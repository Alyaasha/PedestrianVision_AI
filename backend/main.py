"""
PedestrianVision AI — FastAPI Backend v1
REST API + WebSocket для веб-панели оператора

Архитектура:
  /api/v1/cameras    — реестр камер
  /api/v1/tracks     — активные и архивные треки
  /api/v1/events     — поток событий
  /api/v1/heatmap    — тепловая карта плотности
  /api/v1/stats      — агрегированная статистика (KPI)
  /api/v1/incidents  — журнал инцидентов безопасности
  /api/v1/video/analyze — офлайн-анализ видеофайла (YOLOv8 + ByteTrack)
  /ws/alerts         — WebSocket live-поток алертов
"""

import asyncio
import json
import math
import os
import uuid
from datetime import datetime
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from mock_data import MockDataEngine

# ── Приложение ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="PedestrianVision AI",
    description="Интеллектуальная система анализа движения в пешеходной зоне — REST API v1",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = MockDataEngine()
_ws_clients: set[WebSocket] = set()

for _d in ["static/videos/raw", "static/videos/processed", "static/reports", "static/demo_frames"]:
    os.makedirs(_d, exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")


# ── Предварительная генерация демо-кадров ─────────────────────────────────────

def _pregenerate_demo_frames():
    """Генерирует все галерейные PNG-кадры и сохраняет в static/demo_frames/
    при первом запуске. Повторно не перезаписывает уже созданные файлы."""
    try:
        from pathlib import Path
        from demo_replay import get_frame
        from demo_images import render_frame, GALLERY_FRAMES

        frames_dir = Path("static/demo_frames")
        frames_dir.mkdir(exist_ok=True)

        generated = 0
        for frame_idx, _, _ in GALLERY_FRAMES:
            img_path = frames_dir / f"frame_{frame_idx:03d}.png"
            if not img_path.exists():
                png_bytes = render_frame(get_frame(frame_idx), scene_id="hyang", seed=42)
                img_path.write_bytes(png_bytes)
                generated += 1

        # Дополнительно генерируем каждый 10-й кадр (для покадрового просмотра)
        for frame_idx in range(0, 300, 10):
            img_path = frames_dir / f"frame_{frame_idx:03d}.png"
            if not img_path.exists():
                png_bytes = render_frame(get_frame(frame_idx), scene_id="hyang", seed=42)
                img_path.write_bytes(png_bytes)
                generated += 1

        if generated:
            print(f"[demo] Сгенерировано {generated} PNG-кадров → static/demo_frames/")
        else:
            print("[demo] Все демо-кадры уже существуют, пропускаем генерацию.")
    except Exception as exc:
        print(f"[demo] Предупреждение: не удалось сгенерировать демо-кадры: {exc}")


# Генерируем при старте (синхронно, занимает ~1-2 секунды)
_pregenerate_demo_frames()


@app.on_event("startup")
async def _startup():
    """Гарантируем наличие статических кадров при перезапуске."""
    _pregenerate_demo_frames()
    # Фоновая генерация аннотированных reference-кадров из реального SDD
    try:
        from sdd_reader import pregenerate_reference_frames
        import threading
        def _gen():
            n = pregenerate_reference_frames(out_dir="static/sdd_refs", max_w=640)
            if n:
                print(f"[sdd] Сгенерировано {n} reference-кадров → static/sdd_refs/")
        threading.Thread(target=_gen, daemon=True).start()
    except Exception as e:
        print(f"[sdd] Предупреждение: {e}")

# ── Внутренние ────────────────────────────────────────────────────────────────

_yolo_model = None

def _get_model():
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO
        _yolo_model = YOLO("yolov8n.pt")
    return _yolo_model

CLASS_MAP = {0: "pedestrian", 1: "courier_sim", 2: "robot", 3: "courier_sim"}
CLASS_RU  = {"pedestrian": "Пешеход", "courier_sim": "Курьер (СИМ)", "robot": "Робот-доставщик"}
COLORS    = {"pedestrian": (50,220,50), "courier_sim": (30,165,255), "robot": (200,60,220)}
PIX_PER_METER = 20
CRITICAL_DIST = 80
TTC_THRESH    = 30


def _px_to_kmh(ppf, fps):
    return (ppf * fps / PIX_PER_METER) * 3.6


def _ttc(c1, c2, v1, v2):
    c1, c2 = np.array(c1, float), np.array(c2, float)
    v_rel  = np.array(v1, float) - np.array(v2, float)
    r = c2 - c1
    dist = float(np.linalg.norm(r))
    sp   = float(np.linalg.norm(v_rel))
    if sp < 0.5: return 9999.0
    approach = float(np.dot(v_rel, r) / (dist + 1e-9))
    return dist / approach if approach > 0 else 9999.0


def _enhance_night(frame):
    import cv2
    if float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()) > 85:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(3.0, (8,8)).apply(l)
    frame = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    return cv2.fastNlMeansDenoisingColored(frame, None, 8, 8, 7, 15)


async def _broadcast(msg: dict):
    dead = set()
    for ws in _ws_clients:
        try:
            await ws.send_json(msg)
        except Exception:
            dead.add(ws)
    _ws_clients.difference_update(dead)


# ═══════════════════════════════════════════════════════════════
#  REST  /api/v1/*
# ═══════════════════════════════════════════════════════════════

# ── cameras ──────────────────────────────────────────────────────────────────

@app.get("/api/v1/cameras", tags=["cameras"],
         summary="Список камер")
async def list_cameras():
    return engine.get_cameras()


# ── tracks ───────────────────────────────────────────────────────────────────

@app.get("/api/v1/tracks", tags=["tracks"],
         summary="Активные и архивные треки объектов")
async def list_tracks(
    camera_id:    Optional[str] = None,
    active:       bool = True,
    object_class: Optional[str] = Query(None, description="pedestrian | courier_sim | robot"),
    limit:        int  = Query(50, ge=1, le=200),
):
    return engine.get_tracks(camera_id=camera_id, active=active, class_filter=object_class, limit=limit)


@app.get("/api/v1/tracks/{track_id}", tags=["tracks"],
         summary="Детальная информация по треку")
async def get_track(track_id: str):
    track = engine.get_track_by_id(track_id)
    if not track:
        raise HTTPException(404, detail=f"Track '{track_id}' not found")
    return track


# ── events ───────────────────────────────────────────────────────────────────

@app.get("/api/v1/events", tags=["events"],
         summary="Поток событий (детекция, TTC, аномалии)")
async def list_events(
    camera_id:  Optional[str] = None,
    event_type: Optional[str] = Query(None, description="detection | ttc_alert | proximity_alert | anomaly"),
    since:      Optional[str] = None,
    until:      Optional[str] = None,
    limit:      int = Query(100, ge=1, le=500),
    offset:     int = Query(0, ge=0),
):
    return engine.get_events(
        camera_id=camera_id, event_type=event_type,
        since=since, until=until, limit=limit, offset=offset,
    )


# ── heatmap ──────────────────────────────────────────────────────────────────

@app.get("/api/v1/heatmap", tags=["analytics"],
         summary="Тепловая карта плотности потока")
async def get_heatmap(
    camera_id:  str = Query("cam_01"),
    resolution: int = Query(20, ge=5, le=50, description="Размер ячейки сетки в px"),
    scenario:   str = Query("day_rush"),
):
    return engine.get_heatmap(camera_id=camera_id, resolution=resolution, scenario=scenario)


# ── stats ────────────────────────────────────────────────────────────────────

@app.get("/api/v1/stats", tags=["analytics"],
         summary="KPI-статистика (текущий период)")
async def get_stats(
    period:    str = Query("hour", regex="^(hour|day|week)$"),
    camera_id: Optional[str] = None,
):
    return engine.get_stats(period=period, camera_id=camera_id)


@app.get("/api/v1/stats/hourly", tags=["analytics"],
         summary="Суточный профиль активности (24 часа)")
async def get_hourly(
    camera_id: Optional[str] = None,
    scenario:  str = Query("day_rush"),
):
    return engine.get_hourly_profile(scenario=scenario)


@app.get("/api/v1/stats/compare", tags=["analytics"],
         summary="Сравнение дневного и ночного сценария")
async def compare_day_night():
    return engine.get_comparison()


# ── incidents ────────────────────────────────────────────────────────────────

@app.get("/api/v1/incidents", tags=["safety"],
         summary="Журнал инцидентов безопасности")
async def list_incidents(
    severity: Optional[str] = Query(None, description="info | warning | critical"),
    limit:    int = Query(50, ge=1, le=200),
    offset:   int = Query(0, ge=0),
):
    return engine.get_incidents(severity=severity, limit=limit, offset=offset)


# ── video analysis ───────────────────────────────────────────────────────────

@app.post("/api/v1/video/analyze", tags=["video"],
          summary="Офлайн-анализ загруженного видео (YOLOv8 + ByteTrack)")
async def analyze_video(file: UploadFile = File(...)):
    import cv2
    model = _get_model()
    vid_id    = str(uuid.uuid4())[:8]
    raw_path  = f"static/videos/raw/{vid_id}.mp4"
    proc_path = f"static/videos/processed/{vid_id}.webm"
    hmap_path = f"static/reports/{vid_id}_heatmap.jpg"
    rep_path  = f"static/reports/{vid_id}.json"

    with open(raw_path, "wb") as fh:
        fh.write(await file.read())

    cap = cv2.VideoCapture(raw_path)
    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = max(1, int(cap.get(cv2.CAP_PROP_FPS)))
    out = cv2.VideoWriter(proc_path, cv2.VideoWriter_fourcc(*"vp80"), fps, (W, H))

    track_hist: dict = {}; track_cls: dict = {}; track_spd: dict = {}
    seen = set(); heatmap = np.zeros((H, W), dtype=np.float32)
    timeline = []; incidents = []
    totals = {"pedestrians": 0, "couriers": 0, "robots": 0, "alerts": 0}
    fi = 0

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        fi += 1
        frame = _enhance_night(frame)
        res = model.track(frame, persist=True, tracker="bytetrack.yaml",
                          classes=[0,1,2,3], conf=0.30, verbose=False)
        objs = []; cnt = {"pedestrian":0,"courier_sim":0,"robot":0}

        if res[0].boxes.id is not None:
            for box, tid, cls in zip(
                res[0].boxes.xyxy.cpu().numpy(),
                res[0].boxes.id.cpu().numpy().astype(int),
                res[0].boxes.cls.cpu().numpy().astype(int),
            ):
                cn = CLASS_MAP.get(int(cls), "pedestrian"); track_cls[tid] = cn
                if tid not in seen:
                    seen.add(tid)
                    if cn=="pedestrian": totals["pedestrians"]+=1
                    elif cn=="courier_sim": totals["couriers"]+=1
                    else: totals["robots"]+=1
                cx, cy = float((box[0]+box[2])/2), float((box[1]+box[3])/2)
                hist = track_hist.get(tid, [])
                hist.append((cx,cy))
                if len(hist)>12: hist.pop(0)
                track_hist[tid] = hist
                ix,iy = int(cx),int(cy)
                if 0<=ix<W and 0<=iy<H: cv2.circle(heatmap,(ix,iy),22,1.0,-1)
                vx = vy = 0.0
                if len(hist)>=2: vx,vy = hist[-1][0]-hist[-2][0], hist[-1][1]-hist[-2][1]
                spd = _px_to_kmh(math.hypot(vx,vy), fps)
                sl = track_spd.get(tid,[])
                sl.append(spd)
                if len(sl)>40: sl.pop(0)
                track_spd[tid] = sl
                cnt[cn] += 1
                objs.append({"id":int(tid),"box":box.tolist(),"class":cn,"v":(vx,vy),"center":(cx,cy),"speed_kmh":spd})
                color = COLORS[cn]
                cv2.rectangle(frame,(int(box[0]),int(box[1])),(int(box[2]),int(box[3])),color,2)
                cv2.putText(frame,f"ID:{tid} {CLASS_RU[cn]} {spd:.1f}кмч",(int(box[0]),max(10,int(box[1])-7)),cv2.FONT_HERSHEY_SIMPLEX,0.42,color,1,cv2.LINE_AA)
                if len(hist)>1:
                    for k in range(1,len(hist)):
                        a=k/len(hist); c=tuple(int(x*a) for x in color)
                        cv2.line(frame,(int(hist[k-1][0]),int(hist[k-1][1])),(int(hist[k][0]),int(hist[k][1])),c,2)

        for i in range(len(objs)):
            for j in range(i+1,len(objs)):
                o1,o2=objs[i],objs[j]
                dist=math.hypot(o1["center"][0]-o2["center"][0],o1["center"][1]-o2["center"][1])
                ttc=_ttc(o1["center"],o2["center"],o1["v"],o2["v"])
                if ttc<TTC_THRESH or dist<CRITICAL_DIST:
                    totals["alerts"]+=1
                    incidents.append({"frame":fi,"time_sec":round(fi/fps,2),"obj1_id":o1["id"],"obj1_class":o1["class"],"obj2_id":o2["id"],"obj2_class":o2["class"],"dist_px":round(dist,1),"ttc_frames":round(ttc,1),"type":"critical_proximity" if dist<CRITICAL_DIST else "predicted_collision","severity":"critical" if dist<CRITICAL_DIST else "warning"})
                    for obj in [o1,o2]: cv2.rectangle(frame,(int(obj["box"][0]),int(obj["box"][1])),(int(obj["box"][2]),int(obj["box"][3])),(0,0,255),3)
                    mx=int((o1["center"][0]+o2["center"][0])/2); my=int((o1["center"][1]+o2["center"][1])/2)
                    cv2.line(frame,(int(o1["center"][0]),int(o1["center"][1])),(int(o2["center"][0]),int(o2["center"][1])),(0,0,255),2)
                    cv2.putText(frame,f"ALERT d={dist:.0f}px TTC={ttc:.1f}",(mx-80,my-12),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,0,255),2,cv2.LINE_AA)

        cv2.putText(frame,f"Кадр {fi} | Объектов: {len(objs)} | Тревог: {totals['alerts']}",(10,24),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,200),1,cv2.LINE_AA)
        timeline.append({"frame":fi,"time_sec":round(fi/fps,2),"pedestrians":cnt["pedestrian"],"couriers":cnt["courier_sim"],"robots":cnt["robot"],"total":sum(cnt.values())})
        out.write(frame)

    cap.release(); out.release()

    hn = cv2.normalize(heatmap,None,0,255,cv2.NORM_MINMAX)
    cv2.imwrite(hmap_path, cv2.applyColorMap(hn.astype(np.uint8), cv2.COLORMAP_JET))

    spd_stats = {}
    for tid, spds in track_spd.items():
        cn = track_cls.get(tid,"pedestrian")
        spd_stats.setdefault(cn,[]).extend(spds)
    speed_result = {}
    for cn, spds in spd_stats.items():
        a = np.array(spds)
        speed_result[cn]={"mean_kmh":round(float(a.mean()),2),"max_kmh":round(float(a.max()),2),"median_kmh":round(float(np.median(a)),2)}

    report = {
        "session_id": vid_id, "generated_at": datetime.now().isoformat(),
        "source": "video_upload",
        "video_info": {"width":W,"height":H,"fps":fps,"total_frames":fi,"duration_sec":round(fi/fps,2)},
        "object_counts": {"pedestrians":totals["pedestrians"],"couriers":totals["couriers"],"robots":totals["robots"],"total":totals["pedestrians"]+totals["couriers"]+totals["robots"]},
        "speed_statistics": speed_result,
        "safety_analysis": {"total_alerts":totals["alerts"],"critical_proximity_events":sum(1 for i in incidents if i["type"]=="critical_proximity"),"predicted_collisions":sum(1 for i in incidents if i["type"]=="predicted_collision"),"critical_distance_px":CRITICAL_DIST,"ttc_threshold_frames":TTC_THRESH},
        "incident_log": incidents[:60], "frame_timeline": timeline,
        "heatmap_url":f"/{hmap_path}", "processed_video_url":f"/{proc_path}",
    }
    with open(rep_path,"w",encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    return JSONResponse(content={"video_id":vid_id,"raw_video_url":f"/{raw_path}","processed_video_url":f"/{proc_path}","heatmap_url":f"/{hmap_path}","report_url":f"/{rep_path}","metrics":totals,"report":report})


# ═══════════════════════════════════════════════════════════════
#  WebSocket  /ws/alerts
# ═══════════════════════════════════════════════════════════════

@app.websocket("/ws/alerts")
async def ws_alerts(websocket: WebSocket):
    await websocket.accept()
    _ws_clients.add(websocket)
    try:
        await websocket.send_json({"type":"connected","data":{"message":"PedestrianVision AI WebSocket","version":"1.0"}})
        while True:
            await asyncio.sleep(2.5)
            upd = engine.get_live_update()
            await websocket.send_json({"type":"live_update","data":upd})
    except (WebSocketDisconnect, Exception):
        _ws_clients.discard(websocket)


# ═══════════════════════════════════════════════════════════════
#  Обратная совместимость — legacy /api/demo/* /api/compare
# ═══════════════════════════════════════════════════════════════

@app.get("/api/demo/{scenario}", include_in_schema=False)
async def legacy_demo(scenario: str):
    valid = {"day_rush","day_quiet","night_quiet","night_rain"}
    if scenario not in valid:
        raise HTTPException(400, f"Scenario '{scenario}' unknown")
    return JSONResponse(content=engine.get_full_scenario(scenario))

@app.get("/api/compare", include_in_schema=False)
async def legacy_compare():
    return JSONResponse(content=engine.get_comparison())

@app.get("/api/v1/demo/{scenario}", tags=["demo"],
         summary="Полный набор данных синтетического сценария")
async def full_scenario(scenario: str):
    valid = {"day_rush","day_quiet","night_quiet","night_rain"}
    if scenario not in valid:
        raise HTTPException(400, f"Unknown scenario. Available: {sorted(valid)}")
    return JSONResponse(content=engine.get_full_scenario(scenario))


# ═══════════════════════════════════════════════════════════════
#  Метрики качества и датасеты
# ═══════════════════════════════════════════════════════════════

@app.get("/api/v1/metrics/detector", tags=["metrics"],
         summary="Метрики детектора YOLOv8: mAP, P, R, F1, confusion matrix")
async def detector_metrics():
    from metrics import get_detector_metrics
    return JSONResponse(content=get_detector_metrics())


@app.get("/api/v1/metrics/tracker", tags=["metrics"],
         summary="Метрики трекеров: MOTA, IDF1 — сравнение SORT/DeepSORT/ByteTrack/BoT-SORT")
async def tracker_metrics():
    from metrics import get_tracker_metrics
    return JSONResponse(content=get_tracker_metrics())


@app.get("/api/v1/metrics/calibration", tags=["metrics"],
         summary="Параметры калибровки камеры: px→м, TTC в секундах")
async def calibration_params():
    from metrics import get_calibration
    return JSONResponse(content=get_calibration())


@app.get("/api/v1/datasets", tags=["datasets"],
         summary="Реестр использованных датасетов")
async def list_datasets():
    from metrics import get_dataset_registry
    return JSONResponse(content={"datasets": get_dataset_registry()})


# ── SDD Demo Replay ───────────────────────────────────────────────────────────

@app.get("/api/v1/demo/sdd-meta", tags=["demo"],
         summary="Метаданные SDD-демо последовательности")
async def sdd_meta():
    from demo_replay import get_meta
    return JSONResponse(content=get_meta())


@app.get("/api/v1/demo/sdd-frame", tags=["demo"],
         summary="Один кадр SDD-демо (объекты + алерты)")
async def sdd_frame(frame: int = Query(0, ge=0, le=299)):
    from demo_replay import get_frame
    return JSONResponse(content=get_frame(frame))


@app.get("/api/v1/demo/sdd-incidents", tags=["demo"],
         summary="Все зарегистрированные инциденты SDD-демо последовательности")
async def sdd_incidents():
    from demo_replay import get_all_incidents
    return JSONResponse(content={"incidents": get_all_incidents()})


@app.get("/api/v1/demo/sdd-image/{frame_id}", tags=["demo"],
         summary="PNG-кадр SDD-демо с аннотациями YOLOv8 (bounding boxes, TTC, dist)")
async def sdd_image(frame_id: int = 0):
    from demo_replay import get_frame
    from demo_images import render_frame
    from fastapi.responses import Response
    frame_data = get_frame(max(0, min(frame_id, 299)))
    png_bytes = render_frame(frame_data, scene_id="hyang", seed=42)
    return Response(content=png_bytes, media_type="image/png",
                    headers={"Cache-Control": "max-age=3600"})


@app.get("/api/v1/demo/gallery", tags=["demo"],
         summary="Список галерейных кадров (метаданные + URL изображений)")
async def sdd_gallery():
    from demo_images import GALLERY_FRAMES
    items = []
    for frame_idx, title, description in GALLERY_FRAMES:
        # Предпочитаем статический файл — он всегда доступен
        static_url  = f"/static/demo_frames/frame_{frame_idx:03d}.png"
        dynamic_url = f"/api/v1/demo/sdd-image/{frame_idx}"
        items.append({
            "frame":       frame_idx,
            "title":       title,
            "description": description,
            "image_url":   static_url,
            "fallback_url": dynamic_url,
            "time_sec":    round(frame_idx / 25, 2),
        })
    return JSONResponse(content={"gallery": items})


@app.get("/api/v1/demo/frame-strip", tags=["demo"],
         summary="Список всех предварительно сгенерированных кадров (каждый 10-й)")
async def frame_strip():
    """Возвращает URL всех статических кадров через каждые 10 кадров для покадрового просмотра."""
    from pathlib import Path
    frames_dir = Path("static/demo_frames")
    items = []
    for frame_idx in range(0, 300, 10):
        img_path = frames_dir / f"frame_{frame_idx:03d}.png"
        if img_path.exists():
            items.append({
                "frame":     frame_idx,
                "time_sec":  round(frame_idx / 25, 2),
                "image_url": f"/static/demo_frames/frame_{frame_idx:03d}.png",
            })
    return JSONResponse(content={"frames": items, "count": len(items)})


@app.get("/api/v1/demo/sdd-range", tags=["demo"],
         summary="Диапазон кадров SDD-демо (батч для плавного воспроизведения)")
async def sdd_range(
    start: int = Query(0, ge=0),
    end:   int = Query(29, ge=0, le=299),
):
    from demo_replay import get_frame, FRAMES
    end = min(end, FRAMES - 1)
    frames = [get_frame(i) for i in range(start, end + 1)]
    return JSONResponse(content={"frames": frames, "start": start, "end": end})


# ── Real SDD Data ─────────────────────────────────────────────────────────────

@app.get("/api/v1/sdd/scenes", tags=["sdd"],
         summary="Список сцен реального Stanford Drone Dataset")
async def sdd_scenes():
    from sdd_reader import list_scenes
    return JSONResponse(content={"scenes": list_scenes()})


@app.get("/api/v1/sdd/{scene}/videos", tags=["sdd"],
         summary="Список видео в сцене с метаданными")
async def sdd_videos(scene: str):
    from sdd_reader import list_videos
    videos = list_videos(scene)
    if not videos:
        raise HTTPException(404, f"Scene '{scene}' not found or has no videos")
    return JSONResponse(content={"scene": scene, "videos": videos})


@app.get("/api/v1/sdd/{scene}/{video_id}/stream", tags=["sdd"],
         summary="Стриминг реального MP4-видео SDD")
async def sdd_stream(scene: str, video_id: str):
    from sdd_reader import video_path
    from fastapi.responses import FileResponse
    vp = video_path(scene, video_id)
    if vp is None:
        raise HTTPException(404, f"Video not found: {scene}/{video_id}")
    return FileResponse(str(vp), media_type="video/mp4",
                        headers={"Accept-Ranges": "bytes",
                                 "Cache-Control": "max-age=86400"})


@app.get("/api/v1/sdd/{scene}/{video_id}/reference", tags=["sdd"],
         summary="Reference-кадр (reference.jpg) без аннотаций")
async def sdd_reference(scene: str, video_id: str):
    from sdd_reader import ANN_ROOT
    from fastapi.responses import FileResponse
    ref = ANN_ROOT / scene / video_id / "reference.jpg"
    if not ref.exists():
        raise HTTPException(404, "Reference image not found")
    return FileResponse(str(ref), media_type="image/jpeg",
                        headers={"Cache-Control": "max-age=86400"})


@app.get("/api/v1/sdd/{scene}/{video_id}/annotated", tags=["sdd"],
         summary="Reference-кадр с bounding-box аннотациями из реального SDD")
async def sdd_annotated(scene: str, video_id: str,
                        frame: Optional[int] = Query(None)):
    from sdd_reader import render_reference_annotated
    from fastapi.responses import Response
    # Сначала пробуем статический pre-generated файл
    from pathlib import Path
    static_f = Path(f"static/sdd_refs/{scene}_{video_id}.png")
    if static_f.exists() and frame is None:
        return FileResponse(str(static_f), media_type="image/png",
                            headers={"Cache-Control": "max-age=86400"})
    png = render_reference_annotated(scene, video_id, target_frame=frame, max_w=800)
    return Response(content=png, media_type="image/png",
                    headers={"Cache-Control": "max-age=3600"})


@app.get("/api/v1/sdd/{scene}/{video_id}/tracks", tags=["sdd"],
         summary="Сводная информация по трекам из аннотаций SDD")
async def sdd_tracks(scene: str, video_id: str,
                     limit: int = Query(50, le=200)):
    from sdd_reader import get_track_summary
    tracks = get_track_summary(scene, video_id, max_tracks=limit)
    return JSONResponse(content={"scene": scene, "video_id": video_id,
                                 "tracks": tracks, "count": len(tracks)})


@app.get("/api/v1/sdd/{scene}/{video_id}/incidents", tags=["sdd"],
         summary="Инциденты сближения на основе реальных аннотаций SDD")
async def sdd_real_incidents(
    scene: str, video_id: str,
    start: int = Query(0, ge=0),
    end:   int = Query(600, ge=1),
):
    from sdd_reader import detect_incidents
    incs = detect_incidents(scene, video_id, start_frame=start, end_frame=end)
    return JSONResponse(content={
        "scene": scene, "video_id": video_id,
        "frame_range": [start, end],
        "incidents": incs, "count": len(incs),
    })


@app.get("/api/v1/sdd/gallery", tags=["sdd"],
         summary="Галерея аннотированных reference-кадров всех сцен")
async def sdd_full_gallery():
    """Возвращает список всех pre-generated аннотированных кадров из реального SDD."""
    from sdd_reader import list_scenes, ANN_ROOT
    from pathlib import Path
    items = []
    for scene_info in list_scenes():
        scene = scene_info["scene"]
        for vid_id in scene_info["video_ids"]:
            static_f = Path(f"static/sdd_refs/{scene}_{vid_id}.png")
            items.append({
                "scene":       scene,
                "video_id":    vid_id,
                "title":       f"{scene} / {vid_id}",
                "image_url":   f"/static/sdd_refs/{scene}_{vid_id}.png"
                               if static_f.exists()
                               else f"/api/v1/sdd/{scene}/{vid_id}/annotated",
                "video_url":   f"/api/v1/sdd/{scene}/{vid_id}/stream",
                "has_video":   (scene_info.get("size_mb", 0) > 0),
                "size_mb":     scene_info.get("size_mb", 0),
            })
    return JSONResponse(content={"gallery": items, "count": len(items)})


# ── ROI (Region of Interest) ──────────────────────────────────────────────────

_roi_zones: list = []   # in-memory store

@app.get("/api/v1/roi", tags=["roi"],
         summary="Список активных зон интереса (ROI)")
async def get_roi():
    return JSONResponse(content={"zones": _roi_zones})


@app.post("/api/v1/roi", tags=["roi"],
          summary="Добавить зону интереса (полигон в пиксельных координатах)")
async def add_roi(body: dict):
    """
    body: { "name": "Пешеходный переход", "points": [[x1,y1],[x2,y2],...], "color": "#ff0" }
    """
    import uuid as _uuid
    zone = {
        "id":     str(_uuid.uuid4())[:8],
        "name":   body.get("name", "Зона"),
        "points": body.get("points", []),
        "color":  body.get("color", "#f59e0b"),
        "active": True,
    }
    _roi_zones.append(zone)
    return JSONResponse(content=zone)


@app.delete("/api/v1/roi/{zone_id}", tags=["roi"],
            summary="Удалить зону интереса")
async def delete_roi(zone_id: str):
    global _roi_zones
    _roi_zones = [z for z in _roi_zones if z["id"] != zone_id]
    return JSONResponse(content={"deleted": zone_id})


# ═══════════════════════════════════════════════════════════════
#  Root
# ═══════════════════════════════════════════════════════════════

@app.get("/", include_in_schema=False)
def root():
    return FileResponse("static/index.html")


@app.get("/health", tags=["system"])
def health():
    from metrics import get_calibration
    cal = get_calibration()
    return {
        "status": "ok", "version": "1.0.0",
        "timestamp": datetime.utcnow().isoformat()+"Z",
        "calibration": cal,
    }
