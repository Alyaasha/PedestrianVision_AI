"""
sdd_reader.py — Ридер реального Stanford Drone Dataset
=======================================================
Парсит аннотации SDD (annotations.txt), генерирует аннотированные
reference-кадры через PIL и вычисляет инциденты сближения.

Структура данных:
  data/
    annotations/{scene}/{video_id}/annotations.txt
    annotations/{scene}/{video_id}/reference.jpg
    video/{scene}/{video_id}/video.mp4

Формат аннотаций (пробел-разделённый):
  track_id  x_min  y_min  x_max  y_max  frame_id  lost  occluded  generated  "label"

Классы SDD → ВКР:
  Pedestrian → pedestrian
  Biker, Skater → courier_sim
  Cart → robot
  Car, Bus → vehicle  (показываем, не алертим)
"""

from __future__ import annotations

import io
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

# ── Пути ─────────────────────────────────────────────────────────────────────

SDD_ROOT = Path("C:/Users/Алёнка/Documents/МТУСИ/диплом/прототип/data")
ANN_ROOT = SDD_ROOT / "annotations"
VID_ROOT = SDD_ROOT / "video"

# ── Маппинг классов ───────────────────────────────────────────────────────────

SDD_CLASS_MAP: Dict[str, str] = {
    "Pedestrian": "pedestrian",
    "Biker":      "courier_sim",
    "Skater":     "courier_sim",
    "Cart":       "robot",
    "Car":        "vehicle",
    "Bus":        "vehicle",
}

CLASS_COLORS = {
    "pedestrian":  (34,  209, 139),   # зелёный
    "courier_sim": (77,  119, 255),   # синий
    "robot":       (162,  89, 255),   # фиолетовый
    "vehicle":     (180, 120,  60),   # коричневый
}

CLASS_LABELS_RU = {
    "pedestrian":  "Пешеход",
    "courier_sim": "Курьер / СИМ",
    "robot":       "Робот / Тележка",
    "vehicle":     "Транспорт",
}

# Порог инцидента: % диагонали кадра
INCIDENT_DIST_FRAC = 0.025
# Минимальный интервал между повторными регистрациями (кадры)
INCIDENT_COOLDOWN  = 60

FPS_SDD = 30  # SDD снят при 30fps (аннотирован каждый кадр)


# ── Публичные вспомогательные функции ────────────────────────────────────────

def list_scenes() -> List[Dict]:
    """Возвращает все доступные сцены с числом видео и размером."""
    scenes = []
    if not ANN_ROOT.exists():
        return scenes
    for scene in sorted(os.listdir(ANN_ROOT)):
        ann_scene = ANN_ROOT / scene
        vid_scene = VID_ROOT / scene
        if not ann_scene.is_dir():
            continue
        videos = sorted([v for v in os.listdir(ann_scene) if (ann_scene / v).is_dir()])
        size_mb = 0
        if vid_scene.exists():
            for v in videos:
                vp = vid_scene / v / "video.mp4"
                if vp.exists():
                    size_mb += vp.stat().st_size // (1024 * 1024)
        scenes.append({
            "scene":     scene,
            "videos":    len(videos),
            "video_ids": videos,
            "size_mb":   size_mb,
        })
    return scenes


def list_videos(scene: str) -> List[Dict]:
    """Возвращает список видео для сцены с краткой статистикой."""
    ann_scene = ANN_ROOT / scene
    vid_scene = VID_ROOT / scene
    if not ann_scene.exists():
        return []
    result = []
    for vid_id in sorted(os.listdir(ann_scene)):
        ann_path = ann_scene / vid_id / "annotations.txt"
        vid_path = vid_scene / vid_id / "video.mp4"
        ref_path = ann_scene / vid_id / "reference.jpg"
        if not ann_path.exists():
            continue
        size_mb = vid_path.stat().st_size // (1024 * 1024) if vid_path.exists() else 0
        # Быстрая статистика — только уникальные треки и диапазон кадров
        tracks, frames, labels = set(), [], set()
        with open(ann_path, encoding="utf-8") as f:
            for line in f:
                p = line.split()
                if len(p) >= 10:
                    tracks.add(p[0])
                    frames.append(int(p[5]))
                    labels.add(p[9].strip('"'))
        label_counts: Dict[str, int] = defaultdict(int)
        for lb in labels:
            label_counts[SDD_CLASS_MAP.get(lb, "vehicle")] += 1
        result.append({
            "video_id":    vid_id,
            "scene":       scene,
            "has_video":   vid_path.exists(),
            "has_ref":     ref_path.exists(),
            "size_mb":     size_mb,
            "total_tracks": len(tracks),
            "frame_start": min(frames) if frames else 0,
            "frame_end":   max(frames) if frames else 0,
            "duration_sec": round((max(frames) - min(frames)) / FPS_SDD, 1) if frames else 0,
            "sdd_labels":  sorted(labels),
            "vkr_classes": dict(label_counts),
        })
    return result


def parse_annotations(
    scene: str,
    video_id: str,
    start_frame: int = 0,
    end_frame: int = 300,
    skip_lost: bool = True,
) -> Dict[int, List[Dict]]:
    """
    Читает annotations.txt и возвращает dict: frame_id → список объектов.
    Объект: {tid, x1, y1, x2, y2, cx, cy, w, h, label, vkr_class}
    """
    ann_path = ANN_ROOT / scene / video_id / "annotations.txt"
    if not ann_path.exists():
        return {}

    frame_objects: Dict[int, List[Dict]] = defaultdict(list)
    with open(ann_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 10:
                continue
            fid = int(parts[5])
            if fid < start_frame or fid > end_frame:
                continue
            lost = int(parts[6])
            if skip_lost and lost:
                continue
            tid  = int(parts[0])
            x1, y1, x2, y2 = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
            label = parts[9].strip('"')
            vkr   = SDD_CLASS_MAP.get(label, "vehicle")
            frame_objects[fid].append({
                "tid":       tid,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "cx": (x1 + x2) // 2,
                "cy": (y1 + y2) // 2,
                "w":  x2 - x1,
                "h":  y2 - y1,
                "label":     label,
                "vkr_class": vkr,
            })
    return dict(frame_objects)


def get_track_summary(scene: str, video_id: str, max_tracks: int = 50) -> List[Dict]:
    """
    Возвращает сводную информацию по трекам (не более max_tracks самых активных).
    """
    ann_path = ANN_ROOT / scene / video_id / "annotations.txt"
    if not ann_path.exists():
        return []

    track_info: Dict[int, Dict] = {}
    with open(ann_path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) < 10:
                continue
            tid   = int(p[0])
            fid   = int(p[5])
            lost  = int(p[6])
            label = p[9].strip('"')
            vkr   = SDD_CLASS_MAP.get(label, "vehicle")
            cx    = (int(p[1]) + int(p[3])) // 2
            cy    = (int(p[2]) + int(p[4])) // 2
            if tid not in track_info:
                track_info[tid] = {
                    "tid": tid, "label": label, "vkr_class": vkr,
                    "f_start": fid, "f_end": fid,
                    "frames": 0, "lost_frames": 0,
                    "cx_start": cx, "cy_start": cy,
                }
            t = track_info[tid]
            t["f_end"] = max(t["f_end"], fid)
            t["frames"] += 1
            if lost:
                t["lost_frames"] += 1
            t["cx_end"] = cx
            t["cy_end"] = cy

    # Сортируем по длине трека (самые длинные — первые)
    tracks = sorted(track_info.values(), key=lambda t: -(t["f_end"] - t["f_start"]))[:max_tracks]
    for t in tracks:
        t["duration_sec"] = round((t["f_end"] - t["f_start"]) / FPS_SDD, 1)
    return tracks


def detect_incidents(
    scene: str,
    video_id: str,
    start_frame: int = 0,
    end_frame: int = 300,
    img_w: int = 1455,
    img_h: int = 1925,
) -> List[Dict]:
    """
    Ищет инциденты сближения в реальных аннотациях SDD.
    Порог = INCIDENT_DIST_FRAC * диагональ изображения.
    Возвращает список уникальных инцидентов.
    """
    frames = parse_annotations(scene, video_id, start_frame, end_frame)
    if not frames:
        return []

    diag     = math.hypot(img_w, img_h)
    thresh   = INCIDENT_DIST_FRAC * diag  # пикселей
    ppm      = img_w / 50.0               # ~50 м широта сцены → пикс/м

    incidents: List[Dict] = []
    last_inc: Dict[Tuple, int] = {}  # (tid1, tid2) → последний кадр регистрации

    for fid in sorted(frames.keys()):
        objs = frames[fid]
        # Только VKR-классы, не транспорт
        active = [o for o in objs if o["vkr_class"] != "vehicle"]
        for i, a in enumerate(active):
            for b in active[i + 1:]:
                dx = a["cx"] - b["cx"]
                dy = a["cy"] - b["cy"]
                dist_px = math.hypot(dx, dy)
                if dist_px < thresh:
                    key = (min(a["tid"], b["tid"]), max(a["tid"], b["tid"]))
                    if fid - last_inc.get(key, -9999) < INCIDENT_COOLDOWN:
                        continue
                    last_inc[key] = fid
                    # Простой TTC-предиктор (если скорость известна)
                    dist_m    = round(dist_px / ppm, 2)
                    severity  = "critical" if dist_m < 1.5 else "warning"
                    incidents.append({
                        "incident_id": len(incidents) + 1,
                        "frame":       fid,
                        "time_sec":    round(fid / FPS_SDD, 2),
                        "obj1_id":     a["tid"],
                        "obj1_class":  a["vkr_class"],
                        "obj1_label":  a["label"],
                        "obj2_id":     b["tid"],
                        "obj2_class":  b["vkr_class"],
                        "obj2_label":  b["label"],
                        "dist_px":     round(dist_px, 1),
                        "dist_m":      dist_m,
                        "severity":    severity,
                        "scene":       scene,
                        "video_id":    video_id,
                    })
    return incidents


# ── Генерация аннотированных изображений ──────────────────────────────────────

def render_reference_annotated(
    scene: str,
    video_id: str,
    target_frame: Optional[int] = None,
    max_w: int = 800,
) -> bytes:
    """
    Рисует bounding boxes реальных аннотаций поверх reference.jpg.
    Возвращает PNG bytes.
    target_frame: если None — выбирается средний кадр последовательности.
    """
    ref_path = ANN_ROOT / scene / video_id / "reference.jpg"
    ann_path = ANN_ROOT / scene / video_id / "annotations.txt"

    if ref_path.exists():
        img = Image.open(ref_path).convert("RGB")
    else:
        img = Image.new("RGB", (640, 480), (20, 22, 32))

    # Масштабируем если нужно
    orig_w, orig_h = img.size
    if orig_w > max_w:
        scale = max_w / orig_w
        img = img.resize((max_w, int(orig_h * scale)), Image.LANCZOS)
    scale_x = img.width  / orig_w
    scale_y = img.height / orig_h

    draw = ImageDraw.Draw(img)

    if ann_path.exists():
        # Собираем все кадры
        all_frames: List[int] = []
        with open(ann_path, encoding="utf-8") as f:
            for line in f:
                p = line.split()
                if len(p) >= 10 and int(p[6]) == 0:
                    all_frames.append(int(p[5]))

        if not all_frames:
            _draw_no_ann(draw, img.size)
        else:
            # Выбираем target_frame или средний
            mid = sorted(set(all_frames))[len(set(all_frames)) // 2] if target_frame is None else target_frame

            # Читаем только нужный кадр
            objects = []
            with open(ann_path, encoding="utf-8") as f:
                for line in f:
                    p = line.split()
                    if len(p) < 10:
                        continue
                    if int(p[5]) == mid and int(p[6]) == 0:
                        label = p[9].strip('"')
                        vkr   = SDD_CLASS_MAP.get(label, "vehicle")
                        x1 = int(int(p[1]) * scale_x)
                        y1 = int(int(p[2]) * scale_y)
                        x2 = int(int(p[3]) * scale_x)
                        y2 = int(int(p[4]) * scale_y)
                        objects.append({
                            "tid": int(p[0]), "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                            "label": label, "vkr_class": vkr,
                        })

            for obj in objects:
                color = CLASS_COLORS.get(obj["vkr_class"], (150, 150, 150))
                x1, y1, x2, y2 = obj["x1"], obj["y1"], obj["x2"], obj["y2"]
                if x2 <= x1 or y2 <= y1:
                    continue
                # BBox
                for k in range(2):
                    draw.rectangle([(x1+k, y1+k), (x2-k, y2-k)], outline=color)
                # Уголки
                clen = max(5, min(10, (x2-x1)//3))
                for cx, cy, sx, sy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
                    draw.line([(cx, cy),(cx+sx*clen, cy)], fill=color, width=2)
                    draw.line([(cx, cy),(cx, cy+sy*clen)], fill=color, width=2)
                # Метка
                lbl = f"{obj['label']} #{obj['tid']}"
                lw  = len(lbl) * 6 + 4
                lx, ly = x1, max(0, y1 - 14)
                draw.rectangle([(lx, ly), (lx+lw, ly+12)], fill=color)
                draw.text((lx+2, ly+1), lbl, fill=(0, 0, 0))

            # HUD
            hud_h = 18
            draw.rectangle([(0, 0), (img.width, hud_h)], fill=(0, 0, 0))
            draw.text((4, 3), f"SDD / {scene} / {video_id}", fill=(255, 219, 77))
            draw.text((img.width // 2 - 60, 3),
                      f"frame {mid}  |  {len(objects)} objects", fill=(160, 180, 200))
            draw.text((img.width - 130, 3),
                      "YOLOv8m + ByteTrack", fill=(80, 100, 160))
    else:
        _draw_no_ann(draw, img.size)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def _draw_no_ann(draw: ImageDraw.Draw, size: Tuple[int, int]):
    draw.rectangle([(0, 0), size], fill=(20, 22, 32))
    draw.text((size[0]//2 - 60, size[1]//2), "No annotations", fill=(100, 100, 120))


# ── Предварительная генерация reference-кадров для галереи ───────────────────

def pregenerate_reference_frames(out_dir: str = "static/sdd_refs", max_w: int = 640):
    """
    Генерирует аннотированные reference.jpg для каждого scene/video.
    Сохраняет в out_dir/{scene}_{video_id}.png
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    generated = 0
    for scene_info in list_scenes():
        scene = scene_info["scene"]
        for vid_id in scene_info["video_ids"]:
            dst = out_path / f"{scene}_{vid_id}.png"
            if dst.exists():
                continue
            try:
                png = render_reference_annotated(scene, vid_id, max_w=max_w)
                dst.write_bytes(png)
                generated += 1
            except Exception as e:
                print(f"[sdd_reader] Skip {scene}/{vid_id}: {e}")
    return generated


# ── Видео-файлы ───────────────────────────────────────────────────────────────

def video_path(scene: str, video_id: str) -> Optional[Path]:
    p = VID_ROOT / scene / video_id / "video.mp4"
    return p if p.exists() else None
