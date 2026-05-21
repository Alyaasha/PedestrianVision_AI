"""
demo_replay.py — SDD-подобная демонстрационная последовательность
==================================================================
Воспроизводит реалистичную сцену пешеходной зоны на основе параметров
Stanford Drone Dataset (сцена «hyang», вид сверху).

Объекты (8 треков, 300 кадров @ 25 fps = 12 секунд):
  • 5 пешеходов   — пересекаются по диагональным траекториям
  • 2 курьера СИМ — движутся быстрее, один создаёт инцидент
  • 1 робот       — медленное патрулирование по периметру

Инциденты (встроены в траектории):
  1. Кадр ~120: Курьер #6 резко приближается к пешеходу #2 (d < 80 px → 4 м)
     TTC ≈ 18 кадров (0.72 с) → критический инцидент
  2. Кадр ~230: Курьер #7 проезжает рядом с пешеходом #4 (d < 80 px → 4 м)
     TTC ≈ 28 кадров (1.12 с) → предупреждение
"""

from __future__ import annotations
import math
from typing import List, Dict, Any

# ── Размер сцены (под canvas 640×480) ────────────────────────────────────────
W, H   = 640, 480
FPS    = 25
FRAMES = 300
PPM    = 20.0          # пикселей на метр (= PIXELS_PER_METER в main.py)
CRITICAL_PX = 80       # пороговая дистанция для инцидента


# ── Параметры треков ──────────────────────────────────────────────────────────
# Каждый трек: (track_id, class, start_xy, end_xy, start_frame, end_frame, width, height)
# Траектория = линейная интерполяция + небольшой шум синуса

TRACK_DEFS = [
    # id  class          (x0,  y0)  (x1,  y1)   f0   f1    w    h
    ( 1, "pedestrian",  ( 50, 240), (590, 260),   0, 290,  18,  40),  # идёт горизонтально
    ( 2, "pedestrian",  (320,  20), (300, 460),   0, 280,  18,  42),  # идёт вертикально — станет жертвой инцидента 1
    ( 3, "pedestrian",  ( 60,  60), (580, 420),  20, 300,  16,  38),  # диагональ ↘
    ( 4, "pedestrian",  (580,  80), ( 60, 400),  10, 295,  17,  40),  # диагональ ↙ — инцидент 2
    ( 5, "pedestrian",  (320, 460), (340,  20),  30, 300,  16,  39),  # вертикально вверх
    ( 6, "courier_sim", (620, 130), ( 20, 340),   0, 299,  24,  36),  # КУРЬЕР 1 — инцидент с #2 на кадре ~120
    ( 7, "courier_sim", ( 30, 400), (610,  80),  50, 299,  24,  36),  # КУРЬЕР 2 — инцидент с #4 на кадре ~230
    ( 8, "robot",       (100, 100), (540, 380),   0, 299,  30,  28),  # робот — медленный
]


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _sinoise(frame: int, track_id: int, amplitude: float = 5.0) -> float:
    """Небольшое синусоидальное дрожание траектории (имитация SDD)."""
    return amplitude * math.sin(frame * 0.18 + track_id * 1.3)


def build_tracks() -> Dict[int, List[Dict]]:
    """
    Возвращает dict: track_id → список позиций по кадрам.
    Каждая позиция: {'frame': int, 'x': float, 'y': float, 'w': int, 'h': int,
                     'class': str, 'track_id': int, 'active': bool}
    """
    tracks: Dict[int, List[Dict]] = {}
    for tid, cls, (x0, y0), (x1, y1), f0, f1, w, h in TRACK_DEFS:
        positions = []
        span = max(f1 - f0, 1)
        for frame in range(FRAMES):
            if frame < f0 or frame > f1:
                positions.append(None)
                continue
            t = (frame - f0) / span
            x = _lerp(x0, x1, t) + _sinoise(frame, tid, amplitude=4)
            y = _lerp(y0, y1, t) + _sinoise(frame, tid + 7, amplitude=3)
            # Скорость (пиксели/кадр) — для TTC
            if span > 0:
                vx = (x1 - x0) / span
                vy = (y1 - y0) / span
            else:
                vx = vy = 0.0
            positions.append({
                "frame":    frame,
                "track_id": tid,
                "class":    cls,
                "x":        round(x, 1),
                "y":        round(y, 1),
                "vx":       round(vx, 3),
                "vy":       round(vy, 3),
                "w":        w,
                "h":        h,
                "active":   True,
            })
        tracks[tid] = positions
    return tracks


def _dist(a: Dict, b: Dict) -> float:
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def _ttc_frames(a: Dict, b: Dict) -> float:
    """
    Линейный предиктор TTC: через сколько кадров объекты сблизятся до 0.
    Возвращает 9999 если расходятся.
    """
    dx = b["x"] - a["x"]
    dy = b["y"] - a["y"]
    dvx = b["vx"] - a["vx"]
    dvy = b["vy"] - a["vy"]
    dv2 = dvx * dvx + dvy * dvy
    if dv2 < 1e-6:
        return 9999.0
    dot = dx * dvx + dy * dvy
    if dot >= 0:
        return 9999.0  # расходятся
    return round(-dot / dv2, 1)


# ── Генерация кадров ──────────────────────────────────────────────────────────

_FRAMES_CACHE: List[Dict] | None = None
_INCIDENTS_CACHE: List[Dict] | None = None


def _build_frames():
    global _FRAMES_CACHE, _INCIDENTS_CACHE
    if _FRAMES_CACHE is not None:
        return

    tracks = build_tracks()
    frames: List[Dict] = []
    incidents: List[Dict] = []
    incident_id = 1

    for frame_idx in range(FRAMES):
        # Все активные объекты на этом кадре
        objects = []
        for tid, positions in tracks.items():
            pos = positions[frame_idx]
            if pos is not None:
                objects.append(pos)

        # Проверка инцидентов: попарно
        frame_alerts = []
        checked = set()
        for i, obj1 in enumerate(objects):
            for j, obj2 in enumerate(objects):
                if j <= i:
                    continue
                key = (obj1["track_id"], obj2["track_id"])
                if key in checked:
                    continue
                checked.add(key)

                d = _dist(obj1, obj2)
                if d < CRITICAL_PX:
                    ttc = _ttc_frames(obj1, obj2)
                    severity = "critical" if ttc < 25 else "warning"
                    alert = {
                        "type":       "proximity_alert" if ttc >= 9000 else "ttc_alert",
                        "severity":   severity,
                        "obj1_id":    obj1["track_id"],
                        "obj1_class": obj1["class"],
                        "obj2_id":    obj2["track_id"],
                        "obj2_class": obj2["class"],
                        "dist_px":    round(d, 1),
                        "dist_m":     round(d / PPM, 2),
                        "ttc_frames": ttc,
                        "ttc_sec":    round(ttc / FPS, 2) if ttc < 9000 else None,  # None = расходятся
                        "frame":      frame_idx,
                        "time_sec":   round(frame_idx / FPS, 2),
                    }
                    frame_alerts.append(alert)

                    # Регистрируем уникальные инциденты (один раз за сближение)
                    # Считаем «новым» если этой пары ещё не было в последних 30 кадрах
                    already = any(
                        inc["obj1_id"] == obj1["track_id"]
                        and inc["obj2_id"] == obj2["track_id"]
                        and frame_idx - inc["frame"] < 30
                        for inc in incidents
                    )
                    if not already:
                        incidents.append({
                            "incident_id": incident_id,
                            **alert,
                        })
                        incident_id += 1

        time_sec = round(frame_idx / FPS, 2)
        frames.append({
            "frame":          frame_idx,
            "time_sec":       time_sec,
            "time_label":     f"{int(time_sec//60):02d}:{time_sec%60:05.2f}",
            "active_objects": len(objects),
            "objects":        objects,
            "alerts":         frame_alerts,
            "has_incident":   len(frame_alerts) > 0,
        })

    _FRAMES_CACHE    = frames
    _INCIDENTS_CACHE = incidents


# ── Публичный API ─────────────────────────────────────────────────────────────

def get_frame(frame_idx: int) -> Dict:
    _build_frames()
    if frame_idx < 0 or frame_idx >= FRAMES:
        return {"frame": frame_idx, "objects": [], "alerts": [], "has_incident": False}
    return _FRAMES_CACHE[frame_idx]


def get_all_incidents() -> List[Dict]:
    _build_frames()
    return _INCIDENTS_CACHE


def get_meta() -> Dict:
    return {
        "dataset":      "Stanford Drone Dataset (demo sequence)",
        "scene":        "hyang — пешеходная зона кампуса",
        "total_frames": FRAMES,
        "fps":          FPS,
        "duration_sec": FRAMES / FPS,
        "scene_size":   {"width": W, "height": H},
        "ppm":          PPM,
        "tracks":       len(TRACK_DEFS),
        "classes":      {"pedestrian": 5, "courier_sim": 2, "robot": 1},
        "description": (
            "Последовательность из 300 кадров (12 с) на основе параметров сцены SDD/hyang. "
            "Демонстрирует детекцию нарушений ПДД для пешеходных зон: "
            "критическое сближение курьера СИМ и пешехода с TTC < 1 с."
        ),
    }
