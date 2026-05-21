"""
demo_images.py — Генератор аннотированных кадров для интерфейса
===============================================================
Создаёт реалистичные PNG-изображения «вид сверху» с bounding-box
аннотациями, имитирующими реальные кадры из Stanford Drone Dataset.

Используется для:
  - Галереи «Dataset Preview» в интерфейсе
  - Страницы анализа видео (пример детекции)
  - Иллюстраций к ВКР (демонстрация работы YOLOv8)
"""

from __future__ import annotations
import io
import math
import random
from typing import List, Tuple, Optional
from PIL import Image, ImageDraw, ImageFont

# ── Константы ────────────────────────────────────────────────────────────────

W, H = 640, 360          # размер кадра

CLASS_COLORS = {
    "pedestrian":  (34,  208, 122),   # зелёный
    "courier_sim": (96,  165, 250),   # синий
    "robot":       (168,  85, 247),   # фиолетовый
}

CLASS_LABELS = {
    "pedestrian":  "Pedestrian",
    "courier_sim": "Courier SIM",
    "robot":       "Robot",
}

CONF_RANGE = {
    "pedestrian":  (0.82, 0.97),
    "courier_sim": (0.76, 0.94),
    "robot":       (0.71, 0.92),
}


# ── Фоновая сцена ─────────────────────────────────────────────────────────────

def _draw_background(draw: ImageDraw.Draw, seed: int = 0):
    """Рисует фон, имитирующий вид сверху (птичий глаз): асфальт + разметка."""
    rng = random.Random(seed)

    # Асфальт — тёмно-серый с лёгкой текстурой
    for y in range(H):
        noise = rng.randint(-3, 3)
        v = 28 + noise
        draw.line([(0, y), (W, y)], fill=(v, v, v))

    # Пешеходная дорожка (светлее)
    wy = H // 3
    for y in range(wy, wy + H//3):
        v = 38
        draw.line([(0, y), (W, y)], fill=(v, v, v))

    # Разметка — зебра
    stripe_w = 22
    for x in range(W//4, W//4 * 3, stripe_w * 2):
        draw.rectangle(
            [(x, wy + 4), (x + stripe_w, wy + H//3 - 4)],
            fill=(55, 55, 52)
        )

    # Газоны по бокам (зелёная подложка)
    draw.rectangle([(0, 0), (W, wy - 1)], fill=(20, 38, 22))
    draw.rectangle([(0, wy + H//3), (W, H)], fill=(18, 35, 20))

    # Мелкий «шум газона»
    for _ in range(400):
        gx = rng.randint(0, W - 1)
        gy = rng.choice(
            list(range(0, wy)) + list(range(wy + H//3, H))
        )
        v = rng.randint(22, 50)
        draw.point((gx, gy), fill=(12, v, 14))

    # Бордюры
    bord = (60, 60, 58)
    draw.rectangle([(0, wy-3), (W, wy+2)], fill=bord)
    draw.rectangle([(0, wy + H//3 - 2), (W, wy + H//3 + 3)], fill=bord)

    # Центральная линия разметки
    for x in range(0, W, 32):
        draw.rectangle([(x, H//2 - 1), (x+18, H//2 + 1)], fill=(90, 85, 60))


# ── Bounding boxes ─────────────────────────────────────────────────────────────

def _draw_bbox(
    draw: ImageDraw.Draw,
    x: float, y: float, w: int, h: int,
    cls: str, track_id: int, conf: float,
    is_alert: bool = False,
    dist_m: Optional[float] = None,
    ttc_sec: Optional[float] = None,
):
    """Рисует один bounding box в стиле YOLOv8 с подписью."""
    color = CLASS_COLORS.get(cls, (200, 200, 200))
    if is_alert:
        color = (255, 70, 60)

    x1 = int(x - w / 2)
    y1 = int(y - h / 2)
    x2 = int(x + w / 2)
    y2 = int(y + h / 2)

    # Clamp to frame and ensure valid rect
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W - 1, x2), min(H - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return  # degenerate bbox, skip

    # Полупрозрачная заливка
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.rectangle([(x1, y1), (x2, y2)], fill=(*color, 28))
    # Нельзя composite напрямую в RGB, поэтому пропускаем fill — только рамка

    # Рамка (2px)
    lw = 2 if not is_alert else 3
    for i in range(lw):
        draw.rectangle([(x1+i, y1+i), (x2-i, y2-i)], outline=color)

    # Уголки (стиль YOLOv8)
    clen = 10
    for cx, cy, sx, sy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        draw.line([(cx, cy), (cx + sx*clen, cy)], fill=color, width=lw+1)
        draw.line([(cx, cy), (cx, cy + sy*clen)], fill=color, width=lw+1)

    # Label background
    label = f"{CLASS_LABELS.get(cls,'?')} #{track_id}  {conf:.2f}"
    lx, ly = x1, max(0, y1 - 18)
    lw_px = len(label) * 6 + 4
    draw.rectangle([(lx, ly), (lx + lw_px, ly + 16)], fill=color)
    draw.text((lx + 2, ly + 2), label, fill=(0, 0, 0))

    # Дополнительная info-строка (TTC/dist)
    if dist_m is not None or ttc_sec is not None:
        parts = []
        if dist_m is not None:
            parts.append(f"d={dist_m:.1f}m")
        if ttc_sec is not None:
            parts.append(f"TTC={ttc_sec:.1f}s")
        info = "  ".join(parts)
        draw.text((x1 + 2, y2 + 2), info, fill=(255, 90, 80))


def _draw_alert_line(
    draw: ImageDraw.Draw,
    obj1: dict, obj2: dict,
    dist_m: float, ttc_sec: Optional[float]
):
    """Пунктирная линия между двумя опасно близкими объектами."""
    x1, y1 = int(obj1["x"]), int(obj1["y"])
    x2, y2 = int(obj2["x"]), int(obj2["y"])
    # Пунктир
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1:
        return
    steps = int(length / 8)
    for i in range(steps):
        if i % 2 == 0:
            tx1 = int(x1 + dx * i / steps)
            ty1 = int(y1 + dy * i / steps)
            tx2 = int(x1 + dx * (i + 1) / steps)
            ty2 = int(y1 + dy * (i + 1) / steps)
            draw.line([(tx1, ty1), (tx2, ty2)], fill=(255, 70, 60), width=1)
    # Метка в середине
    mx, my = (x1 + x2) // 2, (y1 + y2) // 2 - 10
    ttc_txt = f"TTC {ttc_sec:.1f}s" if ttc_sec else ""
    dist_txt = f"d={dist_m:.1f}m"
    label = f"{dist_txt}  {ttc_txt}".strip()
    lw_px = len(label) * 5 + 6
    draw.rectangle([(mx - lw_px//2, my - 8), (mx + lw_px//2, my + 8)],
                   fill=(40, 5, 5), outline=(255, 70, 60))
    draw.text((mx - lw_px//2 + 3, my - 6), label, fill=(255, 100, 90))


# ── Overlay / HUD ─────────────────────────────────────────────────────────────

def _draw_hud(draw: ImageDraw.Draw, frame_idx: int, scene_id: str,
              obj_counts: dict, has_incident: bool):
    """Информационный оверлей (время, сцена, счётчики)."""
    fps = 25
    time_sec = frame_idx / fps
    ts = f"{int(time_sec // 60):02d}:{time_sec % 60:05.2f}"

    # Верхняя строка
    top_bg = (0, 0, 0)
    draw.rectangle([(0, 0), (W, 20)], fill=top_bg)
    draw.text((4, 3), f"SDD / {scene_id}", fill=(34, 208, 122))
    draw.text((W//2 - 60, 3), f"t = {ts}  |  frame {frame_idx}", fill=(160, 180, 200))

    status = "! INCIDENT" if has_incident else "* MONITORING"
    sc = (255, 70, 60) if has_incident else (34, 208, 122)
    draw.text((W - 110, 3), status, fill=sc)

    # Bottom row — counters
    draw.rectangle([(0, H - 18), (W, H)], fill=top_bg)
    x = 4
    for cls, cnt in obj_counts.items():
        label = f"{CLASS_LABELS.get(cls,'?')}: {cnt}"
        col = CLASS_COLORS.get(cls, (200, 200, 200))
        draw.text((x, H - 15), label, fill=col)
        x += len(label) * 6 + 12

    draw.text((W - 140, H - 15), "YOLOv8m + ByteTrack", fill=(80, 100, 130))

    # Camera icon (ASCII)
    draw.ellipse([(W - 22, 2), (W - 8, 16)], outline=(0, 200, 255), width=1)
    draw.text((W - 20, 4), "o", fill=(0, 200, 255))


# ── Главная функция ───────────────────────────────────────────────────────────

def render_frame(
    frame_data: dict,
    scene_id: str = "hyang",
    seed: int = 42,
) -> bytes:
    """
    Рендерит один кадр SDD-демо в PNG.
    frame_data — объект из demo_replay.get_frame(n).
    Возвращает bytes (PNG).
    """
    img  = Image.new("RGB", (W, H), (30, 30, 30))
    draw = ImageDraw.Draw(img)

    _draw_background(draw, seed=seed)

    objects = frame_data.get("objects", [])
    alerts  = frame_data.get("alerts",  [])
    alert_ids = {a["obj1_id"] for a in alerts} | {a["obj2_id"] for a in alerts}

    # Собираем dist/TTC для подписей
    obj_alert_info: dict[int, dict] = {}
    for a in alerts:
        for oid in [a["obj1_id"], a["obj2_id"]]:
            obj_alert_info[oid] = {
                "dist_m":  a.get("dist_m"),
                "ttc_sec": a.get("ttc_sec"),
            }

    rng = random.Random(seed + frame_data.get("frame", 0))

    obj_counts: dict[str, int] = {}
    for obj in objects:
        cls = obj["class"]
        obj_counts[cls] = obj_counts.get(cls, 0) + 1
        conf_lo, conf_hi = CONF_RANGE.get(cls, (0.7, 0.95))
        conf = rng.uniform(conf_lo, conf_hi)
        info = obj_alert_info.get(obj["track_id"], {})
        _draw_bbox(
            draw,
            x=obj["x"], y=obj["y"],
            w=obj.get("w", 20), h=obj.get("h", 40),
            cls=cls,
            track_id=obj["track_id"],
            conf=conf,
            is_alert=obj["track_id"] in alert_ids,
            dist_m=info.get("dist_m"),
            ttc_sec=info.get("ttc_sec"),
        )

    # Линии сближения
    for a in alerts:
        o1 = next((o for o in objects if o["track_id"] == a["obj1_id"]), None)
        o2 = next((o for o in objects if o["track_id"] == a["obj2_id"]), None)
        if o1 and o2:
            _draw_alert_line(draw, o1, o2, a["dist_m"], a.get("ttc_sec"))

    _draw_hud(draw, frame_data.get("frame", 0), scene_id, obj_counts,
              frame_data.get("has_incident", False))

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


# ── Набор «галерейных» кадров ────────────────────────────────────────────────

GALLERY_FRAMES = [
    # (frame_idx, title, description)
    (  0, "Начало наблюдения",
       "8 объектов обнаружены при входе в зону. Пешеходы и курьер на безопасном расстоянии."),
    ( 60, "Пересечение траекторий",
       "Курьер СИМ #6 пересекает путь пешехода #2 — система прогнозирует сближение."),
    (120, "Критическое сближение",
       "d = 3.1 м, TTC = 0.7 с — сработала тревога. Инцидент зарегистрирован в журнале."),
    (180, "Завершение инцидента",
       "Объекты разошлись. Робот-доставщик #8 продолжает патрулирование по периметру."),
    (240, "Повторное сближение",
       "Курьер #7 и пешеход #4 — предупреждение (TTC = 1.1 с). Тревога низкого уровня."),
    (299, "Конец последовательности",
       "Все 8 треков завершены. Итог: 2 критических инцидента, 5 предупреждений."),
]
