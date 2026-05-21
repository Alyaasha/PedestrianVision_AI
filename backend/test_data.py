"""
Генератор синтетических тестовых данных для двух сценариев:
  - Дневные условия (день_пик, день_тихий)
  - Ночные условия (ночь_тихая, ночь_дождь)
"""

import math
import random
import numpy as np
from scipy.ndimage import gaussian_filter


# Параметры сценариев
SCENARIOS = {
    "day_rush": {
        "duration_sec": 120, "fps": 25,
        "max_concurrent": 22,
        "pedestrian_ratio": 0.55, "courier_ratio": 0.30, "robot_ratio": 0.15,
        "speed_mult": 1.0, "incident_rate": 0.018,
        "hour": 17,
        "description": "Дневные условия — час пик (17:00)",
        "light": "day", "seed": 42,
    },
    "day_quiet": {
        "duration_sec": 90, "fps": 25,
        "max_concurrent": 7,
        "pedestrian_ratio": 0.65, "courier_ratio": 0.20, "robot_ratio": 0.15,
        "speed_mult": 1.05, "incident_rate": 0.004,
        "hour": 14,
        "description": "Дневные условия — спокойный период (14:00)",
        "light": "day", "seed": 77,
    },
    "night_quiet": {
        "duration_sec": 90, "fps": 25,
        "max_concurrent": 5,
        "pedestrian_ratio": 0.20, "courier_ratio": 0.35, "robot_ratio": 0.45,
        "speed_mult": 0.72, "incident_rate": 0.014,
        "hour": 2,
        "description": "Ночные условия — минимальная активность (02:00)",
        "light": "night", "seed": 123,
    },
    "night_rain": {
        "duration_sec": 90, "fps": 25,
        "max_concurrent": 4,
        "pedestrian_ratio": 0.15, "courier_ratio": 0.30, "robot_ratio": 0.55,
        "speed_mult": 0.58, "incident_rate": 0.026,
        "hour": 23,
        "description": "Ночные условия — дождь, ограниченная видимость (23:00)",
        "light": "night", "seed": 99,
    },
}

WIDTH, HEIGHT = 1280, 720
PIX_PER_METER = 20  # масштаб: 20 px = 1 м


# ── Вспомогательные функции ──────────────────────────────────────────────────

def kmh_to_pf(kmh: float, fps: int) -> float:
    """Скорость км/ч → пикселей/кадр."""
    return (kmh / 3.6) * PIX_PER_METER / fps


def choose_class(p: dict, rng: random.Random) -> str:
    r = rng.random()
    if r < p["pedestrian_ratio"]:
        return "pedestrian"
    if r < p["pedestrian_ratio"] + p["courier_ratio"]:
        return "courier_sim"
    return "robot"


def base_speed_kmh(cls: str, rng: random.Random) -> float:
    return {
        "pedestrian": rng.uniform(3.5, 6.5),
        "courier_sim": rng.uniform(10.0, 18.0),
        "robot": rng.uniform(3.8, 7.5),
    }[cls]


def random_route(rng: random.Random):
    """Возвращает (sx, sy, ex, ey) — маршрут через пешеходную зону."""
    zone_y = (290, 430)  # основная полоса движения

    route = rng.choice([
        "lr", "rl", "tb", "bt", "diag_1", "diag_2",
    ])
    zy1, zy2 = zone_y
    if route == "lr":
        sx, sy = -60, rng.randint(zy1, zy2)
        ex, ey = WIDTH + 60, sy + rng.randint(-40, 40)
    elif route == "rl":
        sx, sy = WIDTH + 60, rng.randint(zy1, zy2)
        ex, ey = -60, sy + rng.randint(-40, 40)
    elif route == "tb":
        sx, sy = rng.randint(570, 710), -60
        ex, ey = sx + rng.randint(-30, 30), HEIGHT + 60
    elif route == "bt":
        sx, sy = rng.randint(570, 710), HEIGHT + 60
        ex, ey = sx + rng.randint(-30, 30), -60
    elif route == "diag_1":
        sx, sy = -60, rng.randint(zy1, zy2)
        ex, ey = WIDTH + 60, rng.randint(zy1, zy2)
    else:
        sx, sy = WIDTH + 60, rng.randint(zy1, zy2)
        ex, ey = -60, rng.randint(zy1, zy2)
    return sx, sy, ex, ey


# ── Генерация треков ─────────────────────────────────────────────────────────

def build_tracks(p: dict, rng: random.Random, np_rng: np.random.RandomState) -> list:
    fps = p["fps"]
    total_frames = p["duration_sec"] * fps
    total_objects = p["max_concurrent"] * 4

    tracks = []
    for tid in range(1, total_objects + 1):
        cls = choose_class(p, rng)
        speed_kmh = base_speed_kmh(cls, rng) * p["speed_mult"]
        speed_pf = kmh_to_pf(speed_kmh, fps)

        sx, sy, ex, ey = random_route(rng)
        dx, dy = ex - sx, ey - sy
        dist = math.hypot(dx, dy)
        if dist < 50:
            continue

        travel_frames = max(10, int(dist / max(speed_pf, 0.5)))
        spawn = rng.randint(0, max(0, total_frames - travel_frames - 5))

        noise_scale = {"pedestrian": 3.5, "courier_sim": 2.0, "robot": 0.8}[cls]

        positions = []
        for f in range(travel_frames):
            t = f / travel_frames
            # Синусоидальное ускорение/торможение
            vel_factor = 1.0 + 0.15 * math.sin(t * math.pi)
            spd = speed_kmh * vel_factor
            x = sx + dx * t + float(np_rng.normal(0, noise_scale))
            y = sy + dy * t + float(np_rng.normal(0, noise_scale))
            positions.append({
                "frame": spawn + f,
                "x": round(x, 1),
                "y": round(y, 1),
                "speed_kmh": round(abs(spd), 2),
            })

        tracks.append({"id": tid, "class": cls, "positions": positions})

    return tracks


# ── Аналитика по кадрам ───────────────────────────────────────────────────────

def build_timeline(tracks: list, p: dict) -> list:
    fps = p["fps"]
    total_sec = p["duration_sec"]

    # Индекс: frame -> список объектов
    frame_index: dict[int, list] = {}
    for tr in tracks:
        for pos in tr["positions"]:
            f = pos["frame"]
            frame_index.setdefault(f, []).append((tr["class"], pos["speed_kmh"]))

    timeline = []
    for sec in range(total_sec):
        f = sec * fps
        entries = frame_index.get(f, [])
        counts = {"pedestrian": 0, "courier_sim": 0, "robot": 0}
        speeds = {"pedestrian": [], "courier_sim": [], "robot": []}
        for cls, spd in entries:
            counts[cls] += 1
            speeds[cls].append(spd)

        def avg(lst):
            return round(float(np.mean(lst)), 2) if lst else 0.0

        timeline.append({
            "time_sec": sec,
            "pedestrians": counts["pedestrian"],
            "couriers": counts["courier_sim"],
            "robots": counts["robot"],
            "total": sum(counts.values()),
            "avg_speed_pedestrian": avg(speeds["pedestrian"]),
            "avg_speed_courier": avg(speeds["courier_sim"]),
            "avg_speed_robot": avg(speeds["robot"]),
        })
    return timeline


# ── Тепловая карта ────────────────────────────────────────────────────────────

def build_heatmap(tracks: list) -> list:
    grid_h, grid_w = 36, 64  # 720/20, 1280/20
    hmap = np.zeros((grid_h, grid_w), dtype=np.float32)

    for tr in tracks:
        for pos in tr["positions"][::3]:
            gx = int(pos["x"] / 20)
            gy = int(pos["y"] / 20)
            if 0 <= gx < grid_w and 0 <= gy < grid_h:
                hmap[gy, gx] += 1.0

    hmap = gaussian_filter(hmap, sigma=2.5)
    if hmap.max() > 0:
        hmap /= hmap.max()
    return hmap.tolist()


# ── Инциденты ────────────────────────────────────────────────────────────────

def detect_incidents(tracks: list, p: dict, rng: random.Random) -> list:
    fps = p["fps"]
    critical_dist = 55  # px
    warn_dist = 90      # px

    # Строим индекс по секундам (быстрее попарного сравнения всех кадров)
    by_sec: dict[int, list] = {}
    for tr in tracks:
        for pos in tr["positions"][::fps]:  # 1 раз в секунду
            sec = pos["frame"] // fps
            by_sec.setdefault(sec, []).append((tr["id"], tr["class"], pos))

    incidents = []
    for sec, objs in by_sec.items():
        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                id1, cls1, p1 = objs[i]
                id2, cls2, p2 = objs[j]
                dist = math.hypot(p1["x"] - p2["x"], p1["y"] - p2["y"])
                if dist > warn_dist:
                    continue
                if rng.random() > p["incident_rate"] * 20:
                    continue
                incidents.append({
                    "time_sec": sec,
                    "frame": sec * fps,
                    "object1_id": id1, "object1_class": cls1,
                    "object2_id": id2, "object2_class": cls2,
                    "distance_px": round(dist, 1),
                    "x": round((p1["x"] + p2["x"]) / 2, 1),
                    "y": round((p1["y"] + p2["y"]) / 2, 1),
                    "type": "critical_proximity" if dist < critical_dist else "predicted_collision",
                })
    return incidents[:80]


# ── Суточный профиль ─────────────────────────────────────────────────────────

def hourly_profile(scenario: str, seed: int) -> list:
    rng = random.Random(seed + 1000)

    def bell(h, center, sigma, amp):
        return amp * math.exp(-((h - center) ** 2) / (2 * sigma ** 2))

    is_day = "day" in scenario
    profile = []
    for h in range(24):
        if is_day:
            ped = bell(h, 8, 1.5, 28) + bell(h, 13, 1.2, 18) + bell(h, 18, 2, 35) + 4
            cour = bell(h, 9, 2, 14) + bell(h, 12, 1, 10) + bell(h, 19, 1.5, 20) + 2
            rob = bell(h, 7, 1, 7) + bell(h, 12, 1.5, 9) + bell(h, 20, 2, 14) + 2
        else:
            ped = bell(h, 22, 1.5, 6) + bell(h, 2, 1, 3) + 1
            cour = bell(h, 21, 2, 8) + bell(h, 3, 1.5, 5) + 1
            rob = bell(h, 1, 2, 22) + bell(h, 4, 1.5, 16) + bell(h, 22, 2, 18) + 4

        noise = rng.uniform(0.88, 1.12)
        profile.append({
            "hour": h,
            "pedestrians": round(max(0, ped * noise)),
            "couriers": round(max(0, cour * noise)),
            "robots": round(max(0, rob * noise)),
        })
    return profile


# ── Распределение скоростей ───────────────────────────────────────────────────

def speed_distribution(tracks: list) -> dict:
    raw: dict[str, list] = {"pedestrian": [], "courier_sim": [], "robot": []}
    for tr in tracks:
        for pos in tr["positions"][::4]:
            raw[tr["class"]].append(pos["speed_kmh"])

    result = {}
    for cls, spds in raw.items():
        if not spds:
            continue
        arr = np.array(spds, dtype=float)
        counts, edges = np.histogram(arr, bins=24, range=(0, 30))
        result[cls] = {
            "mean": round(float(arr.mean()), 2),
            "median": round(float(np.median(arr)), 2),
            "std": round(float(arr.std()), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "histogram": {
                "counts": counts.tolist(),
                "bins": [round(float(b), 2) for b in edges[:-1]],
            },
        }
    return result


# ── Главная функция ───────────────────────────────────────────────────────────

def generate_scenario(scenario: str) -> dict:
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")

    p = SCENARIOS[scenario]
    rng = random.Random(p["seed"])
    np_rng = np.random.RandomState(p["seed"])

    tracks = build_tracks(p, rng, np_rng)
    timeline = build_timeline(tracks, p)
    hmap = build_heatmap(tracks)
    incidents = detect_incidents(tracks, p, rng)
    hour_profile = hourly_profile(scenario, p["seed"])
    spd_dist = speed_distribution(tracks)

    counts = {
        "pedestrians": sum(1 for t in tracks if t["class"] == "pedestrian"),
        "couriers": sum(1 for t in tracks if t["class"] == "courier_sim"),
        "robots": sum(1 for t in tracks if t["class"] == "robot"),
    }

    # Обрезаем треки для передачи клиенту (макс 200 точек на трек)
    compact_tracks = []
    for tr in tracks:
        compact_tracks.append({
            "id": tr["id"],
            "class": tr["class"],
            "positions": tr["positions"][::2][:200],
        })

    return {
        "scenario": scenario,
        "description": p["description"],
        "light_condition": p["light"],
        "video_info": {
            "width": WIDTH, "height": HEIGHT,
            "fps": p["fps"], "duration_sec": p["duration_sec"],
        },
        "object_counts": counts,
        "tracks": compact_tracks,
        "frame_timeline": timeline,
        "incidents": incidents,
        "heatmap": hmap,
        "hourly_profile": hour_profile,
        "speed_distribution": spd_dist,
    }


def generate_comparison() -> dict:
    """Сравнение дневного и ночного сценариев для итогового графика."""
    day = generate_scenario("day_rush")
    night = generate_scenario("night_quiet")
    return {
        "day": {
            "label": "День (час пик)",
            "hourly_profile": day["hourly_profile"],
            "object_counts": day["object_counts"],
            "incident_count": len(day["incidents"]),
            "speed_distribution": day["speed_distribution"],
        },
        "night": {
            "label": "Ночь (тихий период)",
            "hourly_profile": night["hourly_profile"],
            "object_counts": night["object_counts"],
            "incident_count": len(night["incidents"]),
            "speed_distribution": night["speed_distribution"],
        },
    }
