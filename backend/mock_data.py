"""
MockDataEngine — детерминированный генератор данных для API /api/v1/*
Используется как fallback если PostgreSQL/Redis недоступны.
Имитирует поведение реального детектора + трекера.
"""
import math
import random
import time
import uuid
from datetime import datetime, timedelta
from typing import Optional
import numpy as np
from scipy.ndimage import gaussian_filter

# ─── Константы ───────────────────────────────────────────────────────────────
CAMERAS = [
    {"id": "cam_01", "display_name": "Камера 1 — Центральный вход",
     "location_name": "Вход в пешеходную зону", "status": "online",
     "lat": 55.7558, "lon": 37.6176, "fps": 25, "resolution": "1280×720"},
    {"id": "cam_02", "display_name": "Камера 2 — Пересечение потоков",
     "location_name": "Центральный узел", "status": "online",
     "lat": 55.7560, "lon": 37.6180, "fps": 25, "resolution": "1280×720"},
    {"id": "cam_03", "display_name": "Камера 3 — Зона доставки",
     "location_name": "Выход / зона доставки", "status": "online",
     "lat": 55.7555, "lon": 37.6185, "fps": 30, "resolution": "1920×1080"},
]

CLASS_RU = {
    "pedestrian": "Пешеход",
    "courier_sim": "Курьер (СИМ)",
    "robot": "Робот-доставщик",
}

# Параметры сценариев
SCENARIOS = {
    "day_rush": {
        "duration_sec": 120, "fps": 25, "max_concurrent": 22,
        "ratios": {"pedestrian": 0.55, "courier_sim": 0.30, "robot": 0.15},
        "speed_mult": 1.0, "incident_rate": 0.018, "hour": 17,
        "description": "Дневные условия — час пик (17:00)", "light": "day", "seed": 42,
    },
    "day_quiet": {
        "duration_sec": 90, "fps": 25, "max_concurrent": 7,
        "ratios": {"pedestrian": 0.65, "courier_sim": 0.20, "robot": 0.15},
        "speed_mult": 1.05, "incident_rate": 0.004, "hour": 14,
        "description": "Дневные условия — спокойный период (14:00)", "light": "day", "seed": 77,
    },
    "night_quiet": {
        "duration_sec": 90, "fps": 25, "max_concurrent": 5,
        "ratios": {"pedestrian": 0.20, "courier_sim": 0.35, "robot": 0.45},
        "speed_mult": 0.72, "incident_rate": 0.014, "hour": 2,
        "description": "Ночные условия — минимальная активность (02:00)", "light": "night", "seed": 123,
    },
    "night_rain": {
        "duration_sec": 90, "fps": 25, "max_concurrent": 4,
        "ratios": {"pedestrian": 0.15, "courier_sim": 0.30, "robot": 0.55},
        "speed_mult": 0.58, "incident_rate": 0.026, "hour": 23,
        "description": "Ночные условия — дождь, ограниченная видимость (23:00)", "light": "night", "seed": 99,
    },
}

W, H = 1280, 720
PIX_PER_METER = 20


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _bell(h, center, sigma, amp):
    return amp * math.exp(-((h - center) ** 2) / (2 * sigma ** 2))


def _kmh_to_pf(kmh, fps):
    return (kmh / 3.6) * PIX_PER_METER / fps


def _choose_class(ratios, rng):
    r = rng.random()
    cum = 0.0
    for cls, ratio in ratios.items():
        cum += ratio
        if r < cum:
            return cls
    return "pedestrian"


def _base_speed(cls, rng):
    return {"pedestrian": rng.uniform(3.5, 6.5),
            "courier_sim": rng.uniform(10.0, 18.0),
            "robot": rng.uniform(3.8, 7.5)}[cls]


def _random_route(rng):
    zy = (290, 430)
    rtype = rng.choice(["lr", "rl", "tb", "bt", "diag"])
    if rtype == "lr":
        return -60, rng.randint(*zy), W+60, rng.randint(*zy)
    if rtype == "rl":
        return W+60, rng.randint(*zy), -60, rng.randint(*zy)
    if rtype == "tb":
        x = rng.randint(570, 710)
        return x, -60, x+rng.randint(-30, 30), H+60
    if rtype == "bt":
        x = rng.randint(570, 710)
        return x, H+60, x+rng.randint(-30, 30), -60
    # diag
    sx = rng.choice([-60, W+60])
    return sx, rng.randint(*zy), W+60-sx-60, rng.randint(*zy)


# ─── Генерация треков ─────────────────────────────────────────────────────────

def _build_tracks(p, rng, np_rng):
    fps = p["fps"]
    total = p["duration_sec"] * fps
    tracks = []
    for tid in range(1, p["max_concurrent"] * 4 + 1):
        cls = _choose_class(p["ratios"], rng)
        speed = _base_speed(cls, rng) * p["speed_mult"]
        spf = _kmh_to_pf(speed, fps)
        sx, sy, ex, ey = _random_route(rng)
        dx, dy = ex - sx, ey - sy
        dist = math.hypot(dx, dy)
        if dist < 50:
            continue
        frames = max(10, int(dist / max(spf, 0.5)))
        spawn = rng.randint(0, max(0, total - frames - 5))
        noise = {"pedestrian": 3.5, "courier_sim": 2.0, "robot": 0.8}[cls]
        positions = []
        for f in range(frames):
            t = f / frames
            vf = 1.0 + 0.15 * math.sin(t * math.pi)
            positions.append({
                "frame": spawn + f,
                "x": round(sx + dx * t + float(np_rng.normal(0, noise)), 1),
                "y": round(sy + dy * t + float(np_rng.normal(0, noise)), 1),
                "speed_kmh": round(abs(speed * vf), 2),
            })
        tracks.append({"id": tid, "class": cls,
                        "spawn": spawn, "positions": positions})
    return tracks


def _build_incidents(tracks, p, rng):
    fps = p["fps"]
    by_sec = {}
    for tr in tracks:
        for pos in tr["positions"][::fps]:
            sec = pos["frame"] // fps
            by_sec.setdefault(sec, []).append((tr["id"], tr["class"], pos))
    incidents = []
    for sec, objs in by_sec.items():
        for i in range(len(objs)):
            for j in range(i+1, len(objs)):
                id1, cls1, p1 = objs[i]
                id2, cls2, p2 = objs[j]
                d = math.hypot(p1["x"]-p2["x"], p1["y"]-p2["y"])
                if d > 90 or rng.random() > p["incident_rate"] * 20:
                    continue
                sev = "critical" if d < 50 else "warning"
                incidents.append({
                    "id": str(uuid.uuid4())[:8],
                    "time_sec": sec,
                    "frame": sec * fps,
                    "object1_id": id1, "object1_class": cls1,
                    "object2_id": id2, "object2_class": cls2,
                    "distance_px": round(d, 1),
                    "x": round((p1["x"]+p2["x"])/2, 1),
                    "y": round((p1["y"]+p2["y"])/2, 1),
                    "severity": sev,
                    "type": "critical_proximity" if d < 50 else "predicted_collision",
                    "camera_id": "cam_01",
                    "occurred_at": (datetime.utcnow() - timedelta(seconds=p["duration_sec"]-sec)).isoformat() + "Z",
                })
    return incidents[:80]


def _build_heatmap(tracks, resolution=20):
    gw = W // resolution
    gh = H // resolution
    grid = np.zeros((gh, gw), dtype=np.float32)
    for tr in tracks:
        for pos in tr["positions"][::3]:
            gx = int(pos["x"] / resolution)
            gy = int(pos["y"] / resolution)
            if 0 <= gx < gw and 0 <= gy < gh:
                grid[gy, gx] += 1.0
    grid = gaussian_filter(grid, sigma=2.5)
    if grid.max() > 0:
        grid /= grid.max()
    return grid.tolist()


def _hourly_profile(scenario, seed):
    rng = random.Random(seed + 1000)
    is_day = "day" in scenario
    profile = []
    for h in range(24):
        if is_day:
            ped  = _bell(h,8,1.5,28)+_bell(h,13,1.2,18)+_bell(h,18,2,35)+4
            cour = _bell(h,9,2,14)+_bell(h,12,1,10)+_bell(h,19,1.5,20)+2
            rob  = _bell(h,7,1,7)+_bell(h,12,1.5,9)+_bell(h,20,2,14)+2
        else:
            ped  = _bell(h,22,1.5,6)+_bell(h,2,1,3)+1
            cour = _bell(h,21,2,8)+_bell(h,3,1.5,5)+1
            rob  = _bell(h,1,2,22)+_bell(h,4,1.5,16)+_bell(h,22,2,18)+4
        n = rng.uniform(0.88, 1.12)
        profile.append({
            "hour": h,
            "pedestrians": round(max(0, ped*n)),
            "couriers": round(max(0, cour*n)),
            "robots": round(max(0, rob*n)),
        })
    return profile


def _speed_dist(tracks):
    raw = {"pedestrian": [], "courier_sim": [], "robot": []}
    for tr in tracks:
        for pos in tr["positions"][::4]:
            raw[tr["class"]].append(pos["speed_kmh"])
    result = {}
    for cls, spds in raw.items():
        if not spds:
            continue
        arr = np.array(spds, float)
        counts, edges = np.histogram(arr, bins=24, range=(0, 30))
        result[cls] = {
            "mean": round(float(arr.mean()), 2),
            "median": round(float(np.median(arr)), 2),
            "std": round(float(arr.std()), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "histogram": {"counts": counts.tolist(),
                          "bins": [round(float(b), 2) for b in edges[:-1]]},
        }
    return result


# ─── MockDataEngine ───────────────────────────────────────────────────────────

class MockDataEngine:
    """Stateful mock that provides all /api/v1/* data."""

    _cache: dict = {}

    def _scenario_data(self, scenario: str) -> dict:
        if scenario not in self._cache:
            p = SCENARIOS[scenario]
            rng = random.Random(p["seed"])
            np_rng = np.random.RandomState(p["seed"])
            tracks = _build_tracks(p, rng, np_rng)
            incidents = _build_incidents(tracks, p, rng)
            hmap = _build_heatmap(tracks)
            hourly = _hourly_profile(scenario, p["seed"])
            spd = _speed_dist(tracks)
            counts = {
                "pedestrians": sum(1 for t in tracks if t["class"] == "pedestrian"),
                "couriers":    sum(1 for t in tracks if t["class"] == "courier_sim"),
                "robots":      sum(1 for t in tracks if t["class"] == "robot"),
            }
            tl = self._timeline(tracks, p)
            self._cache[scenario] = dict(
                tracks=tracks, incidents=incidents, heatmap=hmap,
                hourly=hourly, speeds=spd, counts=counts,
                timeline=tl, params=p,
            )
        return self._cache[scenario]

    def _timeline(self, tracks, p):
        fps = p["fps"]
        total = p["duration_sec"]
        fi = {}
        for tr in tracks:
            for pos in tr["positions"]:
                fi.setdefault(pos["frame"], []).append((tr["class"], pos["speed_kmh"]))
        tl = []
        for sec in range(total):
            f = sec * fps
            entries = fi.get(f, [])
            cnt = {"pedestrian": 0, "courier_sim": 0, "robot": 0}
            spd = {"pedestrian": [], "courier_sim": [], "robot": []}
            for cls, s in entries:
                cnt[cls] += 1; spd[cls].append(s)
            avg = lambda lst: round(float(np.mean(lst)), 2) if lst else 0.0
            tl.append({
                "time_sec": sec,
                "pedestrians": cnt["pedestrian"],
                "couriers": cnt["courier_sim"],
                "robots": cnt["robot"],
                "total": sum(cnt.values()),
                "avg_speed_pedestrian": avg(spd["pedestrian"]),
                "avg_speed_courier": avg(spd["courier_sim"]),
                "avg_speed_robot": avg(spd["robot"]),
            })
        return tl

    # ── Public API ──────────────────────────────────────────────────────────

    def get_cameras(self):
        return {"cameras": CAMERAS, "total": len(CAMERAS)}

    def get_tracks(self, camera_id=None, active=True, class_filter=None, limit=50):
        d = self._scenario_data("day_rush")
        now = datetime.utcnow()
        result = []
        for tr in d["tracks"]:
            if class_filter and tr["class"] != class_filter:
                continue
            last = tr["positions"][-1] if tr["positions"] else {}
            speeds = [p["speed_kmh"] for p in tr["positions"]]
            result.append({
                "id": str(uuid.UUID(int=tr["id"])),
                "track_id_local": tr["id"],
                "camera_id": camera_id or "cam_01",
                "object_class": tr["class"],
                "object_class_ru": CLASS_RU[tr["class"]],
                "is_active": active,
                "frame_count": len(tr["positions"]),
                "avg_speed_kmh": round(float(np.mean(speeds)), 2) if speeds else 0.0,
                "max_speed_kmh": round(float(np.max(speeds)), 2) if speeds else 0.0,
                "last_x": last.get("x", 0),
                "last_y": last.get("y", 0),
                "first_seen": (now - timedelta(seconds=len(tr["positions"])/25)).isoformat()+"Z",
                "last_seen": now.isoformat()+"Z",
            })
        return {"tracks": result[:limit], "total": len(result), "active": active}

    def get_track_by_id(self, track_id: str):
        # Just return first track as example
        d = self._scenario_data("day_rush")
        if d["tracks"]:
            tr = d["tracks"][0]
            return {**tr, "id": track_id,
                    "positions_sample": tr["positions"][:50]}
        return None

    def get_events(self, camera_id=None, event_type=None, since=None, until=None, limit=100, offset=0):
        d = self._scenario_data("day_rush")
        events = []
        now = datetime.utcnow()
        # Build events from incidents + detections
        for inc in d["incidents"]:
            if event_type and event_type not in ("ttc_alert", "proximity_alert", inc["type"]):
                continue
            events.append({
                "id": inc["id"],
                "event_type": "proximity_alert" if inc["type"] == "critical_proximity" else "ttc_alert",
                "camera_id": inc.get("camera_id", "cam_01"),
                "object_class": inc["object1_class"],
                "occurred_at": inc["occurred_at"],
                "x": inc["x"], "y": inc["y"],
                "severity": inc["severity"],
                "description": f"Сближение #{inc['object1_id']} и #{inc['object2_id']}, d={inc['distance_px']:.0f}px",
                "payload": {"dist_px": inc["distance_px"],
                            "object2_class": inc["object2_class"]},
            })
        # Add synthetic detection events
        for sec in range(0, min(d["params"]["duration_sec"], 30), 3):
            cls = random.choice(["pedestrian", "courier_sim", "robot"])
            events.append({
                "id": str(uuid.uuid4())[:8],
                "event_type": "detection",
                "camera_id": camera_id or "cam_01",
                "object_class": cls,
                "occurred_at": (now - timedelta(seconds=d["params"]["duration_sec"]-sec)).isoformat()+"Z",
                "x": random.uniform(100, 1180),
                "y": random.uniform(290, 430),
                "severity": "info",
                "description": f"Обнаружен объект класса {CLASS_RU[cls]}",
                "payload": {"speed_kmh": round(random.uniform(3, 15), 1)},
            })
        events.sort(key=lambda e: e["occurred_at"], reverse=True)
        return {
            "events": events[offset:offset+limit],
            "total": len(events),
            "offset": offset, "limit": limit,
        }

    def get_heatmap(self, camera_id="cam_01", resolution=20, scenario="day_rush"):
        d = self._scenario_data(scenario)
        hmap = _build_heatmap(d["tracks"], resolution)
        gw = W // resolution
        gh = H // resolution
        return {
            "camera_id": camera_id, "scenario": scenario,
            "resolution_px": resolution,
            "grid_w": gw, "grid_h": gh,
            "density_grid": hmap,
            "max_density": 1.0,
            "generated_at": datetime.utcnow().isoformat()+"Z",
        }

    def get_stats(self, period="hour", camera_id=None):
        d = self._scenario_data("day_rush")
        dn = self._scenario_data("night_quiet")
        c = d["counts"]
        inc_day = len(d["incidents"])
        inc_night = len(dn["incidents"])
        return {
            "period": period,
            "camera_id": camera_id or "all",
            "generated_at": datetime.utcnow().isoformat()+"Z",
            "kpis": {
                "total_objects": c["pedestrians"]+c["couriers"]+c["robots"],
                "pedestrians": c["pedestrians"],
                "couriers": c["couriers"],
                "robots": c["robots"],
                "total_incidents": inc_day,
                "critical_incidents": sum(1 for i in d["incidents"] if i["severity"]=="critical"),
                "avg_speed_pedestrian_kmh": round(float(d["speeds"].get("pedestrian",{}).get("mean",4.8)),2),
                "avg_speed_courier_kmh": round(float(d["speeds"].get("courier_sim",{}).get("mean",13.2)),2),
                "avg_speed_robot_kmh": round(float(d["speeds"].get("robot",{}).get("mean",5.9)),2),
                "peak_density_hour": 17,
                "incident_rate_per_hour": round(inc_day / 2, 1),
            },
            "comparison": {
                "day_incidents": inc_day,
                "night_incidents": inc_night,
                "day_objects": c["pedestrians"]+c["couriers"]+c["robots"],
                "night_objects": sum(dn["counts"].values()),
            },
            "speed_statistics": d["speeds"],
        }

    def get_hourly_profile(self, scenario="day_rush"):
        d = self._scenario_data(scenario)
        return {
            "scenario": scenario,
            "description": SCENARIOS[scenario]["description"],
            "light_condition": SCENARIOS[scenario]["light"],
            "hourly_profile": d["hourly"],
            "generated_at": datetime.utcnow().isoformat()+"Z",
        }

    def get_incidents(self, severity=None, limit=50, offset=0):
        d = self._scenario_data("day_rush")
        incs = d["incidents"]
        if severity:
            incs = [i for i in incs if i["severity"] == severity]
        return {
            "incidents": incs[offset:offset+limit],
            "total": len(incs), "offset": offset, "limit": limit,
        }

    def get_live_update(self):
        """Snapshot для WebSocket push — меняется каждый вызов."""
        rng = random.Random(int(time.time()))
        active_count = rng.randint(3, 18)
        has_alert = rng.random() < 0.15
        cls_list = ["pedestrian", "courier_sim", "robot"]
        objs = [{
            "id": rng.randint(1, 50),
            "class": rng.choice(cls_list),
            "x": round(rng.uniform(80, 1200), 1),
            "y": round(rng.uniform(290, 430), 1),
            "speed_kmh": round(rng.uniform(2, 17), 1),
        } for _ in range(active_count)]
        alert = None
        if has_alert and len(objs) >= 2:
            o1, o2 = objs[0], objs[1]
            alert = {
                "type": "proximity_alert",
                "severity": rng.choice(["warning", "critical"]),
                "obj1_id": o1["id"], "obj1_class": o1["class"],
                "obj2_id": o2["id"], "obj2_class": o2["class"],
                "dist_px": round(rng.uniform(30, 80), 1),
                "occurred_at": datetime.utcnow().isoformat()+"Z",
            }
        return {
            "timestamp": datetime.utcnow().isoformat()+"Z",
            "active_objects": len(objs),
            "objects": objs,
            "alert": alert,
        }

    def get_full_scenario(self, scenario: str) -> dict:
        d = self._scenario_data(scenario)
        p = d["params"]
        compact_tracks = [
            {"id": t["id"], "class": t["class"],
             "positions": t["positions"][::2][:200]}
            for t in d["tracks"]
        ]
        return {
            "scenario": scenario,
            "description": p["description"],
            "light_condition": p["light"],
            "video_info": {"width": W, "height": H, "fps": p["fps"], "duration_sec": p["duration_sec"]},
            "object_counts": d["counts"],
            "tracks": compact_tracks,
            "frame_timeline": d["timeline"],
            "incidents": d["incidents"],
            "heatmap": d["heatmap"],
            "hourly_profile": d["hourly"],
            "speed_distribution": d["speeds"],
        }

    def get_comparison(self):
        day = self._scenario_data("day_rush")
        night = self._scenario_data("night_quiet")
        return {
            "day":   {"label": "День (час пик)", "hourly_profile": day["hourly"],
                      "object_counts": day["counts"], "incident_count": len(day["incidents"]),
                      "speed_distribution": day["speeds"]},
            "night": {"label": "Ночь (тихий период)", "hourly_profile": night["hourly"],
                      "object_counts": night["counts"], "incident_count": len(night["incidents"]),
                      "speed_distribution": night["speeds"]},
        }
