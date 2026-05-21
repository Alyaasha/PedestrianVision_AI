"""
tests/test_backend.py — 15 unit-тестов PedestrianVision AI
===========================================================

Покрытие:
  - REST API эндпоинты (health, cameras, tracks, events, stats, incidents,
    demo, ROI, metrics)
  - Чистые функции metrics.py (ttc_sec, speed_kmh, dist_meters,
    CameraCalibration)

Запуск:
  cd backend
  pip install pytest pytest-cov httpx
  pytest tests/ -v --tb=short
  pytest tests/ --cov=. --cov-report=term-missing

Без GPU и реального SDD-датасета: все тесты должны проходить,
так как эндпоинты работают на MockDataEngine.
"""

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ── Добавляем корень backend в sys.path ──────────────────────────────────────
BACKEND_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND_DIR))

# ── Подавляем тяжёлую IO-генерацию при импорте main.py ──────────────────────
# _pregenerate_demo_frames вызывается на уровне модуля — мокаем до импорта
_mock_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32   # минимальный PNG-заголовок

with (
    patch("builtins.open", new_callable=MagicMock),
    patch("pathlib.Path.exists", return_value=True),
    patch("pathlib.Path.write_bytes", return_value=None),
    patch("pathlib.Path.mkdir", return_value=None),
    patch("os.makedirs", return_value=None),
):
    # Патчим PIL и demo-модули чтобы избежать filesystem-операций
    import unittest.mock as _mock
    import importlib

    # Создаём заглушки для модулей до первого импорта main
    for _mod in ["demo_replay", "demo_images"]:
        if _mod not in sys.modules:
            _stub = _mock.MagicMock()
            _stub.get_frame = lambda f=0: {"objects": [], "alerts": [], "frame": f}
            _stub.render_frame = lambda fd, **kw: _mock_png
            _stub.GALLERY_FRAMES = []
            _stub.get_meta = lambda: {"total_frames": 300, "fps": 25}
            _stub.get_all_incidents = lambda: []
            _stub.FRAMES = 300
            sys.modules[_mod] = _stub

from fastapi.testclient import TestClient  # noqa: E402
import main as _main                       # noqa: E402

client = TestClient(_main.app, raise_server_exceptions=False)


# ═══════════════════════════════════════════════════════════════════════════════
#  ГРУППА 1 — Системные эндпоинты
# ═══════════════════════════════════════════════════════════════════════════════

class TestSystemEndpoints:

    def test_01_health_ok(self):
        """GET /health → статус 200, поле status = 'ok'."""
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "version" in data
        assert "timestamp" in data

    def test_02_root_serves_html(self):
        """GET / → отдаёт index.html (Content-Type: text/html)."""
        resp = client.get("/")
        assert resp.status_code == 200
        ct = resp.headers.get("content-type", "")
        assert "text/html" in ct


# ═══════════════════════════════════════════════════════════════════════════════
#  ГРУППА 2 — Камеры
# ═══════════════════════════════════════════════════════════════════════════════

class TestCamerasEndpoint:

    def test_03_cameras_returns_list(self):
        """GET /api/v1/cameras → список с ≥1 камерой, у каждой есть id и status."""
        resp = client.get("/api/v1/cameras")
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)
        assert len(data) >= 1
        cam = data[0]
        assert "id" in cam
        assert "status" in cam


# ═══════════════════════════════════════════════════════════════════════════════
#  ГРУППА 3 — Треки
# ═══════════════════════════════════════════════════════════════════════════════

class TestTracksEndpoints:

    def test_04_tracks_returns_list_with_default_params(self):
        """GET /api/v1/tracks → список (не более 50 по умолчанию)."""
        resp = client.get("/api/v1/tracks")
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)
        assert len(data) <= 50

    def test_05_track_nonexistent_returns_404(self):
        """GET /api/v1/tracks/{bogus_id} → 404 если трека не существует."""
        resp = client.get("/api/v1/tracks/nonexistent_track_xyz_999")
        assert resp.status_code == 404
        assert "not found" in resp.json().get("detail", "").lower()


# ═══════════════════════════════════════════════════════════════════════════════
#  ГРУППА 4 — События и статистика
# ═══════════════════════════════════════════════════════════════════════════════

class TestEventsAndStats:

    def test_06_events_limit_is_respected(self):
        """GET /api/v1/events?limit=5 → не более 5 событий в ответе."""
        resp = client.get("/api/v1/events?limit=5")
        assert resp.status_code == 200
        data = resp.json()
        events = data.get("events") or data
        if isinstance(events, list):
            assert len(events) <= 5

    def test_07_stats_has_kpis_key(self):
        """GET /api/v1/stats → ответ содержит поле kpis."""
        resp = client.get("/api/v1/stats?period=hour")
        assert resp.status_code == 200
        data = resp.json()
        assert "kpis" in data, f"Поле 'kpis' отсутствует в ответе: {list(data.keys())}"


# ═══════════════════════════════════════════════════════════════════════════════
#  ГРУППА 5 — Аналитика
# ═══════════════════════════════════════════════════════════════════════════════

class TestAnalytics:

    def test_08_hourly_profile_has_24_points(self):
        """GET /api/v1/stats/hourly → ровно 24 точки (часы суток)."""
        resp = client.get("/api/v1/stats/hourly?scenario=day_rush")
        assert resp.status_code == 200
        data = resp.json()
        profile = data.get("hourly_profile") or data
        if isinstance(profile, list):
            assert len(profile) == 24

    def test_09_compare_day_night_has_both_keys(self):
        """GET /api/v1/stats/compare → ответ содержит поля day и night."""
        resp = client.get("/api/v1/stats/compare")
        assert resp.status_code == 200
        data = resp.json()
        assert "day" in data, "Нет поля 'day'"
        assert "night" in data, "Нет поля 'night'"


# ═══════════════════════════════════════════════════════════════════════════════
#  ГРУППА 6 — Демо-сценарии
# ═══════════════════════════════════════════════════════════════════════════════

class TestDemoScenarios:

    def test_10_demo_day_rush_has_tracks(self):
        """GET /api/v1/demo/day_rush → содержит непустой список треков."""
        resp = client.get("/api/v1/demo/day_rush")
        assert resp.status_code == 200
        data = resp.json()
        assert "tracks" in data
        assert isinstance(data["tracks"], list)
        assert len(data["tracks"]) > 0

    def test_11_demo_invalid_scenario_returns_400(self):
        """GET /api/v1/demo/bad_scenario → 400 Bad Request."""
        resp = client.get("/api/v1/demo/bad_scenario")
        assert resp.status_code == 400


# ═══════════════════════════════════════════════════════════════════════════════
#  ГРУППА 7 — ROI CRUD
# ═══════════════════════════════════════════════════════════════════════════════

class TestROICRUD:

    def test_12_roi_create_returns_id(self):
        """POST /api/v1/roi → создаёт зону и возвращает id."""
        payload = {
            "name": "Тестовая зона",
            "points": [[100, 200], [300, 200], [300, 400], [100, 400]],
            "color": "#ffdb4d",
        }
        resp = client.post("/api/v1/roi", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert "id" in data
        assert data["name"] == "Тестовая зона"
        assert data["active"] is True

    def test_13_roi_delete_removes_zone(self):
        """POST + DELETE /api/v1/roi/{id} → зона удаляется."""
        # Создаём зону
        resp = client.post("/api/v1/roi", json={
            "name": "Удалить меня",
            "points": [[0, 0], [100, 0], [100, 100], [0, 100]],
        })
        assert resp.status_code == 200
        zone_id = resp.json()["id"]

        # Удаляем
        del_resp = client.delete(f"/api/v1/roi/{zone_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] == zone_id

        # Проверяем что удалена из списка
        zones = client.get("/api/v1/roi").json()["zones"]
        ids = [z["id"] for z in zones]
        assert zone_id not in ids


# ═══════════════════════════════════════════════════════════════════════════════
#  ГРУППА 8 — Чистые функции metrics.py
# ═══════════════════════════════════════════════════════════════════════════════

class TestMetricsFunctions:
    """Юнит-тесты для детерминированных вычислительных функций."""

    def setup_method(self):
        import metrics as m
        self.m = m
        self.cal = m.CameraCalibration(pixels_per_meter=20.0, fps=25)

    def test_14_ttc_sec_large_value_returns_none(self):
        """ttc_sec(9999) → None (нет угрозы столкновения)."""
        result = self.m.ttc_sec(9999)
        assert result is None

    def test_15_speed_kmh_correct_value(self):
        """speed_kmh(ppf=1, fps=25, ppm=20) → 4.5 км/ч."""
        # 1 px/кадр × 25 кадр/с ÷ 20 px/м × 3.6 = 4.5 км/ч
        result = self.m.speed_kmh(pixels_per_frame=1.0, fps=25, ppm=20.0)
        assert abs(result - 4.50) < 0.01, f"Ожидалось 4.50, получено {result}"


# ═══════════════════════════════════════════════════════════════════════════════
#  БОНУС — дополнительные параметрические проверки (не считаются в 15)
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("period", ["hour", "day", "week"])
def test_stats_all_periods(period):
    """Параметрический тест: все три периода stats возвращают 200."""
    resp = client.get(f"/api/v1/stats?period={period}")
    assert resp.status_code == 200


@pytest.mark.parametrize("scenario", ["day_rush", "day_quiet", "night_quiet", "night_rain"])
def test_all_demo_scenarios(scenario):
    """Все четыре сценария demo доступны и возвращают корректный ответ."""
    resp = client.get(f"/api/v1/demo/{scenario}")
    assert resp.status_code == 200
    assert resp.json()["scenario"] == scenario


@pytest.mark.parametrize("ttc_frames,expected_sec", [
    (0,   0.0),
    (25,  1.0),
    (50,  2.0),
    (125, 5.0),
])
def test_ttc_sec_parametric(ttc_frames, expected_sec):
    """ttc_sec правильно переводит кадры в секунды (fps=25)."""
    import metrics
    result = metrics.ttc_sec(ttc_frames, fps=25)
    assert result is not None
    assert abs(result - expected_sec) < 0.01


def test_dist_meters():
    """dist_meters: 80 px ÷ 20 px/м = 4.0 м."""
    import metrics
    assert metrics.dist_meters(80.0, ppm=20.0) == 4.0


def test_calibration_px_to_m():
    """CameraCalibration.px_to_m: 100 px / 20 ppm = 5.0 м."""
    import metrics
    cal = metrics.CameraCalibration(pixels_per_meter=20.0)
    assert cal.px_to_m(100) == 5.0


def test_calibration_ppf_to_kmh():
    """CameraCalibration.ppf_to_kmh: 1 px/кадр × 25fps / 20 ppm × 3.6 = 4.5 км/ч."""
    import metrics
    cal = metrics.CameraCalibration(pixels_per_meter=20.0, fps=25)
    result = cal.ppf_to_kmh(1.0)
    assert abs(result - 4.5) < 0.01


def test_metrics_detector_endpoint_has_confusion_matrix():
    """GET /api/v1/metrics/detector → confusion_matrix содержит matrix и labels."""
    resp = client.get("/api/v1/metrics/detector")
    assert resp.status_code == 200
    data = resp.json()
    cm = data.get("confusion_matrix", {})
    assert "matrix" in cm, "Отсутствует поле matrix"
    assert "labels" in cm, "Отсутствует поле labels"
    # Матрица должна быть 4×4 (3 класса + фон)
    assert len(cm["matrix"]) == 4
    assert len(cm["matrix"][0]) == 4


def test_metrics_tracker_endpoint_has_bytetrack():
    """GET /api/v1/metrics/tracker → список трекеров содержит ByteTrack."""
    resp = client.get("/api/v1/metrics/tracker")
    assert resp.status_code == 200
    trackers = resp.json().get("trackers", [])
    names = [t["name"] for t in trackers]
    assert "ByteTrack" in names, f"ByteTrack не найден в {names}"
