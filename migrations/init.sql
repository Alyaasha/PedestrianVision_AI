-- ============================================================
-- PedestrianVision AI — PostgreSQL Schema v1
-- 6 таблиц: cameras, sessions, tracks, events, incidents,
--            heatmap_snapshots
-- Расширения: pgvector (HNSW-индекс), TimescaleDB-compatible
-- ============================================================

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS vector;          -- pgvector
CREATE EXTENSION IF NOT EXISTS pg_trgm;         -- fuzzy search

-- ────────────────────────────────────────────────────────────
-- 1. cameras — реестр камер
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS cameras (
    id            TEXT PRIMARY KEY,                 -- 'cam_01'
    display_name  TEXT NOT NULL,
    location_name TEXT NOT NULL,
    latitude      DOUBLE PRECISION,
    longitude     DOUBLE PRECISION,
    fov_degrees   INTEGER DEFAULT 90,
    resolution_w  INTEGER DEFAULT 1280,
    resolution_h  INTEGER DEFAULT 720,
    fps           INTEGER DEFAULT 25,
    status        TEXT    NOT NULL DEFAULT 'online'
                  CHECK (status IN ('online','offline','error')),
    kafka_topic   TEXT    NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ────────────────────────────────────────────────────────────
-- 2. sessions — сеансы анализа (загрузка видео / live)
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS sessions (
    id            UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    camera_id     TEXT REFERENCES cameras(id) ON DELETE SET NULL,
    source_type   TEXT NOT NULL CHECK (source_type IN ('live','upload','demo')),
    scenario      TEXT,
    started_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ended_at      TIMESTAMPTZ,
    duration_sec  DOUBLE PRECISION,
    total_objects INTEGER DEFAULT 0,
    total_alerts  INTEGER DEFAULT 0,
    meta          JSONB   DEFAULT '{}'::JSONB
);

-- ────────────────────────────────────────────────────────────
-- 3. tracks — треки объектов
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS tracks (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id      UUID REFERENCES sessions(id) ON DELETE CASCADE,
    camera_id       TEXT REFERENCES cameras(id) ON DELETE SET NULL,
    track_id_local  INTEGER NOT NULL,           -- ID внутри сессии
    object_class    TEXT NOT NULL
                    CHECK (object_class IN ('pedestrian','courier_sim','robot','unknown')),
    first_seen      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_seen       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    is_active       BOOLEAN DEFAULT TRUE,
    frame_count     INTEGER DEFAULT 0,
    avg_speed_kmh   DOUBLE PRECISION,
    max_speed_kmh   DOUBLE PRECISION,
    path_length_m   DOUBLE PRECISION,
    -- pgvector: эмбеддинг Re-ID (128-мерный)
    reid_embedding  vector(128),
    -- Последняя известная позиция
    last_x          DOUBLE PRECISION,
    last_y          DOUBLE PRECISION,
    bbox_last       JSONB,
    meta            JSONB DEFAULT '{}'::JSONB,
    UNIQUE (session_id, track_id_local)
);

-- HNSW-индекс для быстрого поиска по Re-ID вектору
CREATE INDEX IF NOT EXISTS tracks_reid_hnsw
    ON tracks USING hnsw (reid_embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- ────────────────────────────────────────────────────────────
-- 4. events — поток событий детекции (timeseries-ready)
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS events (
    id            BIGSERIAL PRIMARY KEY,
    session_id    UUID    REFERENCES sessions(id) ON DELETE CASCADE,
    camera_id     TEXT    REFERENCES cameras(id),
    track_id      UUID    REFERENCES tracks(id) ON DELETE SET NULL,
    event_type    TEXT    NOT NULL
                  CHECK (event_type IN (
                      'detection','speed_violation','zone_entry',
                      'zone_exit','ttc_alert','proximity_alert','anomaly')),
    object_class  TEXT,
    occurred_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    frame_number  INTEGER,
    x             DOUBLE PRECISION,
    y             DOUBLE PRECISION,
    speed_kmh     DOUBLE PRECISION,
    confidence    DOUBLE PRECISION,
    payload       JSONB DEFAULT '{}'::JSONB
);

-- Составной индекс для фильтрации по времени + типу
CREATE INDEX IF NOT EXISTS events_time_type
    ON events (occurred_at DESC, event_type);

CREATE INDEX IF NOT EXISTS events_camera_time
    ON events (camera_id, occurred_at DESC);

-- ────────────────────────────────────────────────────────────
-- 5. incidents — инциденты безопасности
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS incidents (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id      UUID   REFERENCES sessions(id) ON DELETE CASCADE,
    camera_id       TEXT   REFERENCES cameras(id),
    occurred_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at     TIMESTAMPTZ,
    severity        TEXT NOT NULL DEFAULT 'warning'
                    CHECK (severity IN ('info','warning','critical')),
    incident_type   TEXT NOT NULL
                    CHECK (incident_type IN (
                        'critical_proximity','predicted_collision',
                        'speed_violation','unusual_trajectory','crowd_density')),
    track_id_1      UUID REFERENCES tracks(id) ON DELETE SET NULL,
    track_id_2      UUID REFERENCES tracks(id) ON DELETE SET NULL,
    dist_px         DOUBLE PRECISION,
    ttc_frames      DOUBLE PRECISION,
    ttc_seconds     DOUBLE PRECISION GENERATED ALWAYS AS (ttc_frames / 25.0) STORED,
    x               DOUBLE PRECISION,
    y               DOUBLE PRECISION,
    -- MinIO object key для клипа инцидента
    clip_object_key TEXT,
    is_reviewed     BOOLEAN DEFAULT FALSE,
    operator_note   TEXT,
    payload         JSONB DEFAULT '{}'::JSONB
);

CREATE INDEX IF NOT EXISTS incidents_time_sev
    ON incidents (occurred_at DESC, severity);

-- ────────────────────────────────────────────────────────────
-- 6. heatmap_snapshots — снимки тепловых карт
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS heatmap_snapshots (
    id            BIGSERIAL PRIMARY KEY,
    camera_id     TEXT  REFERENCES cameras(id),
    session_id    UUID  REFERENCES sessions(id) ON DELETE CASCADE,
    captured_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    period        TEXT NOT NULL CHECK (period IN ('realtime','hourly','daily')),
    resolution_px INTEGER NOT NULL DEFAULT 20,
    grid_w        INTEGER NOT NULL,
    grid_h        INTEGER NOT NULL,
    -- JSONB матрица плотностей [grid_h][grid_w]
    density_grid  JSONB NOT NULL,
    max_density   DOUBLE PRECISION,
    meta          JSONB DEFAULT '{}'::JSONB
);

CREATE INDEX IF NOT EXISTS hmap_camera_time
    ON heatmap_snapshots (camera_id, captured_at DESC);

-- ────────────────────────────────────────────────────────────
-- Seed data: 3 демо-камеры
-- ────────────────────────────────────────────────────────────
INSERT INTO cameras (id, display_name, location_name, latitude, longitude,
                     fov_degrees, resolution_w, resolution_h, fps,
                     status, kafka_topic)
VALUES
    ('cam_01', 'Камера 1 — Центральный вход',   'Пешеходная зона, вход',
     55.7558, 37.6176, 120, 1280, 720, 25, 'online', 'camera-cam_01'),
    ('cam_02', 'Камера 2 — Пересечение потоков', 'Пешеходная зона, центр',
     55.7560, 37.6180, 90,  1280, 720, 25, 'online', 'camera-cam_02'),
    ('cam_03', 'Камера 3 — Зона доставки',       'Пешеходная зона, выход',
     55.7555, 37.6185, 110, 1920, 1080, 30, 'online', 'camera-cam_03')
ON CONFLICT (id) DO NOTHING;
