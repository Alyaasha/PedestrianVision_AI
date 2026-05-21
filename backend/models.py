"""
models.py — Структура базы данных PedestrianVision AI
=====================================================
SQLAlchemy 2.0 ORM-модели для PostgreSQL (pgvector/pgvector:pg16).

Схема БД соответствует сервисам docker-compose.yml:
  - PostgreSQL: vkr_db (postgres:5432)
  - Подключение через DATABASE_URL=postgresql+asyncpg://vkr:vkr@postgres:5432/vkr_db

Таблицы:
  cameras         — реестр IP-камер
  tracks          — треки объектов (пешеход, курьер, робот)
  track_points    — позиции объектов покадрово (дочерняя к tracks)
  events          — поток событий детекции
  incidents       — журнал инцидентов безопасности
  roi_zones       — зоны интереса (полигоны)
  video_sessions  — сессии офлайн-анализа видео
  heatmap_snapshots — снимки тепловой карты плотности

Для создания таблиц:
  from models import Base
  from sqlalchemy import create_engine
  engine = create_engine("postgresql+psycopg2://vkr:vkr@localhost:5432/vkr_db")
  Base.metadata.create_all(engine)

Для Alembic:
  alembic init alembic
  # в alembic/env.py: target_metadata = Base.metadata
"""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    SmallInteger,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


# ── Базовый класс ─────────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    """Общий базовый класс всех ORM-моделей."""
    pass


# ═══════════════════════════════════════════════════════════════════════════════
#  Camera — реестр IP-камер
# ═══════════════════════════════════════════════════════════════════════════════

class Camera(Base):
    """
    Реестр IP-камер пешеходной зоны.

    Поля:
        id           — уникальный идентификатор (cam_01, cam_02 …)
        display_name — человекочитаемое название
        location     — текстовое описание местонахождения
        latitude     — широта (GPS)
        longitude    — долгота (GPS)
        fps          — частота кадров
        resolution_w — ширина кадра, px
        resolution_h — высота кадра, px
        rtsp_url     — RTSP-адрес потока (null → демо-режим)
        status       — online | offline | maintenance
        pix_per_meter — калибровочный коэффициент px/м
        created_at   — дата добавления
        updated_at   — последнее обновление
    """
    __tablename__ = "cameras"

    id           : Mapped[str]           = mapped_column(String(32), primary_key=True)
    display_name : Mapped[str]           = mapped_column(String(128), nullable=False)
    location     : Mapped[Optional[str]] = mapped_column(String(256))
    latitude     : Mapped[Optional[float]] = mapped_column(Float)
    longitude    : Mapped[Optional[float]] = mapped_column(Float)
    fps          : Mapped[int]           = mapped_column(SmallInteger, default=25)
    resolution_w : Mapped[int]           = mapped_column(Integer, default=1280)
    resolution_h : Mapped[int]           = mapped_column(Integer, default=720)
    rtsp_url     : Mapped[Optional[str]] = mapped_column(String(512))
    status       : Mapped[str]           = mapped_column(
        String(16), default="online",
        # допустимые значения
    )
    pix_per_meter: Mapped[float]         = mapped_column(Float, default=20.0)
    created_at   : Mapped[datetime]      = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at   : Mapped[datetime]      = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    # Связи
    tracks    : Mapped[List["Track"]]    = relationship(back_populates="camera",
                                                        cascade="all, delete-orphan")
    events    : Mapped[List["Event"]]    = relationship(back_populates="camera",
                                                        cascade="all, delete-orphan")
    incidents : Mapped[List["Incident"]] = relationship(back_populates="camera",
                                                        cascade="all, delete-orphan")
    roi_zones : Mapped[List["ROIZone"]]  = relationship(back_populates="camera",
                                                        cascade="all, delete-orphan")

    __table_args__ = (
        CheckConstraint("status IN ('online','offline','maintenance')", name="ck_camera_status"),
    )

    def __repr__(self) -> str:
        return f"<Camera id={self.id} status={self.status}>"


# ═══════════════════════════════════════════════════════════════════════════════
#  Track — треки объектов
# ═══════════════════════════════════════════════════════════════════════════════

class Track(Base):
    """
    Трек одного объекта на конкретной камере.
    Один трек = непрерывная последовательность детекций одного объекта.

    Поля:
        id           — UUID (генерируется автоматически)
        camera_id    — FK → cameras.id
        object_class — pedestrian | courier_sim | robot
        started_at   — время появления объекта
        ended_at     — время исчезновения (null = активен)
        active       — true если трек ещё отслеживается
        confidence   — средняя уверенность детектора (0–1)
        max_speed_kmh — максимальная скорость за время трека
        avg_speed_kmh — средняя скорость
        total_frames — число кадров в треке
        lost_frames  — число потерянных кадров
        start_x, start_y — начальная позиция, px
        end_x, end_y     — конечная позиция, px
        bbox_avg_w, bbox_avg_h — средний размер bounding box, px
        reid_embedding  — вектор Re-ID признаков (512-dim, для pgvector)
        meta            — доп. метаданные (JSONB)
    """
    __tablename__ = "tracks"

    id           : Mapped[str]            = mapped_column(
        UUID(as_uuid=False), primary_key=True, server_default=func.gen_random_uuid()
    )
    camera_id    : Mapped[str]            = mapped_column(
        String(32), ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False
    )
    object_class : Mapped[str]            = mapped_column(String(32), nullable=False)
    started_at   : Mapped[datetime]       = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    ended_at     : Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    active       : Mapped[bool]           = mapped_column(Boolean, default=True)
    confidence   : Mapped[Optional[float]] = mapped_column(Float)
    max_speed_kmh: Mapped[Optional[float]] = mapped_column(Float)
    avg_speed_kmh: Mapped[Optional[float]] = mapped_column(Float)
    total_frames : Mapped[int]            = mapped_column(Integer, default=0)
    lost_frames  : Mapped[int]            = mapped_column(Integer, default=0)
    start_x      : Mapped[Optional[float]] = mapped_column(Float)
    start_y      : Mapped[Optional[float]] = mapped_column(Float)
    end_x        : Mapped[Optional[float]] = mapped_column(Float)
    end_y        : Mapped[Optional[float]] = mapped_column(Float)
    bbox_avg_w   : Mapped[Optional[float]] = mapped_column(Float)
    bbox_avg_h   : Mapped[Optional[float]] = mapped_column(Float)
    meta         : Mapped[Optional[dict]] = mapped_column(JSONB)

    # Связи
    camera       : Mapped["Camera"]            = relationship(back_populates="tracks")
    points       : Mapped[List["TrackPoint"]]  = relationship(
        back_populates="track", cascade="all, delete-orphan",
        order_by="TrackPoint.frame_id",
    )
    incidents_as_obj1 : Mapped[List["Incident"]] = relationship(
        "Incident", foreign_keys="[Incident.track1_id]", back_populates="track1"
    )
    incidents_as_obj2 : Mapped[List["Incident"]] = relationship(
        "Incident", foreign_keys="[Incident.track2_id]", back_populates="track2"
    )

    __table_args__ = (
        CheckConstraint(
            "object_class IN ('pedestrian','courier_sim','robot')",
            name="ck_track_class"
        ),
        Index("ix_track_camera_active", "camera_id", "active"),
        Index("ix_track_started_at", "started_at"),
    )

    def __repr__(self) -> str:
        return f"<Track id={self.id[:8]} class={self.object_class} active={self.active}>"


# ═══════════════════════════════════════════════════════════════════════════════
#  TrackPoint — позиции объекта покадрово
# ═══════════════════════════════════════════════════════════════════════════════

class TrackPoint(Base):
    """
    Отдельная позиция (детекция) внутри трека — одна строка на кадр.

    Поля:
        id        — суррогатный PK
        track_id  — FK → tracks.id
        frame_id  — номер кадра в потоке камеры
        ts        — timestamp кадра
        cx, cy    — центр bounding box, px
        x1,y1,x2,y2 — bounding box (абсолютные пиксели)
        speed_kmh — скорость на этом кадре
        vx, vy    — вектор скорости, px/кадр
        confidence — уверенность детектора
        occluded  — объект перекрыт
    """
    __tablename__ = "track_points"

    id         : Mapped[int]   = mapped_column(Integer, primary_key=True, autoincrement=True)
    track_id   : Mapped[str]   = mapped_column(
        UUID(as_uuid=False), ForeignKey("tracks.id", ondelete="CASCADE"), nullable=False
    )
    frame_id   : Mapped[int]   = mapped_column(Integer, nullable=False)
    ts         : Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    cx         : Mapped[float] = mapped_column(Float, nullable=False)
    cy         : Mapped[float] = mapped_column(Float, nullable=False)
    x1         : Mapped[Optional[float]] = mapped_column(Float)
    y1         : Mapped[Optional[float]] = mapped_column(Float)
    x2         : Mapped[Optional[float]] = mapped_column(Float)
    y2         : Mapped[Optional[float]] = mapped_column(Float)
    speed_kmh  : Mapped[Optional[float]] = mapped_column(Float)
    vx         : Mapped[Optional[float]] = mapped_column(Float)
    vy         : Mapped[Optional[float]] = mapped_column(Float)
    confidence : Mapped[Optional[float]] = mapped_column(Float)
    occluded   : Mapped[bool]  = mapped_column(Boolean, default=False)

    # Связь
    track : Mapped["Track"] = relationship(back_populates="points")

    __table_args__ = (
        Index("ix_tp_track_frame", "track_id", "frame_id"),
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  Event — поток событий детекции и алертов
# ═══════════════════════════════════════════════════════════════════════════════

class Event(Base):
    """
    Единица потока событий от детектора/трекера/предиктора.

    event_type:
        detection      — первое обнаружение объекта
        ttc_alert      — TTC < порога (предсказанное столкновение)
        proximity_alert — расстояние < критического
        anomaly        — аномалия поведения

    Поля:
        id          — UUID
        camera_id   — FK → cameras.id
        track_id    — FK → tracks.id (nullable — для событий без трека)
        event_type  — тип события
        severity    — info | warning | critical
        occurred_at — время события
        frame_id    — номер кадра
        cx, cy      — позиция события, px
        payload     — произвольный JSON-контекст (дистанция, TTC, …)
    """
    __tablename__ = "events"

    id          : Mapped[str]  = mapped_column(
        UUID(as_uuid=False), primary_key=True, server_default=func.gen_random_uuid()
    )
    camera_id   : Mapped[str]  = mapped_column(
        String(32), ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False
    )
    track_id    : Mapped[Optional[str]] = mapped_column(
        UUID(as_uuid=False), ForeignKey("tracks.id", ondelete="SET NULL")
    )
    event_type  : Mapped[str]  = mapped_column(String(32), nullable=False)
    severity    : Mapped[str]  = mapped_column(String(16), default="info")
    occurred_at : Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    frame_id    : Mapped[Optional[int]] = mapped_column(Integer)
    cx          : Mapped[Optional[float]] = mapped_column(Float)
    cy          : Mapped[Optional[float]] = mapped_column(Float)
    payload     : Mapped[Optional[dict]] = mapped_column(JSONB)

    # Связи
    camera : Mapped["Camera"] = relationship(back_populates="events")

    __table_args__ = (
        CheckConstraint(
            "event_type IN ('detection','ttc_alert','proximity_alert','anomaly')",
            name="ck_event_type"
        ),
        CheckConstraint(
            "severity IN ('info','warning','critical')",
            name="ck_event_severity"
        ),
        Index("ix_event_camera_type", "camera_id", "event_type"),
        Index("ix_event_occurred_at", "occurred_at"),
    )

    def __repr__(self) -> str:
        return f"<Event type={self.event_type} sev={self.severity} at={self.occurred_at}>"


# ═══════════════════════════════════════════════════════════════════════════════
#  Incident — журнал инцидентов безопасности
# ═══════════════════════════════════════════════════════════════════════════════

class Incident(Base):
    """
    Зарегистрированный инцидент между двумя объектами.

    incident_type:
        critical_proximity  — расстояние < 4 м
        predicted_collision — TTC < 1.2 сек

    Поля:
        id           — UUID
        camera_id    — FK → cameras.id
        track1_id    — первый объект (FK → tracks.id)
        track2_id    — второй объект (FK → tracks.id)
        incident_type — тип инцидента
        severity      — warning | critical
        occurred_at   — время инцидента
        frame_id      — кадр регистрации
        dist_px       — расстояние между объектами, px
        dist_m        — расстояние в метрах
        ttc_frames    — TTC в кадрах (None если не вычислялся)
        ttc_sec       — TTC в секундах
        pos_x, pos_y  — средняя позиция инцидента, px
        clip_url      — URL видеоклипа из MinIO (если сохранён)
        resolved      — инцидент обработан оператором
        resolved_at   — время обработки
        notes         — комментарий оператора
    """
    __tablename__ = "incidents"

    id            : Mapped[str]  = mapped_column(
        UUID(as_uuid=False), primary_key=True, server_default=func.gen_random_uuid()
    )
    camera_id     : Mapped[str]  = mapped_column(
        String(32), ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False
    )
    track1_id     : Mapped[Optional[str]] = mapped_column(
        UUID(as_uuid=False), ForeignKey("tracks.id", ondelete="SET NULL")
    )
    track2_id     : Mapped[Optional[str]] = mapped_column(
        UUID(as_uuid=False), ForeignKey("tracks.id", ondelete="SET NULL")
    )
    incident_type : Mapped[str]  = mapped_column(String(32), nullable=False)
    severity      : Mapped[str]  = mapped_column(String(16), default="warning")
    occurred_at   : Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    frame_id      : Mapped[Optional[int]]   = mapped_column(Integer)
    dist_px       : Mapped[Optional[float]] = mapped_column(Float)
    dist_m        : Mapped[Optional[float]] = mapped_column(Float)
    ttc_frames    : Mapped[Optional[float]] = mapped_column(Float)
    ttc_sec       : Mapped[Optional[float]] = mapped_column(Float)
    pos_x         : Mapped[Optional[float]] = mapped_column(Float)
    pos_y         : Mapped[Optional[float]] = mapped_column(Float)
    clip_url      : Mapped[Optional[str]]   = mapped_column(String(512))
    resolved      : Mapped[bool]            = mapped_column(Boolean, default=False)
    resolved_at   : Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    notes         : Mapped[Optional[str]]   = mapped_column(Text)

    # Связи
    camera : Mapped["Camera"] = relationship(back_populates="incidents")
    track1 : Mapped[Optional["Track"]] = relationship(
        "Track", foreign_keys=[track1_id], back_populates="incidents_as_obj1"
    )
    track2 : Mapped[Optional["Track"]] = relationship(
        "Track", foreign_keys=[track2_id], back_populates="incidents_as_obj2"
    )

    __table_args__ = (
        CheckConstraint(
            "incident_type IN ('critical_proximity','predicted_collision')",
            name="ck_incident_type"
        ),
        CheckConstraint(
            "severity IN ('info','warning','critical')",
            name="ck_incident_severity"
        ),
        Index("ix_incident_camera_time", "camera_id", "occurred_at"),
        Index("ix_incident_severity", "severity"),
        Index("ix_incident_resolved", "resolved"),
    )

    def __repr__(self) -> str:
        return f"<Incident type={self.incident_type} dist_m={self.dist_m} resolved={self.resolved}>"


# ═══════════════════════════════════════════════════════════════════════════════
#  ROIZone — зоны интереса (полигоны)
# ═══════════════════════════════════════════════════════════════════════════════

class ROIZone(Base):
    """
    Именованная полигональная зона интереса на кадре камеры.

    Пример points: [[100,200],[300,200],[300,400],[100,400]]

    Поля:
        id         — короткий UUID (8 символов)
        camera_id  — FK → cameras.id
        name       — название зоны
        points     — массив точек [[x,y], …] в пикселях (JSONB)
        color      — HEX-цвет для отображения
        active     — активна ли зона
        zone_type  — crosswalk | waiting_area | restricted | general
        alert_on_entry — уведомлять при входе в зону
        created_at — дата создания
    """
    __tablename__ = "roi_zones"

    id              : Mapped[str]  = mapped_column(String(8), primary_key=True)
    camera_id       : Mapped[Optional[str]] = mapped_column(
        String(32), ForeignKey("cameras.id", ondelete="CASCADE")
    )
    name            : Mapped[str]  = mapped_column(String(128), nullable=False)
    points          : Mapped[dict] = mapped_column(JSONB, nullable=False)
    color           : Mapped[str]  = mapped_column(String(16), default="#f59e0b")
    active          : Mapped[bool] = mapped_column(Boolean, default=True)
    zone_type       : Mapped[str]  = mapped_column(String(32), default="general")
    alert_on_entry  : Mapped[bool] = mapped_column(Boolean, default=False)
    created_at      : Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    # Связь
    camera : Mapped[Optional["Camera"]] = relationship(back_populates="roi_zones")

    __table_args__ = (
        CheckConstraint(
            "zone_type IN ('crosswalk','waiting_area','restricted','general')",
            name="ck_roi_zone_type"
        ),
    )

    def __repr__(self) -> str:
        return f"<ROIZone id={self.id} name={self.name!r} active={self.active}>"


# ═══════════════════════════════════════════════════════════════════════════════
#  VideoSession — сессии офлайн-анализа видео
# ═══════════════════════════════════════════════════════════════════════════════

class VideoSession(Base):
    """
    Запись об офлайн-анализе загруженного видеофайла.

    Поля:
        id             — UUID сессии
        original_name  — оригинальное имя загруженного файла
        raw_path       — путь к оригинальному видео
        processed_path — путь к аннотированному видео
        heatmap_path   — путь к тепловой карте (JPEG)
        report_path    — путь к JSON-отчёту
        status         — pending | processing | done | error
        width, height  — разрешение видео, px
        fps            — частота кадров
        total_frames   — общее число кадров
        duration_sec   — длительность, с
        pedestrians    — детектировано пешеходов
        couriers       — детектировано курьеров
        robots         — детектировано роботов
        alert_count    — число зарегистрированных алертов
        error_msg      — сообщение об ошибке (если status=error)
        created_at     — время создания
        finished_at    — время завершения анализа
    """
    __tablename__ = "video_sessions"

    id             : Mapped[str]  = mapped_column(String(8), primary_key=True)
    original_name  : Mapped[Optional[str]] = mapped_column(String(256))
    raw_path       : Mapped[Optional[str]] = mapped_column(String(512))
    processed_path : Mapped[Optional[str]] = mapped_column(String(512))
    heatmap_path   : Mapped[Optional[str]] = mapped_column(String(512))
    report_path    : Mapped[Optional[str]] = mapped_column(String(512))
    status         : Mapped[str]  = mapped_column(String(16), default="pending")
    width          : Mapped[Optional[int]] = mapped_column(Integer)
    height         : Mapped[Optional[int]] = mapped_column(Integer)
    fps            : Mapped[Optional[int]] = mapped_column(SmallInteger)
    total_frames   : Mapped[Optional[int]] = mapped_column(Integer)
    duration_sec   : Mapped[Optional[float]] = mapped_column(Float)
    pedestrians    : Mapped[int]  = mapped_column(Integer, default=0)
    couriers       : Mapped[int]  = mapped_column(Integer, default=0)
    robots         : Mapped[int]  = mapped_column(Integer, default=0)
    alert_count    : Mapped[int]  = mapped_column(Integer, default=0)
    error_msg      : Mapped[Optional[str]] = mapped_column(Text)
    created_at     : Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    finished_at    : Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        CheckConstraint(
            "status IN ('pending','processing','done','error')",
            name="ck_vs_status"
        ),
        Index("ix_vs_status", "status"),
    )

    def __repr__(self) -> str:
        return f"<VideoSession id={self.id} status={self.status}>"


# ═══════════════════════════════════════════════════════════════════════════════
#  HeatmapSnapshot — снимки тепловой карты
# ═══════════════════════════════════════════════════════════════════════════════

class HeatmapSnapshot(Base):
    """
    Агрегированный снимок тепловой карты плотности за период.
    Хранит grid-матрицу (36×64 ячейки при resolution=20px) как JSON.

    Поля:
        id          — суррогатный PK
        camera_id   — FK → cameras.id
        period      — hour | day | week
        scenario    — day_rush | day_quiet | night_quiet | night_rain
        captured_at — момент снятия снапшота
        resolution  — размер ячейки сетки, px
        grid_rows   — число строк сетки
        grid_cols   — число столбцов сетки
        data        — плоская матрица значений (float[]) в JSONB
        peak_x      — x горячей точки, px
        peak_y      — y горячей точки, px
        total_detections — суммарное число детекций за период
    """
    __tablename__ = "heatmap_snapshots"

    id                : Mapped[int]   = mapped_column(Integer, primary_key=True, autoincrement=True)
    camera_id         : Mapped[str]   = mapped_column(
        String(32), ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False
    )
    period            : Mapped[str]   = mapped_column(String(8), default="hour")
    scenario          : Mapped[Optional[str]] = mapped_column(String(32))
    captured_at       : Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    resolution        : Mapped[int]   = mapped_column(SmallInteger, default=20)
    grid_rows         : Mapped[int]   = mapped_column(SmallInteger, default=36)
    grid_cols         : Mapped[int]   = mapped_column(SmallInteger, default=64)
    data              : Mapped[dict]  = mapped_column(JSONB, nullable=False)
    peak_x            : Mapped[Optional[float]] = mapped_column(Float)
    peak_y            : Mapped[Optional[float]] = mapped_column(Float)
    total_detections  : Mapped[int]   = mapped_column(Integer, default=0)

    __table_args__ = (
        CheckConstraint("period IN ('hour','day','week')", name="ck_hm_period"),
        Index("ix_hm_camera_time", "camera_id", "captured_at"),
    )

    def __repr__(self) -> str:
        return f"<HeatmapSnapshot cam={self.camera_id} period={self.period} at={self.captured_at}>"


# ── Экспорт ───────────────────────────────────────────────────────────────────

__all__ = [
    "Base",
    "Camera",
    "Track",
    "TrackPoint",
    "Event",
    "Incident",
    "ROIZone",
    "VideoSession",
    "HeatmapSnapshot",
]
