"""
Менеджер датасетов PedestrianVision AI
======================================
Скачивает и подготавливает датасеты для обучения и валидации системы.

Используемые датасеты:
  1. Stanford Drone Dataset  — траектории пешеходов/велосипедистов, вид сверху
  2. JAAD (YOLO-формат)      — пешеходы, готово для YOLO fine-tuning
  3. CrowdHuman              — плотные толпы, бенчмарк детектора
  4. Roboflow Scooter        — электросамокаты (класс courier_sim)
  5. Roboflow Swiggy         — курьеры-доставщики (класс courier_sim)

Запуск:
    python scripts/download_datasets.py --all
    python scripts/download_datasets.py --dataset sdd
    python scripts/download_datasets.py --stats
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

# ── Конфигурация датасетов ────────────────────────────────────────────────────

DATASETS = {
    "sdd": {
        "name":    "Stanford Drone Dataset (SDD)",
        "source":  "kaggle",
        "slug":    "aryashah2k/stanford-drone-dataset",
        "desc":    "Аэросъёмка университетского кампуса. Классы: Pedestrian, Bicyclist, Skater, Cart. "
                   "8 сцен, ~19 000 траекторий. Идеален для оценки трекера (MOTA/IDF1).",
        "classes": ["pedestrian", "bicyclist", "skater", "cart", "car", "bus"],
        "vkr_map": {"pedestrian": "pedestrian", "bicyclist": "courier_sim",
                    "skater": "courier_sim", "cart": "robot"},
        "size_gb": 2.3,
        "split":   {"train": 0.7, "val": 0.15, "test": 0.15},
        "target_dir": DATA_DIR / "sdd",
    },
    "jaad": {
        "name":    "JAAD Frames (YOLO format)",
        "source":  "kaggle",
        "slug":    "charvik/jaad-frames-dataset-10-v1-yolo-format",
        "desc":    "Датасет совместного внимания (Joint Attention for Autonomous Driving). "
                   "Пешеходы с YOLO-разметкой. Fine-tuning YOLOv8 для класса pedestrian.",
        "classes": ["pedestrian"],
        "vkr_map": {"pedestrian": "pedestrian"},
        "size_gb": 1.1,
        "split":   {"train": 0.8, "val": 0.1, "test": 0.1},
        "target_dir": DATA_DIR / "jaad",
    },
    "crowdhuman": {
        "name":    "CrowdHuman",
        "source":  "kaggle",
        "slug":    "permanalwep/crowdhuman-crowd-detection",
        "desc":    "Бенчмарк детекции в толпе. 15 000 изображений, 470 000 аннотаций. "
                   "Используется для оценки Precision/Recall в условиях высокой плотности.",
        "classes": ["person"],
        "vkr_map": {"person": "pedestrian"},
        "size_gb": 4.8,
        "split":   {"train": 0.7, "val": 0.2, "test": 0.1},
        "target_dir": DATA_DIR / "crowdhuman",
    },
    "scooter": {
        "name":    "Roboflow Scooter Detection",
        "source":  "roboflow",
        "url":     "https://universe.roboflow.com/yob/scooter-vuoy4",
        "desc":    "Детекция электросамокатов. Fine-tuning для класса courier_sim. "
                   "YOLO-формат, ~1 200 изображений.",
        "classes": ["scooter", "person_on_scooter"],
        "vkr_map": {"scooter": "courier_sim", "person_on_scooter": "courier_sim"},
        "size_gb": 0.3,
        "split":   {"train": 0.8, "val": 0.1, "test": 0.1},
        "target_dir": DATA_DIR / "scooter",
    },
    "delivery": {
        "name":    "Roboflow Swiggy Delivery Couriers",
        "source":  "roboflow",
        "url":     "https://universe.roboflow.com/skypler-25gao/swiggy-delivery",
        "desc":    "Детекция курьеров-доставщиков. Fine-tuning для класса courier_sim. "
                   "YOLO-формат, ~800 изображений.",
        "classes": ["delivery_person", "delivery_bag"],
        "vkr_map": {"delivery_person": "courier_sim", "delivery_bag": "courier_sim"},
        "size_gb": 0.2,
        "split":   {"train": 0.8, "val": 0.1, "test": 0.1},
        "target_dir": DATA_DIR / "delivery",
    },
}

# ── Загрузка через kagglehub ──────────────────────────────────────────────────

def download_kaggle(key: str, cfg: dict) -> Path:
    """Скачивает датасет через kagglehub и возвращает путь."""
    try:
        import kagglehub
    except ImportError:
        print("  [!] kagglehub не установлен. Запустите: pip install kagglehub")
        return None

    dst = cfg["target_dir"]
    if dst.exists() and any(dst.iterdir()):
        print(f"  [✓] {cfg['name']} уже скачан: {dst}")
        return dst

    print(f"  [↓] Скачиваю {cfg['name']} ({cfg['size_gb']} ГБ)...")
    raw_path = kagglehub.dataset_download(cfg["slug"])
    print(f"  [✓] Скачан в: {raw_path}")

    # Копируем в нашу структуру
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(raw_path, dst / "raw", dirs_exist_ok=True)
    print(f"  [→] Скопирован в: {dst}")
    return dst


def download_roboflow(key: str, cfg: dict) -> Path:
    """Инструкция по скачиванию из Roboflow."""
    dst = cfg["target_dir"]
    if dst.exists() and any(dst.iterdir()):
        print(f"  [✓] {cfg['name']} уже скачан")
        return dst

    print(f"\n  [i] {cfg['name']}")
    print(f"      URL: {cfg['url']}")
    print("      Инструкция:")
    print("      1. Откройте URL в браузере")
    print("      2. Нажмите Download → YOLO v8 format")
    print(f"      3. Распакуйте в: {dst}")
    dst.mkdir(parents=True, exist_ok=True)
    return dst


# ── Конвертация SDD → YOLO ────────────────────────────────────────────────────

def convert_sdd_to_yolo(sdd_root: Path):
    """
    Конвертирует аннотации Stanford Drone Dataset в YOLO-формат.
    SDD: класс cx cy w h → YOLO: class_id cx cy w h (нормализованные)
    """
    from_dir = sdd_root / "raw"
    to_dir   = sdd_root / "yolo"
    if not from_dir.exists():
        print(f"  [!] Нет данных в {from_dir}")
        return

    VKR_CLASS = {"pedestrian": 0, "bicyclist": 1, "skater": 1, "cart": 2,
                 "car": 2, "bus": 2}
    count = 0
    to_dir.mkdir(exist_ok=True)

    # Обходим директории аннотаций SDD
    for ann_file in from_dir.rglob("*.txt"):
        if "annotations" not in str(ann_file):
            continue
        scene = ann_file.parent.parent.name
        out_dir = to_dir / scene
        out_dir.mkdir(parents=True, exist_ok=True)
        # SDD формат: trackID xmin ymin xmax ymax frame lost occluded generated label
        frames = {}
        try:
            with open(ann_file) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 10:
                        continue
                    tid, xmin, ymin, xmax, ymax, frame, lost, occ, gen, label = parts[:10]
                    if int(lost) or int(occ):
                        continue
                    cls_id = VKR_CLASS.get(label.strip(), -1)
                    if cls_id < 0:
                        continue
                    frame = int(frame)
                    xmin, ymin, xmax, ymax = map(float, [xmin, ymin, xmax, ymax])
                    # Нормализуем (SDD 720p кадры 1080×1920 или разные)
                    W, H = 1920.0, 1080.0
                    cx = ((xmin+xmax)/2) / W
                    cy = ((ymin+ymax)/2) / H
                    w  = (xmax-xmin) / W
                    h  = (ymax-ymin) / H
                    if any(v<0 or v>1 for v in [cx,cy,w,h]):
                        continue
                    frames.setdefault(frame, []).append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            for frame_id, labels in frames.items():
                with open(out_dir / f"frame_{frame_id:06d}.txt", "w") as fo:
                    fo.write("\n".join(labels))
                count += 1
        except Exception:
            pass

    print(f"  [✓] SDD конвертирован: {count} кадров с аннотациями → {to_dir}")


# ── Статистика ────────────────────────────────────────────────────────────────

def dataset_stats(key: str, cfg: dict) -> dict:
    dst = cfg["target_dir"]
    total_files = sum(1 for _ in dst.rglob("*") if _.is_file()) if dst.exists() else 0
    txt_files   = sum(1 for _ in dst.rglob("*.txt")) if dst.exists() else 0
    img_files   = sum(1 for _ in dst.rglob("*.jpg") if _.is_file()) + \
                  sum(1 for _ in dst.rglob("*.png") if _.is_file()) if dst.exists() else 0
    return {
        "key":        key,
        "name":       cfg["name"],
        "source":     cfg["source"],
        "downloaded": dst.exists() and total_files > 0,
        "total_files": total_files,
        "image_files": img_files,
        "label_files": txt_files,
        "size_gb":    cfg["size_gb"],
        "vkr_classes": cfg["vkr_map"],
        "description": cfg["desc"],
    }


def print_all_stats():
    print("\n" + "═"*60)
    print("  ДАТАСЕТЫ PedestrianVision AI")
    print("═"*60)
    total_gb = 0
    for key, cfg in DATASETS.items():
        s = dataset_stats(key, cfg)
        status = "✓ СКАЧАН" if s["downloaded"] else "✗ НЕТ"
        print(f"\n  [{status}] {s['name']}")
        print(f"    Источник: {s['source']}")
        print(f"    Размер:   {s['size_gb']} ГБ")
        print(f"    Файлы:    {s['image_files']} изображений, {s['label_files']} меток")
        print(f"    Классы ВКР: {s['vkr_classes']}")
        total_gb += s["size_gb"]
    print(f"\n  Итого: {total_gb} ГБ")
    print("═"*60)


def save_dataset_registry():
    """Сохраняет реестр датасетов в JSON для API."""
    registry = []
    for key, cfg in DATASETS.items():
        s = dataset_stats(key, cfg)
        registry.append(s)
    out = ROOT / "backend" / "static" / "reports" / "datasets.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)
    print(f"\n  [✓] Реестр датасетов сохранён: {out}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="PedestrianVision AI — менеджер датасетов")
    parser.add_argument("--all",        action="store_true", help="Скачать все датасеты")
    parser.add_argument("--dataset",    choices=list(DATASETS), help="Скачать конкретный датасет")
    parser.add_argument("--stats",      action="store_true", help="Показать статистику")
    parser.add_argument("--convert",    action="store_true", help="Конвертировать SDD в YOLO")
    parser.add_argument("--registry",   action="store_true", help="Сохранить реестр JSON")
    args = parser.parse_args()

    if args.stats or not any([args.all, args.dataset, args.convert, args.registry]):
        print_all_stats()
        return

    keys = list(DATASETS) if args.all else ([args.dataset] if args.dataset else [])

    for key in keys:
        cfg = DATASETS[key]
        print(f"\n[Обрабатываю] {cfg['name']}")
        if cfg["source"] == "kaggle":
            download_kaggle(key, cfg)
        elif cfg["source"] == "roboflow":
            download_roboflow(key, cfg)

    if args.convert:
        print("\n[Конвертирую SDD → YOLO]")
        convert_sdd_to_yolo(DATASETS["sdd"]["target_dir"])

    if args.registry:
        save_dataset_registry()


if __name__ == "__main__":
    main()
