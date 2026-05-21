"""
conftest.py — глобальные фикстуры pytest для PedestrianVision AI.

Автоматически применяется для всех файлов в tests/.
"""
import sys
import os
from pathlib import Path

# Гарантируем что backend/ в пути Python
BACKEND_DIR = Path(__file__).parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Переключаем рабочий каталог в backend/ чтобы staticfiles и пути к данным работали
os.chdir(BACKEND_DIR)
