"""Запуск моделей релевантности, аттрактивности и персонального ранжирования."""

from pathlib import Path
from models.pipeline import run

if __name__ == "__main__":
    run(Path(__file__).resolve().parent)
