"""Predicción de cancelaciones hoteleras con ciclo MLOps completo."""

import os
import sys

# Se ejecuta antes que cualquier submódulo (también con `python -m hotel_mlops.x`).
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
# La consola de Windows usa cp1252 y MLflow imprime emojis: forzamos UTF-8.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")
