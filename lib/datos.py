"""Carga rápida y segura del dataset del challenge.

Por qué existe: `ref/challenge_utils.load_train(prefer_format="npz")` falla, porque en el
.npz los metadatos de texto (sample_id, subject_id, device_type, session) están guardados
como arrays de objetos y numpy exige `allow_pickle=True` para leerlos. Abrir pickles de un
archivo descargado permite ejecutar código arbitrario, así que no lo hacemos.
Y la ruta parquet/csv es lenta porque reconstruye el tensor desde 2400 columnas.

Solución: el tensor X y las etiquetas salen del .npz (arrays numéricos/texto, sin pickle) y
los metadatos del parquet leyendo solo esas columnas. Se comprueba que ambos coinciden en
número de filas y etiqueta.
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "challenge_data"
META_COLS = ["sample_id", "subject_id", "device_type", "session", "timestamp"]


def _load(base: str, data_dir: Path, with_label: bool):
    d = np.load(data_dir / f"{base}.npz", allow_pickle=False)
    X = d["X"].astype(np.float32)
    cols = META_COLS + (["label"] if with_label else [])
    meta = pd.read_parquet(data_dir / f"{base}.parquet", columns=cols)
    if len(meta) != len(X):
        raise ValueError(f"{base}: {len(X)} ventanas en npz vs {len(meta)} en parquet")
    if not np.allclose(d["timestamp"], meta["timestamp"].to_numpy()):
        raise ValueError(f"{base}: el orden de filas de npz y parquet no coincide")
    if with_label:
        y = d["y"].astype(str)
        if not (y == meta["label"].to_numpy()).all():
            raise ValueError(f"{base}: las etiquetas de npz y parquet no coinciden")
        return X, y, meta.reset_index(drop=True)
    return X, meta.reset_index(drop=True)


def load_train(data_dir: Path = DATA_DIR):
    """X (17280, 200, 12) float32, y (17280,) str, meta DataFrame (incluye 'label')."""
    return _load("train", Path(data_dir), with_label=True)


def load_test(data_dir: Path = DATA_DIR):
    """X (11520, 200, 12) float32, meta DataFrame. Sin etiquetas: es el test ciego."""
    return _load("test_unlabeled", Path(data_dir), with_label=False)
