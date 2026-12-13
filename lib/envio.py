"""Generación del CSV de envío (lo mantiene R1; si necesitas un cambio, pídelo).

Envíos ilimitados hasta el domingo 13 dic 2026, 23:55; cuenta más el mejor (profesor, 27 nov).
Así que se envía pronto y a menudo, pero **el modelo se elige siempre por el LOSO**
(`results/experimentos/`), nunca por la nota que pueda dar un envío: eso sería ajustarse al test.

`generar_envio` entrena con P1–P12 completos, predice el test, escribe el CSV con
`create_submission` (ref/challenge_utils.py) y comprueba sola la checklist §8 de
CONSIDERACIONES.md. Cada envío va ligado a un experimento del registro: así se sabe qué cifra
LOSO tiene y se puede reproducir.

Uso:
    from datos import load_train, load_test
    from challenge_utils import compute_functionals
    from envio import generar_envio
    X, y, meta = load_train(); X_t, meta_t = load_test()
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    generar_envio(rf, compute_functionals(X), y, meta, compute_functionals(X_t), meta_t,
                  id_experimento="baseline_rf72")
    # -> submissions/<fecha>_baseline_rf72.csv

El preprocesado y las features deben ser EXACTAMENTE los del experimento: mismo código para
train y test (p. ej. `normalizar_por_sujeto(X_t, meta_t)` si el experimento normalizaba).
"""
import datetime as _dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from validacion import BASE, CLASES, DIR_EXPERIMENTOS

DIR_ENVIOS = BASE / "submissions"
N_TEST = 11_520


def _experimento(id_exp: str) -> pd.Series:
    archivos = sorted(DIR_EXPERIMENTOS.glob(f"????-??-??_{id_exp}.csv"))
    if not archivos:
        raise FileNotFoundError(
            f"No hay ningún experimento '{id_exp}' en results/experimentos/. Un envío siempre "
            "sale de un experimento medido con evaluar_loso().")
    return pd.read_csv(archivos[-1]).iloc[0]


def generar_envio(modelo, X_train, y, meta_train, X_test, meta_test, *, id_experimento: str,
                  nombre: str = None, sobrescribir: bool = False) -> Path:
    """Entrena con todo el train, predice el test y escribe y valida el CSV de envío.

    modelo: estimador sklearn (se clona y se entrena de cero) o la misma función
        fit_predict(X_tr, y_tr, meta_tr, X_val) que se pasó a evaluar_loso().
    X_train, X_test: ya con el MISMO preprocesado y las MISMAS features que el experimento.
    id_experimento: id del experimento del registro del que sale este envío.
    nombre: nombre del archivo sin extensión. Por defecto `<fecha>_<id_experimento>`.
        Para el definitivo: nombre="FINAL_<equipo>".
    Devuelve la ruta del CSV.
    """
    exp = _experimento(id_experimento)
    if len(X_test) != len(meta_test):
        raise ValueError(f"X_test tiene {len(X_test)} filas y meta_test {len(meta_test)}")

    nombre = nombre or f"{_dt.date.today():%Y-%m-%d}_{id_experimento}"
    ruta = DIR_ENVIOS / f"{nombre}.csv"
    if ruta.exists() and not sobrescribir:
        raise FileExistsError(f"{ruta.name} ya existe. Usa otro nombre o sobrescribir=True.")

    # 1. Entrenar con P1–P12 y predecir
    meta_train = meta_train.reset_index(drop=True)
    if hasattr(modelo, "fit"):
        pred = clone(modelo).fit(X_train, y).predict(X_test)
    else:
        extra = ({"meta_val": meta_test.reset_index(drop=True)}
                 if getattr(modelo, "usa_meta_val", False) else {})   # p. ej. AdaBN
        pred = modelo(X_train, np.asarray(y), meta_train, X_test, **extra)
    pred = np.asarray(pred).astype(str)

    # 2. Escribir con la función oficial
    if str(BASE / "ref") not in sys.path:
        sys.path.append(str(BASE / "ref"))
    from challenge_utils import create_submission
    DIR_ENVIOS.mkdir(parents=True, exist_ok=True)
    ids = meta_test["sample_id"].to_numpy()
    create_submission(ids, pred, str(ruta))

    # 3. Checklist §8, releyendo el archivo escrito
    sub = pd.read_csv(ruta)
    sujetos_train = set(meta_train["subject_id"])
    comprobaciones = {
        "Entrenado con los 12 sujetos del train (P1–P12)": len(sujetos_train) == 12,
        f"{N_TEST} predicciones, una por sample_id del test": len(sub) == N_TEST == len(ids),
        "Columnas exactamente sample_id,predicted_label":
            list(sub.columns) == ["sample_id", "predicted_label"],
        "Todas las etiquetas son de las 6 clases válidas": sub["predicted_label"].isin(CLASES).all(),
        "sample_id sin modificar ni reordenar": (sub["sample_id"].to_numpy() == ids).all(),
        "sample_id sin duplicados": sub["sample_id"].is_unique,
    }
    for texto, ok in comprobaciones.items():
        print(f"  [{'x' if ok else ' '}] {texto}")
    if not all(comprobaciones.values()):
        raise AssertionError(f"El envío {ruta.name} NO pasa la checklist: no lo subas.")

    reparto = sub["predicted_label"].value_counts(normalize=True).reindex(CLASES, fill_value=0)
    print("Reparto de predicciones (%):",
          " · ".join(f"{c} {100 * v:.1f}" for c, v in reparto.items()))
    if reparto.max() > 0.5:
        print("  Aviso: más de la mitad de las predicciones son de una sola clase. Revísalo.")
    print(f"Sale de '{id_experimento}': LOSO Macro F1 {exp['macro_f1']:.2f} % "
          f"[{exp['ic_inf']:.2f}–{exp['ic_sup']:.2f}] ({exp['features']} · {exp['preprocesado']})")
    return ruta
