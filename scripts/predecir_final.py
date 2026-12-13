"""Regenera el CSV del modelo final a partir de los pesos guardados, sin entrenar.

Modelo final: `r1_5sem_adabn_pseudo95` (CNN `cnn_profunda`, 5 semillas, AdaBN y
pseudoetiquetado con umbral 0,95). Las redes de la 2.ª etapa (`models/final/etapa2/`) se
entrenaron con P1–P12 más las ventanas del test pseudoetiquetadas con seguridad
(`models/final/pseudoetiquetas.csv`). Aquí solo se predice:

1. test normalizado por sujeto × aparato (`normalizar_por_sujeto`, igual que en el entrenamiento);
2. cada red predice con AdaBN: BatchNorm recalculada en cada sujeto × aparato del test;
3. promedio del softmax de las 5 redes, en el orden de las semillas, y argmax;
4. CSV con la función oficial `create_submission` y la checklist de formato.

Uso (desde la raíz del repo, con los datos en challenge_data/):
    python scripts/predecir_final.py
    python scripts/predecir_final.py --comparar submissions/INSE_Abner_Carlos_Daniela_Minerva_v2.csv
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parents[1]

p = argparse.ArgumentParser()
p.add_argument("--modelos", default=str(BASE / "models" / "final" / "etapa2"))
p.add_argument("--salida", default=str(BASE / "submissions" / "v2_reproducible_desde_pesos.csv"))
p.add_argument("--comparar", nargs="*", default=[
    str(BASE / "submissions" / "v2_reproducible.csv"),
    str(BASE / "submissions" / "INSE_Abner_Carlos_Daniela_Minerva_v2.csv")],
    help="CSV con los que medir la coincidencia")
p.add_argument("--backend", default="torch", help="backend de Keras 3 (torch o tensorflow)")
a = p.parse_args()

os.environ.setdefault("KERAS_BACKEND", a.backend)
sys.path[:0] = [str(BASE / "lib"), str(BASE / "ref")]

import keras
import numpy as np
import pandas as pd

from challenge_utils import create_submission
from datos import load_test
from preprocesado import normalizar_por_sujeto
from redes import _grupos, _predecir_adaptando_bn
from validacion import CLASES

rutas = sorted(Path(a.modelos).glob("*.keras"),
               key=lambda r: int(r.stem.rsplit("_s", 1)[1]))      # orden de las semillas
if len(rutas) != 5:
    sys.exit(f"Esperaba 5 redes en {a.modelos} y hay {len(rutas)}")
print(f"Keras {keras.__version__} · backend {keras.backend.backend()} · "
      f"redes: {', '.join(r.name for r in rutas)}")

X_t, meta_t = load_test()
Xn = normalizar_por_sujeto(X_t, meta_t)
grupos = _grupos(meta_t)

prob = np.zeros((len(Xn), len(CLASES)))
for r in rutas:
    modelo = keras.models.load_model(r, compile=False)
    prob += _predecir_adaptando_bn(modelo, Xn, grupos)
pred = np.asarray(CLASES)[prob.argmax(axis=1)]

salida = Path(a.salida)
salida.parent.mkdir(parents=True, exist_ok=True)
ids = meta_t["sample_id"].to_numpy()
create_submission(ids, pred, str(salida))

sub = pd.read_csv(salida)
checks = {
    "11520 predicciones, una por sample_id del test": len(sub) == 11520 == len(ids),
    "Columnas exactamente sample_id,predicted_label":
        list(sub.columns) == ["sample_id", "predicted_label"],
    "Todas las etiquetas son de las 6 clases válidas": sub["predicted_label"].isin(CLASES).all(),
    "sample_id sin modificar ni reordenar": (sub["sample_id"].to_numpy() == ids).all(),
}
for texto, bien in checks.items():
    print(f"  [{'x' if bien else ' '}] {texto}")
if not all(checks.values()):
    sys.exit("El CSV no pasa la checklist")

print(f"CSV: {salida}  ·  sha256 {hashlib.sha256(salida.read_bytes()).hexdigest()}")
for otro in a.comparar:
    otro = Path(otro)
    if not otro.exists():
        continue
    ref = pd.read_csv(otro)
    iguales = (ref["sample_id"].to_numpy() == ids).all()
    coinc = (ref["predicted_label"].to_numpy() == pred).mean() if iguales else float("nan")
    print(f"Coincidencia con {otro.name}: {100 * coinc:.2f} % "
          f"({int(round((1 - coinc) * len(pred)))} ventanas distintas)"
          + ("  ·  idéntico byte a byte" if otro.read_bytes() == salida.read_bytes() else ""))
