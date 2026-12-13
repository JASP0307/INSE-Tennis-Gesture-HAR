"""Comprueba que cada cifra LOSO del registro sale de sus predicciones guardadas.

Para cada experimento de `results/experimentos/` que tenga sus predicciones fuera de ronda
(OOF) en `results/oof/<id>.npy`, recalcula el Macro F1, la accuracy y el IC 95 % por
bootstrap de sujetos (mismas réplicas y misma semilla que el arnés, `lib/validacion.py`) y
los compara con lo apuntado en el registro. No entrena nada: tarda unos segundos.

Uso (desde la raíz del repo, con los datos en challenge_data/):
    python scripts/verificar_registro.py
    python scripts/verificar_registro.py --id r1_5sem_adabn_pseudo95
"""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "lib"))

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from datos import load_train
from validacion import CLASES, DIR_OOF, cargar_experimentos, cargar_oof, ic_bootstrap_sujetos

p = argparse.ArgumentParser()
p.add_argument("--id", default="", help="solo este experimento")
a = p.parse_args()

_, y, meta = load_train()
y = np.asarray(y).astype(str)
sujetos = meta["subject_id"].to_numpy().astype(str)

reg = cargar_experimentos()
if a.id:
    reg = reg[reg["id"] == a.id]
    if reg.empty:
        sys.exit(f"No hay ningún experimento '{a.id}' en el registro")

ok, mal, sin_oof = 0, [], []
print(f"{'id':42s} {'Macro F1':>9s} {'IC 95 %':>15s} {'accuracy':>9s}  estado")
for _, r in reg.iterrows():
    if not (DIR_OOF / f"{r['id']}.npy").exists():
        sin_oof.append(r["id"])
        continue
    oof = np.asarray(cargar_oof(r["id"])).astype(str)
    f1 = 100 * f1_score(y, oof, average="macro", labels=CLASES)
    acc = 100 * accuracy_score(y, oof)
    inf, sup, _ = ic_bootstrap_sujetos(y, oof, sujetos, n_boot=int(r["n_boot"]), semilla=0)
    calc = np.round([f1, 100 * inf, 100 * sup, acc], 2)
    apuntado = np.array([r["macro_f1"], r["ic_inf"], r["ic_sup"], r["accuracy"]], dtype=float)
    igual = np.allclose(calc, apuntado, atol=0.006)
    ok += igual
    if not igual:
        mal.append(r["id"])
    print(f"{r['id']:42s} {calc[0]:8.2f}  [{calc[1]:6.2f}–{calc[2]:6.2f}] {calc[3]:8.2f}  "
          f"{'OK' if igual else 'DISTINTO: registro ' + str(apuntado)}")

print(f"\n{ok} experimentos coinciden con el registro · {len(mal)} distintos · "
      f"{len(sin_oof)} sin OOF guardadas")
if sin_oof:
    print("Sin OOF (no se pueden recalcular aquí):", ", ".join(sin_oof))
sys.exit(1 if mal else 0)
