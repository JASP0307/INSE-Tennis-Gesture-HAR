"""R1 · 3 dic 2026 · CSV de envío del experimento r1_logreg85_normsuj_feat (83,37 % LOSO).

Mismo preprocesado que el experimento (`r1_normalizacion.py`): 85 features de
lib/features.py, después normalizar_por_sujeto sobre la tabla de features (sujeto × aparato),
y StandardScaler → LogisticRegression(max_iter=2000). En el test, lo mismo con sus propias
ventanas sin etiqueta. Entrena con P1–P12 completos.

Uso: python -B notebooks/R1_coordinacion/r1_envio_normsuj.py
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(BASE / "lib"), str(BASE / "ref")]

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from datos import load_test, load_train
from envio import generar_envio
from features import extraer
from preprocesado import normalizar_por_sujeto

X, y, meta = load_train()
X_t, meta_t = load_test()
F = normalizar_por_sujeto(extraer(X, "energia_fases_85"), meta)
F_t = normalizar_por_sujeto(extraer(X_t, "energia_fases_85"), meta_t)

modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
ruta = generar_envio(modelo, F, y, meta, F_t, meta_t, id_experimento="r1_logreg85_normsuj_feat")
print(ruta)
