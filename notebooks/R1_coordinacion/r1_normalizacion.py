"""R1 · 3 dic 2026 · ¿Mejora la normalización por sujeto? (envío intermedio del sáb 5)

Hipótesis: el sujeto explica más varianza que el gesto (24 % frente a 19 %, EDA). Si cada
sujeto y aparato se normaliza con sus propias ventanas sin etiqueta (`normalizar_por_sujeto`,
autorizado por el profesor el 27 nov), el modelo ve menos "quién" y más "qué gesto".

Un solo cambio por experimento, frente a su referencia:
  r1_rf72_normsuj_senal      RF + 72, con la señal normalizada antes de las features
                             (frente a baseline_rf72)
  r1_logreg85_normsuj_senal  LogReg + 85, con la señal normalizada antes de las features
                             (frente a r3_logreg_85)
  r1_logreg85_normsuj_feat   LogReg + 85, con la tabla de features normalizada
                             (frente a r3_logreg_85)

Las referencias se vuelven a calcular en este mismo entorno (guardar=False), porque la
versión de scikit-learn mueve las cifras unas décimas. El Δ pareado usa las mismas réplicas
del bootstrap de sujetos (semilla 0) para la referencia y para la variante.

Uso (desde el PC, con el .venv del coordinador):
    python -B notebooks/R1_coordinacion/r1_normalizacion.py            # prueba, no registra
    python -B notebooks/R1_coordinacion/r1_normalizacion.py --guardar  # registra
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(BASE / "lib"), str(BASE / "ref")]

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from datos import load_train
from features import extraer
from preprocesado import normalizar_por_sujeto
from validacion import evaluar_loso

GUARDAR = "--guardar" in sys.argv


def rf():
    return RandomForestClassifier(n_jobs=-1, random_state=42)        # = baseline_rf72


def logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))   # = r3_logreg_85


def delta_pareado(ref, var):
    """Δ Macro F1 (pp) y su IC 95 % con las mismas réplicas de sujetos; sujetos que ganan."""
    d = 100 * (var["replicas_bootstrap"] - ref["replicas_bootstrap"])
    f_ref = ref["resumen"].loc[0, "macro_f1"]
    f_var = var["resumen"].loc[0, "macro_f1"]
    gana = int((var["por_sujeto"]["F1 %"] > ref["por_sujeto"]["F1 %"]).sum())
    return f_var - f_ref, *np.quantile(d, [0.025, 0.975]), gana


def main():
    X, y, meta = load_train()
    Xn = normalizar_por_sujeto(X, meta)                     # sujeto × aparato, media y std
    F72, F85 = extraer(X, "funcionales_72"), extraer(X, "energia_fases_85")
    F72_sn, F85_sn = extraer(Xn, "funcionales_72"), extraer(Xn, "energia_fases_85")
    F85_fn = normalizar_por_sujeto(F85, meta)

    comun = dict(autor="R1", datos="train P1-P12")
    print("== Referencias en este entorno (no se registran)")
    ref_rf = evaluar_loso(rf(), F72, y, meta, id="ref_rf72_local", preprocesado="ninguno",
                          features="funcionales_72", guardar=False, verbose=False, **comun)
    ref_lr = evaluar_loso(logreg(), F85, y, meta, id="ref_logreg85_local",
                          preprocesado="StandardScaler en el Pipeline",
                          features="energia_fases_85", guardar=False, verbose=False, **comun)
    for nombre, r in (("baseline_rf72", ref_rf), ("r3_logreg_85", ref_lr)):
        print(f"  {nombre}: {r['resumen'].loc[0, 'macro_f1']:.2f} % en local")

    pre_senal = ("normalizar_por_sujeto(X, meta) sobre la señal cruda (sujeto × aparato, "
                 "media y std por canal) antes de las features")
    pre_feat = ("normalizar_por_sujeto(F, meta) sobre la tabla de 85 features "
                "(sujeto × aparato, media y std por columna)")
    experimentos = [
        ("r1_rf72_normsuj_senal", rf(), F72_sn, pre_senal, "funcionales_72 (lib/features.py)",
         ref_rf, "baseline_rf72"),
        ("r1_logreg85_normsuj_senal", logreg(), F85_sn, pre_senal + " + StandardScaler en el Pipeline",
         "energia_fases_85 (lib/features.py)", ref_lr, "r3_logreg_85"),
        ("r1_logreg85_normsuj_feat", logreg(), F85_fn, pre_feat + " + StandardScaler en el Pipeline",
         "energia_fases_85 (lib/features.py)", ref_lr, "r3_logreg_85"),
    ]

    filas = []
    for id_exp, modelo, F, pre, feats, ref, nombre_ref in experimentos:
        print(f"\n== {id_exp}")
        # Primero sin guardar, para escribir el Δ en las observaciones del registro
        r = evaluar_loso(modelo, F, y, meta, id=id_exp, preprocesado=pre, features=feats,
                         guardar=False, verbose=False, **comun)
        d, d_inf, d_sup, gana = delta_pareado(ref, r)
        obs = (f"Hipótesis: normalizar cada sujeto × aparato con sus propias ventanas sin "
               f"etiqueta quita la 'firma' del sujeto. Un solo cambio frente a {nombre_ref} "
               f"(recalculado en el mismo entorno: {ref['resumen'].loc[0, 'macro_f1']:.2f} %). "
               f"Δ pareado {d:+.2f} pp [IC95 {d_inf:+.2f}; {d_sup:+.2f}]; mejora en {gana}/12 sujetos.")
        if GUARDAR:
            r = evaluar_loso(modelo, F, y, meta, id=id_exp, preprocesado=pre, features=feats,
                             observaciones=obs, guardar=True, verbose=False, **comun)
        s = r["resumen"].loc[0]
        print(f"  Macro F1 {s.macro_f1:.2f} % [{s.ic_inf:.2f}–{s.ic_sup:.2f}] · Δ {d:+.2f} pp "
              f"[{d_inf:+.2f}; {d_sup:+.2f}] · gana en {gana}/12 · peor {s.peor_sujeto} "
              f"{s.f1_peor_sujeto:.1f} %")
        print("  F1 por gesto:", " · ".join(f"{c} {v:.1f}" for c, v in r["por_clase"].items()))
        print("  Ref. por gesto:", " · ".join(f"{c} {v:.1f}" for c, v in ref["por_clase"].items()))
        filas.append({"id": id_exp, "frente_a": nombre_ref, "macro_f1": s.macro_f1,
                      "ic": f"{s.ic_inf:.2f}–{s.ic_sup:.2f}", "delta_pp": round(d, 2),
                      "delta_ic": f"{d_inf:+.2f}; {d_sup:+.2f}", "sujetos_mejor": f"{gana}/12",
                      "f1_commercial": s.f1_commercial, "f1_custom": s.f1_custom,
                      "peor": f"{s.peor_sujeto} {s.f1_peor_sujeto:.1f}"})
        por_sujeto = pd.DataFrame({"ref": ref["por_sujeto"]["F1 %"], "norm": r["por_sujeto"]["F1 %"]})
        por_sujeto["Δ"] = por_sujeto["norm"] - por_sujeto["ref"]
        print(por_sujeto.round(1).T.to_string())

    print("\n== Resumen")
    print(pd.DataFrame(filas).to_string(index=False))
    print("\nRegistrado en results/experimentos/." if GUARDAR else "\nPrueba: nada registrado.")


if __name__ == "__main__":
    main()
