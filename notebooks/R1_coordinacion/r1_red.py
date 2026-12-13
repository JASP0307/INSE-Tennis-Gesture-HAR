"""R1 (asume el trabajo de R4 desde el 4 dic) · Redes sobre la señal normalizada por sujeto.

Un experimento por ejecución: una arquitectura y una configuración de `red_loso`, medida con
el arnés LOSO-12 y comparada (Δ pareado) con las referencias del registro.

Paso 1 (4 dic): ¿la parada con UN sujeto interno le quitaba nota a `cnn_prueba`?
    Hipótesis: con 1 sujeto interno, la época de parada depende mucho de cuál toque
    (P2 la corta en la época 3). Con 2, la pérdida de validación es más estable.
    Un solo cambio frente a `r1_cnn_prueba`: n_sujetos_internos=1 -> 2. Coste: cada ronda
    entrena con 9 sujetos en vez de 10.

Desde el 8 dic (pasos 6–9, hacia el envío v2) corre en el PC con la GPU: TensorFlow no usa la
GPU en Windows nativo, así que Keras 3 va con el backend **torch** (`KERAS_BACKEND=torch`,
por defecto aquí). Entorno: un venv con torch+CUDA, fuera de Drive
(C:/Users/juana/.venvs/inse-gpu). Las redes de este entorno se comparan con su propia
referencia, `r1_cnn_profunda_e15_pcgpu` (la v1 repetida aquí).

Uso:
    python -B notebooks/R1_coordinacion/r1_red.py --id r1_cnn_prueba_2int --arq cnn_prueba --internos 2
    python -B notebooks/R1_coordinacion/r1_red.py ... --guardar     # registra en results/
    # Prueba de humo (una ronda, valida P8, 5 épocas; no registra nada):
    python -B .../r1_red.py --id x --arq cnn_profunda --prueba
    # Pasos del 8 dic (sin sujeto interno, 15 épocas fijas):
    ... --arq cnn_profunda --internos 0 --epocas 15 --aug rotar,escalar --guardar
    ... --arq cnn_profunda --internos 0 --epocas 15 --semillas 5 --guardar
    ... --arq cnn_profunda,cnn_bigru ...                 # ensemble de arquitecturas
    ... --envio INSE_..._v2                              # además, CSV de envío con la misma fp
"""
import argparse
import os
import sys
sys.stdout.reconfigure(encoding="utf-8"); sys.stderr.reconfigure(encoding="utf-8")   # consola de Windows (cp1252)
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--id", required=True)
p.add_argument("--arq", default="cnn_prueba",
               help="una arquitectura o varias separadas por comas (ensemble)")
p.add_argument("--internos", type=int, default=1)
p.add_argument("--epocas", type=int, default=60)
p.add_argument("--paciencia", type=int, default=8)
p.add_argument("--aug", default="", help="transformaciones de lib/aumento.py, por comas")
p.add_argument("--copias", type=int, default=1, help="copias aumentadas por ventana")
p.add_argument("--semillas", type=int, default=1, help="redes por arquitectura (ensemble)")
p.add_argument("--adabn", action="store_true",
               help="AdaBN al predecir; registra también '<id>_sinadabn' (mismas redes, sin adaptar)")
p.add_argument("--magnitud", action="store_true",
               help="añade ‖a‖ de cada sensor (16 canales), calculada antes de normalizar")
p.add_argument("--features", default="",
               help="conjunto de lib/features.py que entra a la red híbrida (p. ej. forma_88), "
                    "normalizado por sujeto×aparato y empaquetado como un canal más")
p.add_argument("--pseudo", type=float, default=0.0,
               help="umbral del pseudoetiquetado (0 = sin). Permitido por el profesor (10 dic)")
p.add_argument("--calendario", default=None, choices=["coseno"],
               help="calendario de la tasa de aprendizaje (por defecto, fija)")
p.add_argument("--suavizado", type=float, default=0.0, help="label smoothing (0 = sin)")
p.add_argument("--backend", default="torch", help="backend de Keras 3 (torch usa la GPU)")
p.add_argument("--refs", default="", help="ids de referencia extra para comparar_con, por comas")
p.add_argument("--obs", default="")
p.add_argument("--guardar", action="store_true")
p.add_argument("--prueba", action="store_true", help="una ronda (valida P8), 5 épocas")
p.add_argument("--envio", default="", help="nombre del CSV de envío (sin .csv)")
p.add_argument("--modelos", default="",
               help="carpeta donde guardar las redes del envío (y las pseudoetiquetas), "
                    "para poder regenerar el CSV sin reentrenar (scripts/predecir_final.py)")
p.add_argument("--solo-envio", action="store_true",
               help="no repite el LOSO: solo el CSV de --envio para el experimento --id ya registrado")
a = p.parse_args()

os.environ.setdefault("KERAS_BACKEND", a.backend)
sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(BASE / "lib"), str(BASE / "ref"), str(Path(__file__).resolve().parent)]

import numpy as np
import pandas as pd

import keras
import r1_arquitecturas
import redes
from datos import load_train
from preprocesado import anadir_magnitud, normalizar_por_sujeto
from validacion import comparar_con, evaluar_loso

ARQUITECTURAS = {"cnn_prueba": redes.cnn_prueba,
                 "cnn_profunda": r1_arquitecturas.cnn_profunda,
                 "cnn_bigru": r1_arquitecturas.cnn_bigru,
                 "cnn_bilstm": r1_arquitecturas.cnn_bilstm,
                 "inception_time": r1_arquitecturas.inception_time,
                 "cnn_profunda_hibrida": r1_arquitecturas.cnn_profunda_hibrida}
REF_ENTORNO = "r1_cnn_profunda_e15_pcgpu"        # la v1, repetida en este entorno
REFERENCIAS = [REF_ENTORNO, "r1_cnn_profunda_sin_int_e15"]

arqs = [ARQUITECTURAS[n] for n in a.arq.split(",")]
aumento = ({"n_copias": a.copias, "transformaciones": tuple(a.aug.split(","))}
           if a.aug else None)
print(f"Keras {keras.__version__} · backend {keras.backend.backend()}", end="")
if keras.backend.backend() == "torch":
    import torch
    print(f" · CUDA: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO'}")
else:
    print()

entrada = anadir_magnitud if a.magnitud else (lambda X: X)     # señal cruda -> canales de la red


def preparar(X, meta):
    """Señal cruda -> entrada de la red: normalizada por sujeto y, con --features, más la
    tabla de features (normalizada igual) empaquetada como un canal más."""
    Xn = normalizar_por_sujeto(entrada(X), meta)
    if a.features:
        from features import extraer
        Fn = normalizar_por_sujeto(extraer(X, a.features), meta)
        Xn = r1_arquitecturas.empaquetar(Xn, Fn)
    return Xn


X, y, meta = load_train()
Xn = preparar(X, meta)
y = np.asarray(y).astype(str)
PREPRO = ("anadir_magnitud(X) (+4 canales ‖a‖ por sensor, sobre la señal cruda) y "
          if a.magnitud else "") + "normalizar_por_sujeto(X, meta) sobre la señal · "
FEATURES = f"señal cruda (200, {Xn.shape[2] - (1 if a.features else 0)})"
if a.features:
    PREPRO = PREPRO.replace(" · ", f" y sobre la tabla {a.features} · ")
    FEATURES += f" + {a.features} de R2 (lib/features.py) como canal {Xn.shape[2]}"
del X                                            # solo hacía falta para calcular la entrada

kw = dict(epocas=a.epocas, paciencia=a.paciencia, n_sujetos_internos=a.internos,
          aumento=aumento, n_semillas=a.semillas, adaptar_bn=a.adabn,
          suavizado=a.suavizado, calendario=a.calendario)



def crear_fp(dir_modelos=None, **extra_kw):
    """La fit_predict de este experimento (con --pseudo, envuelta en `pseudoetiquetado`).
    Con `dir_modelos`, guarda las redes entrenadas (solo para el envío)."""
    base = lambda **k: redes.red_loso(arqs if len(arqs) > 1 else arqs[0], **{**kw, **extra_kw, **k})
    if a.pseudo > 0:
        return redes.pseudoetiquetado(base, umbral=a.pseudo, dir_modelos=dir_modelos)
    return base(**({"dir_modelos": dir_modelos} if dir_modelos else {}))


if a.prueba:
    va = (meta["subject_id"].astype(str) == "P8").to_numpy()
    fp = crear_fp(epocas=5, paciencia=3, verbose=2)
    t = time.time()
    extra = {"meta_val": meta[va].reset_index(drop=True)} if fp.usa_meta_val else {}
    pred = fp(Xn[~va], y[~va], meta[~va].reset_index(drop=True), Xn[va], **extra)
    print(f"Prueba · accuracy en P8: {(pred == y[va]).mean():.3f} · {time.time() - t:.0f} s")
    if a.pseudo > 0:
        print(f"         1.ª etapa (sin pseudo): {(fp.sin_pseudo()(None, None, None, Xn[va]) == y[va]).mean():.3f}"
              f" · seguras: {fp.info[0]['seguras']} de {fp.info[0]['ventanas']}")
    elif a.adabn:
        print(f"         sin AdaBN (mismas redes): {(fp.pred_sin_adaptar[0] == y[va]).mean():.3f}")
    print(fp.descripcion)
    sys.exit()


def hacer_envio():
    from datos import load_test
    from envio import generar_envio

    X_t, meta_t = load_test()
    fp_env = crear_fp(dir_modelos=a.modelos or None)
    ruta = generar_envio(fp_env, Xn, y, meta, preparar(X_t, meta_t), meta_t,
                         id_experimento=a.id, nombre=a.envio)
    print("CSV de envío:", ruta)


if a.solo_envio:
    if not a.envio:
        sys.exit("--solo-envio necesita --envio NOMBRE")
    hacer_envio()
    sys.exit()

fp = crear_fp()
datos = "train P1-P12" + (" (PC GPU, keras-torch)" if keras.backend.backend() == "torch" else "")
res = evaluar_loso(fp, Xn, y, meta, id=a.id, autor="R1", datos=datos,
                   preprocesado=PREPRO + fp.descripcion,
                   features=FEATURES, observaciones=a.obs, guardar=a.guardar)
if a.pseudo > 0:   # la 1.ª etapa (la configuración de partida): referencia pareada exacta
    fp_sin = fp.sin_pseudo()
    res_sin = evaluar_loso(fp_sin, Xn, y, meta, id=a.id + "_sinpseudo", autor="R1", datos=datos,
                           preprocesado=PREPRO + fp_sin.descripcion, features=FEATURES,
                           observaciones=f"Referencia pareada de {a.id}: 1.ª etapa, sin pseudoetiquetado.",
                           guardar=a.guardar)
    print()
    comparar_con(res, a.id + "_sinpseudo", y, meta)   # la comparación que decide
    print(pd.DataFrame(fp.info).to_string(index=False))
elif a.adabn:     # las MISMAS redes sin adaptar: referencia pareada exacta de AdaBN
    fp_sin = fp.sin_adaptar()
    res_sin = evaluar_loso(fp_sin, Xn, y, meta, id=a.id + "_sinadabn", autor="R1", datos=datos,
                           preprocesado=PREPRO + fp_sin.descripcion, features=FEATURES,
                           observaciones=f"Referencia pareada de {a.id}: mismas redes, sin AdaBN.",
                           guardar=a.guardar)
    print()
    comparar_con(res, a.id + "_sinadabn", y, meta)   # la comparación que decide

print("\nEntrenamiento por ronda:")
h = pd.DataFrame(fp.historial)
por_ronda = max(1, len(h) // max(1, len(res["por_sujeto"])))
h.insert(0, "valida", np.repeat(res["por_sujeto"].index.tolist(), por_ronda)[:len(h)])
print(h.to_string(index=False))

print("\nF1 por gesto (%):")
print(res["por_clase"].round(2).to_frame().T.to_string(index=False))
print("\nPor aparato:")
print(res["por_aparato"].round(2).to_string())
print("\nConfusión:")
print(res["confusion"].to_string())

print()
refs = REFERENCIAS + [r for r in a.refs.split(",") if r]
for ref in refs:
    if ref == a.id:
        continue
    try:
        comparar_con(res, ref, y, meta)
    except FileNotFoundError:
        print(f"(sin OOF de {ref}: no se compara)")

if a.envio:
    hacer_envio()
