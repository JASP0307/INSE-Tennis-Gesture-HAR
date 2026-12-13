"""Preprocesado común del equipo (lo mantiene R1; si necesitas un cambio, pídelo).

`normalizar_por_sujeto`: cada sujeto (y aparato) se normaliza con SUS PROPIAS ventanas, sin
etiquetas. Los profesores confirmaron (27 nov 2026) que en el test ciego está permitido.

Por qué puede ir FUERA del arnés, como las funcionales: las estadísticas de un sujeto salen
solo de las ventanas de ese sujeto. Ninguna información pasa de un sujeto a otro, y en cada
ronda del LOSO el sujeto de validación queda normalizado exactamente igual que lo estará un
sujeto del test (con sus 1 440 ventanas sin etiqueta). No usa etiquetas en ningún caso.

Supuesto: cada sujeto tiene una mezcla de gestos parecida (en train y test hay 720 ventanas
por sujeto y aparato). Si un sujeto tuviera casi solo un gesto, su media se iría hacia ese
gesto y la normalización le borraría parte de la señal.

Medido el 3 dic 2026 (R1, `notebooks/R1_coordinacion/r1_normalizacion.py`), un solo cambio
frente a su referencia, Δ pareado con IC 95 % por sujetos:
    RF + 72, señal normalizada           80,69 %  Δ +11,22 [+5,25; +19,02]   gana en 11/12
    LogReg + 85, señal normalizada       82,25 %  Δ  +8,06 [+4,81; +11,55]   gana en 11/12
    LogReg + 85, features normalizadas   83,37 %  Δ  +9,18 [+4,68; +13,51]   gana en 10/12
→ Gana: es parte del pipeline de aquí en adelante. Las dos variantes (señal o tabla de
  features) empatan entre sí; con redes, la de la señal es la que aplica.

Uso (el mismo código en train y en test):
    from preprocesado import normalizar_por_sujeto
    Xn  = normalizar_por_sujeto(X, meta)          # señal cruda (N, 200, 12)
    Xtn = normalizar_por_sujeto(X_test, meta_test)
    Fn  = normalizar_por_sujeto(F, meta)          # o una tabla de features (N, d)
"""
import numpy as np
import pandas as pd


def normalizar_por_sujeto(X, meta, por=("subject_id", "device_type"), escalar=True):
    """Resta a cada grupo su media y, con `escalar=True`, divide por su desviación.

    X:  (N, T, C) señal cruda -> estadísticas por canal sobre todas las ventanas e instantes
        del grupo; o (N, d) tabla de features -> estadísticas por columna.
    meta: DataFrame alineado con X (mismo orden de filas), con las columnas de `por`.
    por: columnas que definen el grupo. Por defecto sujeto × aparato, porque el sensor se
        coloca distinto en cada aparato. Usa ("subject_id",) para normalizar solo por sujeto.
    Devuelve un array float32 nuevo, con la misma forma que X. No modifica X.
    """
    X = np.asarray(X)
    if X.ndim not in (2, 3):
        raise ValueError(f"X debe ser (N, d) o (N, T, C); tiene forma {X.shape}")
    if len(meta) != len(X):
        raise ValueError(f"X tiene {len(X)} filas y meta {len(meta)}: deben estar alineados")
    faltan = [c for c in por if c not in meta.columns]
    if faltan:
        raise ValueError(f"meta no tiene las columnas {faltan}")

    ejes = (0, 1) if X.ndim == 3 else 0
    grupos = pd.MultiIndex.from_frame(meta[list(por)].astype(str)).to_flat_index()
    codigos, _ = pd.factorize(grupos)

    salida = np.empty(X.shape, dtype=np.float32)
    for g in np.unique(codigos):
        filas = codigos == g
        bloque = X[filas].astype(np.float64)
        media = bloque.mean(axis=ejes, keepdims=True)
        bloque = bloque - media
        if escalar:
            desv = bloque.std(axis=ejes, keepdims=True)
            bloque = bloque / np.where(desv > 1e-8, desv, 1.0)   # canal constante: solo se centra
        salida[filas] = bloque
    return salida


def anadir_magnitud(X):
    """Añade la magnitud ‖a‖ de cada sensor como 4 canales más: (N, 200, 12) -> (N, 200, 16).

    Se calcula sobre la señal CRUDA (antes de `normalizar_por_sujeto`): normalizar resta la
    media y divide por la desviación de cada eje por separado, y después la "magnitud" ya no
    sería la aceleración física. ‖a‖ no depende de cómo esté girado el sensor (cambia de una
    persona y un aparato a otro), y los 12 canales originales se conservan, así que la
    dirección del golpe (que separa derecha y globo) no se pierde.
    Orden de los canales nuevos: pecho, cintura, muñeca izquierda, muñeca derecha.
    Uso: normalizar_por_sujeto(anadir_magnitud(X), meta), y lo mismo con el test.
    """
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[2] != 12:
        raise ValueError(f"Se requiere X de forma (N, 200, 12); se recibió {X.shape}")
    a = X.reshape(len(X), X.shape[1], 4, 3).astype(np.float64)
    magnitud = np.sqrt((a ** 2).sum(axis=-1))
    return np.concatenate([X.astype(np.float32), magnitud.astype(np.float32)], axis=2)
