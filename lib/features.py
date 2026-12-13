"""Conjuntos de features oficiales del equipo (lo mantiene R1; si necesitas un cambio, pídelo).

Traspaso de features: R2 experimenta en `notebooks/R2_features/`. Cuando un conjunto suyo
GANA (su Δ pareado frente al mejor conjunto anterior tiene el límite inferior del IC 95 %
por encima de cero, o el equipo decide adoptarlo), R1 integra aquí su función, se comprueba
que da exactamente las mismas columnas que la de R2 y se añade a `CONJUNTOS`. R3 y R4 usan
SIEMPRE estas funciones, nunca una copia: así todos miden con las mismas features.

Todas trabajan ventana a ventana (cada fila de X sola), así que pueden ir fuera del arnés.

Conjuntos:
- "funcionales_72": baseline del handbook (`compute_functionals`, ref/challenge_utils.py).
- "energia_fases_85" (R2, integrado el 30 nov 2026): 72 funcionales + 3 balances de energía
  relativa + 10 descriptores de fases del gesto. Experimento `r2_rf72_energia_fases`:
  71,60 % Macro F1 [65,14–77,38]; Δ frente al baseline +2,13 pp [IC pareado +0,03; +3,99].
  Ojo: se diseñó después de ver resultados de los mismos 12 sujetos y frente a las 75
  (solo energía) es un empate. Es el mejor candidato, no una mejora confirmada.
  Origen: `notebooks/R2_features/r2_features.py` (familia "energia_relativa"),
  `r2_fases.py` y `features_r3.py`. El código de abajo es el de R2, sin cambios de cálculo.
- "forma_75" y "forma_88" (R2, integrados el 9 dic 2026): 72 o 85 + 3 medidas de forma de
  la muñeca derecha. Con `normalizar_por_sujeto` sobre la tabla, son los mejores clásicos de
  R2 (`r2_logreg75_forma_normsuj_feat` 84,67 %; `r2_logreg88_normsuj_feat` 84,2 %). Se
  integran para la red híbrida de R1 (paso 20), que usa "forma_88". `MEJOR` no cambia.

Uso:
    from features import extraer, nombres, CONJUNTOS
    F = extraer(X, "energia_fases_85")              # (N, 85)
    evaluar_loso(rf, F, y, meta, ..., features="energia_fases_85 (lib/features.py)")
    # con augmentation, las features se calculan dentro de cada ronda:
    con_aumento(CONJUNTOS["energia_fases_85"], rf, transformaciones=("rotar",))
"""
import numpy as np

from challenge_utils import FUNCTIONAL_FEATURE_NAMES, compute_functionals

_BLOQUE = 128


def _comprobar_X(X):
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[1:] != (200, 12):
        raise ValueError(f"Se requiere X de forma (n, 200, 12); se recibió {X.shape}")
    if X.dtype.kind not in "fiu":
        raise TypeError(f"Se esperaban aceleraciones numéricas reales; tipo {X.dtype}")
    return X


def _bloques_centrados(X):
    """Recorre X por bloques: (inicio, energía ‖a‖² por sensor ya centrada, a centrada).

    Centrado de R2: se resta la media de cada eje dentro de la ventana (quita la gravedad
    con orientación fija); restar antes la primera muestra hace que una serie constante
    quede en cero exacto.
    """
    for inicio in range(0, len(X), _BLOQUE):
        bloque = X[inicio:inicio + _BLOQUE].astype(np.float64, copy=False)
        validas = np.isfinite(bloque).all(axis=(1, 2))
        if not validas.all():
            i = inicio + int(np.flatnonzero(~validas)[0])
            raise ValueError(f"La ventana {i} contiene NaN o infinito.")
        a = bloque.reshape(-1, 200, 4, 3)
        centrada = a - a[:, :1, :, :]
        centrada -= centrada.mean(axis=1, keepdims=True)
        yield inicio, centrada


def _cociente(numerador, denominador):
    """Convención de R2: un cociente sin energía de referencia vale cero."""
    return np.divide(numerador, denominador, out=np.zeros_like(numerador),
                     where=denominador > 0)


# ── Energía relativa (R2): 3 balances (E1-E2)/(E1+E2) entre -1 y 1 ────────────────────────
NOMBRES_ENERGIA = ("balance_muneca_izq_muneca_der", "balance_munecas_tronco",
                   "balance_pecho_cintura")


def _energia_relativa_bloque(a):
    # Energía dinámica media por sensor: promedio temporal de ||a(t)||².
    pecho, cintura, izq, der = np.square(a).sum(axis=3).mean(axis=1).T
    munecas, tronco = izq + der, pecho + cintura
    pares = ((izq, der), (munecas, tronco), (pecho, cintura))
    return np.column_stack([_cociente(x - y, x + y) for x, y in pares])


def energia_relativa(X):
    """(N, 200, 12) -> (N, 3): izquierda/derecha, muñecas/tronco y pecho/cintura."""
    X = _comprobar_X(X)
    salida = np.empty((len(X), len(NOMBRES_ENERGIA)), dtype=np.float64)
    for inicio, a in _bloques_centrados(X):
        salida[inicio:inicio + len(a)] = _energia_relativa_bloque(a)
    return salida


# ── Fases del gesto (R2): 6 balances por fase + 4 anchos de energía ───────────────────────
_SENSORES = ("pecho", "cintura", "muneca_izq", "muneca_der")
_FASES = ("inicio_t25", "t25_t75", "t75_fin")
NOMBRES_FASES = tuple(
    f"{fase}_{balance}"
    for fase in _FASES
    for balance in ("balance_izq_der", "balance_munecas_tronco")
) + tuple(f"ancho_energia_25_75_{sensor}" for sensor in _SENSORES)


def _tiempo_acumulado(energia, acumulada, proporcion):
    """Tiempo del primer cruce, interpolado suponiendo energía uniforme en la muestra."""
    objetivo = proporcion * acumulada[:, -1, :]
    indice = (acumulada >= objetivo[:, None, :]).argmax(axis=1)[:, None, :]
    valor_muestra = np.take_along_axis(energia, indice, axis=1)[:, 0, :]
    anterior = np.take_along_axis(acumulada, np.maximum(indice - 1, 0), axis=1)[:, 0, :]
    anterior = np.where(indice[:, 0, :] == 0, 0.0, anterior)
    fraccion = np.divide(objetivo - anterior, valor_muestra, out=np.zeros_like(objetivo),
                         where=valor_muestra > 0)
    return indice[:, 0, :] + np.clip(fraccion, 0.0, 1.0)


def _balance(primero, segundo):
    total = primero + segundo
    return np.divide(primero - segundo, total, out=np.zeros_like(total), where=total > 0)


def fases_energia(X):
    """(N, 200, 12) -> (N, 10). Docstring completo en notebooks/R2_features/r2_fases.py.

    En la muñeca derecha, los instantes t25 y t75 (25 % y 75 % de su energía acumulada)
    dividen la ventana en tres fases; en cada una, balance izquierda/derecha y
    muñecas/tronco. Más el ancho (t75 - t25)/200 de cada sensor.
    """
    X = _comprobar_X(X)
    salida = np.empty((len(X), len(NOMBRES_FASES)), dtype=np.float64)
    t = np.arange(200, dtype=float)[None, :]
    for inicio, centrada in _bloques_centrados(X):
        energia = np.square(centrada).sum(axis=3)
        acumulada = energia.cumsum(axis=1)
        t25 = _tiempo_acumulado(energia, acumulada, 0.25)
        t75 = _tiempo_acumulado(energia, acumulada, 0.75)
        cuarto, tres_cuartos = t25[:, 3:4], t75[:, 3:4]
        fases = ((0.0, cuarto), (cuarto, tres_cuartos), (tres_cuartos, 200.0))
        r = salida[inicio:inicio + len(centrada)]
        for j, (izquierda, derecha) in enumerate(fases):
            peso = np.maximum(0.0, np.minimum(t + 1, derecha) - np.maximum(t, izquierda))
            pecho, cintura, izq, der = np.einsum("nt,nts->ns", peso, energia).T
            r[:, 2*j] = _balance(izq, der)
            r[:, 2*j + 1] = _balance(izq + der, pecho + cintura)
        r[acumulada[:, -1, 3] == 0, :6] = 0.0
        r[:, 6:] = (t75 - t25) / 200
    return salida


# ── Conjuntos oficiales ──────────────────────────────────────────────────────────────────
def funcionales_72(X):
    """Baseline del handbook: mean, std, var, min, max, median × 12 canales."""
    return compute_functionals(_comprobar_X(X))


def energia_fases_85(X):
    """R2: 72 funcionales + 3 balances de energía + 10 de fases, en este orden."""
    X = _comprobar_X(X)
    return np.column_stack((compute_functionals(X), energia_relativa(X), fases_energia(X)))


# ── Forma de la muñeca derecha (R2, integrado el 9 dic 2026) ─────────────────────────────
# Origen: `notebooks/R2_features/r2_forma_normalizada.py` (`forma_muneca`), sin cambios de
# cálculo. Comprobado: columnas idénticas bit a bit a las de R2 en las 17 280 ventanas.
NOMBRES_FORMA = (
    "muneca_der_fraccion_eje_principal",
    "muneca_der_fraccion_eje_menor",
    "muneca_der_fraccion_paralela_a_media",
)


def forma_muneca(X):
    """De (N, 200, 12) a (N, 3). El eje medio es local y no mide la altura."""
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[1:] != (200, 12) or X.dtype.kind not in "fiu":
        raise ValueError("Se requieren ventanas numéricas reales con forma (N, 200, 12).")
    salida = np.zeros((len(X), 3), dtype=np.float64)
    for inicio in range(0, len(X), 256):
        a = X[inicio:inicio + 256, :, 9:12].astype(np.float64, copy=False)
        if not np.isfinite(a).all():
            raise ValueError("La muñeca derecha contiene valores no finitos.")
        # Centrar respecto a la primera muestra hace exactamente nula la energía en reposo.
        relativa = a - a[:, :1]
        dinamica = relativa - relativa.mean(axis=1, keepdims=True)
        dispersion = dinamica.swapaxes(1, 2) @ dinamica
        energia = dispersion.trace(axis1=1, axis2=2)
        autovalores = np.linalg.eigvalsh(dispersion)
        columnas = salida[inicio:inicio + len(a)]
        np.divide(autovalores[:, 2], energia, out=columnas[:, 0], where=energia > 0)
        np.divide(autovalores[:, 0], energia, out=columnas[:, 1], where=energia > 0)
        media = a.mean(axis=1)
        norma2 = np.einsum("ni,ni->n", media, media)
        paralela = np.einsum("ni,nij,nj->n", media, dispersion, media)
        denominador = energia * norma2
        np.divide(paralela, denominador, out=columnas[:, 2], where=denominador > 0)
    return np.clip(salida, 0.0, 1.0)


def forma_88(X):
    """R2: las 85 oficiales + 3 de forma de la muñeca derecha, en este orden."""
    return np.column_stack((energia_fases_85(X), forma_muneca(X)))


def forma_75(X):
    """R2: los 72 funcionales + 3 de forma de la muñeca derecha, en este orden."""
    return np.column_stack((funcionales_72(X), forma_muneca(X)))


CONJUNTOS = {
    "funcionales_72": funcionales_72,
    "energia_fases_85": energia_fases_85,
    "forma_75": forma_75,
    "forma_88": forma_88,
}
_NOMBRES = {
    "funcionales_72": tuple(FUNCTIONAL_FEATURE_NAMES),
    "energia_fases_85": tuple(FUNCTIONAL_FEATURE_NAMES) + NOMBRES_ENERGIA + NOMBRES_FASES,
    "forma_75": tuple(FUNCTIONAL_FEATURE_NAMES) + NOMBRES_FORMA,
    "forma_88": tuple(FUNCTIONAL_FEATURE_NAMES) + NOMBRES_ENERGIA + NOMBRES_FASES + NOMBRES_FORMA,
}
MEJOR = "energia_fases_85"     # el conjunto que gana hoy; se actualiza en cada traspaso


def _conjunto(nombre):
    if nombre not in CONJUNTOS:
        raise ValueError(f"Conjunto desconocido: {nombre!r}. Opciones: {list(CONJUNTOS)}")
    return nombre


def extraer(X, conjunto=MEJOR):
    """Calcula un conjunto oficial: (N, 200, 12) -> (N, d)."""
    return CONJUNTOS[_conjunto(conjunto)](X)


def nombres(conjunto=MEJOR):
    """Nombres de las columnas, en el mismo orden que `extraer`."""
    return _NOMBRES[_conjunto(conjunto)]
