"""R2 · Carlos. Forma de la muñeca derecha para las ventanas del reto de tenis.

Añadir lib/, ref/ y notebooks/R2_features/ del proyecto a sys.path en Colab.
Uso con la normalización por columna de R1::

    from preprocesado import normalizar_por_sujeto
    from r2_forma_normalizada import features
    F75 = normalizar_por_sujeto(features(X), meta)
    F88 = normalizar_por_sujeto(features(X, conjunto="forma_88"), meta)

Cada fila conserva el orden de X y meta. La normalización usa las ventanas sin
etiquetar de cada persona y aparato según el protocolo de R1.
"""
import numpy as np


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


def features(X, conjunto="forma_75"):
    """forma_88 = 85 oficiales + NOMBRES_FORMA; forma_75 = 72 oficiales + NOMBRES_FORMA.

    Las tres últimas columnas son fracciones de energía en el eje principal,
    en el eje menor y en la dirección de la aceleración media de la muñeca.
    Las primeras columnas siguen exactamente el orden del extractor de lib/.
    """
    from features import extraer

    bases = {"forma_88": "energia_fases_85", "forma_75": "funcionales_72"}
    if conjunto not in bases:
        raise ValueError(f"Conjunto desconocido: {conjunto}. Elige forma_88 o forma_75.")
    return np.column_stack((extraer(X, bases[conjunto]), forma_muneca(X)))
