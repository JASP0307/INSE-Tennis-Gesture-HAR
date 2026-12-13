"""Descriptores de ventanas de aceleración del reto R2.

Cada fila de X es una ventana (200 instantes a 50 Hz, 12 canales en g).
Orden requerido: pecho, cintura, muñeca izquierda y muñeca derecha, cada
uno con sus ejes x, y, z originales. Se calcula cada fila independientemente.
"""

from __future__ import annotations

import numpy as np


NOMBRES_SENSORES = ("pecho", "cintura", "muneca_izq", "muneca_der")
FAMILIAS = ("energia_relativa", "espectro_relativo", "direccion_firmada")
_BANDAS = (
    (0.25, 1.0, "0p25_1"),
    (1.0, 3.0, "1_3"),
    (3.0, 8.0, "3_8"),
    (8.0, 25.0, "8_25"),
)
_NOMBRES = {
    "energia_relativa": (
        "balance_muneca_izq_muneca_der",
        "balance_munecas_tronco",
        "balance_pecho_cintura",
    ),
    "espectro_relativo": tuple(
        f"{sensor}_pot_rel_{etiqueta}_Hz"
        for sensor in NOMBRES_SENSORES
        for _, _, etiqueta in _BANDAS
    ),
    "direccion_firmada": tuple(f"muneca_der_dir_pico_{eje}" for eje in "xyz"),
}


def nombres_features(familia: str) -> tuple[str, ...]:
    """Devuelve los nombres en el mismo orden que las columnas de features()."""
    if familia not in _NOMBRES:
        raise ValueError(f"Familia desconocida: {familia!r}. Opciones: {FAMILIAS}")
    return _NOMBRES[familia]


def _cociente(numerador, denominador):
    """Convención común: un cociente sin energía de referencia vale cero."""
    return np.divide(numerador, denominador, out=np.zeros_like(numerador),
                     where=denominador > 0)


def _energia_relativa(a):
    # Energía dinámica media por sensor: promedio temporal de ||a(t)||².
    pecho, cintura, izq, der = np.square(a).sum(axis=3).mean(axis=1).T
    munecas, tronco = izq + der, pecho + cintura
    pares = ((izq, der), (munecas, tronco), (pecho, cintura))
    return np.column_stack([_cociente(x - y, x + y) for x, y in pares])


def _espectro_relativo(a):
    # Se suma la potencia de x,y,z. Tomar primero el módulo temporal podría
    # rectificar una oscilación y trasladar su pico del espectro a otro armónico.
    n = a.shape[1]
    hz = np.fft.rfftfreq(n, d=1 / 50.0)
    potencia = np.square(np.abs(np.fft.rfft(a, axis=1))).sum(axis=3)
    potencia[:, 0, :] = 0.0
    potencia[:, 1:-1, :] *= 2.0  # n=200 es par: Nyquist aparece una sola vez.
    total = potencia.sum(axis=1)
    fracciones = []
    for inferior, superior, _ in _BANDAS:
        incluido = hz <= superior if superior == hz[-1] else hz < superior
        en_banda = (hz >= inferior) & incluido
        fracciones.append(_cociente(potencia[:, en_banda, :].sum(axis=1), total))
    return np.stack(fracciones, axis=2).reshape(len(a), -1)


def _direccion_firmada(a):
    # Un índice por ventana. En empates exactos se toma el primer máximo.
    derecha = a[:, :, 3, :]
    intensidad = np.square(derecha).sum(axis=2)
    instante = intensidad.argmax(axis=1)
    pico = derecha[np.arange(len(a)), instante]
    return _cociente(pico, np.linalg.norm(pico, axis=1, keepdims=True))


_CALCULAR = {
    "energia_relativa": _energia_relativa,
    "espectro_relativo": _espectro_relativo,
    "direccion_firmada": _direccion_firmada,
}


def features(X, familia: str) -> np.ndarray:
    """Calcula una familia y devuelve un array float64 (n_ventanas, n_features).

    energia_relativa: tres balances (E1-E2)/(E1+E2), entre -1 y 1.
    espectro_relativo: potencia por sensor en [0.25,1), [1,3), [3,8) y
    [8,25] Hz, dividida por toda su potencia dinámica. Se usa el periodograma
    de los 4 s sin atenuar los bordes. La resolución es 0.25 Hz.
    direccion_firmada: vector unitario x,y,z de la muñeca derecha en el
    instante de máxima aceleración dinámica, en el marco local del sensor.

    El centrado por eje elimina componentes constantes, incluida la gravedad
    con orientación fija. Una proyección de la gravedad que cambia durante el
    gesto permanece en la señal. Energía y espectro son invariantes a un giro
    fijo de cada sensor. Los signos de la dirección dependen de su montaje.
    Con poca actividad, el ruido puede dominar la dirección y el espectro.
    Si hay picos saturados, el primer máximo puede perder representatividad.
    El valor neutro para cualquier denominador nulo es cero.
    Un lote vacío (0, 200, 12) conserva el número de columnas.
    Los registros con NaN o infinitos se rechazan.
    """
    nombres = nombres_features(familia)
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[1:] != (200, 12):
        raise ValueError(f"Se requiere X de forma (n, 200, 12); se recibió {X.shape}")
    if X.dtype.kind not in "fiu":
        raise TypeError(f"Se esperaban aceleraciones numéricas reales; tipo {X.dtype}")

    resultado = np.empty((len(X), len(nombres)), dtype=np.float64)
    calcular = _CALCULAR[familia]
    for inicio in range(0, len(X), 128):
        bloque = X[inicio:inicio + 128].astype(np.float64, copy=False)
        validas = np.isfinite(bloque).all(axis=(1, 2))
        if not validas.all():
            i = inicio + int(np.flatnonzero(~validas)[0])
            raise ValueError(f"La ventana {i} contiene NaN o infinito.")
        a = bloque.reshape(-1, 200, 4, 3)
        # Equivalente a quitar la media; una serie constante queda en cero
        # exacto incluso si su nivel de reposo tiene redondeo binario.
        centrada = a - a[:, :1, :, :]
        centrada -= centrada.mean(axis=1, keepdims=True)
        resultado[inicio:inicio + len(bloque)] = calcular(centrada)
    return resultado
