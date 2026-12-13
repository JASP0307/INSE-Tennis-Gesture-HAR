"""Distribución temporal de la energía de los cuatro sensores del reto R2."""

import numpy as np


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
    # Consultar directamente la integral anterior evita restar una muestra
    # grande a un acumulado casi idéntico.
    anterior = np.take_along_axis(acumulada, np.maximum(indice - 1, 0), axis=1)[:, 0, :]
    anterior = np.where(indice[:, 0, :] == 0, 0.0, anterior)
    fraccion = np.divide(objetivo - anterior, valor_muestra, out=np.zeros_like(objetivo),
                         where=valor_muestra > 0)
    return indice[:, 0, :] + np.clip(fraccion, 0.0, 1.0)


def _balance(primero, segundo):
    total = primero + segundo
    return np.divide(primero - segundo, total, out=np.zeros_like(total), where=total > 0)


def fases_energia(X):
    """Devuelve seis balances por fase y cuatro anchos de energía, todos adimensionales.

    X: (N, 200, 12), aceleración real a 50 Hz. Se esperan cuatro bloques de
    tres ejes x/y/z: pecho, cintura, muñeca izquierda y muñeca derecha.
    Se resta la media temporal de cada eje en la ventana y se suman sus tres
    cuadrados para obtener la energía instantánea de cada sensor.

    La muestra i ocupa [i, i+1) y aporta energía uniformemente en ese intervalo.
    Para cada sensor, t25 y t75 son los primeros instantes en los que se alcanza
    el 25 % y el 75 % de su energía. Los cuantiles de la muñeca derecha delimitan
    tres fases. Una muestra que cruza un límite contribuye a las fases adyacentes
    en proporción a su solapamiento. En cada fase se calcula (A-B)/(A+B) para
    izquierda/derecha y para ambas muñecas/tronco. Si falta energía en la derecha,
    los seis balances son cero. Cualquier otro cociente con denominador cero vale
    cero. Para cada sensor, el ancho es (t75-t25)/200 y vale cero si está inmóvil.

    Las columnas siguen NOMBRES_FASES. La función trabaja por lotes de ventanas y
    conserva la forma (0,10) en un lote vacío. Los datos deben ser finitos.
    """
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[1:] != (200, 12):
        raise ValueError(f"Se requiere X de forma (n, 200, 12); se recibió {X.shape}")
    if X.dtype.kind not in "fiu":
        raise TypeError(f"Se esperaban aceleraciones numéricas reales; tipo {X.dtype}")
    salida = np.empty((len(X), len(NOMBRES_FASES)), dtype=np.float64)
    t = np.arange(200, dtype=float)[None, :]
    for inicio in range(0, len(X), 128):
        bloque = X[inicio:inicio + 128].astype(np.float64, copy=False)
        validas = np.isfinite(bloque).all(axis=(1, 2))
        if not validas.all():
            i = inicio + int(np.flatnonzero(~validas)[0])
            raise ValueError(f"La ventana {i} contiene NaN o infinito.")
        a = bloque.reshape(-1, 200, 4, 3)
        centrada = a - a[:, :1, :, :]
        centrada -= centrada.mean(axis=1, keepdims=True)
        energia = np.square(centrada).sum(axis=3)
        acumulada = energia.cumsum(axis=1)
        t25 = _tiempo_acumulado(energia, acumulada, 0.25)
        t75 = _tiempo_acumulado(energia, acumulada, 0.75)
        cuarto, tres_cuartos = t25[:, 3:4], t75[:, 3:4]
        fases = ((0.0, cuarto), (cuarto, tres_cuartos), (tres_cuartos, 200.0))
        r = salida[inicio:inicio + len(bloque)]
        for j, (izquierda, derecha) in enumerate(fases):
            peso = np.maximum(0.0, np.minimum(t + 1, derecha) - np.maximum(t, izquierda))
            pecho, cintura, izq, der = np.einsum("nt,nts->ns", peso, energia).T
            r[:, 2*j] = _balance(izq, der)
            r[:, 2*j + 1] = _balance(izq + der, pecho + cintura)
        r[acumulada[:, -1, 3] == 0, :6] = 0.0
        r[:, 6:] = (t75 - t25) / 200
    return salida
