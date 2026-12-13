"""Data augmentation de la señal cruda (lo mantiene R1; si necesitas un cambio, pídelo).

Qué es y qué NO es: no añade información nueva (siguen siendo 12 personas). Genera variantes
de las ventanas de entrenamiento para que el modelo aprenda a ignorar diferencias que no
cambian el gesto: más o menos fuerza, el sensor algo girado, otro ritmo. Son justo las
diferencias entre P1–P12, las personas nuevas del test (P13–P20) y los dos aparatos.

Reglas (CONSIDERACIONES.md §4):
1. Solo se aumenta el TRAIN DE CADA RONDA, dentro de `fit_predict`. Nunca antes del LOSO:
   si no, copias de la persona de validación acabarían en el entrenamiento.
2. Nunca se aumenta la validación ni el test.
3. Solo transformaciones que no cambian el gesto. NO intercambiar muñecas ni reflejar ejes:
   una derecha reflejada se parece a un revés.
4. Semilla fija; `describir()` da el texto para el campo `preprocesado` del registro.
5. Una transformación por experimento; después se combinan las que ayuden.

Forma de X: (N, 200, 12) = 4 sensores × 3 ejes, en el orden de `CHANNEL_NAMES`
(pecho, cintura, muñeca izquierda, muñeca derecha; x, y, z). Cada transformación se sortea
por ventana y, donde tiene sentido, por sensor.

Uso con un modelo clásico (features calculadas DESPUÉS de aumentar):
    from aumento import con_aumento
    fp = con_aumento(compute_functionals, RandomForestClassifier(random_state=42, n_jobs=-1),
                     transformaciones=("rotar",))
    evaluar_loso(fp, X, y, meta, id="rf72_aug_rotar", autor="R4", datos="train P1-P12",
                 preprocesado=fp.descripcion, features="72 funcionales")

Uso con una red (dentro de tu fit_predict):
    from aumento import aumentar
    def fit_predict(X_tr, y_tr, meta_tr, X_val):
        X_tr, y_tr, meta_tr = aumentar(X_tr, y_tr, meta_tr, n_copias=1,
                                       transformaciones=("escalar", "rotar"))
        ...  # separar el sujeto de validación interno, entrenar, predecir X_val
"""
import numpy as np
import pandas as pd
from sklearn.base import clone

N_SENSORES, N_EJES, LARGO = 4, 3, 200


def _por_sensor(X):
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[1:] != (LARGO, N_SENSORES * N_EJES):
        raise ValueError(f"Se requiere X de forma (N, 200, 12); se recibió {X.shape}")
    return X.reshape(len(X), LARGO, N_SENSORES, N_EJES)


# ── Transformaciones: (X, rng, **parámetros) -> X nuevo, misma forma y tipo ──────────────

def ruido(X, rng, sigma=0.05):
    """Suma ruido gaussiano de desviación `sigma` × (desviación del canal en esa ventana).

    Relativo a cada canal: una ventana de espera (casi quieta) recibe poco ruido y un golpe
    recibe más. Simula sensores más o menos ruidosos.
    """
    X = np.asarray(X)
    escala = X.std(axis=1, keepdims=True)
    return (X + rng.standard_normal(X.shape) * sigma * escala).astype(X.dtype, copy=False)


def escalar(X, rng, rango=(0.9, 1.1)):
    """Multiplica cada sensor de cada ventana por una ganancia uniforme en `rango`.

    Los 3 ejes de un sensor comparten ganancia. Simula golpear con más o menos fuerza y
    sensores con distinta ganancia.
    """
    a = _por_sensor(X)
    g = rng.uniform(*rango, size=(len(a), 1, N_SENSORES, 1))
    return (a * g).reshape(np.shape(X)).astype(np.asarray(X).dtype, copy=False)


def _matrices_rotacion(ejes, angulos):
    """Rodrigues: ejes unitarios (..., 3) y ángulos (...) en radianes -> (..., 3, 3)."""
    x, y, z = ejes[..., 0], ejes[..., 1], ejes[..., 2]
    c, s = np.cos(angulos), np.sin(angulos)
    C = 1 - c
    return np.stack([
        np.stack([c + x * x * C, x * y * C - z * s, x * z * C + y * s], axis=-1),
        np.stack([y * x * C + z * s, c + y * y * C, y * z * C - x * s], axis=-1),
        np.stack([z * x * C - y * s, z * y * C + x * s, c + z * z * C], axis=-1),
    ], axis=-2)


def rotar(X, rng, max_grados=15.0):
    """Gira cada sensor de cada ventana un ángulo uniforme en ±`max_grados` alrededor de un
    eje al azar.

    Simula el sensor colocado algo girado (también gira la gravedad, como en la realidad).
    Conserva ‖a‖ de cada sensor en cada instante.
    """
    a = _por_sensor(X)
    n = len(a)
    ejes = rng.standard_normal((n, N_SENSORES, 3))
    ejes /= np.linalg.norm(ejes, axis=-1, keepdims=True)
    angulos = np.deg2rad(rng.uniform(-max_grados, max_grados, size=(n, N_SENSORES)))
    R = _matrices_rotacion(ejes, angulos)                       # (n, 4, 3, 3)
    girada = np.einsum("nsij,ntsj->ntsi", R, a)
    return girada.reshape(np.shape(X)).astype(np.asarray(X).dtype, copy=False)


def desplazar(X, rng, max_muestras=20):
    """Desplaza cada ventana en el tiempo hasta ±`max_muestras` (20 = 0,4 s a 50 Hz).

    El hueco se rellena repitiendo la primera o la última muestra (no es circular).
    Simula que el golpe cae un poco antes o después dentro de la ventana.
    """
    X = np.asarray(X)
    d = rng.integers(-max_muestras, max_muestras + 1, size=len(X))
    idx = np.clip(np.arange(LARGO)[None, :] - d[:, None], 0, LARGO - 1)    # (N, 200)
    return np.take_along_axis(X, idx[:, :, None], axis=1)


def deformar_tiempo(X, rng, sigma=0.2, nudos=4):
    """Time-warping suave: acelera y frena el ritmo dentro de la ventana.

    La velocidad del tiempo se sortea en `nudos` + 2 puntos (media 1, desviación `sigma`,
    entre 0,5 y 1,5), se interpola y se integra: la ventana sigue empezando y acabando en
    las mismas muestras, pero lo de dentro va más rápido o más lento. Simula otro ritmo de
    golpe. Los 12 canales comparten la deformación.
    """
    X = np.asarray(X)
    n = len(X)
    pos = np.linspace(0, LARGO - 1, nudos + 2)
    W = np.stack([np.interp(np.arange(LARGO), pos, fila) for fila in np.eye(nudos + 2)])
    vel = np.clip(1 + sigma * rng.standard_normal((n, nudos + 2)), 0.5, 1.5) @ W   # (N, 200)
    t = np.cumsum(vel, axis=1)
    t = (t - t[:, :1]) / (t[:, -1:] - t[:, :1]) * (LARGO - 1)
    i0 = np.clip(np.floor(t).astype(int), 0, LARGO - 2)
    f = (t - i0)[:, :, None]
    x0 = np.take_along_axis(X, i0[:, :, None], axis=1)
    x1 = np.take_along_axis(X, i0[:, :, None] + 1, axis=1)
    return (x0 * (1 - f) + x1 * f).astype(X.dtype, copy=False)


TRANSFORMACIONES = {
    "ruido": ruido,
    "escalar": escalar,
    "rotar": rotar,
    "desplazar": desplazar,
    "deformar_tiempo": deformar_tiempo,
}


def _comprobar(transformaciones, params):
    desconocidas = [t for t in list(transformaciones) + list(params or {}) if t not in TRANSFORMACIONES]
    if desconocidas:
        raise ValueError(f"Transformaciones desconocidas: {desconocidas}. "
                         f"Opciones: {list(TRANSFORMACIONES)}")


def aumentar(X, y, meta=None, *, n_copias=1, transformaciones=("rotar",), params=None,
             semilla=0):
    """Devuelve las ventanas originales seguidas de `n_copias` copias transformadas.

    transformaciones: nombres de TRANSFORMACIONES, aplicadas en ese orden a cada copia.
    params: {"rotar": {"max_grados": 10}, ...} para cambiar los valores por defecto.
    meta: opcional; si se da, se replica con una columna `copia` (0 = original).
    Llamar SOLO con el train de una ronda (dentro de fit_predict). Con `n_copias=0` devuelve
    la entrada tal cual.
    """
    _comprobar(transformaciones, params)
    params = params or {}
    X, y = np.asarray(X), np.asarray(y)
    if len(X) != len(y) or (meta is not None and len(meta) != len(X)):
        raise ValueError("X, y y meta deben tener las mismas filas")
    if n_copias == 0:
        return X, y, meta
    _por_sensor(X)
    rng = np.random.default_rng(semilla)
    copias = []
    for _ in range(n_copias):
        Xc = X
        for nombre in transformaciones:
            Xc = TRANSFORMACIONES[nombre](Xc, rng, **params.get(nombre, {}))
        copias.append(Xc)
    X_aum = np.concatenate([X, *copias])
    y_aum = np.concatenate([y] * (n_copias + 1))
    meta_aum = None
    if meta is not None:
        meta_aum = pd.concat([meta.assign(copia=k) for k in range(n_copias + 1)],
                             ignore_index=True)
    return X_aum, y_aum, meta_aum


def describir(n_copias=1, transformaciones=("rotar",), params=None, semilla=0):
    """Texto para el campo `preprocesado` del registro de experimentos."""
    _comprobar(transformaciones, params)
    if n_copias == 0:
        return "sin augmentation"
    partes = []
    for t in transformaciones:
        p = (params or {}).get(t, {})
        partes.append(t + ("(" + ", ".join(f"{k}={v}" for k, v in p.items()) + ")" if p else ""))
    return (f"augmentation solo en el train de cada ronda: ×{n_copias} copias, "
            f"{' + '.join(partes) or 'ninguna'}, semilla {semilla}")


def con_aumento(extraer, modelo, *, n_copias=1, transformaciones=("rotar",), params=None,
                semilla=0):
    """Construye una fit_predict(X_tr, y_tr, meta_tr, X_val) para `evaluar_loso` con X crudo.

    En cada ronda: aumenta X_tr → extrae features con `extraer` → entrena un clon de `modelo`
    → predice `extraer(X_val)` (la validación NO se aumenta). `extraer` es cualquier función
    (N, 200, 12) -> (N, d): compute_functionals, features_r3.features…
    La función devuelta lleva `.descripcion` para el campo `preprocesado`.
    """
    _comprobar(transformaciones, params)

    def fit_predict(X_tr, y_tr, meta_tr, X_val):
        Xa, ya, _ = aumentar(X_tr, y_tr, None, n_copias=n_copias,
                             transformaciones=transformaciones, params=params, semilla=semilla)
        m = clone(modelo)
        m.fit(extraer(Xa), ya)
        return m.predict(extraer(X_val))

    fit_predict.__name__ = f"con_aumento({type(modelo).__name__})"
    fit_predict.descripcion = describir(n_copias, transformaciones, params, semilla)
    return fit_predict
