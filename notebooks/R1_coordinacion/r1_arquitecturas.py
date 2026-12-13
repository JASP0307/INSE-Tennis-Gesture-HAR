"""R1 · Arquitecturas de red propuestas desde el 4 dic (R1 asume el trabajo de R4).

Cada función es (forma, n_clases) -> keras.Model SIN compilar, con salida softmax, para
`redes.red_loso()`. Las usan `r1_red.py` (en el PC) y `05_red_colab.ipynb` (en Colab).
Una arquitectura nueva = una función nueva; nunca se cambia una ya registrada.
Desde el 8 dic también corren en el PC con GPU: Keras 3 con backend torch (ver r1_red.py).
"""
import keras
from keras import layers


def cnn_profunda(forma, n_clases):
    """Paso 2 (4 dic): la `cnn_prueba` con 4 bloques convolucionales en vez de 2.

    Hipótesis: con 2 bloques, cada neurona del final "ve" unas 13 muestras (~0,1 s de una
    ventana de 200). Con 4 bloques ve unas 60, así que puede captar la forma del golpe entero,
    que es lo que separa derecha, globo y revés a una mano.
    Un solo cambio frente a `cnn_prueba`: se añaden 2 bloques (128 y 128 filtros). Lo demás
    (kernel 5, BatchNorm, MaxPooling, GAP, Dropout 0,3) es idéntico.
    """
    entrada = keras.Input(forma)
    x = entrada
    for filtros in (32, 64, 128, 128):          # cnn_prueba: (32, 64)
        x = layers.Conv1D(filtros, 5, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling1D(2)(x)           # 200 -> 100 -> 50 -> 25 -> 12
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    salida = layers.Dense(n_clases, activation="softmax")(x)
    return keras.Model(entrada, salida, name="cnn_profunda")


def cnn_bigru(forma, n_clases):
    """Paso 8 (8 dic): bloques conv de `cnn_profunda` + una capa recurrente bidireccional.

    Hipótesis: la CNN con GAP ve "qué patrones aparecen", pero no en qué ORDEN. Derecha y
    globo tienen intensidades parecidas y se distinguen por la secuencia de fases del golpe
    (preparación → impacto → acompañamiento). Una GRU bidireccional sobre la salida de la
    CNN modela ese orden. Los tres primeros del leaderboard usan redes temporales.
    Frente a `cnn_profunda`: 3 bloques conv (32, 64, 128) en vez de 4 (quedan 25 pasos de
    tiempo para la GRU, en vez de 12) y, antes del GAP, Bidirectional(GRU(64)). Lo demás
    (kernel 5, BatchNorm, MaxPooling, GAP, Dropout 0,3) es idéntico.
    """
    entrada = keras.Input(forma)
    x = entrada
    for filtros in (32, 64, 128):
        x = layers.Conv1D(filtros, 5, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling1D(2)(x)          # 200 -> 100 -> 50 -> 25
    x = layers.Bidirectional(layers.GRU(64, return_sequences=True))(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    salida = layers.Dense(n_clases, activation="softmax")(x)
    return keras.Model(entrada, salida, name="cnn_bigru")


def cnn_bilstm(forma, n_clases):
    """Paso 21 (9 dic): `cnn_bigru` con una LSTM bidireccional en vez de la GRU.

    De dónde sale: la clase de RNN del profesor (LSTMs-INSE2324.pdf). La LSTM añade a la GRU
    una celda de memoria aparte y una puerta más (olvido, entrada y salida por separado), que
    retiene mejor lo que pasó pasos atrás: la preparación del golpe cuando llega el
    acompañamiento. El primero del leaderboard usa una red recurrente, y ninguna recurrente
    nuestra ha tenido todavía AdaBN ni 5 semillas (las dos palancas que sí han funcionado).
    Un solo cambio frente a `cnn_bigru`: GRU(64) -> LSTM(64), bidireccional. Lo demás (3
    bloques conv con BatchNorm, que admite AdaBN; GAP, Dropout 0,3) es idéntico.
    """
    entrada = keras.Input(forma)
    x = entrada
    for filtros in (32, 64, 128):
        x = layers.Conv1D(filtros, 5, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling1D(2)(x)          # 200 -> 100 -> 50 -> 25
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    salida = layers.Dense(n_clases, activation="softmax")(x)
    return keras.Model(entrada, salida, name="cnn_bilstm")


def _modulo_inception(x, filtros=32, kernels=(9, 19, 39)):
    """Un módulo de InceptionTime: cuello de botella 1×1 y tres convoluciones en paralelo con
    ventanas cortas, medias y largas, más una rama de MaxPool; se concatenan (4×filtros)."""
    cuello = layers.Conv1D(filtros, 1, padding="same", use_bias=False)(x) if x.shape[-1] > 1 else x
    ramas = [layers.Conv1D(filtros, k, padding="same", use_bias=False)(cuello) for k in kernels]
    pool = layers.MaxPooling1D(3, strides=1, padding="same")(x)
    ramas.append(layers.Conv1D(filtros, 1, padding="same", use_bias=False)(pool))
    x = layers.Concatenate()(ramas)
    x = layers.BatchNormalization()(x)
    return layers.Activation("relu")(x)


def inception_time(forma, n_clases, profundidad=6, filtros=32):
    """Paso 17 (9 dic): InceptionTime (Fawaz et al., 2020), versión de una sola red.

    Hipótesis: la CNN profunda ve el golpe a una sola escala (kernel 5 y pooling). Las
    convoluciones en paralelo de 9, 19 y 39 muestras ven a la vez el impacto (corto) y el
    recorrido entero del brazo (largo), que es lo que separa la derecha del globo (el globo va
    hacia arriba al final). Sin pooling entre módulos: la resolución temporal se mantiene.
    6 módulos con un atajo residual cada 3 (como el original), GAP, Dropout 0,3 (como la
    cnn_profunda) y softmax. Tiene BatchNorm en cada módulo, así que admite AdaBN.
    """
    entrada = keras.Input(forma)
    x, atajo = entrada, entrada
    for d in range(profundidad):
        x = _modulo_inception(x, filtros)
        if d % 3 == 2:                            # atajo residual cada 3 módulos
            s = layers.Conv1D(int(x.shape[-1]), 1, padding="same", use_bias=False)(atajo)
            s = layers.BatchNormalization()(s)
            x = layers.Activation("relu")(layers.Add()([x, s]))
            atajo = x
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    salida = layers.Dense(n_clases, activation="softmax")(x)
    return keras.Model(entrada, salida, name="inception_time")


# ── Paso 20 (9 dic): red híbrida, señal + features de R2 ────────────────────────────────────
N_FEATURES_HIBRIDA = 88          # "forma_88" de lib/features.py (R2)


def empaquetar(Xn, Fn):
    """Mete la tabla de features como un canal más de la señal, para no tocar el arnés.

    (N, 200, 12) + (N, d) -> (N, 200, 13): el canal 13 lleva las d features en sus primeras d
    muestras y ceros en el resto. Así `evaluar_loso`, `generar_envio`, `red_loso` y AdaBN
    reparten las filas igual que siempre (cada ventana viaja con sus features). La red híbrida
    separa las dos cosas en su primera capa; las convoluciones NO ven ese canal.
    Xn y Fn deben venir ya normalizados por sujeto×aparato (`normalizar_por_sujeto`).
    """
    import numpy as np
    Xn, Fn = np.asarray(Xn, dtype=np.float32), np.asarray(Fn, dtype=np.float32)
    if len(Xn) != len(Fn) or Fn.ndim != 2 or Fn.shape[1] > Xn.shape[1]:
        raise ValueError(f"No se pueden empaquetar {Xn.shape} y {Fn.shape}")
    canal = np.zeros((len(Xn), Xn.shape[1], 1), dtype=np.float32)
    canal[:, :Fn.shape[1], 0] = Fn
    return np.concatenate([Xn, canal], axis=2)


def cnn_profunda_hibrida(forma, n_clases):
    """Paso 20 (9 dic): `cnn_profunda` + las 88 features de R2 ("forma_88") antes de decidir.

    De dónde sale: la LogReg de R2 sobre esas features (`r2_logreg88_normsuj_feat`, 84,2 %)
    acierta el 42 % de las ventanas que InceptionTime + AdaBN falla; otra red (la CNN) solo
    el 21 %. Sus errores se parecen menos, pero falla en 2 249 ventanas que la red acierta, así
    que votar no sirve: hay que dejar que la red decida cuándo hacerles caso.
    Un solo cambio frente a `cnn_profunda`: la salida del GAP (128) se concatena con las 88
    features pasadas por una Dense(32, relu), y después Dropout 0,3 y softmax como siempre.
    La rama de features NO tiene BatchNorm: ya vienen normalizadas por sujeto×aparato, así que
    AdaBN solo adapta las convoluciones, igual que en `r1_5sem_adabn_colab`.
    Entrada: (200, 13) de `empaquetar(Xn, Fn)`.
    """
    entrada = keras.Input(forma)
    n_senal = forma[-1] - 1
    x = layers.Lambda(lambda t: t[:, :, :n_senal], name="senal")(entrada)
    f = layers.Lambda(lambda t: t[:, :N_FEATURES_HIBRIDA, n_senal], name="features")(entrada)
    for filtros in (32, 64, 128, 128):          # idéntico a cnn_profunda
        x = layers.Conv1D(filtros, 5, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling1D(2)(x)
    x = layers.GlobalAveragePooling1D()(x)
    f = layers.Dense(32, activation="relu")(f)
    x = layers.Concatenate()([x, f])
    x = layers.Dropout(0.3)(x)
    salida = layers.Dense(n_clases, activation="softmax")(x)
    return keras.Model(entrada, salida, name="cnn_profunda_hibrida")
