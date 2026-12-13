"""Base común para redes sobre la señal cruda (lo mantiene R1; si necesitas un cambio, pídelo).

Qué resuelve: entrenar una red de Keras dentro del arnés LOSO sin fugas. Tú solo escribes la
ARQUITECTURA (una función que construye el modelo). `red_loso()` pone lo demás:

- **Early stopping con un sujeto interno.** En cada ronda se aparta un sujeto del train
  (sorteado con la semilla, nunca el de validación). Ese sujeto elige la época, y se
  restauran los pesos de la mejor. El sujeto de la ronda y el test no se ven nunca.
- **Augmentation opcional** (`lib/aumento.py`), solo sobre el train interno: ni el sujeto
  interno ni la validación se aumentan.
- **Semilla fija** y sesión de Keras limpia en cada ronda: modelo nuevo, nada se arrastra.
- Devuelve las etiquetas como texto, que es lo que esperan `evaluar_loso` y `generar_envio`.

La señal se normaliza por sujeto ANTES del arnés, igual que las features (medido el 3 dic:
+8 a +11 puntos con modelos clásicos). Ver lib/preprocesado.py.

Uso (en Colab, con GPU):
    import keras
    from preprocesado import normalizar_por_sujeto
    from redes import red_loso
    from validacion import evaluar_loso

    def mi_red(forma, n_clases):                      # forma = (200, 12)
        entrada = keras.Input(forma)
        x = keras.layers.Conv1D(64, 7, padding="same", activation="relu")(entrada)
        ...
        return keras.Model(entrada, keras.layers.Dense(n_clases, activation="softmax")(x))

    Xn = normalizar_por_sujeto(X, meta)
    fp = red_loso(mi_red, epocas=60, paciencia=8)
    evaluar_loso(fp, Xn, y, meta, id="r4_mi_red", autor="R4", datos="train P1-P12",
                 preprocesado="normalizar_por_sujeto(X, meta) sobre la señal · " + fp.descripcion,
                 features="señal cruda (200, 12)")

    # Envío: la MISMA fp, con la señal del test normalizada igual
    generar_envio(fp, Xn, y, meta, normalizar_por_sujeto(X_t, meta_t), meta_t,
                  id_experimento="r4_mi_red")

`cnn_prueba` es solo para comprobar que la tubería funciona. NO es una propuesta de
arquitectura: las arquitecturas las decide R4.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from validacion import CLASES

_INDICE = {c: i for i, c in enumerate(CLASES)}


def _sujeto_interno(meta_tr, n_sujetos, semilla):
    """Sortea `n_sujetos` del train de la ronda para el early stopping (determinista)."""
    sujetos = np.array(sorted(meta_tr["subject_id"].astype(str).unique(),
                              key=lambda s: int(s.lstrip("Pp"))))
    if n_sujetos >= len(sujetos):
        raise ValueError(f"Hacen falta más de {n_sujetos} sujetos en el train de la ronda")
    # La semilla se combina con los sujetos presentes: cada ronda sortea el suyo, pero
    # siempre el mismo para la misma ronda.
    clave = semilla + sum(int(s.lstrip("Pp")) for s in sujetos)
    rng = np.random.default_rng(clave)
    return {str(s) for s in rng.choice(sujetos, size=n_sujetos, replace=False)}


def _grupos(meta):
    """Etiqueta sujeto×aparato de cada fila (el mismo grupo que `normalizar_por_sujeto`)."""
    return (meta["subject_id"].astype(str) + "|" + meta["device_type"].astype(str)).to_numpy()


def _predecir_adaptando_bn(modelo, X, grupos):
    """AdaBN: predice cada grupo con las estadísticas de BatchNorm recalculadas en ese grupo.

    Para cada sujeto×aparato, y capa a capa en orden (la entrada de una BN depende de las
    anteriores ya adaptadas), se sustituyen la media y la varianza móviles de la BN por las
    de las ventanas de ese grupo. No usa etiquetas: es la misma idea que
    `normalizar_por_sujeto`, aplicada dentro de la red. Después se restauran las originales.
    """
    import keras

    bns = [l for l in modelo.layers if isinstance(l, keras.layers.BatchNormalization)]
    if not bns:
        raise ValueError(f"{modelo.name} no tiene capas BatchNormalization: no hay nada que adaptar")
    entradas = [keras.Model(modelo.inputs, l.input) for l in bns]
    originales = [(keras.ops.convert_to_numpy(l.moving_mean),
                   keras.ops.convert_to_numpy(l.moving_variance)) for l in bns]
    prob = np.zeros((len(X), modelo.output_shape[-1]))
    for g in np.unique(grupos):
        filas = grupos == g
        Xg = X[filas]
        for capa, entrada in zip(bns, entradas):
            f = np.asarray(entrada.predict(Xg, batch_size=1024, verbose=0), dtype=np.float64)
            ejes = tuple(range(f.ndim - 1))
            capa.moving_mean.assign(f.mean(axis=ejes).astype(np.float32))
            capa.moving_variance.assign(f.var(axis=ejes).astype(np.float32))
        prob[filas] = modelo.predict(Xg, batch_size=1024, verbose=0)
        for capa, (m, v) in zip(bns, originales):
            capa.moving_mean.assign(m)
            capa.moving_variance.assign(v)
    return prob


def red_loso(construir, *, epocas=60, paciencia=8, lote=128, tasa=1e-3, n_sujetos_internos=1,
             aumento=None, semilla=0, n_semillas=1, adaptar_bn=False, suavizado=0.0,
             calendario=None, dir_modelos=None, verbose=0):
    """Devuelve una fit_predict(X_tr, y_tr, meta_tr, X_val) para `evaluar_loso` y `generar_envio`.

    construir: función (forma, n_clases) -> keras.Model SIN compilar, con salida softmax.
        También una LISTA de funciones: se entrena una red de cada y se promedian sus softmax
        (ensemble de arquitecturas).
    epocas / paciencia: máximo de épocas y épocas sin mejorar la pérdida del sujeto interno.
    lote, tasa: tamaño de lote y tasa de aprendizaje de Adam.
    n_sujetos_internos: sujetos que se apartan para el early stopping (1 por defecto).
        Con 0 no se aparta a nadie ni hay early stopping: se entrena con todo el train de la
        ronda durante exactamente `epocas` épocas (fijadas de antemano) y se usan los pesos
        de la última. `paciencia` no se usa.
    aumento: None o un dict con los argumentos de `aumento.aumentar`, por ejemplo
        {"n_copias": 1, "transformaciones": ("rotar",)}. Solo se aumenta el train interno.
    semilla: fija pesos iniciales, orden de los lotes, sujeto interno y augmentation.
    n_semillas: con k > 1, cada arquitectura se entrena k veces (semillas semilla…semilla+k−1,
        también para la augmentation) y se promedian los softmax antes de decidir. Con 1 (por
        defecto) todo es idéntico a antes, incluido el texto de `.descripcion`.
    adaptar_bn: AdaBN. Al predecir, cada sujeto×aparato de validación/test se predice con las
        estadísticas de BatchNorm recalculadas en sus propias ventanas (sin etiquetas). Necesita
        `meta_val`: `evaluar_loso` y `generar_envio` lo pasan solos cuando la función lleva
        `.usa_meta_val = True`. Las mismas redes predicen además SIN adaptar, y esas
        predicciones se guardan en `.pred_sin_adaptar`; `.sin_adaptar()` las devuelve como una
        fit_predict que las repite, para registrarlas y comparar AdaBN con Δ pareado exacto
        (mismas redes, sin ruido de entrenamiento).
    suavizado: label smoothing de la entropía cruzada (0 = sin suavizar, como siempre). Con
        s > 0 la etiqueta correcta vale 1 − s + s/6 y las demás s/6: la red deja de empujar
        sus probabilidades hasta 0/1 en el train. Se hace con etiquetas one-hot y
        CategoricalCrossentropy, que admite el suavizado en cualquier versión de Keras 3.
    calendario: None (por defecto: tasa fija, como siempre) o "coseno": la tasa de Adam baja
        con un decaimiento coseno desde `tasa` hasta tasa/100 a lo largo de las `epocas`
        épocas (paso a paso, por lote). Es un calendario fijado de antemano: no mira ninguna
        validación, así que vale también sin sujeto interno. Con early stopping el calendario
        cubre igualmente `epocas` épocas aunque la parada llegue antes.
    dir_modelos: None (por defecto: no se guarda nada, como siempre) o una carpeta donde se
        guarda cada red entrenada como `<arquitectura>_s<semilla>.keras` (pesos sin adaptar;
        AdaBN se aplica al predecir). Pensado para el envío, que entrena una sola vez: en el
        LOSO cada ronda sobrescribiría las de la anterior. No cambia el entrenamiento.
    La función devuelta lleva `.descripcion`, para el campo `preprocesado` del registro, y
    `.historial`, con las épocas de cada ronda (una fila por red entrenada).
    """
    import keras

    from aumento import aumentar, describir

    if calendario not in (None, "coseno"):
        raise ValueError(f"calendario desconocido: {calendario!r} (None o 'coseno')")
    arquitecturas = list(construir) if isinstance(construir, (list, tuple)) else [construir]
    if not arquitecturas or n_semillas < 1:
        raise ValueError("Hace falta al menos una arquitectura y n_semillas >= 1")
    miembros = [(c, semilla + k) for c in arquitecturas for k in range(n_semillas)]
    historial = []
    pred_sin_adaptar = []

    def fit_predict(X_tr, y_tr, meta_tr, X_val, meta_val=None):
        X_tr = np.asarray(X_tr, dtype=np.float32)
        X_val = np.asarray(X_val, dtype=np.float32)
        y_idx = np.array([_INDICE[str(v)] for v in y_tr])
        if adaptar_bn:
            if meta_val is None or len(meta_val) != len(X_val):
                raise ValueError("adaptar_bn=True necesita meta_val alineado con X_val")
            grupos = _grupos(meta_val)

        internos = (_sujeto_interno(meta_tr, n_sujetos_internos, semilla)
                    if n_sujetos_internos > 0 else set())
        es_int = meta_tr["subject_id"].astype(str).isin(internos).to_numpy()
        prob = np.zeros((len(X_val), len(CLASES)))
        prob_sin = np.zeros((len(X_val), len(CLASES)))
        for construir_m, semilla_m in miembros:
            modelo = _entrenar(construir_m, semilla_m, X_tr, y_idx, es_int, internos)
            if dir_modelos is not None:
                from pathlib import Path
                Path(dir_modelos).mkdir(parents=True, exist_ok=True)
                modelo.save(Path(dir_modelos) / f"{modelo.name}_s{semilla_m}.keras")
            p = modelo.predict(X_val, batch_size=1024, verbose=0)
            if adaptar_bn:
                prob_sin += p
                p = _predecir_adaptando_bn(modelo, X_val, grupos)
            prob += p
        if adaptar_bn:
            pred_sin_adaptar.append(np.asarray(CLASES)[prob_sin.argmax(axis=1)])
        fit_predict.ultima_prob = prob / len(miembros)     # softmax medio (lo usa `pseudoetiquetado`)
        return np.asarray(CLASES)[prob.argmax(axis=1)]

    def _entrenar(construir, semilla, X_tr, y_idx, es_int, internos):
        """Una red: la misma receta de siempre, con la semilla del miembro del ensemble."""
        keras.backend.clear_session()
        keras.utils.set_random_seed(semilla)
        Xa, ya = X_tr[~es_int], y_idx[~es_int]
        Xi, yi = X_tr[es_int], y_idx[es_int]
        if aumento:
            Xa, ya, _ = aumentar(Xa, ya, None, semilla=semilla, **aumento)
            Xa = Xa.astype(np.float32, copy=False)

        modelo = construir(X_tr.shape[1:], len(CLASES))
        if suavizado > 0:
            ya = keras.utils.to_categorical(ya, len(CLASES))
            yi = keras.utils.to_categorical(yi, len(CLASES))
            perdida = keras.losses.CategoricalCrossentropy(label_smoothing=suavizado)
        else:
            perdida = "sparse_categorical_crossentropy"
        if calendario == "coseno":
            pasos = epocas * int(np.ceil(len(Xa) / lote))
            lr = keras.optimizers.schedules.CosineDecay(tasa, decay_steps=pasos, alpha=0.01)
        else:
            lr = tasa
        modelo.compile(optimizer=keras.optimizers.Adam(lr), loss=perdida, metrics=["accuracy"])
        if n_sujetos_internos > 0:
            parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=paciencia,
                                                   restore_best_weights=True)
            h = modelo.fit(Xa, ya, validation_data=(Xi, yi), epochs=epocas, batch_size=lote,
                           shuffle=True, callbacks=[parada], verbose=verbose)
            perdidas = h.history["val_loss"]
            mejor = int(np.argmin(perdidas))
            historial.append({"sujetos_internos": sorted(internos), "epocas": len(perdidas),
                              "mejor_epoca": mejor + 1, "val_loss": float(perdidas[mejor]),
                              "val_acc_interno": float(h.history["val_accuracy"][mejor])})
        else:                                  # sin sujeto interno: épocas fijas, sin parada
            h = modelo.fit(Xa, ya, epochs=epocas, batch_size=lote, shuffle=True,
                           verbose=verbose)
            historial.append({"sujetos_internos": [], "epocas": epocas,
                              "loss_train_final": float(h.history["loss"][-1]),
                              "acc_train_final": float(h.history["accuracy"][-1])})
        if len(miembros) > 1:
            historial[-1] = {"red": getattr(construir, "__name__", "red"), "semilla": semilla,
                             **historial[-1]}

        return modelo

    nombre ="+".join(getattr(c, "__name__", "red") for c in arquitecturas)
    aug = describir(**aumento, semilla=semilla) if aumento else "sin augmentation"
    fit_predict.__name__ = f"red_loso({nombre})"
    if n_sujetos_internos > 0:                 # (texto idéntico al de los experimentos ya registrados)
        fit_predict.descripcion = (
            f"red {nombre}: Adam {tasa}, lote {lote}, máx. {epocas} "
            f"épocas, early stopping (paciencia {paciencia}) con {n_sujetos_internos} sujeto(s) "
            f"interno(s) del train de cada ronda, pesos de la mejor época, semilla {semilla} · {aug}")
    else:
        fit_predict.descripcion = (
            f"red {nombre}: Adam {tasa}, lote {lote}, {epocas} épocas "
            f"fijas, sin sujeto interno ni early stopping (todo el train de la ronda), pesos de "
            f"la última época, semilla {semilla} · {aug}")
    if len(miembros) > 1:
        fit_predict.descripcion += (
            f" · ensemble de {len(miembros)} redes ({len(arquitecturas)} arquitectura(s) × "
            f"{n_semillas} semilla(s): {semilla}…{semilla + n_semillas - 1}, augmentation con la "
            f"semilla de cada red), promedio del softmax")
    if suavizado > 0:
        fit_predict.descripcion += f" · label smoothing {suavizado}"
    if calendario == "coseno":
        fit_predict.descripcion += (f" · tasa con decaimiento coseno de {tasa} a {tasa / 100:g} "
                                    f"a lo largo de las {epocas} épocas")
    descripcion_sin = fit_predict.descripcion
    if adaptar_bn:
        fit_predict.descripcion += (" · AdaBN: BatchNorm recalculada en cada sujeto×aparato de "
                                    "validación/test (sin etiquetas) antes de predecir")
    fit_predict.historial = historial
    fit_predict.usa_meta_val = adaptar_bn
    fit_predict.pred_sin_adaptar = pred_sin_adaptar

    def sin_adaptar():
        """fit_predict que repite, ronda a ronda y en el mismo orden, lo que predijeron las
        mismas redes SIN AdaBN (para registrarlo con `evaluar_loso` sin reentrenar)."""
        if not pred_sin_adaptar:
            raise RuntimeError("Primero hay que pasar la fit_predict con adaptar_bn=True por el LOSO")
        cola = iter(list(pred_sin_adaptar))

        def repetir(X_tr, y_tr, meta_tr, X_val):
            pred = next(cola)
            if len(pred) != len(X_val):
                raise ValueError("Las rondas no coinciden con las del LOSO de la red adaptada")
            return pred

        repetir.__name__ = fit_predict.__name__
        repetir.descripcion = (descripcion_sin + " · predicción SIN AdaBN de las mismas redes "
                               "(referencia pareada de la variante con AdaBN)")
        return repetir

    fit_predict.sin_adaptar = sin_adaptar
    return fit_predict


def cnn_prueba(forma, n_clases):
    """CNN 1D mínima SOLO para probar la tubería. No es una propuesta de arquitectura."""
    import keras
    from keras import layers

    entrada = keras.Input(forma)
    x = entrada
    for filtros in (32, 64):
        x = layers.Conv1D(filtros, 5, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling1D(2)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    salida = layers.Dense(n_clases, activation="softmax")(x)
    return keras.Model(entrada, salida, name="cnn_prueba")


def especialista(base, construir, *, clases=("Drive", "Lob"), **kw_red):
    """Segunda etapa: una red que SOLO decide entre `clases` (por defecto derecha y globo).

    base: dict sample_id -> etiqueta de la primera etapa (las OOF de un experimento del
        registro para el LOSO y su CSV para el test; ver `base_desde_registro`).
    construir, **kw_red: la red especialista, con los mismos argumentos que `red_loso`
        (semillas, AdaBN, augmentation...). Se entrena solo con las ventanas de `clases` del
        train de la ronda, así que su softmax solo aprende esas clases.

    Para cada ventana de validación/test: si la primera etapa dijo una de `clases`, la decide
    el especialista; si no, se queda la etiqueta de la primera etapa. Cada ventana se sigue
    clasificando sola (dos etapas sobre la misma ventana). Como la primera etapa es fija, el
    Δ pareado frente a su experimento mide SOLO al especialista.
    """
    fp_esp = red_loso(construir, **kw_red)
    clases = tuple(clases)
    cambios = []

    def fit_predict(X_tr, y_tr, meta_tr, X_val, meta_val=None):
        if meta_val is None:
            raise ValueError("especialista necesita meta_val (sample_id) para leer la primera etapa")
        y_tr = np.asarray(y_tr).astype(str)
        ids = meta_val["sample_id"].astype(str).to_numpy()
        faltan = [i for i in ids if i not in base]
        if faltan:
            raise KeyError(f"La primera etapa no tiene {len(faltan)} ventanas (p. ej. {faltan[0]})")
        pred = np.array([base[i] for i in ids], dtype=object)
        m_tr, m_val = np.isin(y_tr, clases), np.isin(pred, clases)
        if m_val.any():
            nuevo = fp_esp(X_tr[m_tr], y_tr[m_tr], meta_tr[m_tr].reset_index(drop=True),
                           X_val[m_val], meta_val=meta_val[m_val].reset_index(drop=True))
            nuevo = np.where(np.isin(nuevo, clases), nuevo, pred[m_val])   # por si acaso
            cambios.append({"ventanas_a_especialista": int(m_val.sum()),
                            "cambiadas": int((nuevo != pred[m_val]).sum())})
            pred[m_val] = nuevo
        return pred.astype(str)

    fit_predict.__name__ = f"especialista({'/'.join(clases)}) · {fp_esp.__name__}"
    fit_predict.descripcion = (f"2.ª etapa: especialista {'/'.join(clases)} (solo las ventanas que "
                               f"la 1.ª etapa asigna a esas clases) · {fp_esp.descripcion}")
    fit_predict.usa_meta_val = True
    fit_predict.historial = fp_esp.historial
    fit_predict.cambios = cambios
    return fit_predict


def base_desde_registro(id_exp, meta_train, csv_test=None, meta_test=None):
    """dict sample_id -> etiqueta con las OOF de `id_exp` (train) y, si se da, su CSV de test."""
    import pandas as pd
    from validacion import cargar_oof

    oof = cargar_oof(id_exp)
    if len(oof) != len(meta_train):
        raise ValueError(f"{id_exp}: {len(oof)} OOF para {len(meta_train)} ventanas del train")
    base = dict(zip(meta_train["sample_id"].astype(str), np.asarray(oof).astype(str)))
    if csv_test is not None:
        s = pd.read_csv(csv_test)
        base.update(zip(s["sample_id"].astype(str), s["predicted_label"].astype(str)))
        if meta_test is not None and not set(meta_test["sample_id"].astype(str)) <= set(base):
            raise ValueError("El CSV de la primera etapa no cubre todo el test")
    return base


def sin_ventanas(fp, excluir, motivo):
    """Envuelve una fit_predict para que entrene SIN las ventanas cuyo sample_id esté en
    `excluir` (p. ej. bloques con etiquetas dudosas). Solo se quitan del TRAIN de cada ronda:
    la validación y el test se predicen y se puntúan enteros, con sus etiquetas originales."""
    excluir = set(map(str, excluir))
    quitadas = []

    def fit_predict(X_tr, y_tr, meta_tr, X_val, meta_val=None):
        keep = ~meta_tr["sample_id"].astype(str).isin(excluir).to_numpy()
        quitadas.append(int((~keep).sum()))
        extra = {"meta_val": meta_val} if getattr(fp, "usa_meta_val", False) else {}
        return fp(X_tr[keep], np.asarray(y_tr)[keep], meta_tr[keep].reset_index(drop=True),
                  X_val, **extra)

    fit_predict.__name__ = fp.__name__
    fit_predict.descripcion = f"{fp.descripcion} · train sin {len(excluir)} ventanas ({motivo})"
    fit_predict.usa_meta_val = getattr(fp, "usa_meta_val", False)
    fit_predict.historial = getattr(fp, "historial", [])
    fit_predict.quitadas = quitadas
    return fit_predict


def ids_de_bloques(meta, bloques):
    """sample_id de los bloques (sujeto, aparato, sesión, etiqueta) dados."""
    m = np.zeros(len(meta), dtype=bool)
    for s, a, ses, lab in bloques:
        m |= ((meta["subject_id"] == s) & (meta["device_type"] == a) & (meta["session"] == ses)
              & (meta["label"] == lab)).to_numpy()
    return meta.loc[m, "sample_id"].astype(str).tolist()


def pseudoetiquetado(crear_fp, umbral=0.95, dir_modelos=None):
    """Pseudoetiquetado en dos etapas sobre las ventanas SIN etiqueta de validación/test.

    Permitido por el profesor (respuesta del 10 dic, ver CONSIDERACIONES.md), también en el
    LOSO sobre el sujeto de validación.

    crear_fp: función SIN argumentos que devuelve una fit_predict nueva de `red_loso` (la misma
        configuración las dos veces), p. ej. `lambda: red_loso(arq, n_semillas=5, adaptar_bn=True)`.
    umbral: probabilidad media mínima (softmax del ensemble, ya con AdaBN si lo lleva) para que
        una ventana de validación entre con su predicción como etiqueta provisional.
    dir_modelos: None o una carpeta; las redes de cada etapa se guardan en `etapa1/` y
        `etapa2/` (crear_fp debe aceptar entonces `dir_modelos=`), y las etiquetas
        provisionales en `pseudoetiquetas.csv`. Para el envío; no cambia nada más.

    Etapa 1: entrena con el train de la ronda y predice validación/test, como siempre.
    Etapa 2: entrena OTRAS redes con el train + las ventanas de validación/test con predicción
        segura (etiqueta = la predicha) y vuelve a predecir TODAS las de validación/test.
    No usa ninguna etiqueta real de validación/test ni el orden de las ventanas: cada ventana
    se clasifica sola. Si la meta de validación trae `label` (en el LOSO la trae), se
    sustituye por la etiqueta provisional antes de juntarla al train.

    La función devuelta lleva `.descripcion`, `.historial` (el de la etapa 2), `.info` (por
    ronda: ventanas, ventanas seguras y su reparto por clase) y `.sin_pseudo()`, que repite lo
    que predijo la etapa 1 (la configuración de partida) para registrarlo y comparar con Δ
    pareado exacto, como `sin_adaptar()` en AdaBN.
    """
    from pathlib import Path

    import pandas as pd

    pred_etapa1, info, historial = [], [], []
    plantilla = crear_fp()

    def fit_predict(X_tr, y_tr, meta_tr, X_val, meta_val=None):
        if meta_val is None or len(meta_val) != len(X_val):
            raise ValueError("pseudoetiquetado necesita meta_val alineado con X_val")
        y_tr = np.asarray(y_tr).astype(str)
        extra = {"meta_val": meta_val} if plantilla.usa_meta_val else {}

        dirs = ({"dir_modelos": str(Path(dir_modelos) / "etapa1")} if dir_modelos else {})
        fp1 = crear_fp(**dirs)
        pred1 = fp1(X_tr, y_tr, meta_tr, X_val, **extra)
        pred_etapa1.append(pred1)
        seguras = fp1.ultima_prob.max(axis=1) >= umbral

        meta_ps = meta_val[seguras].reset_index(drop=True).copy()
        if "label" in meta_tr.columns:   # en el LOSO la trae (se pisa); el test no la tiene
            meta_ps["label"] = pred1[seguras]          # nunca la etiqueta real
        X2 = np.concatenate([np.asarray(X_tr), np.asarray(X_val)[seguras]])
        y2 = np.concatenate([y_tr, pred1[seguras]])
        meta2 = pd.concat([meta_tr.reset_index(drop=True), meta_ps[list(meta_tr.columns)]],
                          ignore_index=True)
        info.append({"valida": ",".join(sorted(meta_val["subject_id"].astype(str).unique())),
                     "ventanas": int(len(X_val)), "seguras": int(seguras.sum()),
                     "fraccion": float(seguras.mean()),
                     **{f"n_{c}": int((pred1[seguras] == c).sum()) for c in CLASES}})

        if dir_modelos:   # qué ventanas entraron y con qué etiqueta provisional
            pd.DataFrame({"fila": np.flatnonzero(seguras),
                          "sample_id": meta_val["sample_id"].to_numpy()[seguras]
                          if "sample_id" in meta_val.columns else np.flatnonzero(seguras),
                          "pseudoetiqueta": pred1[seguras],
                          "prob_media": fp1.ultima_prob.max(axis=1)[seguras].round(6)}
                         ).to_csv(Path(dir_modelos) / "pseudoetiquetas.csv", index=False)
        fp2 = crear_fp(**({"dir_modelos": str(Path(dir_modelos) / "etapa2")} if dir_modelos else {}))
        pred2 = fp2(X2, y2, meta2, X_val, **extra)
        historial.extend(fp2.historial)
        return pred2

    fit_predict.__name__ = f"pseudo({plantilla.__name__})"
    fit_predict.descripcion = (plantilla.descripcion + f" · pseudoetiquetado: 2.ª etapa con "
                               f"otras redes entrenadas con el train + las ventanas de "
                               f"validación/test con softmax medio ≥ {umbral} (etiqueta = la "
                               f"predicha en la 1.ª etapa), sin etiquetas reales ni orden")
    fit_predict.usa_meta_val = True                      # el arnés pasa siempre meta_val
    fit_predict.historial, fit_predict.info = historial, info

    def sin_pseudo():
        """fit_predict que repite, ronda a ronda, lo que predijo la etapa 1."""
        if not pred_etapa1:
            raise RuntimeError("Primero hay que pasar la fit_predict por el LOSO")
        cola = iter(list(pred_etapa1))

        def repetir(X_tr, y_tr, meta_tr, X_val, meta_val=None):
            pred = next(cola)
            if len(pred) != len(X_val):
                raise ValueError("Las rondas no coinciden con las del LOSO con pseudoetiquetado")
            return pred

        repetir.__name__ = plantilla.__name__
        repetir.descripcion = (plantilla.descripcion + " · predicción de la 1.ª etapa del "
                               "pseudoetiquetado (referencia pareada)")
        return repetir

    fit_predict.sin_pseudo = sin_pseudo
    return fit_predict
