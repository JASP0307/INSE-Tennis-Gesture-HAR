"""Arnés de validación del challenge (lo mantiene R1; si necesitas un cambio, pídelo).

Dos partes:

1. **Diagnóstico de features** (`varianza_explicada`, `comparar_features`): ¿de dónde viene
   la variación de un conjunto de features, del gesto, del sujeto o del aparato? Se usa
   ANTES de entrenar, para descartar o priorizar ideas.

2. **Arnés LOSO-12** (`evaluar_loso`): la única forma de producir una cifra comparable.
   - 12 rondas con `LeaveOneGroupOut` (groups = sujeto): entrena con 11, valida con 1.
   - Modelo nuevo en cada ronda (`clone`), o tu función `fit_predict` llamada de cero.
   - Predicciones fuera de ronda (OOF) de las 17 280 ventanas.
   - **Macro F1 sobre todas las OOF juntas** (protocolo congelado, ver CONSIDERACIONES.md).
   - IC 95 % por bootstrap de sujetos (se remuestrean los 12 sujetos, no las ventanas).
   - Registro automático: un archivo por experimento en results/experimentos/ y sus OOF en
     results/oof/. En Drive varias personas lanzan experimentos a la vez: nunca un CSV común.

Qué cuenta como fuga:
- PUEDE IR FUERA del arnés lo que se calcula con una sola ventana (funcionales, FFT de una
  ventana…) y lo que usa solo las ventanas SIN ETIQUETA DEL PROPIO SUJETO
  (`normalizar_por_sujeto` de lib/preprocesado.py: permitido en el test, profesor 27 nov).
- VA DENTRO del `Pipeline` o de tu `fit_predict` lo que aprende de VARIOS sujetos o de las
  etiquetas (escalado global, selección de features, PCA, hiperparámetros, early stopping).
- PROHIBIDO usar ventanas vecinas (orden o timestamp): cada ventana se clasifica sola.

Uso típico:
    from datos import load_train
    from challenge_utils import compute_functionals
    from validacion import evaluar_loso, cargar_experimentos
    X, y, meta = load_train()
    F = compute_functionals(X)
    res = evaluar_loso(RandomForestClassifier(random_state=42, n_jobs=-1), F, y, meta,
                       id="rf_72func", autor="R3", datos="train P1-P12",
                       preprocesado="ninguno", features="72 funcionales")
    cargar_experimentos()
    comparar_con(res, "baseline_rf72", y, meta)      # Δ pareado con IC frente a otro experimento

Redes (Keras) u otros modelos sin .fit de sklearn: pasa una función
    def fit_predict(X_tr, y_tr, meta_tr, X_val):   # -> etiquetas (str) de X_val
        ...
    evaluar_loso(fit_predict, X, y, meta, id=..., ...)
"""
import datetime as _dt
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut

FACTORES = {"gesto": "label", "sujeto": "subject_id", "aparato": "device_type"}


def _eta2_por_feature(Fz: np.ndarray, grupos: np.ndarray) -> np.ndarray:
    """Fracción de la varianza de cada columna que explica agrupar por `grupos` (η², 0–1)."""
    df = pd.DataFrame(Fz)
    medias = df.groupby(grupos).transform("mean").to_numpy()
    entre = ((medias - Fz.mean(axis=0)) ** 2).sum(axis=0)
    total = ((Fz - Fz.mean(axis=0)) ** 2).sum(axis=0)
    return np.divide(entre, total, out=np.zeros_like(entre), where=total > 0)


def varianza_explicada(F, y, meta, nombres=None, por_feature=False):
    """¿Qué % de la variación de las features explica el gesto, el sujeto y el aparato?

    F: (N, d) features de las ventanas de train · y: etiquetas · meta: DataFrame de load_train.
    Cada feature se estandariza (media 0, std 1) para que todas pesen igual; así el valor
    global es la media de los η² de cada feature.

    Lectura: queremos features donde **gesto > sujeto**. Si el sujeto domina, el modelo
    tendrá la tentación de aprender "quién" en vez de "qué gesto" y fallará con P13–P20.

    No hay fuga: es un diagnóstico descriptivo sobre el train, no alimenta ningún modelo.

    Devuelve un dict {factor: %} o, con por_feature=True, un DataFrame (una fila por feature,
    ordenado de más "personal" a menos) con la columna `gesto/sujeto`.
    """
    F = np.asarray(F, dtype=np.float64)
    if F.ndim != 2 or len(F) != len(meta):
        raise ValueError(f"F debe ser (N, d) con N = {len(meta)}; llegó {F.shape}")
    std = F.std(axis=0)
    Fz = (F - F.mean(axis=0)) / np.where(std > 0, std, 1)
    grupos = {"gesto": np.asarray(y), "sujeto": meta["subject_id"].to_numpy(),
              "aparato": meta["device_type"].to_numpy()}
    eta = {k: _eta2_por_feature(Fz, g) for k, g in grupos.items()}
    if not por_feature:
        return {k: round(100 * float(v.mean()), 1) for k, v in eta.items()}
    nombres = list(nombres) if nombres is not None else [f"f{i}" for i in range(F.shape[1])]
    out = pd.DataFrame({k: 100 * v for k, v in eta.items()}, index=nombres).round(1)
    out["gesto/sujeto"] = (out["gesto"] / out["sujeto"].clip(lower=0.1)).round(2)
    return out.sort_values("gesto/sujeto")


def comparar_features(conjuntos: dict, y, meta):
    """Tabla resumen para varios conjuntos de features: {nombre: F}. Ordenada por gesto/sujeto."""
    filas = []
    for nombre, F in conjuntos.items():
        r = varianza_explicada(F, y, meta)
        filas.append({"features": nombre, "n_features": np.asarray(F).shape[1], **r,
                      "gesto/sujeto": round(r["gesto"] / max(r["sujeto"], 0.1), 2)})
    return pd.DataFrame(filas).set_index("features").sort_values("gesto/sujeto", ascending=False)


# ════════════════════════════════════════════════════════════════════════════════════
#  Arnés LOSO-12 y registro de experimentos
# ════════════════════════════════════════════════════════════════════════════════════

BASE = Path(__file__).resolve().parents[1]
DIR_EXPERIMENTOS = BASE / "results" / "experimentos"
DIR_OOF = BASE / "results" / "oof"

# Mismo orden que VALID_CLASSES de ref/challenge_utils.py y ref/evaluate_ranking.py
CLASES = ["BackhandRH", "BackhandTwoH", "Drive", "Lob", "Serve", "Waiting"]
PROTOCOLO = "LOSO-12 · Macro F1 sobre OOF juntas · IC95 bootstrap de sujetos"

# Columnas del registro (una fila por archivo). Las métricas van en %.
COLUMNAS = ["fecha", "id", "autor", "datos", "preprocesado", "features", "modelo",
            "hiperparametros", "protocolo", "macro_f1", "ic_inf", "ic_sup", "accuracy",
            "f1_commercial", "f1_custom", "peor_sujeto", "f1_peor_sujeto",
            "f1_media_sujetos", "n_boot", "duracion_s", "observaciones"]


def _num_sujeto(s) -> int:
    return int(str(s).lstrip("Pp"))


def _f1_macro_desde_confusion(C: np.ndarray) -> np.ndarray:
    """Macro F1 a partir de matrices de confusión (..., k, k) (filas = real, cols = predicha).

    Igual que sklearn `f1_score(average="macro", labels=CLASES)`: una clase sin ejemplos
    reales ni predichos cuenta como F1 = 0.
    """
    tp = np.diagonal(C, axis1=-2, axis2=-1).astype(float)
    fp = C.sum(axis=-2) - tp
    fn = C.sum(axis=-1) - tp
    den = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)
    return f1.mean(axis=-1)


def _confusion(y_true, y_pred) -> np.ndarray:
    idx = {c: i for i, c in enumerate(CLASES)}
    C = np.zeros((len(CLASES), len(CLASES)), dtype=np.int64)
    np.add.at(C, ([idx[v] for v in y_true], [idx[v] for v in y_pred]), 1)
    return C


def ic_bootstrap_sujetos(y_true, y_pred, sujetos, n_boot=1000, semilla=0, nivel=0.95):
    """IC del Macro F1 (OOF juntas) remuestreando SUJETOS con reemplazo.

    Las ventanas de un mismo sujeto no son independientes (se solapan un 75 % y comparten
    persona), así que la unidad de remuestreo es el sujeto. Cada réplica: se sortean 12
    sujetos con reemplazo, se juntan sus ventanas (sumando sus matrices de confusión) y se
    recalcula el Macro F1. Devuelve (inf, sup) en fracción 0–1 y el vector de réplicas.
    """
    y_true, y_pred, sujetos = (np.asarray(a).astype(str) for a in (y_true, y_pred, sujetos))
    subs = sorted(set(sujetos), key=_num_sujeto)
    cms = np.stack([_confusion(y_true[sujetos == s], y_pred[sujetos == s]) for s in subs])
    rng = np.random.default_rng(semilla)
    sorteos = rng.integers(0, len(subs), size=(n_boot, len(subs)))
    pesos = np.stack([np.bincount(f, minlength=len(subs)) for f in sorteos])
    replicas = _f1_macro_desde_confusion(np.einsum("bs,sij->bij", pesos, cms))
    a = (1 - nivel) / 2
    return float(np.quantile(replicas, a)), float(np.quantile(replicas, 1 - a)), replicas


def _describir_modelo(modelo):
    """(nombre, hiperparámetros) para el registro."""
    if not hasattr(modelo, "get_params"):
        return getattr(modelo, "__name__", type(modelo).__name__), "función fit_predict"
    if hasattr(modelo, "steps"):
        nombre = " → ".join(type(paso).__name__ for _, paso in modelo.steps)
    else:
        nombre = type(modelo).__name__
    return nombre, re.sub(r"\s+", " ", repr(modelo))   # repr de sklearn: solo lo no por defecto


def _comprobar_id(id_exp: str, sobrescribir: bool):
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", id_exp or ""):
        raise ValueError(f"id {id_exp!r} no válido: usa letras, números, '_' o '-' (sin espacios)")
    previos = list(DIR_EXPERIMENTOS.glob(f"????-??-??_{id_exp}.csv"))
    if previos and not sobrescribir:
        raise FileExistsError(
            f"Ya existe un experimento con id '{id_exp}' ({previos[0].name}). Usa otro id "
            f"(p. ej. '{id_exp}_v2'). Si es tuyo y quieres repetirlo, sobrescribir=True.")
    return previos


def evaluar_loso(modelo, X, y, meta, *, id: str, autor: str, datos: str, preprocesado: str,
                 features: str, observaciones: str = "", n_boot: int = 1000, semilla: int = 0,
                 guardar: bool = True, sobrescribir: bool = False, verbose: bool = True) -> dict:
    """Valida `modelo` con LOSO-12 y (si guardar=True) lo apunta en el registro.

    modelo : estimador de scikit-learn (o Pipeline) → se clona en cada ronda;
             o función fit_predict(X_tr, y_tr, meta_tr, X_val) -> etiquetas de X_val.
    X      : (N, ...) features o señal; la primera dimensión son las 17 280 ventanas.
    y, meta: de `load_train()`.
    id     : nombre corto y único del experimento (p. ej. "rf_72func_mag"). Sin espacios.
    autor  : R1…R4 o tu nombre. datos / preprocesado / features: texto libre, breve.
    guardar: False para pruebas rápidas que no deben ir al registro.

    Devuelve un dict con: resumen (DataFrame 1 fila, lo que se guarda), oof, por_sujeto,
    por_clase, por_aparato, confusion (DataFrame 6×6), replicas_bootstrap.
    """
    y = np.asarray(y).astype(str)
    meta = meta.reset_index(drop=True)
    n = len(y)
    if len(X) != n or len(meta) != n:
        raise ValueError(f"X ({len(X)}), y ({n}) y meta ({len(meta)}) deben tener las mismas filas")
    if guardar:
        _comprobar_id(id, sobrescribir)
    es_sklearn = hasattr(modelo, "fit") and hasattr(modelo, "predict")
    if not es_sklearn and not callable(modelo):
        raise TypeError("modelo debe ser un estimador de sklearn o una función fit_predict")

    sujetos = meta["subject_id"].to_numpy().astype(str)
    aparatos = meta["device_type"].to_numpy().astype(str)
    oof = np.full(n, "", dtype="<U16")
    rondas = list(LeaveOneGroupOut().split(np.zeros(n), y, groups=sujetos))
    rondas.sort(key=lambda r: _num_sujeto(sujetos[r[1][0]]))
    t0 = time.time()
    for k, (tr, va) in enumerate(rondas, 1):
        t = time.time()
        if es_sklearn:
            m = clone(modelo)                    # modelo nuevo: nada viene de rondas anteriores
            m.fit(X[tr], y[tr])
            pred = m.predict(X[va])
        else:
            extra = ({"meta_val": meta.iloc[va].reset_index(drop=True)}
                     if getattr(modelo, "usa_meta_val", False) else {})   # p. ej. AdaBN
            pred = modelo(X[tr], y[tr], meta.iloc[tr].reset_index(drop=True), X[va], **extra)
        pred = np.asarray(pred).astype(str).ravel()
        if len(pred) != len(va):
            raise ValueError(f"Ronda {sujetos[va[0]]}: {len(pred)} predicciones para {len(va)} ventanas")
        malas = set(pred) - set(CLASES)
        if malas:
            raise ValueError(f"Ronda {sujetos[va[0]]}: etiquetas no válidas {malas}")
        oof[va] = pred
        if verbose:
            print(f"  ronda {k:2d}/{len(rondas)} · valida {sujetos[va[0]]:>3s} · "
                  f"F1 {100 * f1_score(y[va], pred, average='macro', labels=CLASES):5.1f} % "
                  f"· {time.time() - t:5.1f} s", flush=True)
    duracion = time.time() - t0
    if (oof == "").any():
        raise RuntimeError("Hay ventanas sin predicción fuera de ronda")

    # ── Métricas ────────────────────────────────────────────────────────────────
    def pct(v):
        return round(100 * float(v), 2)

    def f1m(mask):
        return f1_score(y[mask], oof[mask], average="macro", labels=CLASES)

    macro = f1_score(y, oof, average="macro", labels=CLASES)
    acc = accuracy_score(y, oof)
    inf, sup, replicas = ic_bootstrap_sujetos(y, oof, sujetos, n_boot=n_boot, semilla=semilla)

    por_clase = pd.Series(100 * f1_score(y, oof, average=None, labels=CLASES),
                          index=CLASES, name="F1 %").round(1)
    por_aparato = pd.DataFrame(
        {ap: {"F1 macro %": pct(f1m(aparatos == ap)),
              "accuracy %": pct(accuracy_score(y[aparatos == ap], oof[aparatos == ap]))}
         for ap in ["Commercial", "Custom"]}).T
    filas = []
    for s in sorted(set(sujetos), key=_num_sujeto):
        ms = sujetos == s
        filas.append({"sujeto": s, "F1 %": pct(f1m(ms)),
                      "accuracy %": pct(accuracy_score(y[ms], oof[ms])),
                      "F1 Commercial %": pct(f1m(ms & (aparatos == "Commercial"))),
                      "F1 Custom %": pct(f1m(ms & (aparatos == "Custom")))})
    por_sujeto = pd.DataFrame(filas).set_index("sujeto")
    combos = por_sujeto[["F1 Commercial %", "F1 Custom %"]].stack()
    (peor_s, peor_ap), peor_f1 = combos.idxmin(), float(combos.min())
    peor = f"{peor_s}-{peor_ap.split()[1]}"
    confusion = pd.DataFrame(_confusion(y, oof), index=[f"real {c}" for c in CLASES],
                             columns=[f"pred {c}" for c in CLASES])

    nombre, hp = _describir_modelo(modelo)
    resumen = pd.DataFrame([{
        "fecha": _dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "id": id, "autor": autor,
        "datos": datos, "preprocesado": preprocesado, "features": features,
        "modelo": nombre, "hiperparametros": hp, "protocolo": PROTOCOLO,
        "macro_f1": pct(macro), "ic_inf": pct(inf), "ic_sup": pct(sup), "accuracy": pct(acc),
        "f1_commercial": por_aparato.loc["Commercial", "F1 macro %"],
        "f1_custom": por_aparato.loc["Custom", "F1 macro %"],
        "peor_sujeto": peor, "f1_peor_sujeto": peor_f1,
        "f1_media_sujetos": round(float(por_sujeto["F1 %"].mean()), 2),
        "n_boot": n_boot, "duracion_s": round(duracion, 1), "observaciones": observaciones,
    }], columns=COLUMNAS)

    if verbose:
        print(f"\n{id}: Macro F1 {pct(macro):.1f} % [IC95 {pct(inf):.1f}–{pct(sup):.1f}] · "
              f"accuracy {pct(acc):.1f} % · peor {peor} {peor_f1:.1f} % · {duracion:.0f} s")
    if guardar:
        ruta = _guardar_experimento(resumen, oof, sobrescribir)
        if verbose:
            print(f"Guardado en {ruta.relative_to(BASE).as_posix()} (+ results/oof/{id}.npy)")

    return {"resumen": resumen, "oof": oof, "por_sujeto": por_sujeto, "por_clase": por_clase,
            "por_aparato": por_aparato, "confusion": confusion, "replicas_bootstrap": replicas}


def _guardar_experimento(resumen: pd.DataFrame, oof: np.ndarray, sobrescribir: bool) -> Path:
    id_exp = resumen.loc[0, "id"]
    for previo in _comprobar_id(id_exp, sobrescribir):       # solo hay previos si sobrescribir
        previo.unlink()
    DIR_EXPERIMENTOS.mkdir(parents=True, exist_ok=True)
    DIR_OOF.mkdir(parents=True, exist_ok=True)
    ruta = DIR_EXPERIMENTOS / f"{_dt.date.today():%Y-%m-%d}_{id_exp}.csv"
    resumen.to_csv(ruta, index=False, encoding="utf-8")
    np.save(DIR_OOF / f"{id_exp}.npy", oof, allow_pickle=False)
    return ruta


def cargar_experimentos(directorio: Path = None) -> pd.DataFrame:
    """Junta todos los experimentos del registro en una tabla, de mejor a peor Macro F1."""
    d = Path(directorio) if directorio else DIR_EXPERIMENTOS
    archivos = sorted(d.glob("????-??-??_*.csv"))
    if not archivos:
        return pd.DataFrame(columns=COLUMNAS)
    tabla = pd.concat([pd.read_csv(a, encoding="utf-8") for a in archivos], ignore_index=True)
    return tabla.sort_values("macro_f1", ascending=False).reset_index(drop=True)


def cargar_oof(id_exp: str) -> np.ndarray:
    """Predicciones fuera de ronda de un experimento (mismo orden que load_train())."""
    return np.load(DIR_OOF / f"{id_exp}.npy", allow_pickle=False)


def comparar_con(res, id_ref, y, meta, n_boot=1000, semilla=0):
    """Δ pareado de Macro F1 (pp) entre un resultado de `evaluar_loso` y un experimento del registro.

    Usa las mismas réplicas del bootstrap de sujetos para los dos (misma semilla), así que el
    IC es el de la DIFERENCIA, no el de cada uno por separado. Lectura: si el límite inferior
    está por encima de 0, la mejora es real; si el IC cruza el 0, es un empate.
    Ojo: si la referencia se midió con otra versión de scikit-learn (Colab frente al PC), puede
    moverse unas décimas.
    """
    y = np.asarray(y).astype(str)
    sujetos = meta["subject_id"].to_numpy().astype(str)
    oof_ref = cargar_oof(id_ref)
    _, _, rep_ref = ic_bootstrap_sujetos(y, oof_ref, sujetos, n_boot=n_boot, semilla=semilla)
    _, _, rep = ic_bootstrap_sujetos(y, res["oof"], sujetos, n_boot=n_boot, semilla=semilla)
    d = 100 * (rep - rep_ref)
    f_ref = 100 * f1_score(y, oof_ref, average="macro", labels=CLASES)
    f_new = 100 * f1_score(y, res["oof"], average="macro", labels=CLASES)
    f1_suj_ref = {s: f1_score(y[sujetos == s], oof_ref[sujetos == s], average="macro",
                              labels=CLASES) for s in set(sujetos)}
    gana = sum(100 * f1_suj_ref[s] < res["por_sujeto"].loc[s, "F1 %"] for s in f1_suj_ref)
    inf, sup = np.quantile(d, [0.025, 0.975])
    veredicto = "mejora" if inf > 0 else "empeora" if sup < 0 else "empate"
    # Solo caracteres que también admite la consola de Windows (cp1252)
    print(f"Diferencia frente a {id_ref} ({f_ref:.2f} %): {f_new - f_ref:+.2f} pp "
          f"[IC95 {inf:+.2f}; {sup:+.2f}] -> {veredicto} · mejor en {gana}/{len(f1_suj_ref)} sujetos")
    return {"delta": f_new - f_ref, "ic_inf": float(inf), "ic_sup": float(sup),
            "sujetos_mejor": int(gana), "veredicto": veredicto}


def informe_profesores(oof, y, meta, nombre="oof_train"):
    """Pasa las OOF por el evaluador oficial (ref/evaluate_ranking.py) usando el train como
    'ground truth'. Imprime el mismo informe que verán los profesores y devuelve su dict.
    Sirve para comprobar que el arnés y el evaluador oficial dan la misma cifra."""
    if str(BASE / "ref") not in sys.path:
        sys.path.append(str(BASE / "ref"))
    from evaluate_ranking import evaluate_single_submission, print_detailed_report
    gt = meta[["sample_id", "subject_id", "device_type"]].reset_index(drop=True).copy()
    gt["label"] = np.asarray(y).astype(str)
    with tempfile.TemporaryDirectory() as tmp:
        ruta = Path(tmp) / f"{nombre}.csv"
        pd.DataFrame({"sample_id": gt["sample_id"].to_numpy(),
                      "predicted_label": np.asarray(oof)}).to_csv(ruta, index=False)
        res = evaluate_single_submission(str(ruta), gt, student_id=nombre)
    print_detailed_report(res)
    return res
