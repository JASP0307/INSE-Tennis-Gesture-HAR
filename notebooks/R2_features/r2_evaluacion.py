"""Análisis de predicciones fuera de muestra (OOF) ya generadas con LOSO.

Una fila representa una ventana de la partición etiquetada. «aparato» identifica
la plataforma de adquisición (p. ej., comercial o prototipo). Se debe conservar
el identificador original de la ventana al exportar las predicciones de R1.
"""

import numpy as np
import pandas as pd


_META = ["ventana", "sujeto", "aparato", "gesto"]


def _indexar(tabla, nombre, con_prediccion=False):
    columnas = _META + (["prediccion"] if con_prediccion else [])
    if not isinstance(tabla, pd.DataFrame) or not tabla.columns.is_unique:
        raise ValueError(f"{nombre}: se requiere un DataFrame con columnas únicas.")
    faltan = [columna for columna in columnas if columna not in tabla]
    if faltan:
        raise ValueError(f"{nombre}: faltan las columnas {faltan}.")
    tabla = tabla.loc[:, columnas]
    if tabla.empty or tabla.isna().any().any():
        raise ValueError(f"{nombre}: se encontró una tabla vacía o valores ausentes.")
    if tabla["ventana"].duplicated().any():
        raise ValueError(f"{nombre}: hay varias filas para el mismo ID de ventana.")
    return tabla.set_index("ventana")


def _alinear(tabla, inventario, nombre):
    faltan = inventario.index.difference(tabla.index, sort=False)
    sobran = tabla.index.difference(inventario.index, sort=False)
    if len(faltan) or len(sobran):
        raise ValueError(f"{nombre}: faltan {len(faltan)} ventanas y sobran {len(sobran)}.")
    tabla = tabla.loc[inventario.index]
    for columna in ("sujeto", "aparato", "gesto"):
        if not np.array_equal(tabla[columna].to_numpy(), inventario[columna].to_numpy()):
            raise ValueError(f"{nombre}: {columna} no coincide con el inventario por ventana.")
    return tabla


def _matrices(grupos, reales, predichas, n_grupos, n_clases):
    cuentas = np.zeros((n_grupos, n_clases, n_clases), dtype=np.int64)
    np.add.at(cuentas, (grupos, reales, predichas), 1)
    return cuentas


def _f1_clases(cuentas):
    # Funciona con una matriz o con un lote. Filas = clase real.
    aciertos = cuentas.diagonal(axis1=-2, axis2=-1)
    total = cuentas.sum(axis=-1) + cuentas.sum(axis=-2)
    return np.divide(2 * aciertos, total, out=np.zeros_like(total, dtype=float), where=total > 0)


def _puntuacion(matrices_sujeto, pesos, estadistico):
    # Cada fila de pesos indica cuántas veces se incluye cada persona.
    if estadistico == "media_sujetos":
        f1_sujetos = _f1_clases(matrices_sujeto).mean(axis=-1)
        return (pesos @ f1_sujetos) / pesos.sum(axis=1)
    cuentas = np.tensordot(pesos, matrices_sujeto, axes=([1], [0]))
    return _f1_clases(cuentas).mean(axis=-1)


def _resumen_grupos(nombre, columna, grupos, matrices):
    return pd.DataFrame({
        "experimento": nombre,
        columna: grupos,
        "n_ventanas": matrices.sum(axis=(1, 2)),
        "n_clases_presentes": (matrices.sum(axis=2) > 0).sum(axis=1),
        "f1_macro": _f1_clases(matrices).mean(axis=1),
    })


def analizar_oof(oof_por_experimento, clases, *, baseline="baseline", inventario=None,
                 repeticiones=1000, confianza=0.95, semilla=0, estadistico="global",
                 bootstrap_r1=None):
    """Calcula F1 (escala 0–1) y el IC percentil por remuestreo de personas.

    oof_por_experimento: {nombre: DataFrame[ventana,sujeto,aparato,gesto,prediccion]}.
    clases: etiquetas en orden oficial, con el mismo tipo que gesto y prediccion.
    inventario: DataFrame[ventana,sujeto,aparato,gesto] obtenido al cargar la
    partición etiquetada, antes de predecir. Si se omite, la cobertura solo se
    comprueba contra las ventanas del baseline.

    'global' agrupa todas las ventanas antes de calcular el macro-F1.
    'media_sujetos' calcula el macro-F1 de cada persona y luego los promedia.
    Se usan siempre las clases indicadas. Si una está ausente tanto de la verdad
    como de la predicción en un subgrupo, su F1 se fija en cero (zero_division=0).
    Los recuentos de clases presentes permiten identificar tales subgrupos.

    El bootstrap extrae con reemplazo tantos sujetos como sujetos distintos hay,
    conserva todas sus ventanas y usa los mismos pesos para todas las familias.
    El IC de la diferencia se calcula directamente sobre (familia - baseline).
    Con bootstrap_r1=validacion.ic_bootstrap_sujetos se usan directamente las
    réplicas de R1. Esto requiere estadistico='global' y las clases de R1.
    Por defecto se reproduce su sorteo (P1…P12, 1.000 réplicas, semilla 0).
    Los IC son individuales por experimento, sin ajuste por comparación múltiple.
    La procedencia LOSO y que el clasificador se haya mantenido fijo se acreditan
    con la configuración del arnés de R1.
    """
    if baseline not in oof_por_experimento:
        raise ValueError(f"Faltan las OOF de referencia '{baseline}'.")
    if estadistico not in ("global", "media_sujetos"):
        raise ValueError("estadistico debe ser 'global' o 'media_sujetos'.")
    if bootstrap_r1 is not None and estadistico != "global":
        raise ValueError("El bootstrap de R1 calcula el macro-F1 de las OOF juntas.")
    if not 0 < confianza < 1:
        raise ValueError("confianza debe estar entre 0 y 1.")
    if not isinstance(repeticiones, (int, np.integer)) or repeticiones < 2:
        raise ValueError("Se requieren al menos dos repeticiones de bootstrap.")
    etiquetas = pd.Index(clases)
    if etiquetas.empty or not etiquetas.is_unique or etiquetas.hasnans:
        raise ValueError("Se requiere una lista de clases distintas y sin nulos.")

    con_inventario = inventario is not None
    fuente = inventario if con_inventario else oof_por_experimento[baseline]
    referencia = _indexar(fuente, "inventario" if con_inventario else baseline)
    reales = etiquetas.get_indexer(referencia["gesto"])
    if (reales < 0).any() or np.unique(reales).size != len(etiquetas):
        raise ValueError("Las clases verdaderas de la partición deben coincidir con 'clases'.")
    sujetos = pd.Index(sorted(referencia["sujeto"].unique()))
    numeros = sujetos.astype(str).str.extract(r"^[Pp](\d+)$", expand=False)
    if numeros.notna().all():
        sujetos = sujetos.take(np.argsort(numeros.astype(int)))
    cod_sujeto = sujetos.get_indexer(referencia["sujeto"])
    cod_aparato, aparatos = pd.factorize(referencia["aparato"], sort=True)
    if len(sujetos) < 2:
        raise ValueError("El IC por remuestreo de personas requiere al menos dos sujetos.")

    n_sujetos = len(sujetos)
    if bootstrap_r1 is None:
        sorteos = np.random.default_rng(semilla).integers(
            n_sujetos, size=(repeticiones, n_sujetos)
        )
        pesos = np.stack([np.bincount(fila, minlength=n_sujetos) for fila in sorteos])
    todos_una_vez = np.ones((1, n_sujetos), dtype=int)
    extremos = [(1 - confianza) / 2, (1 + confianza) / 2]
    tabla_experimentos, por_clase, por_sujeto, por_aparato = [], [], [], []
    confusiones = {}
    orden = [baseline] + [nombre for nombre in oof_por_experimento if nombre != baseline]
    for nombre in orden:
        tabla = _alinear(_indexar(oof_por_experimento[nombre], nombre, True), referencia, nombre)
        predichas = etiquetas.get_indexer(tabla["prediccion"])
        if (predichas < 0).any():
            raise ValueError(f"{nombre}: hay clases predichas fuera del orden oficial.")
        ms = _matrices(cod_sujeto, reales, predichas, n_sujetos, len(etiquetas))
        ma = _matrices(cod_aparato, reales, predichas, len(aparatos), len(etiquetas))
        cuentas = ms.sum(axis=0)
        confusiones[nombre] = pd.DataFrame(
            cuentas, index=etiquetas.rename("gesto_real"), columns=etiquetas.rename("prediccion")
        )
        f1 = float(_puntuacion(ms, todos_una_vez, estadistico)[0])
        if bootstrap_r1 is None:
            muestras = _puntuacion(ms, pesos, estadistico)
        else:
            _, _, muestras = bootstrap_r1(
                tabla["gesto"], tabla["prediccion"], tabla["sujeto"],
                n_boot=repeticiones, semilla=semilla, nivel=confianza,
            )
        por_gesto = (_f1_clases(cuentas) if estadistico == "global"
                     else _f1_clases(ms).mean(axis=0))
        if nombre == baseline:
            f1_base, muestras_base, gestos_base = f1, muestras, por_gesto
        inferior, superior = np.quantile(muestras, extremos)
        delta_inf, delta_sup = np.quantile(muestras - muestras_base, extremos)
        tabla_experimentos.append({
            "experimento": nombre, "n_ventanas": len(reales), "n_sujetos": n_sujetos,
            "f1_macro": f1, "ic_inf": inferior, "ic_sup": superior,
            "delta_f1": f1 - f1_base, "delta_ic_inf": delta_inf, "delta_ic_sup": delta_sup,
        })
        por_clase.append(pd.DataFrame({
            "experimento": nombre, "gesto": etiquetas, "n_ventanas": cuentas.sum(axis=1),
            "f1": por_gesto, "delta_f1": por_gesto - gestos_base,
        }))
        por_sujeto.append(_resumen_grupos(nombre, "sujeto", sujetos, ms))
        por_aparato.append(_resumen_grupos(nombre, "aparato", aparatos, ma))

    return {
        "experimentos": pd.DataFrame(tabla_experimentos),
        "por_clase": pd.concat(por_clase, ignore_index=True),
        "por_sujeto": pd.concat(por_sujeto, ignore_index=True),
        "por_aparato": pd.concat(por_aparato, ignore_index=True),
        "confusiones": confusiones,
        "protocolo": {"baseline": baseline, "estadistico": estadistico, "confianza": confianza,
                      "repeticiones": repeticiones, "semilla": semilla,
                      "origen_replicas": "arnés R1" if bootstrap_r1 else "remuestreo local",
                      "cobertura": "inventario" if con_inventario else "solo frente al baseline"},
    }


def figuras_oof(analisis, experimento):
    """Devuelve tres figuras matplotlib, accesibles por 'confusion', 'aparato' y 'sujeto'."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    nombres = {"baseline": "72 funcionales", "energia_relativa": "72 + energía relativa",
               "energia_fases": "72 + energía con fases",
               "espectro_relativo": "72 + espectro relativo", "direccion_firmada": "72 + dirección firmada"}

    cuentas = analisis["confusiones"][experimento]
    porcentajes = cuentas.div(cuentas.sum(axis=1), axis=0).mul(100)
    n = len(cuentas)
    figura, ax = plt.subplots(figsize=(max(7.5, n * 1.3), max(5.5, n)), layout="constrained")
    imagen = ax.imshow(porcentajes.to_numpy(), cmap="Blues", vmin=0, vmax=100)
    figura.colorbar(imagen, ax=ax, shrink=0.75, label="% de ventanas del gesto real")
    for fila in range(n):
        for columna in range(n):
            valor = porcentajes.iloc[fila, columna]
            ax.text(columna, fila, f"{valor:.0f}%\n({cuentas.iloc[fila, columna]})",
                    ha="center", va="center", color="white" if valor >= 55 else "#142238")
    ax.set_xticks(range(n), labels=cuentas.columns, rotation=35, ha="right")
    ax.set_yticks(range(n), labels=cuentas.index)
    ax.set(xlabel="Gesto predicho", ylabel="Gesto real",
           title=f"Matriz de confusión · {nombres.get(experimento, experimento)}")
    figuras = {"confusion": figura}

    base = analisis["protocolo"]["baseline"]
    for campo in ("aparato", "sujeto"):
        datos = analisis[f"por_{campo}"]
        comparacion = datos.pivot(index=campo, columns="experimento", values="f1_macro")
        if campo == "sujeto" and comparacion.index.astype(str).str.fullmatch(r"[Pp]\d+").all():
            comparacion = comparacion.sort_index(key=lambda s: s.str[1:].astype(int))
        grupos = list(comparacion.index)
        y = np.arange(len(grupos))
        figura, ax = plt.subplots(figsize=(8, max(3.0, len(grupos) * 0.45 + 1.5)),
                                  layout="constrained")
        if experimento != base:
            ax.hlines(y, comparacion[base], comparacion[experimento], color="#a6b1be", zorder=1)
            ax.scatter(comparacion[base], y, label=nombres.get(base, base), color="#576777", marker="x", s=38, zorder=3)
        ax.scatter(comparacion[experimento], y, label=nombres.get(experimento, experimento), color="#006c78", s=42, zorder=2)
        ax.set_yticks(y, labels=grupos)
        ax.set_ylim(len(grupos) - 0.5, -0.5)
        ax.set(xlim=(-0.025, 1.025), xlabel="F1 macro", title=f"F1 macro por {campo}")
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(axis="x", color="#d6dde3", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        figuras[campo] = figura
    return figuras
