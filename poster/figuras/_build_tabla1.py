"""Tabla 1 del póster (bloque 5) como figura: del baseline al modelo final.

Uso (con el .venv de MUISE/INSE/CHALLENGE):
    python -B _build_tabla1.py

Salida, junto a este script: tabla1_resultados.png (25,5 cm de ancho, 300 ppp).
Las cifras se leen del registro (results/experimentos/), nunca se escriben a mano.
Modelo final (decidido el 13 dic): CNN, 5 semillas + AdaBN + pseudoetiquetado (envío v2).
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "lib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

from decimal import Decimal, ROUND_HALF_UP

from validacion import cargar_experimentos

CM = 1 / 2.54
W, H = 25.5 * CM, 17.0 * CM
DPI = 300

INK, INK2, GRID, SURF = "#1A1A1A", "#5A5F66", "#C4C8CF", "#F4F5F7"
FOREST, GREEN, FINAL_BG = "#14532D", "#1F7A4D", "#E4F0E9"

plt.rcParams.update({"font.family": "Arial", "font.size": 20, "text.color": INK,
                     "savefig.facecolor": "white"})

# (texto en el póster, id en el registro, rol)  ·  None = cabecera de grupo
FILAS = [
    None, "Features y modelos clásicos",
    ("Baseline: 72 funcionales + Random Forest", "baseline_rf72", ""),
    ("+ features de tenis (muñeca)", "r2_rf88_forma_muneca", "R2"),
    ("+ normalización por sujeto (mismo RF)", "r1_rf72_normsuj_senal", ""),
    ("LogReg + 75 features de forma", "r2_logreg75_forma_normsuj_feat", "R2"),
    ("Ensemble LogReg + HistGB + SVM", "r3_ensemble3_85_normfeat", "R3"),
    None, "Redes sobre la señal cruda",
    ("FCN, 3 bloques", "r4_fcn_853_interno_v1", "R4"),
    ("CNN (envío v1)", "r1_cnn_profunda_sin_int_e15", ""),
    ("CNN + aumentación, 3 semillas", "r4_s2_cnn_profunda_escalado_3sem", "R4"),
    ("CNN, 5 semillas", "r1_cnn_profunda_e15_5sem", ""),
    ("+ AdaBN", "r1_5sem_adabn_colab", ""),
    ("+ pseudoetiquetado (modelo final)", "r1_5sem_adabn_pseudo95", "FINAL"),
]


def es(x):
    """Un decimal, redondeo comercial (93,25 -> 93,3, como en el texto del póster)."""
    d = Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return str(d).replace(".", ",")


def main(path):
    reg = cargar_experimentos().set_index("id")
    # aplanar: cabeceras de grupo (str) y filas (tupla)
    items = []
    it = iter(FILAS)
    for f in it:
        items.append(("grupo", next(it)) if f is None else ("fila", f))

    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    n = len(items) + 1.6                 # + cabecera y eje
    ax.set_ylim(n, 0)
    ax.axis("off")

    # columnas (fracción del ancho)
    X_PASO, X_F1, X_IC = 0.02, 0.615, 0.64
    B0, B1 = 0.795, 0.955                # mini gráfico del IC
    LO, HI = 60, 100

    def bx(v):
        return B0 + (v - LO) / (HI - LO) * (B1 - B0)

    # cabecera
    y = 0.55
    for x, t, ha in [(X_PASO, "Paso", "left"), (X_F1, "Macro F1 (%)", "right"),
                     (X_IC, "IC 95 %", "left")]:
        ax.text(x, y, t, ha=ha, va="center", fontsize=20, fontweight="bold", color=FOREST)
    ax.text((B0 + B1) / 2, y, "Macro F1 e IC", ha="center", va="center", fontsize=20,
            fontweight="bold", color=FOREST)
    ax.add_line(Line2D([0.015, 0.985], [1.05, 1.05], color=FOREST, lw=2.5))

    # guías verticales del mini gráfico
    top_rows, bot_rows = 1.15, len(items) + 1.0
    for v in (70, 80, 90, 100):
        ax.add_line(Line2D([bx(v)] * 2, [top_rows, bot_rows], color=GRID, lw=1.0, zorder=0))
        ax.text(bx(v), bot_rows + 0.12, str(v), ha="center", va="top", fontsize=18, color=INK2)
    base = reg.loc["baseline_rf72", "macro_f1"]
    ax.add_line(Line2D([bx(base)] * 2, [top_rows, bot_rows], color=INK2, lw=1.4,
                       ls=(0, (3, 3)), zorder=0))

    for i, (tipo, f) in enumerate(items):
        y = i + 1.5
        if tipo == "grupo":
            ax.text(X_PASO, y + 0.08, f, ha="left", va="center", fontsize=19,
                    fontweight="bold", color=INK2, style="italic")
            continue
        texto, id_, rol = f
        r = reg.loc[id_]
        final = rol == "FINAL"
        if final:
            ax.add_patch(Rectangle((0.008, y - 0.5), 0.984, 1.0, fc=FINAL_BG, ec="none",
                                   zorder=0))
        peso = "bold" if final else "normal"
        t = ax.text(X_PASO, y, texto, ha="left", va="center", fontsize=20, fontweight=peso)
        if rol and not final:   # etiqueta del rol justo detrás del texto
            ax.annotate(rol, xy=(1, 0.5), xycoords=t, xytext=(12, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=17,
                        color=INK2)
        ax.text(X_F1, y, es(r.macro_f1), ha="right", va="center", fontsize=20,
                fontweight="bold" if final else "normal", color=FOREST if final else INK)
        ax.text(X_IC, y, f"{es(r.ic_inf)}–{es(r.ic_sup)}", ha="left", va="center",
                fontsize=20, color=INK2 if not final else INK, fontweight=peso)
        col = FOREST if final else GREEN
        ax.add_line(Line2D([bx(r.ic_inf), bx(r.ic_sup)], [y, y], color=col,
                           lw=5 if final else 3.5, solid_capstyle="round", zorder=2))
        ax.plot(bx(r.macro_f1), y, "o", ms=13 if final else 10, color=col, mec="white",
                mew=2, zorder=3)
        if not final:
            ax.add_line(Line2D([0.015, 0.985], [y + 0.5] * 2, color=SURF, lw=1.5, zorder=0))

    fig.savefig(path, dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    main(HERE / "tabla1_resultados.png")
    print("ok")
