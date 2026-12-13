"""Figuras 6 y 7 del póster (bloque 5) con el modelo final.

Modelo final (decidido el 13 dic): CNN, 5 semillas + AdaBN + pseudoetiquetado
(`r1_5sem_adabn_pseudo95`, envío v2). Se leen sus predicciones OOF del LOSO.

Uso (con el .venv de MUISE/INSE/CHALLENGE):
    python -B _build_fig6_fig7.py

Salidas, junto a este script, al tamaño del hueco del póster (12,34 x 13,36 cm, 300 ppp):
    fig6_confusion.png   -  matriz de confusión (filas reales, columnas predichas)
    fig7_f1_jugador.png  -  Macro F1 por jugador y aparato
Mismo estilo que las versiones anteriores del póster (colores tomados de ellas).
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "lib"))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from sklearn.metrics import f1_score
from decimal import Decimal, ROUND_HALF_UP

from datos import load_train
from validacion import cargar_oof

ID_FINAL = "r1_5sem_adabn_pseudo95"
CM = 1 / 2.54
W, H = 1458 / 300, 1580 / 300   # píxeles exactos de la imagen actual del póster
DPI = 300

FOREST = "#105238"     # diagonal / aciertos
ERR_HI = "#B5481B"     # confusiones grandes (>= 100)
ERR_MID = "#F8D9C6"    # 50-99
ERR_LO = "#FBECE3"     # 10-49
NEUTRO = "#EFF3F2"     # < 10
TXT = "#17353A"
TXT2 = "#465961"
TXT0 = "#7A8A86"       # ceros

plt.rcParams.update({"font.family": "Arial", "text.color": TXT,
                     "savefig.facecolor": "white"})

CLASES = [("BackhandRH", "Revés 1M"), ("BackhandTwoH", "Revés 2M"), ("Drive", "Derecha"),
          ("Lob", "Globo"), ("Serve", "Saque"), ("Waiting", "Espera")]


def es(x):
    return str(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)).replace(".", ",")


X, y, meta = load_train()
oof = np.asarray(cargar_oof(ID_FINAL)).astype(str)
assert len(oof) == len(y)


# ================================================================ FIGURA 6
def figura6(path):
    claves = [c for c, _ in CLASES]
    C = np.zeros((6, 6), int)
    for i, a in enumerate(claves):
        for j, b in enumerate(claves):
            C[i, j] = int(((y == a) & (oof == b)).sum())
    assert C.sum() == len(y)

    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ax = fig.add_axes([0.23, 0.235, 0.76, 0.625])
    gap = 0.045
    for i in range(6):
        for j in range(6):
            v = C[i, j]
            if i == j:
                fc, tc, fw = FOREST, "white", "bold"
            elif v >= 100:
                fc, tc, fw = ERR_HI, "white", "bold"
            elif v >= 50:
                fc, tc, fw = ERR_MID, TXT, "normal"
            elif v >= 10:
                fc, tc, fw = ERR_LO, TXT, "normal"
            else:
                fc, tc, fw = NEUTRO, TXT0 if v == 0 else TXT, "normal"
            ax.add_patch(Rectangle((j + gap / 2, 5 - i + gap / 2), 1 - gap, 1 - gap,
                                   fc=fc, ec="none"))
            ax.text(j + 0.5, 5.5 - i, str(v), ha="center", va="center", color=tc,
                    fontsize=17 if i == j else 18, fontweight=fw)
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 6)
    ax.set_xticks(np.arange(6) + 0.5)
    ax.set_yticks(np.arange(6) + 0.5)
    ax.set_xticklabels([n for _, n in CLASES], rotation=45, ha="right", rotation_mode="anchor",
                       fontsize=15, color=TXT)
    ax.set_yticklabels([n for _, n in CLASES][::-1], fontsize=15, color=TXT)
    ax.tick_params(length=0, pad=6)
    for sp in ax.spines.values():
        sp.set_visible(False)

    fig.text(0.5, 0.955, "Matriz de confusión", ha="center", va="center", fontsize=24,
             fontweight="bold", color=FOREST)
    fig.text(0.5, 0.898, "Filas reales y columnas predichas", ha="center", va="center",
             fontsize=15, color=TXT2)
    fig.text(0.5, 0.035, "1M y 2M indican una y dos manos", ha="center", va="center",
             fontsize=14, color=TXT2)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)

    err = int(C.sum() - np.trace(C))
    dl = int(C[2, 3] + C[3, 2])
    return C, err, dl


# ================================================================ FIGURA 7
def figura7(path):
    subj = meta["subject_id"].to_numpy()
    dev = meta["device_type"].to_numpy()
    sujetos = sorted(set(subj), key=lambda s: int(s[1:]))
    aparatos = ["Commercial", "Custom"]
    F = np.array([[100 * f1_score(y[(subj == s) & (dev == a)], oof[(subj == s) & (dev == a)],
                                  average="macro", labels=[c for c, _ in CLASES])
                   for a in aparatos] for s in sujetos])
    peor = np.unravel_index(np.argmin(F), F.shape)

    cmap = LinearSegmentedColormap.from_list("verde", ["#D6EBE0", "#8BB8A5", "#347962",
                                                       "#13513A"])
    lo, hi = 86.0, 100.0

    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ax = fig.add_axes([0.145, 0.015, 0.845, 0.83])
    n = len(sujetos)
    gap = 0.07
    for i in range(n):
        for j in range(2):
            v = F[i, j]
            t = min(max((v - lo) / (hi - lo), 0), 1)
            if (i, j) == peor:
                fc, tc, fw = "#AD4B20", "white", "bold"
            else:
                fc, fw = cmap(t), "normal"
                tc = "white" if t > 0.5 else TXT
            ax.add_patch(Rectangle((j + gap / 4, n - 1 - i + gap / 2), 1 - gap / 2, 1 - gap,
                                   fc=fc, ec="none"))
            ax.text(j + 0.5, n - 0.5 - i, es(v), ha="center", va="center", color=tc,
                    fontsize=18, fontweight=fw)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, n)
    ax.axis("off")
    for i, s in enumerate(sujetos):
        ax.text(-0.04, n - 0.5 - i, s, ha="right", va="center", fontsize=18, color=TXT)
    for j, a in enumerate(aparatos):
        ax.text(j + 0.5, n + 0.35, a, ha="center", va="bottom", fontsize=16, color=TXT)
    fig.text(0.5, 0.955, "Macro F1 por jugador (%)", ha="center", va="center", fontsize=24,
             fontweight="bold", color=FOREST)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return sujetos[peor[0]], aparatos[peor[1]], F[peor]


if __name__ == "__main__":
    C, err, dl = figura6(HERE / "fig6_confusion.png")
    s, a, v = figura7(HERE / "fig7_f1_jugador.png")
    print(f"errores {err} · derecha<->globo {dl} ({100 * dl / err:.0f} %)")
    print(f"peor: {s}-{a} {es(v)} %")
