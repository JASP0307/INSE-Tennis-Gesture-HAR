"""Figuras 1 y 2 del bloque «1 · El problema» del póster (R1).

Uso (desde cualquier carpeta, con el .venv de MUISE/INSE/CHALLENGE):
    python -B _build_fig1_fig2.py

Salidas, junto a este script:
    fig1_sensores_gestos.png  -  silueta con los 4 sensores + una ventana real por gesto
    fig2_loso.png             -  rejilla LOSO 12 x 12 + por qué no dividir al azar

Tamaño: el hueco del póster, 25,5 x 25,3 cm a 300 ppp. Texto >= 20 pt a tamaño real.
Paleta «Classic · Forest» de la plantilla; colores de serie validados con el skill dataviz
(verde #1F7A4D, ámbar #C2770E, azul #3A63C9: CVD ΔE >= 8, contraste >= 3:1).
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
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
from matplotlib.lines import Line2D

from datos import load_train

# ---------------------------------------------------------------- estilo
CM = 1 / 2.54
W, H = 25.5 * CM, 25.3 * CM
DPI = 300

INK = "#1A1A1A"        # texto principal
INK2 = "#5A5F66"       # texto secundario
GRID = "#C4C8CF"       # ejes y rejilla
SURF = "#F4F5F7"       # fondos suaves
FOREST = "#14532D"     # verde de la plantilla (títulos)
GREEN = "#1F7A4D"      # serie 1 / entrenamiento
AMBER = "#C2770E"      # serie 2 / validación
BLUE = "#3A63C9"       # serie 3
GREEN_TINT = "#A9CDB9" # entrenamiento en la rejilla (masa de celdas, menos peso)
BODY = "#DADDE2"       # silueta

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 20,
    "text.color": INK,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.linewidth": 1.2,
    "savefig.facecolor": "white",
})

GESTOS = [  # (clave del dataset, nombre en el póster)
    ("Drive", "Derecha"),
    ("Serve", "Saque"),
    ("BackhandRH", "Revés a 1 mano"),
    ("BackhandTwoH", "Revés a 2 manos"),
    ("Lob", "Globo"),
    ("Waiting", "Espera"),
]
SUJETO, APARATO = "P1", "Commercial"   # ventanas de ejemplo de la Fig. 1


# ---------------------------------------------------------------- datos
X, y, meta = load_train()
subj = meta["subject_id"].to_numpy()
dev = meta["device_type"].to_numpy()

# Cifras que muestra la Fig. 2: comprobarlas contra los datos
sujetos = sorted(set(subj), key=lambda s: int(s[1:]))
assert len(sujetos) == 12, sujetos
assert (meta.groupby("subject_id").size() == 1440).all()
assert (meta.groupby(["subject_id", "device_type", "session", "label"]).size() == 60).all()
assert meta["device_type"].nunique() == 2 and meta["session"].nunique() == 2
assert X.shape[1:] == (200, 12)


def ventana_representativa(clave):
    """Ventana de SUJETO/APARATO cuyo resumen de |a| en la muñeca dcha. está más cerca
    de la mediana del gesto (media, desviación y p95 de |a|, estandarizados).
    Así no se elige a mano ni se muestra un caso raro como típico."""
    sel = np.where((y == clave) & (subj == SUJETO) & (dev == APARATO))[0]
    a = np.linalg.norm(X[sel][:, :, 9:12], axis=2)
    f = np.c_[a.mean(1), a.std(1), np.percentile(a, 95, axis=1)]
    z = (f - f.mean(0)) / (f.std(0) + 1e-9)
    d = np.linalg.norm(z - np.median(z, 0), axis=1)
    return X[sel[np.argmin(d)], :, 9:12]


# ================================================================ FIGURA 1
def figura1(path):
    fig = plt.figure(figsize=(W, H), dpi=DPI)

    # ---- izquierda: silueta con sensores (coordenadas propias 0..10 x 0..14)
    ax = fig.add_axes([0.0, 0.0, 0.40, 1.0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 15.6)
    ax.set_aspect("equal")
    ax.axis("off")

    lw_limb = 34
    kw = dict(color=BODY, lw=lw_limb, solid_capstyle="round", zorder=1)
    # piernas
    ax.plot([4.3, 3.95, 3.8], [6.2, 4.4, 2.5], **kw)
    ax.plot([5.7, 6.05, 6.2], [6.2, 4.4, 2.5], **kw)
    # tronco
    ax.add_patch(FancyBboxPatch((3.55, 6.0), 2.9, 4.3, boxstyle="round,pad=0,rounding_size=0.9",
                                fc=BODY, ec="none", zorder=1))
    # brazos: el derecho del jugador (a la izquierda del lector) con raqueta
    ax.plot([3.75, 2.8, 1.75], [9.8, 8.4, 7.0], **kw)
    ax.plot([6.25, 7.2, 8.2], [9.8, 8.4, 7.0], **kw)
    # cuello y cabeza
    ax.plot([5, 5], [10.2, 10.8], **kw)
    ax.add_patch(Circle((5, 11.7), 0.95, fc=BODY, ec="none", zorder=1))
    # raqueta en la mano derecha
    ax.plot([1.6, 1.15], [6.75, 5.65], color=INK2, lw=6, solid_capstyle="round", zorder=2)
    ax.add_patch(matplotlib.patches.Ellipse((0.85, 4.55), 1.25, 2.0, angle=20,
                                            fc="none", ec=INK2, lw=4, zorder=2))

    sensores = [  # (x, y, nombre, x_texto, y_texto, alineación)
        (5.0, 9.1, "Pecho", 6.6, 12.7, "left"),
        (5.0, 6.9, "Cintura", 6.9, 4.7, "left"),
        (1.85, 7.15, "Muñeca\ndcha.", 0.2, 10.0, "left"),
        (8.1, 7.15, "Muñeca\nizda.", 9.9, 10.0, "right"),
    ]
    for x0, y0, nombre, xt, yt, ha in sensores:
        ax.add_patch(Rectangle((x0 - 0.33, y0 - 0.25), 0.66, 0.5, fc=GREEN, ec="white",
                               lw=2.5, zorder=4))
        ax.annotate(nombre, xy=(x0, y0), xytext=(xt, yt), ha=ha, va="bottom",
                    fontsize=22, fontweight="bold", color=INK, zorder=5, linespacing=1.05,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=1.6,
                                    shrinkA=4, shrinkB=10))

    ax.text(5.0, 14.75, "4 acelerómetros\n3 ejes · 50 Hz", ha="center", va="center",
            fontsize=22, color=FOREST, fontweight="bold", linespacing=1.2)
    ax.text(5.0, 0.15, "12 canales\nventana de 4 s = 200 muestras", ha="center",
            va="bottom", fontsize=20, color=INK2, linespacing=1.3)

    # ---- derecha: una ventana real por gesto, muñeca dcha.
    señales = {k: ventana_representativa(k) for k, _ in GESTOS}
    lim = np.ceil(max(np.abs(s).max() for s in señales.values()) * 2) / 2
    t = np.arange(200) / 50

    x0, x1 = 0.455, 0.985
    top, bot = 0.875, 0.095
    ncol, nrow = 2, 3
    gx, gy = 0.03, 0.065
    pw = (x1 - x0 - gx * (ncol - 1)) / ncol
    ph = (top - bot - gy * (nrow - 1)) / nrow

    fig.text((x0 + x1) / 2, 0.975, f"Muñeca dcha. · ventana real de {SUJETO}",
             ha="center", va="center", fontsize=22, color=FOREST, fontweight="bold")
    colores = [GREEN, AMBER, BLUE]
    for i, eje in enumerate("xyz"):  # leyenda única
        fig.lines.append(Line2D([0.565 + i * 0.13, 0.605 + i * 0.13], [0.935] * 2,
                                transform=fig.transFigure, color=colores[i], lw=3.5))
        fig.text(0.612 + i * 0.13, 0.935, eje, va="center", fontsize=20, color=INK)

    for n, (clave, nombre) in enumerate(GESTOS):
        r, c = divmod(n, ncol)
        a = fig.add_axes([x0 + c * (pw + gx), top - (r + 1) * ph - r * gy, pw, ph])
        s = señales[clave]
        for i in range(3):
            a.plot(t, s[:, i], color=colores[i], lw=2.0)
        a.set_xlim(0, 4)
        a.set_ylim(-lim, lim)
        a.set_title(nombre, fontsize=21, fontweight="bold", loc="left", pad=6, color=INK)
        a.set_xticks([0, 2, 4])
        a.set_yticks([-np.floor(lim), 0, np.floor(lim)])
        a.tick_params(labelsize=18, length=0, pad=4)
        a.grid(axis="y", color=GRID, lw=0.8)
        for sp in ("top", "right", "left", "bottom"):
            a.spines[sp].set_visible(False)
        if c:
            a.set_yticklabels([])
        if r < nrow - 1:
            a.set_xticklabels([])
    fig.text(x0 - 0.05, (top + bot) / 2, "aceleración (g)", rotation=90, ha="center",
             va="center", fontsize=20, color=INK2)
    fig.text((x0 + x1) / 2, 0.03, "tiempo (s)", ha="center", va="center", fontsize=20,
             color=INK2)

    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ================================================================ FIGURA 2
def figura2(path):
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    n = len(sujetos)

    # ---- arriba: rejilla LOSO
    gx0, gx1, gy0, gy1 = 0.115, 0.70, 0.475, 0.865
    ax = fig.add_axes([gx0, gy0, gx1 - gx0, gy1 - gy0])
    gap = 0.07
    for r in range(n):
        for c in range(n):
            val = r == c
            ax.add_patch(Rectangle((c + gap / 2, n - 1 - r + gap / 2), 1 - gap, 1 - gap,
                                   fc=AMBER if val else GREEN_TINT, ec="none"))
    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    ax.axis("off")
    for c, s in enumerate(sujetos):
        ax.text(c + 0.5, n + 0.25, s, ha="center", va="bottom", fontsize=18, color=INK2)
    for r in range(n):
        ax.text(-0.25, n - 0.5 - r, f"R{r + 1}", ha="right", va="center", fontsize=18,
                color=INK2)
    ax.text(n / 2, n + 1.05, "Persona", ha="center", va="bottom", fontsize=20, color=INK2)
    ax.text(-1.55, n / 2, "Ronda", ha="center", va="center", rotation=90, fontsize=20,
            color=INK2)

    # leyenda arriba
    ly = 0.955
    fig.patches.append(Rectangle((0.115, ly - 0.012), 0.03, 0.024, fc=GREEN_TINT, ec="none",
                                 transform=fig.transFigure))
    fig.text(0.152, ly, "Entrenamiento: 11 personas", va="center", fontsize=20)
    fig.patches.append(Rectangle((0.52, ly - 0.012), 0.03, 0.024, fc=AMBER, ec="none",
                                 transform=fig.transFigure))
    fig.text(0.557, ly, "Validación: 1 persona", va="center", fontsize=20)

    # derecha: de 12 rondas a una nota con IC
    bx = 0.725
    fig.lines.append(Line2D([bx, bx + 0.015, bx + 0.015, bx], [gy1, gy1, gy0, gy0],
                            transform=fig.transFigure, color=INK2, lw=1.8))
    fig.lines.append(Line2D([bx + 0.015, bx + 0.04], [(gy0 + gy1) / 2] * 2,
                            transform=fig.transFigure, color=INK2, lw=1.8))
    tx = bx + 0.05
    fig.text(tx, 0.80, "Cada persona,\npredicha sin\nhaberla visto", va="center",
             fontsize=20, color=INK, linespacing=1.25)
    fig.text(tx, 0.665, "Macro F1\nde las 12\njuntas", va="center", fontsize=24,
             fontweight="bold", color=FOREST, linespacing=1.15)
    fig.text(tx, 0.535, "+ IC 95 %\n(bootstrap\nde personas)", va="center", fontsize=20,
             color=INK, linespacing=1.25)
    fig.text(0.115, 0.435,
             "Cada persona: 1440 ventanas = 2 aparatos × 2 sesiones × 6 gestos × 60",
             va="center", fontsize=18, color=INK2)

    # ---- abajo: por qué no al azar
    fig.lines.append(Line2D([0.03, 0.97], [0.405] * 2, transform=fig.transFigure,
                            color=GRID, lw=1.2))
    fig.text(0.5, 0.372, "Las ventanas se solapan un 75 %: 4 s que avanzan de 1 en 1 s",
             ha="center", va="center", fontsize=21, fontweight="bold", color=FOREST)

    def panel(xa, titulo, colores, veredicto, col_ver):
        a = fig.add_axes([xa, 0.125, 0.40, 0.18])
        k = len(colores)
        for i, colr in enumerate(colores):
            a.add_patch(FancyBboxPatch((i + 0.04, k - 1 - i + 0.14), 4 - 0.08, 0.72,
                                       boxstyle="round,pad=0,rounding_size=0.12",
                                       fc=colr, ec="none"))
        a.set_xlim(0, k + 3)
        a.set_ylim(0, k + 0.3)
        a.set_xticks(range(0, k + 4, 2))
        a.tick_params(labelsize=18, length=0, pad=4, left=False, labelleft=False)
        for sp in ("top", "right", "left"):
            a.spines[sp].set_visible(False)
        a.set_xlabel("tiempo en la sesión (s)", fontsize=18, labelpad=2)
        a.set_title(titulo, fontsize=20, fontweight="bold", color=INK, loc="left", pad=8)
        fig.text(xa, 0.008, veredicto, fontsize=20, fontweight="bold", color=col_ver,
                 va="bottom")
        return a

    # al azar: la ventana central a validación y sus vecinas a entrenamiento
    a1 = panel(0.06, "División al azar", [GREEN_TINT, GREEN_TINT, AMBER, GREEN_TINT, AMBER],
               "Fuga → nota inflada", AMBER)
    # 3 s compartidos entre la ventana de validación (fila 3) y su vecina anterior (fila 2)
    a1.add_patch(Rectangle((2, 2.06), 3, 1.88, fc="none", ec=INK, lw=2.2, ls=(0, (4, 3))))
    a1.text(8.0, 4.45, "3 s de 4\nen común", ha="right", va="center", fontsize=18,
            color=INK, linespacing=1.1)
    panel(0.56, "LOSO: la persona entera fuera", [AMBER] * 5,
          "Sin fuga → persona nueva", GREEN)

    fig.savefig(path, dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    figura1(HERE / "fig1_sensores_gestos.png")
    figura2(HERE / "fig2_loso.png")
    print("ok")
