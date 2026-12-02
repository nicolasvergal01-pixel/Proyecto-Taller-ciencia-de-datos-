"""Figuras de la sección 8 (título que dice el mensaje, una idea por figura, ejes con unidades, fuente y n)."""
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .config import FIGURAS, FUENTE_PIE

PALETA = sns.color_palette("colorblind")
GRIS, DESTACADO = "#9aa0a6", PALETA[0]


def _guardar(fig, nombre, pie):
    pie = "\n".join(textwrap.wrap(pie, 105))
    fig.text(0.01, 0.01, pie, ha="left", va="bottom", fontsize=8, color="#444444")
    fig.tight_layout(rect=[0, 0.09, 1, 1])
    FIGURAS.mkdir(parents=True, exist_ok=True)
    ruta = FIGURAS / nombre
    fig.savefig(ruta, dpi=160)
    plt.close(fig)
    return ruta


def fig_comparacion_modelos(resumen: dict, elegido: str, n_filas: int, n_comunas: int, base="Baseline mediana"):
    """Mensaje: cuánto baja el error el modelo elegido frente al baseline (con la variabilidad entre pliegues)."""
    orden = sorted(resumen, key=lambda k: resumen[k]["MAE"], reverse=True)
    colores = [GRIS if k == base else (DESTACADO if k == elegido else "#cfd8e3") for k in orden]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.barh(orden, [resumen[k]["MAE"] for k in orden], xerr=[resumen[k]["MAE_sd"] for k in orden],
            color=colores, capsize=3)
    ax.axvline(resumen[base]["MAE"], color="black", ls="--", lw=1)
    ax.set_title(f"{elegido}: error medio de {resumen[elegido]['MAE']:.1f} t frente a {resumen[base]['MAE']:.1f} t del baseline")
    ax.set_xlabel("Error absoluto medio, MAE (t de CO₂ por fila; menor es mejor)")
    return _guardar(fig, "08_comparacion_modelos.png",
                    f"{FUENTE_PIE} Validación cruzada por comuna (4 pliegues, {n_comunas} comunas, n = {n_filas} filas); barras = ± 1 desviación.")


def fig_real_vs_predicho(df_pred, r2: float, pct_sub: float, etiqueta: str):
    """Mensaje: el modelo ordena los grupos pero se queda corto en una parte de las filas."""
    fig, ax = plt.subplots(figsize=(6.4, 6))
    grupos = sorted(df_pred["grupo_vehiculo"].unique())
    for i, g in enumerate(grupos):
        s = df_pred[df_pred["grupo_vehiculo"] == g]
        ax.scatter(s["y_real"], s["y_pred"], label=g, color=PALETA[i % len(PALETA)], marker="os^Dvp"[i % 6], alpha=0.85)
    lim = float(max(df_pred["y_real"].max(), df_pred["y_pred"].max())) * 1.05
    ax.plot([0, lim], [0, lim], color="black", lw=1, ls="--")
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="CO₂ registrado (t por fila)", ylabel="CO₂ estimado por el modelo (t por fila)")
    ax.set_title(f"El modelo sigue el orden de los grupos (R² = {r2:.2f}) pero subestima {pct_sub:.0f} % de las filas")
    ax.title.set_fontsize(10)
    ax.legend(title="Grupo vehicular", fontsize=8)
    return _guardar(fig, "08_real_vs_predicho.png", f"{FUENTE_PIE} {etiqueta} Bajo la línea punteada el modelo subestima.")


def fig_error_por_subgrupo(tabla, columna: str, nombre_archivo: str, titulo_sujeto: str, n_total: int):
    """Mensaje: el error no es parejo entre subgrupos; se muestra con su intervalo de confianza (IC 95 %)."""
    t = tabla.sort_values("MAE_t")
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(t) + 1.8))
    y = np.arange(len(t))
    ax.errorbar(t["MAE_t"], y, xerr=[t["MAE_t"] - t["IC95_inf"], t["IC95_sup"] - t["MAE_t"]],
                fmt="o", color=DESTACADO, capsize=3, label="Modelo (IC 95 %)")
    if "MAE_baseline_t" in t:
        ax.scatter(t["MAE_baseline_t"], y, marker="x", color="black", label="Baseline mediana", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{v} (n={n})" for v, n in zip(t[columna], t["n"])])
    ax.set_xlabel("Error absoluto medio, MAE (t de CO₂ por fila; menor es mejor)")
    ax.set_title(f"El error va de {t['MAE_t'].min():.1f} t a {t['MAE_t'].max():.1f} t según {titulo_sujeto}")
    ax.legend(fontsize=8)
    return _guardar(fig, nombre_archivo, f"{FUENTE_PIE} Predicciones fuera de muestra con validación por comuna, n = {n_total} filas; IC 95 % por bootstrap.")
