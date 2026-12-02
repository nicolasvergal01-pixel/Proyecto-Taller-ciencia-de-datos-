"""Tabla de resultados generada con código y exportada a reports/ (.md, .csv, .tex)."""
import pandas as pd

from .config import REPORTES


def tabla_resultados(resumen: dict, elegido: str, base: str = "Baseline mediana") -> pd.DataFrame:
    """Opciones en filas, ordenadas por MAE (la métrica principal), con baseline y comparación contra él."""
    filas = []
    for nombre, r in resumen.items():
        filas.append({
            "Opción": nombre,
            "MAE (t)": f"{r['MAE']:.2f} ± {r['MAE_sd']:.2f}",
            "RMSE (t)": f"{r['RMSE']:.2f} ± {r['RMSE_sd']:.2f}",
            "R²": f"{r['R2']:.3f} ± {r['R2_sd']:.3f}",
            "vs. baseline (MAE)": "referencia" if nombre == base else
                                  f"{r['MAE'] - resumen[base]['MAE']:+.2f} t ({(r['MAE'] / resumen[base]['MAE'] - 1) * 100:+.1f} %)",
            "_mae": r["MAE"],
        })
    t = pd.DataFrame(filas).sort_values("_mae").reset_index(drop=True)
    t["Elegido"] = ["sí" if o.startswith(elegido) or o == elegido else "" for o in t["Opción"]]
    return t.drop(columns="_mae")


def tabla_test(metr_modelo: dict, perfil_modelo: dict, metr_base: dict, perfil_base: dict, nombre: str, n_test: int) -> pd.DataFrame:
    """Resultado en test (usado una sola vez), en unidades reales, junto al baseline."""
    def fila(n, m, p):
        return {"Opción": n, "n": n_test, "MAE (t)": round(m["MAE"], 2), "RMSE (t)": round(m["RMSE"], 2),
                "R²": round(m["R2"], 3), "Subestimación media (t)": round(p["subestimacion_media_t"], 2),
                "Sobreestimación media (t)": round(p["sobreestimacion_media_t"], 2),
                "% filas subestimadas": round(p["pct_filas_subestimadas"], 1)}
    return pd.DataFrame([fila(nombre, metr_modelo, perfil_modelo), fila("Baseline mediana", metr_base, perfil_base)])


def a_markdown(tabla: pd.DataFrame, titulo: str, nota: str, resaltar_primera: bool = False) -> str:
    """Markdown con nota al pie. Con resaltar_primera=True la primera fila (la mejor, tabla ordenada por MAE) va en negrita."""
    t = tabla.astype(str).copy()
    if resaltar_primera and len(t):
        t.iloc[0] = [f"**{v}**" if v.strip() else v for v in t.iloc[0]]
    cab = "| " + " | ".join(t.columns) + " |\n|" + "|".join(["---"] * len(t.columns)) + "|\n"
    cuerpo = "".join("| " + " | ".join(f) + " |\n" for f in t.itertuples(index=False))
    return f"### {titulo}\n\n{cab}{cuerpo}\n*{nota}*\n"


def guardar(tabla: pd.DataFrame, nombre: str, markdown: str = None, carpeta=REPORTES) -> None:
    """Exporta la tabla a .csv, .tex y (si se entrega) .md dentro de reports/."""
    carpeta.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(carpeta / f"{nombre}.csv", index=False, encoding="utf-8")
    tabla.to_latex(carpeta / f"{nombre}.tex", index=False)
    if markdown:
        (carpeta / f"{nombre}.md").write_text(markdown, encoding="utf-8")
