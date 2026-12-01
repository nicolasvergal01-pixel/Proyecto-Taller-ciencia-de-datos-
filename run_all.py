"""Un comando: datos procesados -> modelos -> tabla de resultados, figuras, modelo guardado y ejemplo de predicción.

Uso:  python run_all.py
Entrada declarada: data/processed/df_master_pre_modelado.csv (versionado en el repositorio).
Salidas: reports/*.md|csv|tex|json, figs/08_*.png, models/modelo_final.joblib
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.base import clone

from src import config as C
from src.datos import preparar_dataset, separar_xy
from src.evaluacion import desempeno_por_subgrupo, predicciones_fuera_de_muestra
from src.figuras import fig_comparacion_modelos, fig_error_por_subgrupo, fig_real_vs_predicho
from src.modelado import (busqueda_anidada, busqueda_final, cargar_modelo, elegir_modelo, guardar_modelo,
                          metricas, modelos_base, particiones_cv, partir_por_comuna, perfil_error,
                          prediccion_ejemplo, validar_cv)
from src.privacidad import celda_minima, celdas_pequenas
from src.reportes import a_markdown, guardar, tabla_resultados, tabla_test


def main() -> dict:
    t0 = time.time()
    np.random.seed(C.SEMILLA)
    C.REPORTES.mkdir(exist_ok=True)

    # 1. Datos (limpieza que no aprende de los datos: filtro de contaminante, derivadas, validación)
    df = preparar_dataset()
    X, y, g = separar_xy(df)
    idx_tr, idx_te = partir_por_comuna(X, y, g)
    X_tr, X_te, y_tr, y_te, g_tr = X.iloc[idx_tr], X.iloc[idx_te], y.iloc[idx_tr], y.iloc[idx_te], g.iloc[idx_tr]
    parts = particiones_cv(X_tr, y_tr, g_tr)
    print(f"Datos: {len(df)} filas | train {len(X_tr)} ({g_tr.nunique()} comunas) | test {len(X_te)} "
          f"({g.iloc[idx_te].nunique()} comunas: {sorted(g.iloc[idx_te].unique())})")

    # 2. Validación cruzada: mismo Pipeline en todas las opciones, mismas particiones externas
    mb = modelos_base()
    resumen = {}
    resumen["Baseline mediana"], _ = validar_cv(mb["Baseline mediana"], X_tr, y_tr, parts)
    resumen["Ridge (alpha = 1.0, fijo)"], _ = validar_cv(mb["Ridge"], X_tr, y_tr, parts)
    resumen["Ridge (alpha buscado, anidado)"], filas_ridge = busqueda_anidada(mb["Ridge"], C.GRID_RIDGE, X_tr, y_tr, g_tr, parts)
    resumen["Random Forest (parámetros fijos)"], _ = validar_cv(mb["Random Forest"], X_tr, y_tr, parts)
    resumen["Random Forest (búsqueda anidada)"], filas_rf = busqueda_anidada(mb["Random Forest"], C.GRID_RF, X_tr, y_tr, g_tr, parts)
    decision = elegir_modelo(resumen)
    elegido = decision["elegido"]
    print("Elegido:", elegido, "| empate práctico:", decision["empate"], "| supera baseline:", decision["supera_baseline"])

    # 3. Ajuste final solo con entrenamiento y evaluación única en test (modelo elegido y baseline)
    es_ridge = elegido.startswith("Ridge")
    gs = busqueda_final(mb["Ridge" if es_ridge else "Random Forest"], C.GRID_RIDGE if es_ridge else C.GRID_RF, X_tr, y_tr, g_tr)
    modelo_final = gs.best_estimator_
    base_final = clone(mb["Baseline mediana"]).fit(X_tr, y_tr)
    pred_te, pred_base_te = modelo_final.predict(X_te), base_final.predict(X_te)
    m_te, m_base = metricas(y_te, pred_te), metricas(y_te, pred_base_te)
    p_te, p_base = perfil_error(y_te, pred_te), perfil_error(y_te, pred_base_te)

    # 4. Guardar el modelo, volver a cargarlo y predecir (misma predicción que antes de guardar)
    guardar_modelo(modelo_final)
    recargado = cargar_modelo()
    assert np.allclose(recargado.predict(X_te), pred_te), "El modelo recargado no reproduce las predicciones."
    ejemplo_test = X_te.iloc[0].to_dict()
    ejemplo_nuevo = {**{c: float(X_tr[c].median()) for c in C.FEATURES_CONTEO + C.FEATURES_NUM},
                     "comuna_norm": X_tr["comuna_norm"].mode()[0], "grupo_vehiculo": "Livianos pasajeros"}
    pd.DataFrame([
        {"caso": "fila del test", "comuna": ejemplo_test["comuna_norm"], "grupo": ejemplo_test["grupo_vehiculo"],
         "CO2 registrado (t)": float(y_te.iloc[0]), "CO2 estimado (t)": prediccion_ejemplo(recargado, ejemplo_test)},
        {"caso": "ejemplo nuevo (valores medianos del entrenamiento)", "comuna": ejemplo_nuevo["comuna_norm"],
         "grupo": ejemplo_nuevo["grupo_vehiculo"], "CO2 registrado (t)": np.nan,
         "CO2 estimado (t)": prediccion_ejemplo(recargado, ejemplo_nuevo)},
    ]).to_csv(C.REPORTES / "ejemplo_prediccion.csv", index=False)

    # 5. Tabla de resultados (generada con código) y resultado en test
    t_cv = tabla_resultados(resumen, elegido)
    nota = (f"MAE y RMSE: toneladas de CO₂ por fila (comuna-grupo-año), menor es mejor; R²: mayor es mejor y es inestable con pocas filas. "
            f"Media ± desviación muestral (ddof = 1) de {len(parts)} pliegues GroupKFold sobre las {g_tr.nunique()} comunas de entrenamiento "
            f"(n = {len(X_tr)} filas). Ridge y Random Forest con búsqueda de hiperparámetros anidada. "
            f"Empate práctico entre candidatos: {'sí' if decision['empate'] else 'no'}.")
    guardar(t_cv, "tabla_resultados", a_markdown(t_cv, "Resultados en validación cruzada", nota, resaltar_primera=True))
    t_te = tabla_test(m_te, p_te, m_base, p_base, elegido, len(X_te))
    guardar(t_te, "tabla_test", a_markdown(t_te, "Resultado en test (usado una sola vez)",
            f"{len(X_te)} filas de {g.iloc[idx_te].nunique()} comunas no vistas; toneladas de CO₂ por fila. Subestimar es el error más costoso."))

    # 6. Subgrupos con IC 95 % (predicciones fuera de muestra sobre las 10 comunas)
    oof = predicciones_fuera_de_muestra(clone(modelo_final), X, y, g)
    oof_base = predicciones_fuera_de_muestra(clone(mb["Baseline mediana"]), X, y, g)
    por_comuna = desempeno_por_subgrupo(oof, "comuna_norm", oof_base)
    por_grupo = desempeno_por_subgrupo(oof, "grupo_vehiculo", oof_base)
    por_comuna.to_csv(C.REPORTES / "desempeno_por_comuna.csv", index=False)
    por_grupo.to_csv(C.REPORTES / "desempeno_por_grupo.csv", index=False)

    # 7. Riesgo de reidentificación: tamaño de celdas
    celdas_pequenas(df).to_csv(C.REPORTES / "celdas_pequenas.csv", index=False)
    celda_minima(df).to_csv(C.REPORTES / "celda_minima.csv", index=False)

    # 8. Figuras (≥ 3)
    fig_comparacion_modelos(resumen, elegido, len(X_tr), g_tr.nunique())
    fig_real_vs_predicho(pd.DataFrame({"y_real": y_te, "y_pred": pred_te, "grupo_vehiculo": X_te["grupo_vehiculo"]}),
                         m_te["R2"], p_te["pct_filas_subestimadas"],
                         f"Test: {len(X_te)} filas de comunas no vistas.")
    fig_error_por_subgrupo(por_comuna, "comuna_norm", "08_error_por_comuna.png", "la comuna", len(oof))
    fig_error_por_subgrupo(por_grupo, "grupo_vehiculo", "08_error_por_grupo.png", "el grupo vehicular", len(oof))

    # 9. Coherencia con la sección 6 del informe: se declara toda diferencia
    ref = C.REFERENCIA_INFORME
    comp = []
    for k in ("Baseline mediana", "Ridge (alpha buscado, anidado)", "Random Forest (búsqueda anidada)"):
        comp.append({"cifra": f"MAE validación: {k}", "informe": ref[k]["MAE"], "esta ejecución": round(resumen[k]["MAE"], 2)})
    comp.append({"cifra": "MAE test: modelo elegido", "informe": ref["test_modelo_elegido_MAE"], "esta ejecución": round(m_te["MAE"], 2)})
    comp.append({"cifra": "MAE test: baseline", "informe": ref["test_baseline_MAE"], "esta ejecución": round(m_base["MAE"], 2)})
    comp = pd.DataFrame(comp)
    comp["diferencia"] = (comp["esta ejecución"] - comp["informe"]).round(2)
    comp["coincide (±0.05 t)"] = comp["diferencia"].abs() <= 0.05
    comp.to_csv(C.REPORTES / "comparacion_con_informe.csv", index=False)

    # 10. Cifras clave en un solo archivo: de aquí salen el resumen ejecutivo, la ficha y el README
    cifras = {
        "n_filas": len(df), "n_train": len(X_tr), "n_test": len(X_te), "comunas_test": sorted(g.iloc[idx_te].unique()),
        "elegido": elegido, "decision": decision, "validacion": resumen,
        "test": {"modelo": m_te, "baseline": m_base, "perfil_modelo": p_te, "perfil_baseline": p_base},
        "mejores_parametros_final": {k: (None if v is None else (v if isinstance(v, str) else float(v)))
                                     for k, v in gs.best_params_.items()},
        "oof_MAE_global": float((oof["y_real"] - oof["y_pred"]).abs().mean()),
        "tiempo_segundos": round(time.time() - t0, 1),
    }
    (C.REPORTES / "cifras_clave.json").write_text(json.dumps(cifras, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(comp.to_string(index=False))
    print(f"Listo en {cifras['tiempo_segundos']} s. Resultados en reports/, figuras en figs/, modelo en models/.")
    return cifras


if __name__ == "__main__":
    main()
