"""Conversión de la columna `cantidad_toneladas` del RUEA (RETC) a toneladas numéricas.

El archivo trae el valor como texto con formatos mezclados:

* inequívocos: ceros, decimal con coma (``0,247406783``), decimal con punto (``9.17328``) y notación
  científica (``4.96E-03``): se convierten directamente;
* enteros que perdieron el separador decimal (``3929294231`` en 2022; ``3,929,294,231`` en 2023): el texto
  sola no dice dónde iba la coma, así que la escala se recupera con una referencia dentro de la misma fila de
  la fuente.

Referencia: el dióxido de azufre (SO2). Donde CO2 y SO2 están bien formados, CO2/SO2 es casi constante (~1,0566)
para todos los tipos de vehículo, porque ambos son proporcionales al combustible quemado. Para un CO2 con el
decimal perdido se prueban todas las posiciones posibles del decimal y se elige la que deja el valor más cerca de
``razón × SO2``; se acepta si la diferencia es de hasta 2 %. Si no hay referencia, el registro queda sin valor
(NaN) y se marca; nunca se inventa una escala.

Solo CO2 y SO2 se pueden recuperar así: para los demás gases la razón con SO2 depende de la tecnología del
vehículo, así que sus enteros sin decimal quedan como NaN.
"""
import re

import numpy as np
import pandas as pd

CO2 = "Dióxido de carbono (CO2)"
SO2 = "Dióxido de azufre (SO2)"
RAZON_INFORME = 1.0566          # CO2/SO2 que declara el informe (la función calcula la suya desde los datos)
TOLERANCIA = 0.02               # diferencia máxima aceptada contra razón × SO2
MAX_POSICIONES = 25             # posiciones decimales probadas al recuperar un entero
CLAVES_PAR = ["año", "id_comuna", "tipo_vehiculo", "tipo_vehiculo_ccf8", "tipo_emision"]

_PAT_CERO = re.compile(r"0+(?:[.,]0+)?")
_PAT_CIENT = re.compile(r"[+-]?\d+(?:[.,]\d+)?[eE][+-]?\d+")
_PAT_MILES = re.compile(r"\d{1,3}(?:,\d{3})+")
_PAT_COMA = re.compile(r"\d+,\d+")
_PAT_PUNTO = re.compile(r"\d+\.\d+")
_PAT_ENTERO = re.compile(r"\d+")
_PAT_UN_GRUPO = re.compile(r"\d{1,3},\d{3}")

FORMATOS_DIRECTOS = ("cero", "cientifica", "coma_decimal", "punto_decimal")
FORMATOS_SIN_DECIMAL = ("entero_sin_decimal", "entero_con_miles")


def _limpiar(valor):
    """Texto sin espacios, o None si el valor está vacío."""
    if valor is None or (not isinstance(valor, str) and pd.isna(valor)):
        return None
    t = str(valor).strip().replace(" ", "")
    return t or None


def clasificar_formato(valor) -> str:
    """Clasifica el texto: cero, cientifica, coma_decimal, punto_decimal, entero_sin_decimal, entero_con_miles,
    vacio o desconocido."""
    t = _limpiar(valor)
    if t is None:
        return "vacio"
    if _PAT_CERO.fullmatch(t):
        return "cero"
    if _PAT_CIENT.fullmatch(t):
        return "cientifica"
    if _PAT_MILES.fullmatch(t):
        return "entero_con_miles"       # incluye "1,234", que también podría ser 1.234 (ver `es_ambiguo`)
    if _PAT_COMA.fullmatch(t):
        return "coma_decimal"
    if _PAT_PUNTO.fullmatch(t):
        return "punto_decimal"
    if _PAT_ENTERO.fullmatch(t):
        return "entero_sin_decimal"
    return "desconocido"


def es_ambiguo(valor) -> bool:
    """True si el texto tiene un solo grupo de tres dígitos tras la coma (``1,234``): puede ser decimal o miles."""
    t = _limpiar(valor)
    return bool(t and _PAT_UN_GRUPO.fullmatch(t))


def convertir_directo(valor) -> float:
    """Convierte los formatos inequívocos; devuelve NaN para los enteros sin decimal y para lo desconocido."""
    t = _limpiar(valor)
    formato = clasificar_formato(valor)
    if formato == "cero":
        return 0.0
    if formato in ("cientifica", "coma_decimal"):
        return float(t.replace(",", "."))
    if formato == "punto_decimal":
        return float(t)
    return np.nan


def a_entero(valor) -> int:
    """Dígitos del texto como entero (se quitan las comas de miles)."""
    return int(_limpiar(valor).replace(",", ""))


def recuperar_decimal(entero: int, referencia: float, tolerancia: float = TOLERANCIA,
                      max_posiciones: int = MAX_POSICIONES) -> float:
    """Elige la posición del decimal que deja ``entero × 10^-k`` más cerca de ``referencia``.

    Devuelve NaN si no hay referencia válida o si la mejor posición se aleja más de ``tolerancia`` (relativa).
    Posiciones vecinas difieren ×10, así que con una tolerancia de 2 % solo una puede ser válida.
    """
    if referencia is None or not np.isfinite(referencia) or referencia <= 0 or entero <= 0:
        return np.nan
    mejor, mejor_err = np.nan, np.inf
    for k in range(max_posiciones + 1):
        cand = entero * 10.0 ** (-k)
        err = abs(cand - referencia) / referencia
        if err < mejor_err:
            mejor, mejor_err = cand, err
    return mejor if mejor_err <= tolerancia else np.nan


def _claves_presentes(df: pd.DataFrame, claves) -> list:
    presentes = [c for c in claves if c in df.columns]
    if not presentes:
        raise ValueError(f"El DataFrame no tiene ninguna de las columnas de emparejamiento: {list(claves)}")
    return presentes


def _tabla_directa(df, col_texto, col_cont, gas, claves) -> pd.DataFrame:
    """Filas de un gas con valor directo y positivo, con clave única (las claves repetidas se descartan)."""
    sub = df[df[col_cont] == gas]
    valor = sub[col_texto].map(convertir_directo)
    t = sub[claves].astype(str).assign(valor=valor.values)
    t = t[t["valor"] > 0]
    return t.drop_duplicates(claves, keep=False)


def razon_entre_gases(df, col_texto="cantidad_toneladas", col_cont="contaminantes", gas_a=CO2, gas_b=SO2,
                      claves=CLAVES_PAR) -> dict:
    """Razón gas_a/gas_b en las filas donde ambos están bien formados (idealmente, todo el país).

    Devuelve la mediana, los percentiles 10 y 90, su cociente (qué tan constante es) y el número de pares.
    """
    claves = _claves_presentes(df, claves)
    a = _tabla_directa(df, col_texto, col_cont, gas_a, claves).rename(columns={"valor": "a"})
    b = _tabla_directa(df, col_texto, col_cont, gas_b, claves).rename(columns={"valor": "b"})
    par = a.merge(b, on=claves, how="inner")
    if par.empty:
        raise ValueError("No hay pares con ambos gases bien formados para calcular la razón.")
    r = par["a"] / par["b"]
    p10, p90 = float(r.quantile(0.10)), float(r.quantile(0.90))
    return {"razon": float(r.median()), "p10": p10, "p90": p90, "p90_sobre_p10": p90 / p10, "n_pares": int(len(r))}


def convertir_cantidad_toneladas(df, col_texto="cantidad_toneladas", col_cont="contaminantes", claves=CLAVES_PAR,
                                 pares=((CO2, SO2), (SO2, CO2)), razon=None, df_razon=None,
                                 tolerancia=TOLERANCIA):
    """Convierte la columna de texto a toneladas y audita cada registro.

    Parámetros
    ----------
    df : DataFrame con el texto, el contaminante y las columnas de ``claves`` (que identifican la misma fila de
        la fuente para CO2 y SO2).
    pares : tuplas (gas a recuperar, gas de referencia). Por defecto CO2 con SO2 y SO2 con CO2.
    razon : razón CO2/SO2. Si es None se calcula con ``df_razon`` (o con ``df``).
    df_razon : datos para estimar la razón; conviene pasar todo el país (hay más pares bien formados).

    Devuelve
    --------
    valores : Series de toneladas (NaN si no se pudo convertir), con el índice de ``df``.
    auditoria : DataFrame con formato, metodo, valor_referencia, ambiguo y valor final.
        metodo: directo | recuperado_por_referencia | sin_referencia | fuera_de_tolerancia | no_convertido
    info : dict con la razón usada y los conteos por método de cada gas recuperable.
    """
    claves = _claves_presentes(df, claves)
    texto = df[col_texto]
    formato = texto.map(clasificar_formato)
    valores = texto.map(convertir_directo).astype(float)
    metodo = pd.Series("sin_referencia", index=df.index, dtype=object)
    metodo[formato.isin(FORMATOS_DIRECTOS)] = "directo"
    metodo[formato.isin(["vacio", "desconocido"])] = "no_convertido"
    ref_usada = pd.Series(np.nan, index=df.index, dtype=float)

    info_razon = razon_entre_gases(df_razon if df_razon is not None else df, col_texto, col_cont, CO2, SO2, claves) \
        if razon is None else {"razon": float(razon), "fuente": "entregada"}
    r_co2_so2 = info_razon["razon"]

    for gas_obj, gas_ref in pares:
        factor = r_co2_so2 if (gas_obj, gas_ref) == (CO2, SO2) else 1.0 / r_co2_so2
        pend = df.index[(df[col_cont] == gas_obj) & formato.isin(FORMATOS_SIN_DECIMAL)]
        if len(pend) == 0:
            continue
        refs = _tabla_directa(df, col_texto, col_cont, gas_ref, claves).rename(columns={"valor": "valor_ref"})
        base = (df.loc[pend, claves].astype(str).rename_axis("idx_orig").reset_index()
                    .merge(refs, on=claves, how="left").set_index("idx_orig"))
        for idx in pend:
            v_ref = base.at[idx, "valor_ref"] if idx in base.index else np.nan
            if not np.isfinite(v_ref):
                metodo[idx] = "sin_referencia"
                continue
            ref_usada[idx] = v_ref
            rec = recuperar_decimal(a_entero(texto[idx]), factor * v_ref, tolerancia)
            if np.isfinite(rec):
                valores[idx], metodo[idx] = rec, "recuperado_por_referencia"
            else:
                metodo[idx] = "fuera_de_tolerancia"

    # Cualquier otro gas con el decimal perdido no se recupera: ya quedó NaN y con método «sin_referencia».

    auditoria = pd.DataFrame({
        "formato": formato, "metodo": metodo, "ambiguo": texto.map(es_ambiguo) & (formato != "cero"),
        "valor_referencia": ref_usada, "toneladas": valores,
    })
    info = dict(info_razon)
    for gas in {p[0] for p in pares}:
        info[gas] = auditoria.loc[df[col_cont] == gas, "metodo"].value_counts().to_dict()
    return valores, auditoria, info
