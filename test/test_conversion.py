"""Pruebas de la conversión de cantidad_toneladas. Ejecutar con:  pytest -q   (desde la raíz del repositorio)."""
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
RAIZ = _SCRIPT_DIR.parent if _SCRIPT_DIR.name in ("src", "tests") else _SCRIPT_DIR

if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

URL_BASE_SRC = (
    "https://raw.githubusercontent.com/nicolasvergal01-pixel/"
    "Proyecto-Taller-ciencia-de-datos-/main/src/"
)


def _cargar_modulo_src(nombre_modulo: str) -> ModuleType:
    nombre_completo = f"src.{nombre_modulo}"
    try:
        return importlib.import_module(nombre_completo)
    except ModuleNotFoundError:
        import requests

        url = f"{URL_BASE_SRC}{nombre_modulo}.py"
        print(f"No encuentro {nombre_completo}; descargo {url}")
        r = requests.get(url, timeout=120)
        r.raise_for_status()

        spec = importlib.util.spec_from_loader(nombre_completo, loader=None)
        modulo = importlib.util.module_from_spec(spec)
        exec(r.text, modulo.__dict__)
        sys.modules[nombre_completo] = modulo
        return modulo


_mod = _cargar_modulo_src("conversion_cantidad_toneladas")
CO2 = _mod.CO2
SO2 = _mod.SO2
clasificar_formato = _mod.clasificar_formato
convertir_cantidad_toneladas = _mod.convertir_cantidad_toneladas
convertir_directo = _mod.convertir_directo
recuperar_decimal = _mod.recuperar_decimal


def _frame(textos_co2, textos_so2):
    """Un CO2 y un SO2 por fila de la fuente, identificados por (año, comuna, tipo de vehículo)."""
    filas = []
    for i, (c, s) in enumerate(zip(textos_co2, textos_so2)):
        clave = dict(año=2022, id_comuna="8101", tipo_vehiculo=f"tipo{i}", tipo_vehiculo_ccf8="x", tipo_emision="tubo")
        filas.append({**clave, "contaminantes": CO2, "cantidad_toneladas": c})
        filas.append({**clave, "contaminantes": SO2, "cantidad_toneladas": s})
    return pd.DataFrame(filas)


def test_formatos_se_clasifican_y_los_directos_se_convierten():
    casos = {"0": ("cero", 0.0), "0,247406783": ("coma_decimal", 0.247406783), "9.17328": ("punto_decimal", 9.17328),
             "4.96E-03": ("cientifica", 0.00496), "3929294231": ("entero_sin_decimal", None),
             "3,929,294,231": ("entero_con_miles", None), "": ("vacio", None)}
    for texto, (formato, valor) in casos.items():
        assert clasificar_formato(texto) == formato, texto
        if valor is None:
            assert np.isnan(convertir_directo(texto)), f"{texto!r} no debe convertirse sin referencia"
        else:
            assert abs(convertir_directo(texto) - valor) < 1e-12


def test_el_decimal_perdido_se_recupera_con_la_referencia_de_so2():
    # CO2 verdadero 0.3929294231 t (se perdió la coma: «3929294231»); SO2 de la misma fila: 0.3719 t (razón 1.0566)
    df = _frame(["3929294231"], ["0,3719"])
    valores, aud, _ = convertir_cantidad_toneladas(df, razon=1.0566)
    fila = df.index[df["contaminantes"] == CO2][0]
    assert aud.loc[fila, "metodo"] == "recuperado_por_referencia"
    assert abs(valores[fila] - 0.3929294231) < 1e-9
    # con la escala de otra década como referencia, la recuperación cambia de posición decimal (no usa una escala fija)
    df2 = _frame(["3929294231"], ["3.719"])
    v2, _, _ = convertir_cantidad_toneladas(df2, razon=1.0566)
    assert abs(v2[df2.index[df2["contaminantes"] == CO2][0]] - 3.929294231) < 1e-9


def test_sin_referencia_o_fuera_de_tolerancia_no_se_inventa_un_valor():
    assert np.isnan(recuperar_decimal(3929294231, np.nan))
    assert np.isnan(recuperar_decimal(3929294231, 0.9))            # ninguna posición decimal cae a menos de 2 %
    df = _frame(["3929294231"], ["3929294231"])                    # el SO2 también perdió el decimal: no sirve de referencia
    valores, aud, _ = convertir_cantidad_toneladas(df, razon=1.0566)
    fila = df.index[df["contaminantes"] == CO2][0]
    assert np.isnan(valores[fila]) and aud.loc[fila, "metodo"] == "sin_referencia"


def test_otros_gases_con_decimal_perdido_quedan_sin_valor():
    df = _frame(["0,3929"], ["0,3719"])
    extra = df.iloc[[0]].copy()
    extra["contaminantes"], extra["cantidad_toneladas"] = "NOx", "3929294231"
    df = pd.concat([df, extra], ignore_index=True)
    valores, aud, _ = convertir_cantidad_toneladas(df, razon=1.0566)
    assert np.isnan(valores.iloc[-1]), "un gas sin referencia validada no se convierte con una escala fija"