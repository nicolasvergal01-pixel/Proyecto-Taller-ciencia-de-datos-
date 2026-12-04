"""Genera `data/processed/df_master_pre_modelado.csv`: una fila por año-comuna-grupo vehicular para CO2.

Une las emisiones del RUEA (RETC) con los permisos de circulación (INE) de las 10 comunas del Gran Concepción.

Uso (desde la raíz del repositorio):
    python -m src.generar_df_master

Entradas (en `data/raw/`; si faltan, se descargan del repositorio de GitHub):
    dataset.zip        con ruea-tr-2022-ckan.csv, ruea-tr-2023-ckan.csv y ruea-tr-2024-ckan_mejora.csv
    csc biobio.zip     con permisos_desagregados_biobio.csv
Salidas (en `data/processed/`):
    df_master_pre_modelado.csv           dataset de modelado (CO2)
    co2_registros_gran_concepcion.csv    detalle por registro: texto original, formato, método y valor final
    ruea_sin_comuna_revision.csv, ruea_sin_equivalencia_revision.csv, permisos_sin_equivalencia_revision.csv
"""
import importlib.util
import io
import re
import sys
import unicodedata
import zipfile
from pathlib import Path
from types import ModuleType
from urllib.parse import quote

import numpy as np
import pandas as pd

# Si el script está en src/, sube un nivel; si está en la raíz del proyecto, usa su propia carpeta
_SCRIPT_DIR = Path(__file__).resolve().parent
RAIZ = _SCRIPT_DIR.parent if _SCRIPT_DIR.name == "src" else _SCRIPT_DIR

if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

DATA_RAW = RAIZ / "data" / "raw"
DATA_PROC = RAIZ / "data" / "processed"
URL_BASE_RAW = (
    "https://raw.githubusercontent.com/nicolasvergal01-pixel/"
    "Proyecto-Taller-ciencia-de-datos-/main/data/raw/"
)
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
convertir_cantidad_toneladas = _mod.convertir_cantidad_toneladas

ZIP_RUEA = "dataset.zip"
ZIP_PERMISOS = "csc biobio.zip"
CSV_PERMISOS = "permisos_desagregados_biobio.csv"
ARCHIVOS_RUEA = {2022: "ruea-tr-2022-ckan.csv", 2023: "ruea-tr-2023-ckan.csv", 2024: "ruea-tr-2024-ckan_mejora.csv"}

COMUNAS_GC = ["Concepción", "Coronel", "Lota", "San Pedro de la Paz", "Talcahuano",
              "Hualpén", "Chiguayante", "Hualqui", "Penco", "Tomé"]
ALIAS_COMUNA = {"san pedro": "san pedro de la paz", "san pedro paz": "san pedro de la paz"}
MAPA_RUEA = {
    "vehiculos particulares": "Livianos pasajeros", "alquiler": "Livianos pasajeros",
    "comerciales uso particular": "Comerciales livianos",
    "taxis-colectivos": "Taxis", "taxis colectivos": "Taxis",
    "motocicletas": "Motocicletas",
    "buses urbanos": "Buses", "buses interurbanos": "Buses", "buses rurales": "Buses",
    "camiones livianos": "Camiones", "camiones pesados": "Camiones",
}
MAPA_PERMISOS = {1: "Livianos pasajeros", 2: "Comerciales livianos", 3: "Livianos pasajeros",
                 4: "Comerciales livianos", 5: "Motocicletas", 7: "Taxis", 8: "Taxis", 9: "Taxis",
                 10: "Buses", 11: "Buses", 12: "Camiones", 13: "Camiones"}
CONTAMINANTES_MAESTRO = (CO2,)

VALIDACION_INFORME = {
    "filas CO2 de las 10 comunas": 3040, "convertidas directamente": 1587, "recuperadas con SO2": 1386,
    "sin referencia": 67, "filas del maestro": 110, "filas 2022": 50, "filas 2023": 60,
    "mediana (t)": 5.75, "media (t)": 12.85, "máximo (t)": 69.28,
    "media 2022 (t)": 12.37, "media 2023 (t)": 13.26,
}


# ---------------------------------------------------------------------------------------------------------
# Normalización de texto
# ---------------------------------------------------------------------------------------------------------
def normalizar_columna(nombre) -> str:
    """Nombre de columna en minúsculas, sin tildes ni símbolos (``tipo_vehiculo(ccf8)`` -> ``tipo_vehiculo_ccf8``)."""
    nombre = unicodedata.normalize("NFKD", str(nombre).strip().lower()).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "_", nombre).strip("_")


def normalizar_texto(valor):
    """Texto en minúsculas, sin tildes y con espacios simples; NA se conserva."""
    if pd.isna(valor):
        return pd.NA
    valor = unicodedata.normalize("NFKD", str(valor).strip().lower()).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", valor)


# ---------------------------------------------------------------------------------------------------------
# Lectura de los datos crudos (local primero; si no está, se descarga del repositorio)
# ---------------------------------------------------------------------------------------------------------
def _abrir_zip(nombre_zip: str) -> zipfile.ZipFile:
    local = DATA_RAW / nombre_zip
    if local.exists():
        return zipfile.ZipFile(local)
    import requests
    url = URL_BASE_RAW + quote(nombre_zip)
    print(f"No encuentro {local}; descargo {url}")
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return zipfile.ZipFile(io.BytesIO(r.content))

def _leer_csv(nombre_csv: str, nombre_zip: str, **kwargs) -> pd.DataFrame:
    """Lee un CSV suelto de data/raw/ o, si no está, desde su zip."""
    suelto = DATA_RAW / nombre_csv
    if suelto.exists():
        return pd.read_csv(suelto, **kwargs)
    with _abrir_zip(nombre_zip) as z:
        coincidencias = [n for n in z.namelist() if n.endswith(nombre_csv)]
        if not coincidencias:
            raise FileNotFoundError(f"No se encontró {nombre_csv} dentro de {nombre_zip}")
        with z.open(coincidencias[0]) as f:
            return pd.read_csv(f, **kwargs)


def cargar_emisiones() -> pd.DataFrame:
    """RUEA 2022-2024 (separador «;») con las columnas normalizadas y `año` como entero."""
    partes = []
    for anio, nombre in ARCHIVOS_RUEA.items():
        d = _leer_csv(nombre, ZIP_RUEA, sep=";", low_memory=False)
        d["anio_archivo"] = anio
        partes.append(d)
    df = pd.concat(partes, ignore_index=True)
    df.columns = [normalizar_columna(c) for c in df.columns]
    if "ano" in df.columns and "año" not in df.columns:      # la ñ se pierde al normalizar
        df = df.rename(columns={"ano": "año"})
    faltan = sorted({"tipo_vehiculo", "cantidad_toneladas", "año", "comuna", "contaminantes"} - set(df.columns))
    if faltan:
        raise ValueError(f"Columnas RUEA faltantes: {faltan}")
    df["año"] = pd.to_numeric(df["año"], errors="coerce")
    return df


def cargar_permisos() -> pd.DataFrame:
    """Permisos de circulación desagregados de la región (un registro por vehículo)."""
    df = _leer_csv(CSV_PERMISOS, ZIP_PERMISOS, sep=None, engine="python")
    df.columns = [normalizar_columna(c) for c in df.columns]
    faltan = sorted({"anio_permiso", "glosa_comuna", "destino", "tipovehiculo", "tipo_combustible", "catalitico"}
                    - set(df.columns))
    if faltan:
        raise ValueError(f"Columnas de permisos faltantes: {faltan}")
    df["anio_permiso"] = pd.to_numeric(df["anio_permiso"], errors="coerce")
    return df


# ---------------------------------------------------------------------------------------------------------
# Preparación y agregación
# ---------------------------------------------------------------------------------------------------------
def preparar_emisiones(df_emisiones: pd.DataFrame):
    """Normaliza la comuna y separa: comunas del Gran Concepción, filas sin comuna (RUEA 2024) y el resto."""
    comunas_norm = [normalizar_texto(c) for c in COMUNAS_GC]
    df = df_emisiones.copy()
    df["comuna_norm"] = df["comuna"].map(normalizar_texto).replace(ALIAS_COMUNA)
    sin_comuna = df[df["comuna_norm"].isna()].copy()
    comunal = df[df["comuna_norm"].isin(comunas_norm)].copy()
    comunal["tipo_vehiculo_norm"] = comunal["tipo_vehiculo"].map(normalizar_texto)
    comunal["grupo_vehiculo"] = comunal["tipo_vehiculo_norm"].map(MAPA_RUEA)
    return comunal, sin_comuna


def convertir_emisiones(df_todas: pd.DataFrame, comunal: pd.DataFrame):
    """Convierte `cantidad_toneladas` de las comunas del estudio. La razón CO2/SO2 se estima con todo el país."""
    base = df_todas[df_todas["año"].isin([2022, 2023])]
    valores, auditoria, info = convertir_cantidad_toneladas(comunal, df_razon=base)
    out = comunal.copy()
    out["cantidad_toneladas_original"] = out["cantidad_toneladas"]
    out["cantidad_toneladas"] = valores
    out["formato"] = auditoria["formato"]
    out["metodo_conversion"] = auditoria["metodo"]
    out["valor_referencia_so2"] = auditoria["valor_referencia"]
    return out, info


def agregar_emisiones(comunal_conv: pd.DataFrame, contaminantes=CONTAMINANTES_MAESTRO) -> pd.DataFrame:
    """Suma toneladas por año-comuna-grupo-contaminante (masa aditiva). Los registros sin valor quedan fuera."""
    d = comunal_conv[comunal_conv["contaminantes"].isin(contaminantes)]
    d = d.dropna(subset=["año", "comuna_norm", "grupo_vehiculo", "cantidad_toneladas"])
    return (d.groupby(["año", "comuna_norm", "grupo_vehiculo", "contaminantes"], as_index=False)
              .agg(emisiones_agregadas_toneladas=("cantidad_toneladas", "sum"),
                   registros_ruea=("cantidad_toneladas", "size")))


def agregar_permisos(df_permisos: pd.DataFrame) -> pd.DataFrame:
    """Conteos de permisos por año-comuna-grupo: total, por combustible y por condición catalítica."""
    comunas_norm = [normalizar_texto(c) for c in COMUNAS_GC]
    p = df_permisos.copy()
    p["comuna_norm"] = p["glosa_comuna"].map(normalizar_texto).replace(ALIAS_COMUNA)
    p["tipovehiculo_num"] = pd.to_numeric(p["tipovehiculo"], errors="coerce")
    p["grupo_vehiculo"] = p["tipovehiculo_num"].map(MAPA_PERMISOS)
    gc = p[p["comuna_norm"].isin(comunas_norm) & p["anio_permiso"].isin([2022, 2023, 2024])].copy()
    gc["catalitico_num"] = pd.to_numeric(gc["catalitico"], errors="coerce")
    claves = ["anio_permiso", "comuna_norm", "grupo_vehiculo"]
    base = gc.dropna(subset=claves)

    total = (base.groupby(claves, as_index=False).size()
                 .rename(columns={"anio_permiso": "año", "size": "registros_permiso"}))
    comb = (base.assign(tipo_combustible=base["tipo_combustible"].fillna("No informado").astype(str))
                .pivot_table(index=claves, columns="tipo_combustible", values="tipovehiculo_num",
                             aggfunc="count", fill_value=0).reset_index())
    comb.columns = [normalizar_columna(c) if isinstance(c, str) else c for c in comb.columns]
    comb = comb.rename(columns={"anio_permiso": "año"})
    comb = comb.rename(columns={c: f"permisos_combustible_{c}" for c in comb.columns
                                if c not in ["año", "comuna_norm", "grupo_vehiculo"]})
    cat = (base.groupby(claves)["catalitico_num"]
               .agg(registros_catalitico="count",
                    permisos_cataliticos=lambda s: int((s == 1).sum()),
                    permisos_no_cataliticos=lambda s: int((s == 0).sum()))
               .reset_index().rename(columns={"anio_permiso": "año"}))
    claves_m = ["año", "comuna_norm", "grupo_vehiculo"]
    return total.merge(comb, on=claves_m, how="left").merge(cat, on=claves_m, how="left"), gc


def integrar(emisiones: pd.DataFrame, permisos: pd.DataFrame) -> pd.DataFrame:
    """Une emisiones y permisos (muchos a uno). La ausencia de cruce no se rellena con ceros."""
    claves = ["año", "comuna_norm", "grupo_vehiculo"]
    m = emisiones.merge(permisos, on=claves, how="left", validate="many_to_one")
    m["tiene_registro_permiso"] = m["registros_permiso"].notna()
    if m.duplicated(claves + ["contaminantes"]).any():
        raise ValueError("La base maestra contiene duplicados en su clave analítica.")
    return m


# ---------------------------------------------------------------------------------------------------------
# Comprobación contra el informe
# ---------------------------------------------------------------------------------------------------------
def comparar_con_informe(df_master: pd.DataFrame, comunal_conv: pd.DataFrame, info: dict) -> pd.DataFrame:
    """Tabla informe vs esta ejecución para las cifras de 3.2, 3.3 y 4 (no detiene la ejecución si difieren)."""
    co2 = comunal_conv[comunal_conv["contaminantes"] == CO2]
    metodos = co2["metodo_conversion"].value_counts()
    y = df_master["emisiones_agregadas_toneladas"]
    por_anio = df_master.groupby("año")["emisiones_agregadas_toneladas"].agg(["size", "mean"])
    obtenido = {
        "filas CO2 de las 10 comunas": len(co2), "convertidas directamente": int(metodos.get("directo", 0)),
        "recuperadas con SO2": int(metodos.get("recuperado_por_referencia", 0)),
        "sin referencia": int(metodos.get("sin_referencia", 0) + metodos.get("fuera_de_tolerancia", 0)),
        "filas del maestro": len(df_master),
        "filas 2022": int(por_anio["size"].get(2022, 0)), "filas 2023": int(por_anio["size"].get(2023, 0)),
        "mediana (t)": round(float(y.median()), 2), "media (t)": round(float(y.mean()), 2),
        "máximo (t)": round(float(y.max()), 2),
        "media 2022 (t)": round(float(por_anio["mean"].get(2022, np.nan)), 2),
        "media 2023 (t)": round(float(por_anio["mean"].get(2023, np.nan)), 2),
    }
    t = pd.DataFrame({"informe": pd.Series(VALIDACION_INFORME), "esta ejecución": pd.Series(obtenido)})
    t["coincide"] = (t["informe"] - t["esta ejecución"]).abs() <= 0.011
    return t


def guardar_salidas(df_master, comunal_conv, sin_comuna, permisos_gc) -> None:
    """Escribe el maestro, el detalle de CO2 por registro y los tres archivos de revisión en data/processed/."""
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    df_master.to_csv(DATA_PROC / "df_master_pre_modelado.csv", index=False, encoding="utf-8-sig")
    columnas = ["año", "comuna_norm", "tipo_vehiculo", "tipo_vehiculo_ccf8", "cantidad_toneladas_original",
                "formato", "metodo_conversion", "valor_referencia_so2", "cantidad_toneladas"]
    detalle = comunal_conv[comunal_conv["contaminantes"] == CO2]
    detalle[[c for c in columnas if c in detalle.columns]].to_csv(
        DATA_PROC / "co2_registros_gran_concepcion.csv", index=False, encoding="utf-8-sig")
    sin_comuna.to_csv(DATA_PROC / "ruea_sin_comuna_revision.csv", index=False, encoding="utf-8-sig")
    comunal_conv[comunal_conv["grupo_vehiculo"].isna()].to_csv(
        DATA_PROC / "ruea_sin_equivalencia_revision.csv", index=False, encoding="utf-8-sig")
    permisos_gc[permisos_gc["grupo_vehiculo"].isna()].to_csv(
        DATA_PROC / "permisos_sin_equivalencia_revision.csv", index=False, encoding="utf-8-sig")
    print("Exportado en", DATA_PROC)


# ---------------------------------------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------------------------------------
def generar_df_master(contaminantes=CONTAMINANTES_MAESTRO, guardar: bool = True) -> pd.DataFrame:
    """Lee los crudos, convierte toneladas, integra con permisos y (opcionalmente) guarda el maestro."""
    df_emisiones = cargar_emisiones()
    df_permisos = cargar_permisos()
    print("RUEA:", df_emisiones.shape, "| permisos:", df_permisos.shape)

    comunal, sin_comuna = preparar_emisiones(df_emisiones)
    comunal_conv, info = convertir_emisiones(df_emisiones, comunal)
    print(f"Razón CO2/SO2: {info['razon']:.5f} (p90/p10 = {info['p90_sobre_p10']:.4f}; {info['n_pares']} pares bien formados)")
    print("Conversión de CO2:", info.get(CO2))

    emisiones = agregar_emisiones(comunal_conv, contaminantes)
    permisos, permisos_gc = agregar_permisos(df_permisos)
    df_master = integrar(emisiones, permisos)
    print("Filas maestras:", len(df_master), "| sin cruce de permisos:", int((~df_master['tiene_registro_permiso']).sum()))

    comparacion = comparar_con_informe(df_master, comunal_conv, info)
    print("\nComparación con el informe:\n", comparacion.to_string())
    if not comparacion["coincide"].all():
        print("\nAVISO: alguna cifra no coincide con el informe; revisa la tabla de arriba antes de usar el maestro.")

    if guardar:
        guardar_salidas(df_master, comunal_conv, sin_comuna, permisos_gc)
    return df_master


if __name__ == "__main__":
    generar_df_master()
