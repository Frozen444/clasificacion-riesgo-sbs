"""
Integración de las dos bases y construcción de variables
========================================================

Cruza la serie semestral de clasificaciones de riesgo (data/clasificaciones_sbs.csv,
salida de scraper_sbs.py) con los indicadores financieros mensuales de la SBS
(data/financieros_sbs.csv, salida de descargar_financieros.py) y arma la tabla
con la que se entrenan los modelos.

Unidad de análisis: entidad × semestre de clasificación (origen t).

Alineación temporal (sin fuga de datos)
---------------------------------------
Las clasificaciones semestrales se emiten con los estados financieros al cierre
de diciembre (clasificación de marzo) y de junio (clasificación de septiembre).
Para cada origen t se usan solo:
  * las notas publicadas hasta t (inclusive), y
  * los indicadores financieros hasta el mes de corte de t
    (diciembre del año anterior si t es marzo; junio si t es septiembre).
El objetivo es la nota del semestre siguiente (t+1), que se publica seis meses
después y usa estados financieros que el modelo nunca ve.

Variables objetivo
------------------
  * categoria_sig: categoría de la nota de consenso en t+1:
      A (A-, A, A+), B (B-, B, B+) o "C o menor" (C+ hacia abajo).
  * cambio_sig: si la nota en t+1 baja, se mantiene o sube frente a t,
      comparando solo las clasificadoras que calificaron a la entidad en ambos
      semestres (así, la entrada o salida de una clasificadora no cuenta como cambio).

Uso:
    python preparar_dataset.py

Resultado: data/dataset_modelo.csv y data/mapeo_entidades.csv
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DIR_DATOS = BASE / "data"
ARCHIVO_NOTAS = DIR_DATOS / "clasificaciones_sbs.csv"
ARCHIVO_FIN = DIR_DATOS / "financieros_sbs.csv"
ARCHIVO_SALIDA = DIR_DATOS / "dataset_modelo.csv"
ARCHIVO_MAPEO = DIR_DATOS / "mapeo_entidades.csv"

TIPOS = {
    "Banco": "Banco",
    "Financiera": "Financiera",
    "Caja Municipal de Ahorro y Crédito": "Caja Municipal",
    "Caja Rural de Ahorro y Crédito": "Caja Rural",
}
CATEGORIAS = ["C o menor", "B", "A"]          # de peor a mejor
CAMBIOS = ["Baja", "Mantiene", "Sube"]


def clave(nombre: str) -> str:
    """Nombre normalizado de una entidad en los cuadros financieros de la SBS."""
    t = unicodedata.normalize("NFKD", str(nombre))
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    t = re.sub(r"\(.*?\)|\(.*$|\d+/|\*+|!", " ", t)
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# Cada entidad clasificada (nombre en la página de la SBS, que usa la razón social
# actual) y los nombres que tuvo en los cuadros financieros a lo largo del tiempo.
# Los cambios de nombre y las conversiones (p. ej. de financiera a banco) se
# verificaron con las fechas en que cada nombre aparece en los cuadros.
ALIAS = {
    # Bancos
    "BBVA": ["b continental", "b bbva peru"],
    "BANCO DE CREDITO": ["b de credito del peru"],
    "INTERBANK": ["interbank"],
    "SCOTIABANK PERU": ["scotiabank peru"],
    "BANBIF": ["b interamericano de finanzas"],
    "BANCO PICHINCHA": ["b financiero", "b pichincha"],
    "BANCOM": ["b de comercio", "bancom"],
    "CITIBANK DEL PERU": ["citibank"],
    "MIBANCO": ["mibanco"],
    "BANCO GNB": ["hsbc bank peru hsbc bank peru", "b gnb hsbc bank peru"],
    "BANCO FALABELLA": ["b falabella peru"],
    "SANTANDER PERU": ["b santander peru"],
    "BANCO RIPLEY": ["b ripley"],
    "ALFIN BANCO": ["b azteca peru", "alfin banco"],
    "DEUTSCHE BANK PERU": ["deutsche bank peru"],
    "ICBC PERU BANK S.A.": ["b icbc"],
    "BANK OF CHINA (PERU)": ["b china peru", "bank of china"],
    "BANCO BCI": ["b bci peru"],
    "COMPARTAMOS BANCO": ["financiera crear", "compartamos financiera", "compartamos banco"],
    "BANCO EFECTIVA": ["financiera efectiva", "b efectiva"],
    "BN. SANTANDER CONS.": ["crediscotia financiera", "financiera santander consumer",
                            "santander consumer bank"],
    # Financieras
    "FINANCIERA CONFIANZA": ["financiera confianza"],
    "FINANCIERA QAPAQ": ["financiera universal", "financiera qapaq"],
    "INFINANCE XP S.A.": ["financiera uno", "financiera oh", "infinance xp"],
    "FINANC. PROEMPRESA": ["financiera proempresa"],
    "FINANC. CREDINKA": ["financiera nueva vision", "financiera credinka"],
    "FINANCIERA EDYFICAR": ["financiera edyficar"],
    "FINANCIERA TFC EL": ["financiera tfc s a"],
    "AMERIKA FINANC. EL": ["amerika financiera"],
    "MITSUI AUTO FINANCE": ["mitsui auto finance"],
    "FINANCIERA SURGIR": ["financiera surgir"],
    # Cajas municipales
    "CMAC AREQUIPA": ["cmac arequipa"],
    "CMAC CUSCO": ["cmac cusco"],
    "CMAC DEL SANTA": ["cmac del santa"],
    "CMAC HUANCAYO": ["cmac huancayo"],
    "CMAC ICA": ["cmac ica"],
    "CMAC MAYNAS": ["cmac maynas"],
    "CMAC PAITA": ["cmac paita"],
    "CMAC PISCO": ["cmac pisco"],
    "CMAC PIURA": ["cmac piura"],
    "CMAC SULLANA": ["cmac sullana"],
    "CMAC TACNA": ["cmac tacna"],
    "CMAC TRUJILLO": ["cmac trujillo"],
    "CMCP LIMA": ["cmcp lima"],
    # Cajas rurales
    "CRAC CENCOSUD SCOTIA": ["b cencosud", "crac cat", "crac cencosud scotia"],
    "CRAC LOS ANDES": ["crac los andes"],
    "CRAC PRYMERA": ["crac prymera"],
    "CRAC INCASUR": ["crac incasur"],
    "CRAC DEL CENTRO": ["crac del centro"],
    "CRAC CAJAMARCA": ["crac cajamarca"],
    "CRAC CREDINKA": ["crac credinka"],
    "CRAC NUESTRA GENTE": ["crac nuestra gente"],
    "CRAC PROFINANZAS": ["crac profinanzas"],
    "CRAC SIPAN LIQUID.": ["crac sipan"],
    "CRAC Raíz en Liquida": ["crac chavin", "crac raiz"],
    "CAJA LOS LIBERTADORE": ["crac libertadores ayacucho"],
    "CR SR LUREN EL": ["crac senor de luren"],
}

# Indicadores que se usan en el modelo (los de depósitos/créditos y adeudos solo
# existen para las cajas, por eso no se usan: no serían comparables).
BASICOS = ["rcg", "pasivo_capital", "morosidad", "alto_riesgo_u", "provisiones",
           "gastos_adm", "gastos_margen", "ing_fin_activo", "roe", "roa",
           "liquidez_mn", "liquidez_me", "log_activo", "patrimonio_activo",
           "log_creditos_personal"]
CON_TENDENCIA = ["morosidad", "alto_riesgo_u", "rcg", "roe", "roa", "liquidez_mn",
                 "provisiones", "gastos_margen", "patrimonio_activo"]
CON_VOLATILIDAD = ["morosidad", "roe", "roa", "rcg", "liquidez_mn"]
CON_PENDIENTE = ["morosidad", "roe"]
RELATIVOS = ["morosidad", "alto_riesgo_u", "roe", "rcg", "log_activo", "gastos_margen", "liquidez_mn"]


# ---------------------------------------------------------------- clasificaciones
def cargar_notas() -> pd.DataFrame:
    d = pd.read_csv(ARCHIVO_NOTAS, encoding="utf-8-sig", dtype={"periodo": int})
    d = d[d["tipo_entidad"].isin(TIPOS)].copy()
    d = d[d["nota_num"].notna()]                      # quita RET y vacíos
    d["semestre"] = (d["periodo"] // 100 - 2012) * 2 + (d["periodo"] % 100 - 1)
    return d


def consenso(d: pd.DataFrame) -> pd.DataFrame:
    """Una fila por entidad y semestre con la nota de consenso y su contexto."""
    por_clas = (d.groupby(["entidad", "semestre", "periodo", "etiqueta", "clasificadora"], as_index=False)
                  .agg(nota_num=("nota_num", "mean"), cambio=("cambio", "first")))
    g = por_clas.groupby(["entidad", "semestre", "periodo", "etiqueta"])
    c = g.agg(nota=("nota_num", "median"), nota_min=("nota_num", "min"),
              nota_max=("nota_num", "max"), n_clasificadoras=("nota_num", "size")).reset_index()
    # Mediana redondeada hacia abajo: ante un empate se toma la nota más prudente.
    c["nota"] = np.floor(c["nota"])
    c["dispersion"] = c["nota_max"] - c["nota_min"]
    flags = g["cambio"].agg(lambda s: (s == "Subió").any()).rename("subio_t").reset_index()
    c = c.merge(flags, on=["entidad", "semestre", "periodo", "etiqueta"])
    flags = g["cambio"].agg(lambda s: (s == "Bajó").any()).rename("bajo_t").reset_index()
    c = c.merge(flags, on=["entidad", "semestre", "periodo", "etiqueta"])
    c["subio_t"] = c["subio_t"].astype(int)
    c["bajo_t"] = c["bajo_t"].astype(int)
    c["tipo_actual"] = c["entidad"].map(d.drop_duplicates("entidad").set_index("entidad")["tipo_entidad"].map(TIPOS))
    return c.sort_values(["entidad", "semestre"]).reset_index(drop=True), por_clas


def categoria(nota: float) -> str | float:
    if pd.isna(nota):
        return np.nan
    return "A" if nota >= 13 else ("B" if nota >= 10 else "C o menor")


def historial(c: pd.DataFrame, por_clas: pd.DataFrame) -> pd.DataFrame:
    """Rezagos de la nota y variables objetivo del semestre siguiente."""
    out = []
    notas_clas = por_clas.set_index(["entidad", "semestre", "clasificadora"])["nota_num"]
    for ent, g in c.groupby("entidad"):
        g = g.set_index("semestre").sort_index()
        idx = range(g.index.min(), g.index.max() + 2)       # +1 para el semestre siguiente
        g = g.reindex(idx)
        g["entidad"] = ent
        g["nota_t1"] = g["nota"].shift(1)
        g["nota_t2"] = g["nota"].shift(2)
        g["delta_1"] = g["nota"] - g["nota_t1"]
        g["delta_2"] = g["nota"] - g["nota_t2"]
        # semestres seguidos con la misma nota de consenso
        racha, prev, rachas = 0, None, []
        for v in g["nota"]:
            racha = racha + 1 if (pd.notna(v) and v == prev) else (1 if pd.notna(v) else 0)
            prev = v
            rachas.append(racha)
        g["semestres_igual"] = rachas
        g["nota_sig"] = g["nota"].shift(-1)
        # dirección del cambio con las clasificadoras comunes a t y t+1
        cambios = []
        for s in g.index:
            if pd.isna(g.at[s, "nota"]) or pd.isna(g.at[s, "nota_sig"]):
                cambios.append(np.nan)
                continue
            try:
                a = notas_clas.loc[(ent, s)]
                b = notas_clas.loc[(ent, s + 1)]
                comunes = a.index.intersection(b.index)
            except KeyError:
                comunes = []
            dif = (b[comunes] - a[comunes]).mean() if len(comunes) else g.at[s, "nota_sig"] - g.at[s, "nota"]
            cambios.append("Sube" if dif > 0 else ("Baja" if dif < 0 else "Mantiene"))
        g["cambio_sig"] = cambios
        out.append(g.reset_index())
    h = pd.concat(out, ignore_index=True)
    h = h[h["nota"].notna()].copy()
    h["categoria_t"] = h["nota"].map(categoria)
    h["categoria_sig"] = h["nota_sig"].map(categoria)
    return h


# ----------------------------------------------------------------- financieros
def cargar_financieros() -> tuple[pd.DataFrame, pd.DataFrame]:
    f = pd.read_csv(ARCHIVO_FIN, encoding="utf-8-sig", parse_dates=["fecha"])
    f["clave"] = f["entidad_sbs"].map(clave)
    inverso = {k: ent for ent, ks in ALIAS.items() for k in ks}
    f["entidad"] = f["clave"].map(inverso)
    mapeo = (f.groupby(["entidad", "tipo_sbs", "entidad_sbs"], dropna=False)["fecha"]
               .agg(desde="min", hasta="max", meses="size").reset_index()
               .sort_values(["entidad", "desde"]))
    f = f[f["entidad"].notna()].copy()
    f = f.sort_values(["entidad", "fecha"]).drop_duplicates(["entidad", "fecha"], keep="first")
    return f, mapeo


def variables_financieras(f: pd.DataFrame) -> pd.DataFrame:
    """Niveles, variaciones a 6 y 12 meses, volatilidad, pendiente y posición
    relativa frente a las demás entidades del mismo tipo, todo en el mes."""
    f = f.copy()
    # Cartera de alto riesgo = atrasada + refinanciada y reestructurada. Las cajas
    # la reportan directamente; para bancos y financieras se reconstruye.
    f["alto_riesgo_u"] = f["alto_riesgo"].fillna(f["morosidad"] + f["refinanciados"])
    f["log_activo"] = np.log(f["activo_total"].where(f["activo_total"] > 0))
    f["patrimonio_activo"] = 100 * f["patrimonio"] / f["activo_total"].where(f["activo_total"] > 0)
    f["log_creditos_personal"] = np.log1p(f["creditos_personal"].clip(lower=0))
    partes = []
    for ent, g in f.groupby("entidad"):
        g = g.set_index("fecha").sort_index()
        meses = pd.date_range(g.index.min(), g.index.max(), freq="ME")
        g = g.reindex(meses)
        g["entidad"] = ent
        g["tipo_sbs"] = g["tipo_sbs"].ffill()
        for v in CON_TENDENCIA:
            g[f"{v}_d6"] = g[v] - g[v].shift(6)
            g[f"{v}_d12"] = g[v] - g[v].shift(12)
        g["crec_activo_12"] = 100 * (g["log_activo"] - g["log_activo"].shift(12))
        for v in CON_VOLATILIDAD:
            g[f"{v}_vol12"] = g[v].rolling(12, min_periods=6).std()
        t = pd.Series(np.arange(len(g)), index=g.index, dtype=float)
        for v in CON_PENDIENTE:
            cov = g[v].rolling(12, min_periods=6).cov(t)
            var = t.rolling(12, min_periods=6).var()
            g[f"{v}_pend12"] = cov / var
        partes.append(g.rename_axis("fecha").reset_index())
    p = pd.concat(partes, ignore_index=True)
    p = p[p["rcg"].notna() | p["morosidad"].notna()]          # meses sin dato
    for v in RELATIVOS:
        med = p.groupby(["fecha", "tipo_sbs"])[v].transform("median")
        p[f"{v}_rel"] = p[v] - med
    p["pct_tamano"] = p.groupby(["fecha", "tipo_sbs"])["log_activo"].rank(pct=True)
    return p


def columnas_financieras() -> list[str]:
    cols = list(BASICOS)
    cols += [f"{v}_d6" for v in CON_TENDENCIA] + [f"{v}_d12" for v in CON_TENDENCIA]
    cols += ["crec_activo_12"]
    cols += [f"{v}_vol12" for v in CON_VOLATILIDAD]
    cols += [f"{v}_pend12" for v in CON_PENDIENTE]
    cols += [f"{v}_rel" for v in RELATIVOS] + ["pct_tamano"]
    return cols


def mes_de_corte(periodo: int) -> pd.Timestamp:
    """Estados financieros que sustentan la clasificación del periodo."""
    anio, sem = divmod(int(periodo), 100)
    return pd.Timestamp(anio - 1, 12, 31) if sem == 1 else pd.Timestamp(anio, 6, 30)


# ------------------------------------------------------------------------ main
def main() -> None:
    if not ARCHIVO_NOTAS.exists() or not ARCHIVO_FIN.exists():
        sys.exit("Faltan datos: ejecute scraper_sbs.py y descargar_financieros.py.")
    notas = cargar_notas()
    cons, por_clas = consenso(notas)
    hist = historial(cons, por_clas)
    fin, mapeo = cargar_financieros()
    panel = variables_financieras(fin)
    cols_fin = columnas_financieras()

    hist["periodo"] = hist["periodo"].astype("Int64")
    hist["fecha_corte"] = hist["periodo"].map(mes_de_corte)
    base = panel[["entidad", "fecha", "tipo_sbs"] + cols_fin].rename(columns={"fecha": "fecha_corte"})
    ds = hist.merge(base, on=["entidad", "fecha_corte"], how="left")

    ultimo = int(hist["semestre"].max())
    ds["conjunto"] = np.where(ds["semestre"] == ultimo, "pronostico", "modelo")
    sin_fin = ds["tipo_sbs"].isna()
    con_fin = set(ds.loc[~sin_fin, "entidad"])
    excluidas = sorted(set(ds.loc[sin_fin, "entidad"]) - con_fin)
    parciales = ds.loc[sin_fin & ds["entidad"].isin(con_fin)]
    ds = ds[~sin_fin]
    # Solo filas con objetivo conocido (o el último semestre, que se pronostica)
    ds = ds[(ds["conjunto"] == "pronostico") | ds["categoria_sig"].notna()]

    # Pronóstico con el último mes publicado: misma entidad y nota del último
    # semestre, pero indicadores del mes más reciente disponible.
    ult_mes = panel["fecha"].max()
    act = ds[ds["conjunto"] == "pronostico"].drop(columns=["tipo_sbs"] + cols_fin)
    act = act.merge(base[base["fecha_corte"] == ult_mes].drop(columns="fecha_corte"),
                    on="entidad", how="inner")
    act["fecha_corte"] = ult_mes
    act["conjunto"] = "pronostico_actual"
    ds = pd.concat([ds, act], ignore_index=True)

    ds = ds.rename(columns={"tipo_sbs": "tipo"})
    primeras = ["conjunto", "entidad", "tipo", "tipo_actual", "periodo", "etiqueta", "semestre",
                "fecha_corte", "nota", "categoria_t", "nota_sig", "categoria_sig", "cambio_sig"]
    resto = [c for c in ds.columns if c not in primeras and c not in ("nota_min", "nota_max")]
    ds = ds[primeras + resto].sort_values(["conjunto", "semestre", "tipo", "entidad"])
    ds.to_csv(ARCHIVO_SALIDA, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    mapeo.to_csv(ARCHIVO_MAPEO, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")

    m = ds[ds["conjunto"] == "modelo"]
    print(f"Filas para modelar: {len(m)} ({m['entidad'].nunique()} entidades, "
          f"semestres {m['etiqueta'].min()} a {m['etiqueta'].max()})")
    print(m.groupby("tipo").size().to_string())
    print("Categoría t+1:", m["categoria_sig"].value_counts().to_dict())
    print("Cambio t+1:", m["cambio_sig"].value_counts().to_dict())
    print(f"Pronóstico: {(ds['conjunto'] == 'pronostico').sum()} entidades "
          f"(corte {mes_de_corte(int(hist.loc[hist['semestre'] == ultimo, 'periodo'].iloc[0])):%Y-%m}) "
          f"y {(ds['conjunto'] == 'pronostico_actual').sum()} con datos a {ult_mes:%Y-%m}")
    sin_alias = mapeo[mapeo["entidad"].isna()]["entidad_sbs"].tolist()
    print("Entidades clasificadas sin datos financieros (excluidas):", ", ".join(excluidas) or "ninguna")
    print(f"Semestres sin dato financiero en el mes de corte (descartados): {len(parciales)} "
          f"(p. ej. clasificaciones previas a que la entidad entrara al cuadro de la SBS)")
    print("Nombres financieros sin clasificación (no se usan):", len(sin_alias))


if __name__ == "__main__":
    main()
