"""
Descarga de los indicadores financieros mensuales de la SBS
===========================================================

Base complementaria del proyecto. La SBS publica cada mes, en su Boletín
Estadístico (Sistema Financiero), cuadros en Excel con la información de cada
empresa supervisada. Se usan dos cuadros por tipo de entidad:

| Tipo de entidad      | Indicadores financieros | Balance general |
|----------------------|-------------------------|-----------------|
| Bancos (banca múltiple) | B-2401               | B-2201          |
| Empresas financieras | B-3301                  | B-3101          |
| Cajas municipales    | C-1301                  | C-1101          |
| Cajas rurales        | C-2301                  | C-2101          |

Los indicadores cubren solvencia (ratio de capital global, apalancamiento),
calidad de cartera (morosidad, refinanciados, cartera de alto riesgo, cobertura
de provisiones), eficiencia, rentabilidad (ROE, ROA) y liquidez (MN y ME). Del
balance general se toman el activo total y el patrimonio (tamaño de la entidad).

Los archivos están en
https://intranet2.sbs.gob.pe/estadistica/financiera/<año>/<Mes>/<código>-<mm><año>.XLS
y, a diferencia de la página de clasificaciones, se descargan sin navegador.

Uso:
    python descargar_financieros.py               # descarga los meses que faltan
    python descargar_financieros.py --desde 2015  # solo desde 2015
    python descargar_financieros.py --actualizar  # vuelve a procesar todo

Resultado: data/financieros_sbs.csv (una fila por entidad y mes).
"""

from __future__ import annotations

import argparse
import io
import re
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd
import requests

BASE = Path(__file__).resolve().parent
DIR_DATOS = BASE / "data"
DIR_XLS = DIR_DATOS / "financiero_xls"          # copia local de los Excel (no se sube a GitHub)
ARCHIVO = DIR_DATOS / "financieros_sbs.csv"

URL = "https://intranet2.sbs.gob.pe/estadistica/financiera/{anio}/{mes}/{codigo}-{abrev}{anio}.XLS"
ENCABEZADOS = {"User-Agent": "Mozilla/5.0 (proyecto academico de clasificacion de riesgo)"}

MESES = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio", "Agosto",
         "Setiembre", "Octubre", "Noviembre", "Diciembre"]
ABREV = ["en", "fe", "ma", "ab", "my", "jn", "jl", "ag", "se", "oc", "no", "di"]

# Tipo de entidad -> (cuadro de indicadores, cuadro de balance)
CUADROS = {
    "Banco": ("B-2401", "B-2201"),
    "Financiera": ("B-3301", "B-3101"),
    "Caja Municipal": ("C-1301", "C-1101"),
    "Caja Rural": ("C-2301", "C-2101"),
}

# Primer mes descargado: diciembre de 2010 (da 15 meses de historia antes de la
# primera clasificación, de marzo de 2012, que usa estados financieros a diciembre de 2011).
INICIO = (2010, 12)


def sin_tildes(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", str(texto))
    return "".join(c for c in texto if not unicodedata.combining(c))


def limpiar(texto) -> str:
    """Texto en minúsculas, sin tildes ni espacios repetidos."""
    if not isinstance(texto, str):
        return ""
    return re.sub(r"\s+", " ", sin_tildes(texto)).strip().lower()


# Cada indicador se reconoce por su etiqueta. Las etiquetas cambian un poco con
# los años (p. ej. "Cartera Atrasada" pasó a "Créditos Atrasados (criterio SBS)"),
# por eso se usan expresiones regulares sobre el texto limpio.
INDICADORES = [
    ("rcg", r"^ratio de capital global"),
    ("pasivo_capital", r"^pasivo total / capital social"),
    ("morosidad", r"^(cartera atrasada|creditos atrasados)( \(criterio sbs\))?\**\s*/ creditos directos( \(%\))?$"),
    ("refinanciados", r"^creditos refinanciados y reestructurados / creditos directos"),
    ("alto_riesgo", r"^cartera de alto riesgo / creditos directos"),
    ("provisiones", r"^provisiones / (cartera|creditos) atrasad"),
    ("gastos_adm", r"^gastos de administracion anualizad"),
    ("gastos_margen", r"^gastos de operacion"),
    ("ing_fin_activo", r"^ingresos financieros anualizados / activo productivo"),
    ("creditos_personal", r"^creditos directos / (personal|empleados)"),
    ("roe", r"^utilidad (neta )?anualizada (/|sobre) patrimonio"),
    ("roa", r"^utilidad (neta )?anualizada (/|sobre) activo"),
    ("liquidez_mn", r"^ratio de liquidez (en )?m\.? ?n"),
    ("liquidez_me", r"^ratio de liquidez (en )?m\.? ?e"),
    ("depositos_creditos", r"^depositos ?/ ?creditos directos"),
    ("adeudos_pasivo", r"^adeudos / pasivo total"),
]
COLUMNAS_INDICADORES = [n for n, _ in INDICADORES]


def nombre_columna(hoja: pd.DataFrame, fila_ini: int, fila_fin: int, col: int) -> str:
    """Une las celdas de texto de una columna del encabezado (a veces el nombre
    de la entidad ocupa dos filas, p. ej. 'CMAC' / 'Arequipa')."""
    partes = []
    for i in range(fila_ini, fila_fin):
        v = hoja.iat[i, col]
        if isinstance(v, str) and v.strip() and v.strip().upper() not in {"MN", "ME", "TOTAL"}:
            partes.append(v.strip())
    return re.sub(r"\s+", " ", " ".join(partes)).strip()


def es_total(nombre: str) -> bool:
    return limpiar(nombre).startswith("total")


def columnas_de_entidades(hoja: pd.DataFrame, ini: int, fin: int, desde: int = 1) -> list[int]:
    """Columnas con una entidad. Se saltan las de totales (p. ej. 'TOTAL CMAC'),
    pero se sigue leyendo después de ellas porque la Caja Metropolitana de Lima
    aparece entre el total de las CMAC y el total de cajas municipales. Tras un
    total seguido de varias columnas vacías, la tabla terminó."""
    cols, tras_total, vacias = [], False, 0
    for col in range(desde, hoja.shape[1]):
        nombre = nombre_columna(hoja, ini, fin, col)
        valido = (bool(nombre) and not re.fullmatch(r"[\d\-: ]+", nombre)
                  and "porcentaje" not in limpiar(nombre)
                  and limpiar(nombre) not in {"activo", "pasivo", "patrimonio", "empresas"})
        if not valido:
            vacias += 1
            if tras_total and vacias > 4:
                break
            continue
        vacias = 0
        if es_total(nombre):
            tras_total = True
            continue
        cols.append(col)
    return cols


def leer_indicadores(contenido: bytes) -> pd.DataFrame:
    hojas = pd.read_excel(io.BytesIO(contenido), sheet_name=None, header=None)
    hoja = None
    for h in hojas.values():
        textos = " ".join(limpiar(x) for x in h.iloc[:6, 0].tolist())
        if "indicadores financieros" in textos:
            hoja = h
            break
    if hoja is None:
        hoja = next(iter(hojas.values()))
    etiquetas = [limpiar(x) for x in hoja.iloc[:, 0].tolist()]
    fila_solv = next(i for i, e in enumerate(etiquetas) if e.startswith("solvencia"))
    fila_titulo = next(i for i, e in enumerate(etiquetas) if "indicadores financieros" in e)
    # El encabezado con los nombres está entre el título (y la fecha) y "SOLVENCIA".
    ini = fila_titulo + 1
    registros = {}
    for col in columnas_de_entidades(hoja, ini, fila_solv):
        registros[col] = {"entidad_sbs": nombre_columna(hoja, ini, fila_solv, col)}
    for i, etq in enumerate(etiquetas):
        for clave, patron in INDICADORES:
            if re.search(patron, etq):
                for col, reg in registros.items():
                    if clave not in reg:
                        reg[clave] = pd.to_numeric(hoja.iat[i, col], errors="coerce")
                break
    return pd.DataFrame(list(registros.values()))


def leer_balance(contenido: bytes) -> pd.DataFrame:
    hoja = pd.read_excel(io.BytesIO(contenido), sheet_name=0, header=None)
    # Las etiquetas suelen estar en la columna A, pero en algunos meses en la B.
    col_etq = next(c for c in range(3)
                   if any(limpiar(x) == "total activo" for x in hoja.iloc[:, c].tolist()))
    etiquetas = [limpiar(x) for x in hoja.iloc[:, col_etq].tolist()]
    # Fila de las sub-columnas MN / ME / TOTAL
    fila_sub = next(i for i in range(min(20, len(hoja)))
                    if sum(str(v).strip().upper() == "TOTAL" for v in hoja.iloc[i, col_etq + 1:]) >= 2)
    fila_act = next(i for i, e in enumerate(etiquetas) if e == "total activo")
    fila_pat = next((i for i, e in enumerate(etiquetas)
                     if e in ("patrimonio", "total patrimonio") and i > fila_act), None)
    filas = []
    for col in columnas_de_entidades(hoja, 4, fila_sub, desde=col_etq + 1):
        nombre = nombre_columna(hoja, 4, fila_sub, col)
        # La entidad ocupa tres columnas (MN, ME, TOTAL): se toma la de TOTAL.
        tot = next((c for c in range(col, min(col + 4, hoja.shape[1]))
                    if str(hoja.iat[fila_sub, c]).strip().upper() == "TOTAL"), None)
        if tot is None:
            continue
        filas.append({
            "entidad_sbs": nombre,
            "activo_total": pd.to_numeric(hoja.iat[fila_act, tot], errors="coerce"),
            "patrimonio": (pd.to_numeric(hoja.iat[fila_pat, tot], errors="coerce")
                           if fila_pat is not None else float("nan")),
        })
    return pd.DataFrame(filas)


def bajar(codigo: str, anio: int, mes: int, sesion: requests.Session) -> bytes | None:
    """Devuelve el Excel (desde la copia local si ya se bajó) o None si no existe."""
    local = DIR_XLS / f"{anio}{mes:02d}" / f"{codigo}.XLS"
    if local.exists() and local.stat().st_size > 0:
        return local.read_bytes()
    url = URL.format(anio=anio, mes=MESES[mes - 1], codigo=codigo, abrev=ABREV[mes - 1])
    for intento in range(4):
        try:
            r = sesion.get(url, headers=ENCABEZADOS, timeout=90)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(r.content)
            return r.content
        except requests.RequestException:
            time.sleep(3 * (intento + 1))
    return None


def procesar_mes(anio: int, mes: int) -> pd.DataFrame | None:
    sesion = requests.Session()
    partes = []
    for tipo, (cod_ind, cod_bal) in CUADROS.items():
        ind = bajar(cod_ind, anio, mes, sesion)
        if ind is None:
            if tipo == "Banco":           # el mes aún no se publica
                return None
            continue
        try:
            df = leer_indicadores(ind)
        except Exception as e:  # formato inesperado: se avisa y se sigue
            print(f"  ! {cod_ind} {anio}-{mes:02d}: no se pudo leer ({e})")
            continue
        bal = bajar(cod_bal, anio, mes, sesion)
        if bal is not None:
            try:
                df = unir_balance(df, leer_balance(bal))
            except Exception as e:
                print(f"  ! {cod_bal} {anio}-{mes:02d}: no se pudo leer el balance ({e})")
        df.insert(0, "tipo_sbs", tipo)
        partes.append(df)
    if not partes:
        return None
    out = pd.concat(partes, ignore_index=True)
    out.insert(0, "fecha", pd.Timestamp(anio, mes, 1) + pd.offsets.MonthEnd(0))
    return out


def clave_nombre(nombre: str) -> str:
    """Clave para cruzar el cuadro de indicadores con el balance del mismo mes."""
    t = limpiar(nombre).replace("censosud", "cencosud")   # errata en algunos cuadros
    t = re.sub(r"\(.*?\)|\d+/|\*+", " ", t)
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    t = re.sub(r"\b(b|banco|cmac|crac|cmcp|financiera|empresa|caja|rural|municipal|"
               r"de|del|la|el|s a|sa|peru|con|sucursales|en|exterior)\b", " ", t)
    return re.sub(r"\s+", "", t)


def unir_balance(ind: pd.DataFrame, bal: pd.DataFrame) -> pd.DataFrame:
    """Cruza indicadores y balance del mismo mes por nombre. Si el nombre no
    coincide exacto (p. ej. 'B. GNB HSBC Bank Perú' frente a 'B. GNB'), se acepta
    que una clave contenga a la otra."""
    claves_bal = {clave_nombre(n): i for i, n in enumerate(bal["entidad_sbs"])} if len(bal) else {}
    activos, patrimonios = [], []
    for nombre in ind["entidad_sbs"]:
        k = clave_nombre(nombre)
        i = claves_bal.get(k)
        if i is None:
            cand = [j for kb, j in claves_bal.items() if kb and k and (kb in k or k in kb)]
            i = cand[0] if len(cand) == 1 else None
        activos.append(bal["activo_total"].iat[i] if i is not None else float("nan"))
        patrimonios.append(bal["patrimonio"].iat[i] if i is not None else float("nan"))
    ind = ind.copy()
    activos = [a if pd.notna(a) and a > 0 else float("nan") for a in activos]
    ind["activo_total"] = activos
    ind["patrimonio"] = patrimonios
    return ind


def meses_a_procesar(desde: int | None) -> list[tuple[int, int]]:
    hoy = date.today()
    anio, mes = INICIO
    if desde and desde > anio:
        anio, mes = desde, 1
    lista = []
    while (anio, mes) <= (hoy.year, hoy.month):
        lista.append((anio, mes))
        mes += 1
        if mes == 13:
            anio, mes = anio + 1, 1
    return lista


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--desde", type=int, help="año inicial (por defecto, diciembre de 2010)")
    ap.add_argument("--actualizar", action="store_true", help="vuelve a procesar los meses ya guardados")
    ap.add_argument("--hilos", type=int, default=6, help="descargas en paralelo (por defecto 6)")
    args = ap.parse_args()

    previo = pd.DataFrame()
    if ARCHIVO.exists() and not args.actualizar:
        previo = pd.read_csv(ARCHIVO, parse_dates=["fecha"])
    hechos = set(previo["fecha"].dt.strftime("%Y%m")) if len(previo) else set()
    # El último mes guardado se vuelve a revisar: la SBS a veces corrige cifras.
    if hechos:
        hechos.discard(max(hechos))
    pendientes = [(a, m) for a, m in meses_a_procesar(args.desde) if f"{a}{m:02d}" not in hechos]
    print(f"Meses por procesar: {len(pendientes)}")

    nuevos = []
    with ThreadPoolExecutor(max_workers=args.hilos) as ex:
        for (a, m), df in zip(pendientes, ex.map(lambda x: procesar_mes(*x), pendientes)):
            if df is None:
                print(f"  {a}-{m:02d}: aún no publicado")
                continue
            print(f"  {a}-{m:02d}: {len(df)} entidades")
            nuevos.append(df)

    if not nuevos and len(previo):
        print("Sin meses nuevos.")
        return
    todo = pd.concat([previo] + nuevos, ignore_index=True) if len(previo) else pd.concat(nuevos, ignore_index=True)
    todo["fecha"] = pd.to_datetime(todo["fecha"])
    todo = (todo.drop_duplicates(["fecha", "tipo_sbs", "entidad_sbs"], keep="last")
                .sort_values(["fecha", "tipo_sbs", "entidad_sbs"]))
    columnas = ["fecha", "tipo_sbs", "entidad_sbs"] + COLUMNAS_INDICADORES + ["activo_total", "patrimonio"]
    for c in columnas:
        if c not in todo:
            todo[c] = float("nan")
    todo = todo[columnas]
    DIR_DATOS.mkdir(exist_ok=True)
    todo.to_csv(ARCHIVO, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    print(f"Guardado {ARCHIVO.name}: {len(todo)} filas, "
          f"{todo['fecha'].min():%Y-%m} a {todo['fecha'].max():%Y-%m}.")


if __name__ == "__main__":
    sys.exit(main())
