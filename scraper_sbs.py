"""
Descarga de las clasificaciones de riesgo publicadas por la SBS
===============================================================

Fuente: "Clasificaciones e Informes Semestrales de las Empresas Clasificadoras
de Riesgo" (SBS, Res. SBS N.° 18400-2010)
https://www.sbs.gob.pe/app/iece/paginas/MostrarResumenClasificaciones.aspx

La página publica, para cada semestre (marzo y septiembre desde 2012), la nota
que cada empresa clasificadora de riesgo (Apoyo & Asociados, Class & Asociados,
JCR LATAM, MicroRate, Moody's Local y PCR) le asigna a cada empresa del sistema
financiero y de seguros. Cada nota enlaza al PDF del informe semestral.

La web está protegida contra bots (Incapsula), así que una petición simple con
`requests` recibe una página vacía. Por eso se usa Selenium con un navegador real
(Chrome o Edge): el navegador resuelve la verificación y luego el script consulta
cada periodo, guarda el HTML y lo convierte en una tabla.

Uso:
    python scraper_sbs.py                     # descarga todos los periodos
    python scraper_sbs.py --desde 2020        # solo desde 2020
    python scraper_sbs.py --actualizar        # vuelve a descargar lo ya guardado
    python scraper_sbs.py --solo-procesar     # rehace el CSV con el HTML guardado
    python scraper_sbs.py --pdfs --tipo Banco # además baja los PDFs de los bancos

Curso: Formulación, Evaluación y Gestión de Proyectos
Integrantes: Arturo Moisés Becerra Delgado, Bruno Alessandro Solórzano Rivera,
             Carla Viviana García Galarza y Leonardo Félix Quesada Tinco
"""

from __future__ import annotations

import argparse
import random
import re
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
from bs4 import BeautifulSoup

URL = "https://www.sbs.gob.pe/app/iece/paginas/MostrarResumenClasificaciones.aspx"
ID_PERIODO = "ctl00_MainContent_DdlPeriodos"
NOMBRE_BOTON = "ctl00$MainContent$BtnConsultar"
ID_PANEL = "ctl00_MainContent_UpTblResumen"

BASE = Path(__file__).resolve().parent
DIR_DATOS = BASE / "data"
DIR_HTML = DIR_DATOS / "html"
DIR_PDF = DIR_DATOS / "pdfs"
ARCHIVO_CSV = DIR_DATOS / "clasificaciones_sbs.csv"
ARCHIVO_XLSX = DIR_DATOS / "clasificaciones_sbs.xlsx"

# Escala de fortaleza financiera (Res. SBS 18400-2010): A+ es la mejor, E- la peor.
ESCALA = ["E-", "E", "E+", "D-", "D", "D+", "C-", "C", "C+",
          "B-", "B", "B+", "A-", "A", "A+"]
NOTA_A_NUMERO = {nota: i + 1 for i, nota in enumerate(ESCALA)}  # E- = 1 ... A+ = 15

# Nombres cortos de las clasificadoras. Se busca por palabra clave porque la SBS
# ha cambiado los nombres con los años (p. ej. Equilibrium -> Moody's Local).
CLASIFICADORAS = [
    ("apoyo", "Apoyo & Asociados"),
    ("class", "Class & Asociados"),
    ("jcr", "JCR LATAM"),
    ("microrate", "MicroRate"),
    ("moody", "Moody's Local"),
    ("equilibrium", "Moody's Local"),
    ("pcr", "PCR"),
    ("pacific", "PCR"),
]

MESES = {"01": "Marzo", "02": "Septiembre"}


def nombre_corto(nombre: str) -> str:
    bajo = nombre.lower()
    for clave, corto in CLASIFICADORAS:
        if clave in bajo:
            return corto
    return nombre.strip()


def info_periodo(codigo: str) -> dict:
    """'202602' -> año 2026, semestre 2 (septiembre), fecha 2026-09-30."""
    anio, sem = int(codigo[:4]), codigo[4:]
    mes = 3 if sem == "01" else 9
    return {
        "periodo": codigo,
        "anio": anio,
        "mes": MESES.get(sem, sem),
        "fecha": pd.Timestamp(anio, mes, 1) + pd.offsets.MonthEnd(0),
        "etiqueta": f"{anio}-{'03' if sem == '01' else '09'}",
    }


# --------------------------------------------------------------------------- #
# 1. Descarga con Selenium
# --------------------------------------------------------------------------- #
def abrir_navegador(navegador: str, oculto: bool):
    """Abre Chrome o Edge. Selenium Manager descarga el driver automáticamente."""
    from selenium import webdriver

    errores = []
    orden = ["chrome", "edge"] if navegador == "auto" else [navegador]
    for nombre in orden:
        try:
            if nombre == "chrome":
                opciones = webdriver.ChromeOptions()
            else:
                opciones = webdriver.EdgeOptions()
            if oculto:
                opciones.add_argument("--headless=new")
            opciones.add_argument("--window-size=1400,900")
            opciones.add_argument("--disable-blink-features=AutomationControlled")
            opciones.add_experimental_option("excludeSwitches", ["enable-automation"])
            driver = (webdriver.Chrome(options=opciones) if nombre == "chrome"
                      else webdriver.Edge(options=opciones))
            print(f"Navegador: {nombre}{' (oculto)' if oculto else ''}")
            return driver
        except Exception as e:  # el navegador no está instalado o falló el driver
            errores.append(f"{nombre}: {str(e).splitlines()[0]}")
    sys.exit("No se pudo abrir Chrome ni Edge:\n  " + "\n  ".join(errores))


def esperar_formulario(driver, segundos: int = 60):
    """Espera a que pase la verificación anti-bots y aparezca el combo de periodos."""
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.support.ui import WebDriverWait

    return WebDriverWait(driver, segundos).until(
        EC.presence_of_element_located((By.ID, ID_PERIODO)))


def periodos_disponibles(driver) -> list[str]:
    from selenium.webdriver.support.ui import Select

    combo = Select(esperar_formulario(driver))
    return [o.get_attribute("value") for o in combo.options if o.get_attribute("value")]


def consultar_periodo(driver, codigo: str) -> str:
    """Selecciona un periodo, pulsa 'Consultar' y devuelve el HTML resultante."""
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import Select, WebDriverWait

    combo = esperar_formulario(driver)
    Select(combo).select_by_value(codigo)
    # La tabla está dentro de un UpdatePanel de ASP.NET: "Consultar" la reemplaza por
    # AJAX sin recargar la página. Se deja una marca dentro del panel y se espera a
    # que desaparezca (señal de que llegó la tabla nueva) y a que no quede AJAX pendiente.
    driver.execute_script(
        "document.getElementById(arguments[0])"
        ".insertAdjacentHTML('beforeend', '<span id=\"marca-scraper\"></span>');", ID_PANEL)
    driver.find_element(By.NAME, NOMBRE_BOTON).click()
    WebDriverWait(driver, 180, poll_frequency=1).until(lambda d: d.execute_script(
        "if (document.getElementById('marca-scraper')) return false;"
        "try { return !Sys.WebForms.PageRequestManager.getInstance()"
        ".get_isInAsyncPostBack(); } catch (e) { return true; }"))
    html = driver.page_source
    if f"codPeriodo={codigo}" not in html and "gridStyle" in html:
        raise RuntimeError(f"La tabla recibida no corresponde al periodo {codigo}")
    return html


def descargar(desde: int, hasta: int, actualizar: bool, navegador: str,
              oculto: bool) -> dict:
    DIR_HTML.mkdir(parents=True, exist_ok=True)
    driver = abrir_navegador(navegador, oculto)
    try:
        driver.get(URL)
        periodos = [p for p in periodos_disponibles(driver)
                    if desde <= int(p[:4]) <= hasta]
        if not periodos:
            sys.exit(f"No hay periodos publicados entre {desde} y {hasta}.")
        print(f"Periodos disponibles en el rango: {len(periodos)} "
              f"({periodos[-1]} a {periodos[0]})")
        for i, codigo in enumerate(periodos, 1):
            destino = DIR_HTML / f"{codigo}.html"
            etiqueta = info_periodo(codigo)["etiqueta"]
            if destino.exists() and not actualizar:
                print(f"[{i:>2}/{len(periodos)}] {etiqueta}: ya descargado")
                continue
            for intento in range(1, 4):
                try:
                    html = consultar_periodo(driver, codigo)
                    destino.write_text(html, encoding="utf-8")
                    filas = html.count('class="data"')
                    print(f"[{i:>2}/{len(periodos)}] {etiqueta}: {filas} entidades")
                    break
                except Exception as e:
                    print(f"[{i:>2}/{len(periodos)}] {etiqueta}: intento {intento} "
                          f"falló ({type(e).__name__}); reintentando...")
                    driver.get(URL)
                    time.sleep(3 * intento)
            else:
                print(f"    No se pudo descargar {etiqueta}; se omite.")
            time.sleep(random.uniform(1.0, 2.5))  # pausa para no saturar la web
        # Cookies de la sesión ya verificada: sirven para bajar los PDFs con requests.
        cookies = {c["name"]: c["value"] for c in driver.get_cookies()}
        cookies["__user_agent__"] = driver.execute_script("return navigator.userAgent")
        return cookies
    finally:
        driver.quit()


# --------------------------------------------------------------------------- #
# 2. Procesamiento del HTML -> tabla larga
# --------------------------------------------------------------------------- #
def parsear_html(html: str, codigo: str) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")
    grilla = soup.select_one("table.gridStyle")
    if grilla is None:
        return []
    filas = grilla.find_all("tr", recursive=False) or grilla.select(":scope > tbody > tr")
    encabezado = [c.get_text(" ", strip=True) for c in filas[0].find_all(["th", "td"], recursive=False)]
    clasificadoras = encabezado[2:]
    periodo = info_periodo(codigo)

    registros = []
    for fila in filas[1:]:
        if "data" not in (fila.get("class") or []):
            continue
        celdas = fila.find_all("td", recursive=False)
        tipo = celdas[0].get_text(strip=True)
        entidad = celdas[1].get_text(" ", strip=True)
        for nombre, celda in zip(clasificadoras, celdas[2:]):
            categoria = celda.select_one("td.categoria")
            if categoria is None:
                continue
            nota = categoria.get_text(strip=True)
            if not nota:
                continue
            enlace = categoria.find("a")
            url_pdf = enlace["href"] if enlace else ""
            consulta = parse_qs(urlparse(url_pdf).query) if url_pdf else {}
            icono = celda.select_one("td.cambio img")
            cambio = ""
            if icono is not None:
                src = icono.get("src", "").upper()
                cambio = "Subió" if "SUBIO" in src else "Bajó" if "BAJO" in src else ""
            registros.append({
                **periodo,
                "tipo_entidad": tipo,
                "entidad": entidad,
                "clasificadora": nombre_corto(nombre),
                "clasificadora_sbs": nombre,
                "nota": nota,
                "nota_num": NOTA_A_NUMERO.get(nota),
                "cambio": cambio,
                "cod_clasificadora": consulta.get("codClasificadora", [""])[0],
                "url_pdf": url_pdf,
            })
    return registros


def procesar() -> pd.DataFrame:
    archivos = sorted(DIR_HTML.glob("*.html"))
    if not archivos:
        sys.exit("No hay HTML descargados en data/html. Ejecute primero sin --solo-procesar.")
    registros = []
    for archivo in archivos:
        registros += parsear_html(archivo.read_text(encoding="utf-8"), archivo.stem)
    df = pd.DataFrame(registros)
    # Fecha de la última descarga (la del HTML más reciente); el dashboard la muestra.
    df["fecha_descarga"] = pd.Timestamp(max(a.stat().st_mtime for a in archivos), unit="s").date()
    df = df.sort_values(["fecha", "tipo_entidad", "entidad", "clasificadora"]).reset_index(drop=True)
    DIR_DATOS.mkdir(exist_ok=True)
    df.to_csv(ARCHIVO_CSV, index=False, encoding="utf-8-sig")
    try:
        with pd.ExcelWriter(ARCHIVO_XLSX) as xl:
            df.drop(columns=["clasificadora_sbs"]).to_excel(xl, sheet_name="Datos (formato largo)", index=False)
            ancho = df.pivot_table(index=["periodo", "etiqueta", "tipo_entidad", "entidad"],
                                   columns="clasificadora", values="nota", aggfunc="first")
            ancho.reset_index().to_excel(xl, sheet_name="Notas por clasificadora", index=False)
    except PermissionError:
        print(f"Aviso: no se pudo escribir {ARCHIVO_XLSX.name} (¿está abierto en Excel?).")

    sin_escala = sorted(set(df.loc[df["nota_num"].isna(), "nota"]))
    print(f"\nRegistros: {len(df):,} | periodos: {df['periodo'].nunique()} | "
          f"entidades: {df['entidad'].nunique()} | clasificadoras: {df['clasificadora'].nunique()}")
    if sin_escala:
        print(f"Notas fuera de la escala A+...E- (quedan sin valor numérico): {sin_escala}")
    print(f"Guardado en: {ARCHIVO_CSV.relative_to(BASE)} y {ARCHIVO_XLSX.relative_to(BASE)}")
    return df


# --------------------------------------------------------------------------- #
# 3. (Opcional) Descarga de los PDFs de los informes semestrales
# --------------------------------------------------------------------------- #
def descargar_pdfs(df: pd.DataFrame, cookies: dict, tipo: str | None,
                   entidad: str | None, desde: int) -> None:
    import requests

    sel = df[(df["url_pdf"] != "") & (df["anio"] >= desde)]
    if tipo:
        sel = sel[sel["tipo_entidad"].str.contains(tipo, case=False, regex=False)]
    if entidad:
        sel = sel[sel["entidad"].str.contains(entidad, case=False, regex=False)]
    print(f"\nPDFs a descargar: {len(sel):,}")

    sesion = requests.Session()
    sesion.headers["User-Agent"] = cookies.pop("__user_agent__", "Mozilla/5.0")
    sesion.cookies.update(cookies)
    nuevos = fallidos = 0
    for fila in sel.itertuples():
        carpeta = DIR_PDF / fila.etiqueta
        carpeta.mkdir(parents=True, exist_ok=True)
        limpio = re.sub(r"[^\w\-]+", "_", f"{fila.entidad}_{fila.clasificadora}").strip("_")
        destino = carpeta / f"{limpio}.pdf"
        if destino.exists():
            continue
        try:
            r = sesion.get(fila.url_pdf, timeout=60)
            if r.ok and r.content[:4] == b"%PDF":
                destino.write_bytes(r.content)
                nuevos += 1
            else:
                fallidos += 1
        except requests.RequestException:
            fallidos += 1
        time.sleep(random.uniform(0.5, 1.5))
    print(f"PDFs nuevos: {nuevos} | fallidos: {fallidos} | carpeta: {DIR_PDF.relative_to(BASE)}")
    if fallidos and not nuevos:
        print("La SBS rechazó las descargas directas. Puede abrir los PDFs desde el "
              "dashboard (columna 'Informe').")


def main() -> None:
    p = argparse.ArgumentParser(description="Descarga las clasificaciones de riesgo de la SBS.")
    p.add_argument("--desde", type=int, default=2000, help="Primer año a descargar")
    p.add_argument("--hasta", type=int, default=2100, help="Último año a descargar")
    p.add_argument("--actualizar", action="store_true", help="Vuelve a bajar periodos ya guardados")
    p.add_argument("--solo-procesar", action="store_true", help="No descarga; rehace el CSV")
    p.add_argument("--navegador", choices=["auto", "chrome", "edge"], default="auto")
    p.add_argument("--oculto", action="store_true", help="Navegador sin ventana (headless)")
    p.add_argument("--pdfs", action="store_true", help="Descarga también los PDFs")
    p.add_argument("--tipo", help="Con --pdfs: filtra por tipo de entidad (p. ej. Banco)")
    p.add_argument("--entidad", help="Con --pdfs: filtra por nombre de entidad")
    args = p.parse_args()

    cookies = {}
    if not args.solo_procesar:
        cookies = descargar(args.desde, args.hasta, args.actualizar, args.navegador, args.oculto)
    df = procesar()
    if args.pdfs:
        descargar_pdfs(df, cookies, args.tipo, args.entidad, args.desde)


if __name__ == "__main__":
    main()
