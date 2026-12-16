"""
Informe técnico en PDF
======================

Arma el informe técnico del proyecto con los datos de data/ y los resultados de
resultados/ (salidas de preparar_dataset.py y entrenar_modelos.py). Los números,
tablas y gráficos se leen de esos archivos, así que el informe se puede regenerar
cuando cambien los datos.

Uso:
    python generar_informe.py

Resultado: informe/Informe_Tecnico_Clasificacion_Riesgo_SBS.pdf
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

from preparar_dataset import ALIAS, columnas_financieras

BASE = Path(__file__).resolve().parent
DIR_RES = BASE / "resultados"
DIR_INF = BASE / "informe"
DIR_FIG = DIR_INF / "figuras"
SALIDA = DIR_INF / "Informe_Tecnico_Clasificacion_Riesgo_SBS.pdf"

INTEGRANTES = ["Arturo Moisés Becerra Delgado", "Bruno Alessandro Solórzano Rivera",
               "Carla Viviana García Galarza", "Leonardo Félix Quesada Tinco"]
URL_DASH = "https://clasificacion-riesgo-sbs.streamlit.app/"
URL_REPO = "https://github.com/Frozen444/clasificacion-riesgo-sbs"
TIPOS = ["Banco", "Financiera", "Caja Municipal", "Caja Rural"]
MODELOS = ["Persistencia", "Regresión logística", "Random Forest", "LightGBM", "Red neuronal (MLP)"]
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
         "septiembre", "octubre", "noviembre", "diciembre"]

AZUL, NARANJA, VERDE, AMBAR, ROJO, GRIS = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948", "#898781"
COLOR_MODELO = dict(zip(MODELOS, [GRIS, AZUL, VERDE, NARANJA, "#6250d6"]))
TINTA, TINTA2, GRILLA = "#0b0b0b", "#52514e", "#e1e0d9"

# ------------------------------------------------------------------ tipografía
FUENTES = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVu", str(FUENTES / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(FUENTES / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Italic", str(FUENTES / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu-Italic",
                              boldItalic="DejaVu-Bold")
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRILLA, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight",
})

E = {
    "cuerpo": ParagraphStyle("cuerpo", fontName="DejaVu", fontSize=9.5, leading=14, alignment=TA_JUSTIFY,
                             spaceAfter=6, textColor=colors.HexColor(TINTA)),
    "vineta": ParagraphStyle("vineta", fontName="DejaVu", fontSize=9.5, leading=13.5, leftIndent=14,
                             bulletIndent=4, spaceAfter=3, alignment=TA_JUSTIFY),
    "h1": ParagraphStyle("h1", fontName="DejaVu-Bold", fontSize=15, leading=19, spaceBefore=6, spaceAfter=10,
                         textColor=colors.HexColor("#0d366b")),
    "h2": ParagraphStyle("h2", fontName="DejaVu-Bold", fontSize=11.5, leading=15, spaceBefore=10, spaceAfter=6,
                         textColor=colors.HexColor("#1c5cab")),
    "leyenda": ParagraphStyle("leyenda", fontName="DejaVu-Italic", fontSize=8, leading=10.5,
                              textColor=colors.HexColor(TINTA2), spaceBefore=2, spaceAfter=10, alignment=TA_CENTER),
    "celda": ParagraphStyle("celda", fontName="DejaVu", fontSize=7.8, leading=9.8),
    "celda_b": ParagraphStyle("celda_b", fontName="DejaVu-Bold", fontSize=7.8, leading=9.8,
                              textColor=colors.white),
    "portada_t": ParagraphStyle("pt", fontName="DejaVu-Bold", fontSize=22, leading=28, alignment=TA_CENTER,
                                textColor=colors.HexColor("#0d366b")),
    "portada_s": ParagraphStyle("ps", fontName="DejaVu", fontSize=12, leading=17, alignment=TA_CENTER,
                                textColor=colors.HexColor(TINTA2)),
    "toc1": ParagraphStyle("toc1", fontName="DejaVu", fontSize=10, leading=16, leftIndent=10),
    "toc2": ParagraphStyle("toc2", fontName="DejaVu", fontSize=9, leading=13, leftIndent=26,
                           textColor=colors.HexColor(TINTA2)),
}


class Documento(SimpleDocTemplate):
    """Registra los títulos en el índice."""

    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
            nivel = 0 if f.style.name == "h1" else 1
            texto = f.getPlainText()
            clave = f"t{id(f)}"
            self.canv.bookmarkPage(clave)
            self.canv.addOutlineEntry(texto, clave, level=nivel, closed=nivel > 0)
            self.notify("TOCEntry", (nivel, texto, self.page, clave))


def pie(canv, doc):
    if doc.page == 1:
        return
    canv.saveState()
    canv.setFont("DejaVu", 7.5)
    canv.setFillColor(colors.HexColor(GRIS))
    canv.drawString(2 * cm, 1.2 * cm, "Predicción de clasificaciones de riesgo · Sistema financiero peruano")
    canv.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Página {doc.page}")
    canv.restoreState()


# -------------------------------------------------------------------- utilidades
def p(texto: str, estilo: str = "cuerpo") -> Paragraph:
    return Paragraph(texto, E[estilo])


def vinetas(items: list[str]) -> list[Paragraph]:
    return [Paragraph(t, E["vineta"], bulletText="•") for t in items]


def tabla(filas: list[list], anchos: list[float], encabezado: bool = True, resaltar: list[int] | None = None,
          chica: bool = False) -> Table:
    datos = []
    for i, f in enumerate(filas):
        estilo = E["celda_b"] if (encabezado and i == 0) else E["celda"]
        if chica:
            estilo = ParagraphStyle(estilo.name + "_ch", parent=estilo, fontSize=7, leading=8.6)
        datos.append([c if isinstance(c, Paragraph) else Paragraph(str(c), estilo) for c in f])
    t = Table(datos, colWidths=[a * cm for a in anchos], repeatRows=1 if encabezado else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c3c2b7")),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    if encabezado:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1c5cab")))
    for i in range(1 if encabezado else 0, len(filas)):
        if i % 2 == 0:
            st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f4f3ef")))
    for i in resaltar or []:
        st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#dbe9fb")))
    t.setStyle(TableStyle(st))
    return t


def figura(nombre: str, ancho_cm: float, leyenda: str) -> KeepTogether:
    ruta = DIR_FIG / f"{nombre}.png"
    img = Image(str(ruta))
    escala = ancho_cm * cm / img.imageWidth
    img.drawWidth, img.drawHeight = img.imageWidth * escala, img.imageHeight * escala
    return KeepTogether([img, p(leyenda, "leyenda")])


def f3(x) -> str:
    return "—" if pd.isna(x) else f"{x:.3f}"


def pct(x, dec=0) -> str:
    return "—" if pd.isna(x) else f"{100 * x:.{dec}f} %"


def guardar(fig, nombre):
    DIR_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(DIR_FIG / f"{nombre}.png")
    plt.close(fig)


def mes_texto(etq: str) -> str:
    return f"{MESES[int(etq[5:7]) - 1]} de {etq[:4]}"


def siguiente(etq: str) -> str:
    a, m = int(etq[:4]), int(etq[5:7])
    return f"{a + 1}-03" if m == 9 else f"{a}-09"


# ---------------------------------------------------------------------- figuras
def fig_arquitectura():
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.15, 6.2)
    ax.axis("off")

    def caja(x, y, w, h, texto, color, sub=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    fc=color + "22", ec=color, lw=1.2))
        ax.text(x + w / 2, y + h / 2 + (0.13 if sub else 0), texto, ha="center", va="center",
                fontsize=8.3, fontweight="bold", color=TINTA)
        if sub:
            ax.text(x + w / 2, y + h / 2 - 0.2, sub, ha="center", va="center", fontsize=6.8, color=TINTA2)

    def flecha(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=TINTA2, lw=1))

    caja(0.2, 5.1, 4.2, 0.9, "SBS · Clasificaciones semestrales", AZUL, "marzo y septiembre, desde 2012")
    caja(5.6, 5.1, 4.2, 0.9, "SBS · Boletín estadístico mensual", NARANJA, "indicadores y balance por empresa")
    caja(0.2, 3.75, 4.2, 0.85, "scraper_sbs.py", AZUL, "Selenium (página con anti-bots)")
    caja(5.6, 3.75, 4.2, 0.85, "descargar_financieros.py", NARANJA, "descarga directa de Excel, incremental")
    caja(2.2, 2.45, 5.6, 0.85, "preparar_dataset.py", VERDE,
         "cruce de nombres · corte temporal sin fuga · variables")
    caja(2.2, 1.2, 5.6, 0.85, "entrenar_modelos.py", "#6250d6",
         "5 modelos · ventana expansiva · métricas por tipo · pronóstico")
    caja(0.2, 0.0, 4.2, 0.8, "dashboard.py (Streamlit Cloud)", AMBAR, "se publica con cada cambio en GitHub")
    caja(5.6, 0.0, 4.2, 0.8, "generar_informe.py", AMBAR, "informe técnico en PDF")
    flecha(2.3, 5.1, 2.3, 4.6)
    flecha(7.7, 5.1, 7.7, 4.6)
    flecha(2.3, 3.75, 3.6, 3.3)
    flecha(7.7, 3.75, 6.4, 3.3)
    flecha(5.0, 2.45, 5.0, 2.05)
    flecha(4.0, 1.2, 2.3, 0.8)
    flecha(6.0, 1.2, 7.7, 0.8)
    ax.text(1.1, 2.2, "GitHub Actions\n(días 5 y 20):\ndescarga → dataset\n→ modelos → commit",
            ha="center", va="center", fontsize=6.6, color="#6250d6", style="italic")
    guardar(fig, "arquitectura")


def fig_linea_tiempo():
    fig, ax = plt.subplots(figsize=(8.2, 1.9))
    ax.set_xlim(-0.5, 13)
    ax.set_ylim(-1.4, 1.5)
    ax.axis("off")
    ax.plot([-0.3, 12.8], [0, 0], color=TINTA2, lw=1)
    marcas = [(0, "dic Y-1", "estados\nfinancieros\n(corte de t)", NARANJA),
              (3, "mar Y", "nota t\n(origen)", AZUL),
              (6, "jun Y", "estados\nfinancieros\nde t+1", GRIS),
              (9, "sep Y", "nota t+1\n(objetivo)", ROJO)]
    for x, etq, txt, c in marcas:
        ax.plot(x, 0, "o", color=c, ms=8)
        ax.text(x, 0.35, etq, ha="center", fontsize=8, fontweight="bold", color=TINTA)
        ax.text(x, -0.35, txt, ha="center", va="top", fontsize=7, color=TINTA2)
    ax.annotate("", xy=(3, 1.15), xytext=(-0.3, 1.15), arrowprops=dict(arrowstyle="-", color=VERDE, lw=3))
    ax.text(1.35, 1.32, "información que usa el modelo", ha="center", fontsize=7.2, color=VERDE)
    ax.annotate("", xy=(9, 1.15), xytext=(3.1, 1.15), arrowprops=dict(arrowstyle="-", color="#d6d4cc", lw=3))
    ax.text(6, 1.32, "no se usa (futuro respecto del origen)", ha="center", fontsize=7.2, color=GRIS)
    ax.text(11.2, 0.35, "horizonte: 1 semestre", ha="center", fontsize=7.5, color=TINTA2)
    guardar(fig, "linea_tiempo")


def fig_ventana(res):
    fig, ax = plt.subplots(figsize=(8.2, 2.4))
    etiquetas = [f"{a}-{m:02d}" for a in range(2012, 2027) for m in (3, 9)][:29]
    n = len(etiquetas)
    i_val = etiquetas.index(res["inicio_validacion"])
    i_pru = etiquetas.index(res["inicio_prueba"])
    i_fin = etiquetas.index(res["ultimo_origen_prueba"])
    filas = [i_val, i_val + 3, i_pru, i_pru + 6, i_fin]
    for k, s in enumerate(filas):
        y = len(filas) - k
        ax.barh(y, s, left=0, color=AZUL, height=0.55)
        ax.barh(y, 1, left=s, color=AMBAR if s < i_pru else ROJO, height=0.55)
        ax.text(s + 1.3, y, f"predice origen {etiquetas[s]}", va="center", fontsize=7, color=TINTA2)
    ax.set_yticks([])
    ax.set_xticks(range(0, n, 2))
    ax.set_xticklabels(etiquetas[::2], rotation=45, fontsize=6.5)
    ax.set_xlim(0, n + 5)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=AZUL, label="entrenamiento (orígenes anteriores)"),
                       Patch(color=AMBAR, label="validación (elige hiperparámetros)"),
                       Patch(color=ROJO, label="prueba (métricas finales)")],
              loc="upper left", fontsize=7, ncol=3, bbox_to_anchor=(0, 1.22))
    guardar(fig, "ventana_expansiva")


def fig_distribucion(ds):
    m = ds[ds["conjunto"] == "modelo"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.7))
    for ax, col, clases, cols in [
        (axes[0], "categoria_sig", ["A", "B", "C o menor"], [AZUL, AMBAR, ROJO]),
        (axes[1], "cambio_sig", ["Baja", "Mantiene", "Sube"], [ROJO, GRIS, AZUL])]:
        tab = pd.crosstab(m["tipo"], m[col]).reindex(index=TIPOS, columns=clases).fillna(0)
        tab = tab.div(tab.sum(axis=1), axis=0) * 100
        izq = np.zeros(len(tab))
        for c, color in zip(clases, cols):
            ax.barh(tab.index, tab[c], left=izq, color=color, label=c, height=0.6)
            for y, (l, v) in enumerate(zip(izq, tab[c])):
                if v >= 7:
                    ax.text(l + v / 2, y, f"{v:.0f}%", ha="center", va="center", fontsize=6.8, color="white")
            izq += tab[c].values
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3, fontsize=7)
        ax.grid(axis="y", visible=False)
    axes[0].set_title("Categoría en t+1", fontsize=8.5, pad=24)
    axes[1].set_title("Cambio de nota en t+1", fontsize=8.5, pad=24)
    axes[1].set_yticklabels([])
    fig.tight_layout()
    guardar(fig, "distribucion_objetivos")


def fig_comparacion(met):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0), sharey=True)
    for ax, obj, titulo in [(axes[0], "categoria", "Categoría en t+1"), (axes[1], "cambio", "Cambio de nota en t+1")]:
        g = met[met["objetivo"] == obj].set_index("modelo").reindex(MODELOS)
        y = np.arange(len(MODELOS))
        ax.barh(y, g["macro_f1"], color=[COLOR_MODELO[mo] for mo in MODELOS], height=0.6)
        ax.errorbar(g["macro_f1"], y, xerr=[g["macro_f1"] - g["macro_f1_ic_inf"],
                                            g["macro_f1_ic_sup"] - g["macro_f1"]],
                    fmt="none", ecolor=TINTA, elinewidth=1, capsize=2.5)
        for yy, v in zip(y, g["macro_f1"]):
            ax.text(0.02, yy, f"{v:.3f}", va="center", fontsize=7, color="white", fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels(MODELOS)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.05)
        ax.set_title(titulo, fontsize=8.5)
        ax.set_xlabel("Macro-F1 (IC 95 %)")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    guardar(fig, "comparacion_modelos")


def fig_por_tipo(mt, obj, nombre):
    g = mt[mt["objetivo"] == obj]
    fig, ax = plt.subplots(figsize=(8.2, 2.8))
    ancho = 0.16
    x = np.arange(len(TIPOS))
    for k, mo in enumerate(MODELOS):
        v = g[g["modelo"] == mo].set_index("tipo").reindex(TIPOS)["macro_f1"]
        ax.bar(x + (k - 2) * ancho, v, ancho, color=COLOR_MODELO[mo], label=mo)
    n = g[g["modelo"] == "Persistencia"].set_index("tipo").reindex(TIPOS)["n"]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}\n(n = {int(k)})" for t, k in zip(TIPOS, n)])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro-F1")
    ax.legend(ncol=5, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    ax.grid(axis="x", visible=False)
    guardar(fig, nombre)


def fig_por_semestre(ms, obj, mejor, nombre):
    g = ms[ms["objetivo"] == obj]
    fig, ax = plt.subplots(figsize=(8.2, 2.5))
    for mo in MODELOS:
        s = g[g["modelo"] == mo]
        destacado = mo in (mejor, "Persistencia")
        ax.plot(s["etiqueta"], s["macro_f1"], marker="o", ms=3 if destacado else 0,
                lw=1.8 if destacado else 0.8, color=COLOR_MODELO[mo], alpha=1 if destacado else 0.45,
                ls="--" if mo == "Persistencia" else "-", label=mo)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro-F1")
    ax.tick_params(axis="x", rotation=60, labelsize=6.5)
    ax.legend(ncol=5, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    guardar(fig, nombre)


def fig_confusion(cm, obj, modelo, clases, nombre):
    g = cm[(cm["objetivo"] == obj) & (cm["modelo"] == modelo)]
    mat = g.pivot(index="real", columns="prediccion", values="n").reindex(index=clases, columns=clases).fillna(0)
    pct_f = mat.div(mat.sum(axis=1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    ax.imshow(pct_f.values, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(clases)):
        for j in range(len(clases)):
            v = pct_f.values[i, j]
            ax.text(j, i, f"{int(mat.values[i, j])}\n({v * 100:.0f}%)", ha="center", va="center", fontsize=7.5,
                    color="white" if v > 0.55 else TINTA)
    ax.set_xticks(range(len(clases)))
    ax.set_xticklabels(clases)
    ax.set_yticks(range(len(clases)))
    ax.set_yticklabels(clases)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.grid(False)
    ax.set_title(modelo, fontsize=8.5)
    guardar(fig, nombre)


NOMBRES = {
    "nota": "Nota actual", "nota_t1": "Nota t-1", "nota_t2": "Nota t-2", "delta_1": "Cambio de nota (1 sem.)",
    "delta_2": "Cambio de nota (2 sem.)", "n_clasificadoras": "N.° de clasificadoras",
    "dispersion": "Discrepancia entre clasificadoras", "subio_t": "Alguna subió en t", "bajo_t": "Alguna bajó en t",
    "semestres_igual": "Semestres con la misma nota", "rcg": "Ratio de capital global",
    "pasivo_capital": "Pasivo / capital y reservas", "morosidad": "Morosidad", "alto_riesgo_u": "Cartera alto riesgo",
    "provisiones": "Provisiones / atrasados", "gastos_adm": "Gastos administrativos", "gastos_margen": "Gastos op. / margen",
    "ing_fin_activo": "Ingresos fin. / activo prod.", "roe": "ROE", "roa": "ROA", "liquidez_mn": "Liquidez MN",
    "liquidez_me": "Liquidez ME", "log_activo": "Tamaño (log activo)", "patrimonio_activo": "Patrimonio / activo",
    "log_creditos_personal": "Créditos por empleado", "crec_activo_12": "Crecimiento del activo 12m",
    "pct_tamano": "Percentil de tamaño", "tipo_Banco": "Es banco", "tipo_Financiera": "Es financiera",
    "tipo_Caja Municipal": "Es caja municipal", "tipo_Caja Rural": "Es caja rural",
}
SUF = {"_d6": " (Δ 6m)", "_d12": " (Δ 12m)", "_vol12": " (volatilidad)", "_pend12": " (tendencia)",
       "_rel": " (vs. mediana del tipo)"}


def nombre_var(v):
    for s, t in SUF.items():
        if v.endswith(s):
            return NOMBRES.get(v[: -len(s)], v[: -len(s)]) + t
    return NOMBRES.get(v, v)


def fig_importancia(imp, obj, modelo, nombre):
    g = imp[(imp["objetivo"] == obj) & (imp["modelo"] == modelo)].sort_values("importancia", ascending=False).head(15)
    g = g.iloc[::-1]
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    ax.barh([nombre_var(v) for v in g["variable"]], g["importancia"] * 100, color=COLOR_MODELO[modelo])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.tick_params(axis="y", labelsize=6.8)
    ax.grid(axis="y", visible=False)
    ax.set_title(modelo, fontsize=8.5)
    guardar(fig, nombre)


# ------------------------------------------------------------------------ main
def main() -> None:
    res = json.loads((DIR_RES / "resumen.json").read_text(encoding="utf-8"))
    met = pd.read_csv(DIR_RES / "metricas.csv", encoding="utf-8-sig")
    mt = pd.read_csv(DIR_RES / "metricas_por_tipo.csv", encoding="utf-8-sig")
    ms = pd.read_csv(DIR_RES / "metricas_por_semestre.csv", encoding="utf-8-sig")
    cm_ = pd.read_csv(DIR_RES / "matrices_confusion.csv", encoding="utf-8-sig")
    imp = pd.read_csv(DIR_RES / "importancia_variables.csv", encoding="utf-8-sig")
    hip = pd.read_csv(DIR_RES / "hiperparametros.csv", encoding="utf-8-sig")
    pron = pd.read_csv(DIR_RES / "pronostico.csv", encoding="utf-8-sig")
    ds = pd.read_csv(BASE / "data" / "dataset_modelo.csv", encoding="utf-8-sig")
    fin = pd.read_csv(BASE / "data" / "financieros_sbs.csv", encoding="utf-8-sig", parse_dates=["fecha"])
    notas = pd.read_csv(BASE / "data" / "clasificaciones_sbs.csv", encoding="utf-8-sig")
    mapeo = pd.read_csv(BASE / "data" / "mapeo_entidades.csv", encoding="utf-8-sig")

    m = ds[ds["conjunto"] == "modelo"]
    obj_c, obj_m = res["objetivos"]["categoria"], res["objetivos"]["cambio"]
    mejor_c, mejor_m = obj_c["mejor_modelo"], obj_m["mejor_modelo"]
    Mc = met[met["objetivo"] == "categoria"].set_index("modelo")
    Mm = met[met["objetivo"] == "cambio"].set_index("modelo")

    fig_arquitectura()
    fig_linea_tiempo()
    fig_ventana(res)
    fig_distribucion(ds)
    fig_comparacion(met)
    fig_por_tipo(mt, "categoria", "por_tipo_categoria")
    fig_por_tipo(mt, "cambio", "por_tipo_cambio")
    fig_por_semestre(ms, "categoria", mejor_c, "semestre_categoria")
    fig_por_semestre(ms, "cambio", mejor_m, "semestre_cambio")
    fig_confusion(cm_, "categoria", "Persistencia", obj_c["clases"], "cm_cat_persistencia")
    fig_confusion(cm_, "categoria", mejor_c, obj_c["clases"], "cm_cat_mejor")
    fig_confusion(cm_, "cambio", "Persistencia", obj_m["clases"], "cm_cam_persistencia")
    fig_confusion(cm_, "cambio", mejor_m, obj_m["clases"], "cm_cam_mejor")
    con_imp = [mo for mo in ("LightGBM", "Random Forest", "Regresión logística") if mo in set(imp["modelo"])]
    imp_c = mejor_c if mejor_c in con_imp else con_imp[0]
    imp_m = mejor_m if mejor_m in con_imp else con_imp[0]
    fig_importancia(imp, "categoria", imp_c, "imp_categoria")
    fig_importancia(imp, "cambio", imp_m, "imp_cambio")

    # ------------------------------------------------------------- cifras base
    n_notas = len(notas)
    n_periodos = notas["periodo"].nunique()
    per_ini, per_fin = notas["etiqueta"].min(), notas["etiqueta"].max()
    n_fin = len(fin)
    fin_ini, fin_fin = fin["fecha"].min(), fin["fecha"].max()
    transic = pd.crosstab(m["categoria_t"], m["categoria_sig"]).reindex(
        index=obj_c["clases"], columns=obj_c["clases"]).fillna(0).astype(int)
    n_cambio_cat = int((m["categoria_t"] != m["categoria_sig"]).sum())
    dist_m = m["cambio_sig"].value_counts()
    info_p = res["pronostico"]
    destino = siguiente(info_p["origen"])
    modelos4 = [mo for mo in MODELOS if mo != "Persistencia"]
    sens_m = max(modelos4, key=lambda mo: Mm.at[mo, "aciertos_en_cambios"])     # modelo más sensible
    sens_c = max(modelos4, key=lambda mo: Mc.at[mo, "aciertos_en_cambios"])
    rango_m = (min(Mm.loc[modelos4, "macro_f1"]), max(Mm.loc[modelos4, "macro_f1"]))
    supera_c = [mo for mo in modelos4 if Mc.at[mo, "macro_f1"] > Mc.at["Persistencia", "macro_f1"]]
    todos_superan_m = all(Mm.at[mo, "macro_f1"] > Mm.at["Persistencia", "macro_f1"] for mo in modelos4)

    hist = []
    # ------------------------------------------------------------------ portada
    hist += [Spacer(1, 3.2 * cm),
             p("Predicción de las clasificaciones de riesgo de las entidades del sistema financiero peruano",
               "portada_t"),
             Spacer(1, 0.6 * cm),
             p("Bancos, financieras, cajas municipales y cajas rurales · 2012–" + per_fin[:4], "portada_s"),
             Spacer(1, 0.4 * cm),
             p("Informe técnico", "portada_s"),
             Spacer(1, 2.2 * cm),
             p("Curso: Formulación, Evaluación y Gestión de Proyectos", "portada_s"),
             Spacer(1, 0.8 * cm),
             p("<b>Integrantes</b>", "portada_s")]
    hist += [p(n, "portada_s") for n in INTEGRANTES]
    hoy = date.today()
    hist += [Spacer(1, 2.2 * cm), p(f"Lima, {MESES[hoy.month - 1]} de {hoy.year}", "portada_s"),
             Spacer(1, 0.4 * cm),
             p(f"Dashboard: {URL_DASH}<br/>Repositorio: {URL_REPO}", "portada_s"),
             PageBreak()]

    # -------------------------------------------------------------------- índice
    toc = TableOfContents()
    toc.levelStyles = [E["toc1"], E["toc2"]]
    hist += [Paragraph("Contenido", ParagraphStyle("contenido", parent=E["h1"])), toc, PageBreak()]

    # --------------------------------------------------------- resumen ejecutivo
    sup_c = Mc.at[mejor_c, "prob_supera_persistencia"]
    hist += [p("Resumen ejecutivo", "h1"),
             p(f"Este proyecto construye un sistema predictivo de la clasificación de riesgo (fortaleza "
               f"financiera) del semestre siguiente para las cuatro tipologías de entidades de depósito y "
               f"crédito del Perú. Integra la serie histórica oficial de clasificaciones de la SBS "
               f"({n_periodos} semestres, de {mes_texto(per_ini)} a {mes_texto(per_fin)}; {n_notas:,} notas) "
               f"con los indicadores financieros mensuales que la propia SBS publica por empresa "
               f"({n_fin:,} registros entidad-mes, de {MESES[fin_ini.month - 1]} de {fin_ini.year} a "
               f"{MESES[fin_fin.month - 1]} de {fin_fin.year}).".replace(",", " ")),
             p(f"La base de modelamiento tiene {res['filas_modelo']} observaciones entidad-semestre de "
               f"{res['entidades']} entidades y {res['variables']} variables. Se predicen dos objetivos: la "
               f"categoría de la nota en t+1 (A, B o C o menor) y la dirección del cambio de nota "
               f"(baja, se mantiene o sube). Se comparan cuatro modelos (regresión logística multinomial, "
               f"Random Forest, LightGBM y una red neuronal MLP) contra una línea base de persistencia, con "
               f"validación de ventana expansiva por semestre ({res['semestres_prueba']} semestres de prueba, "
               f"de {res['inicio_prueba']} a {res['ultimo_origen_prueba']})."),
             ]
    hist += vinetas([
        f"<b>Categoría en t+1:</b> la clasificación es muy persistente: solo {n_cambio_cat} de "
        f"{len(m)} observaciones ({n_cambio_cat / len(m) * 100:.1f} %) cambian de categoría. La persistencia logra "
        f"un macro-F1 de {f3(Mc.at['Persistencia', 'macro_f1'])} y "
        + ("ningún modelo la supera en esa métrica" if not supera_c else f"solo {', '.join(supera_c)} la supera")
        + f" (el modelo elegido, {mejor_c}, obtiene {f3(Mc.at[mejor_c, 'macro_f1'])}; IC 95 %: "
        f"{f3(Mc.at[mejor_c, 'macro_f1_ic_inf'])}–{f3(Mc.at[mejor_c, 'macro_f1_ic_sup'])}). Lo que sí aportan los "
        f"modelos son probabilidades mucho mejor calibradas (log-loss {f3(Mc.at[mejor_c, 'log_loss'])} frente a "
        f"{f3(Mc.at['Persistencia', 'log_loss'])}; ROC-AUC {f3(Mc.at[mejor_c, 'roc_auc'])} frente a "
        f"{f3(Mc.at['Persistencia', 'roc_auc'])}), útiles para graduar el riesgo de un cambio de categoría.",
        f"<b>Cambio de nota en t+1:</b> el {dist_m.get('Mantiene', 0) / len(m) * 100:.0f} % de los casos "
        f"mantiene la nota. Aquí " + ("los cuatro modelos superan" if todos_superan_m else "los modelos superan")
        + f" a la persistencia: macro-F1 de {rango_m[0]:.3f} a {rango_m[1]:.3f} frente a "
        f"{f3(Mm.at['Persistencia', 'macro_f1'])}, con probabilidad bootstrap de superarla de "
        f"{pct(Mm.at[mejor_m, 'prob_supera_persistencia'])} para el modelo elegido ({mejor_m}). Hay una disyuntiva "
        f"clara: {mejor_m} es conservador (anticipa el {pct(Mm.at[mejor_m, 'aciertos_en_cambios'])} de las subidas "
        f"y bajadas con {pct(Mm.at[mejor_m, 'falsas_alarmas'], 1)} de falsas alarmas), mientras que {sens_m} "
        f"anticipa el {pct(Mm.at[sens_m, 'aciertos_en_cambios'])} a costa de "
        f"{pct(Mm.at[sens_m, 'falsas_alarmas'])} de falsas alarmas.",
        "Para la categoría pesa sobre todo la historia de la nota (nivel actual y de los dos semestres "
        "previos) y el tamaño; para anticipar cambios pesan las tendencias de la cartera de alto riesgo, la "
        "rentabilidad (ROA, ROE) y la solvencia, más que la propia nota.",
        f"El sistema se actualiza solo: GitHub Actions descarga cada mes los nuevos indicadores, reentrena "
        f"los modelos y el dashboard ({URL_DASH}) muestra el pronóstico para {destino}.",
    ])
    hist.append(PageBreak())

    # --------------------------------------------------------------- 1. objetivo
    hist += [p("1. Introducción y objetivo", "h1"),
             p("Las clasificaciones de riesgo de las entidades del sistema financiero resumen, en una escala de "
               "A+ a E-, la opinión de las empresas clasificadoras sobre su fortaleza financiera. La SBS exige "
               "que cada entidad cuente con al menos dos clasificaciones semestrales (Res. SBS N.° 18400-2010) y "
               "publica todas las notas vigentes. Anticipar una rebaja (o una mejora) tiene valor para "
               "depositantes, inversionistas, el propio supervisor y las áreas de riesgo de las entidades."),
             p("<b>Objetivo general.</b> Desarrollar un sistema de aprendizaje automático (machine learning) que prediga la "
               "clasificación de riesgo del semestre siguiente de bancos, financieras, cajas municipales y cajas "
               "rurales a partir de datos históricos oficiales."),
             p("<b>Objetivos específicos.</b>")]
    hist += vinetas([
        "Extraer y depurar la serie histórica de clasificaciones de la SBS desde marzo de 2012.",
        "Integrar una base complementaria de variables financieras oficial, mensual y con cobertura de las "
        "cuatro tipologías, alineada en el tiempo para evitar fuga de datos.",
        "Construir variables rezagadas, de tendencia, de volatilidad y ratios relativos.",
        "Entrenar, validar y comparar al menos cuatro modelos (lineal, ensambles de árboles y red neuronal) "
        "con un esquema de validación temporal y métricas adecuadas al desbalance.",
        "Analizar el desempeño por tipo de entidad, publicar los resultados en un dashboard que se actualiza "
        "automáticamente y documentar las limitaciones prácticas.",
    ])

    # ----------------------------------------------------------------- 2. fuentes
    cob = (m.groupby("tipo").agg(entidades=("entidad", "nunique"), obs=("entidad", "size"))
           .reindex(TIPOS))
    hist += [p("2. Fuentes de datos", "h1"),
             p("2.1 Base principal: clasificaciones de riesgo", "h2"),
             p(f"Fuente: SBS, <i>Clasificaciones e Informes Semestrales de las Empresas Clasificadoras de "
               f"Riesgo</i> (Resumen de Clasificaciones). Se descargaron los {n_periodos} periodos semestrales "
               f"(marzo y septiembre) de {per_ini[:4]} a {per_fin[:4]}, para los 13 tipos de entidad y las 6 "
               f"clasificadoras (Apoyo &amp; Asociados, Moody's Local, PCR, Class &amp; Asociados, JCR LATAM y "
               f"MicroRate). La página está protegida contra bots, por lo que la descarga usa un navegador real "
               f"controlado con Selenium. Para el modelo se usan los cuatro tipos solicitados."),
             p("2.2 Base complementaria: indicadores financieros de la SBS", "h2"),
             p("Se eligió el <b>Boletín Estadístico del Sistema Financiero de la SBS</b>, que publica cada mes, "
               "en Excel, cuadros con la información de cada empresa supervisada. Se usan dos cuadros por "
               "tipología:")]
    hist.append(tabla([
        ["Tipología", "Indicadores financieros", "Balance general", "Entidades / obs. en el modelo"],
        ["Bancos (banca múltiple)", "B-2401", "B-2201", f"{cob.at['Banco', 'entidades']} / {cob.at['Banco', 'obs']}"],
        ["Empresas financieras", "B-3301", "B-3101", f"{cob.at['Financiera', 'entidades']} / {cob.at['Financiera', 'obs']}"],
        ["Cajas municipales", "C-1301", "C-1101", f"{cob.at['Caja Municipal', 'entidades']} / {cob.at['Caja Municipal', 'obs']}"],
        ["Cajas rurales", "C-2301", "C-2101", f"{cob.at['Caja Rural', 'entidades']} / {cob.at['Caja Rural', 'obs']}"],
    ], [4.2, 3.6, 3.2, 5.0]))
    hist.append(p("Tabla 1. Cuadros de la SBS usados como base complementaria. El tipo de entidad es el "
                  "que tenía la entidad en cada mes (p. ej. Compartamos figura como financiera hasta 2024).",
                  "leyenda"))
    hist += [p("<b>Justificación de la elección.</b>")]
    hist += vinetas([
        "<b>Rigor institucional:</b> es la información que las entidades reportan a su supervisor, auditada y "
        "con definiciones homogéneas (Glosario de Términos e Indicadores Financieros de la SBS). Es la misma "
        "información que analizan las clasificadoras.",
        "<b>Periodicidad:</b> mensual y disponible desde antes de 2012, lo que permite construir tendencias y "
        "volatilidades de 6 y 12 meses antes de cada clasificación. Se usaron "
        f"{fin['fecha'].dt.to_period('M').nunique()} meses.",
        "<b>Cobertura:</b> cubre las cuatro tipologías con el mismo esquema (solvencia, calidad de activos, "
        "eficiencia y gestión, rentabilidad y liquidez), además del balance para medir el tamaño.",
        "<b>Accesibilidad:</b> los archivos se descargan sin navegador, lo que permite la actualización "
        "automática mensual.",
        "<b>Alternativas descartadas:</b> el BCRP publica principalmente agregados por tipo de institución, no "
        "por empresa; la SMV solo cubre a las entidades emisoras de valores, que son una minoría de las cajas "
        "y financieras. Ambas sirven como contexto, pero no como base por entidad.",
    ])

    # ------------------------------------------------------------ 3. arquitectura
    hist += [PageBreak(), p("3. Arquitectura de datos", "h1"),
             figura("arquitectura", 15.5, "Figura 1. Arquitectura de datos y flujo de procesamiento."),
             p("El proyecto se organiza en scripts independientes y reproducibles; cada uno lee las salidas del "
               "anterior y escribe archivos CSV versionados en GitHub:")]
    hist.append(tabla([
        ["Etapa", "Script", "Salida"],
        ["Extracción (clasificaciones)", "scraper_sbs.py", "data/clasificaciones_sbs.csv"],
        ["Extracción (financieros)", "descargar_financieros.py", "data/financieros_sbs.csv"],
        ["Limpieza, integración y variables", "preparar_dataset.py", "data/dataset_modelo.csv, data/mapeo_entidades.csv"],
        ["Entrenamiento y evaluación", "entrenar_modelos.py", "resultados/*.csv, resultados/resumen.json"],
        ["Reporte", "generar_informe.py", "informe/*.pdf"],
        ["Visualización", "dashboard.py", "Streamlit Community Cloud"],
    ], [5.0, 4.2, 6.8]))
    hist.append(p("Tabla 2. Etapas del flujo y archivos que producen.", "leyenda"))
    hist += [p("<b>Actualización automática.</b> Una tarea de GitHub Actions corre los días 5 y 20 de cada mes: "
               "descarga los meses nuevos del boletín, rehace el dataset, reentrena los modelos y sube los "
               "resultados al repositorio; Streamlit Community Cloud vuelve a publicar el dashboard en el mismo "
               "enlace. La descarga de clasificaciones no puede correr en GitHub porque la página de la SBS "
               "bloquea a los navegadores sin pantalla; cada semestre un integrante ejecuta el scraper y, al subir "
               "el CSV, la tarea reentrena los modelos.")]

    # ----------------------------------------------------- 4. limpieza e integración
    renombres = [
        ["BBVA", "B. Continental → B. BBVA Perú"],
        ["Banco Pichincha", "B. Financiero → B. Pichincha"],
        ["Alfin Banco", "B. Azteca Perú → Alfin Banco"],
        ["Banco GNB", "HSBC Bank Perú → B. GNB"],
        ["Bancom", "B. De Comercio → BANCOM"],
        ["Compartamos Banco", "Financiera Crear → Compartamos Financiera → Compartamos Banco"],
        ["Banco Efectiva", "Financiera Efectiva → B. Efectiva"],
        ["Santander Consumer", "Crediscotia Financiera → Financiera Santander Consumer → Santander Consumer Bank"],
        ["InFinance XP", "Financiera UNO → Financiera Oh! → InFinance XP"],
        ["Financiera Qapaq", "Financiera Universal → Financiera Qapaq"],
        ["Financiera Credinka", "Financiera Nueva Visión → Financiera Credinka"],
        ["CRAC Cencosud Scotia", "B. Cencosud → CRAC CAT → CRAC Cencosud Scotia"],
        ["CRAC Raíz", "CRAC Chavín → CRAC Raíz"],
    ]
    hist += [PageBreak(), p("4. Limpieza e integración", "h1"),
             p("4.1 Clasificaciones", "h2")]
    hist += vinetas([
        "Se conservan las cuatro tipologías solicitadas y se descartan las notas retiradas (RET) o vacías.",
        "Cada nota se convierte a la escala ordinal 1 (E-) – 15 (A+). Si una clasificadora aparece dos veces "
        "para la misma entidad y semestre, se promedia.",
        "<b>Nota de consenso:</b> mediana de las clasificadoras vigentes en el semestre, redondeada hacia abajo "
        "ante empates (criterio prudencial). Se guardan también el número de clasificadoras y la discrepancia "
        "(nota máxima menos mínima).",
    ])
    hist += [p("4.2 Indicadores financieros", "h2")]
    hist += vinetas([
        "Los cuadros cambian de formato con los años: nombres de entidades repartidos en dos filas, etiquetas "
        "distintas para el mismo indicador (p. ej. <i>Cartera Atrasada</i> pasó a <i>Créditos Atrasados "
        "(criterio SBS)</i>), columnas de totales intercaladas (la Caja Metropolitana de Lima aparece después "
        "del total de las CMAC) y la columna de etiquetas desplazada en algunos meses. El lector identifica "
        "cada indicador con expresiones regulares sobre el texto normalizado y descarta los totales.",
        "Se estandarizan 16 indicadores: ratio de capital global, pasivo/capital, morosidad, refinanciados, "
        "cartera de alto riesgo, provisiones/atrasados, gastos administrativos, gastos operativos/margen, "
        "ingresos financieros/activo productivo, créditos por empleado, ROE, ROA, liquidez MN y ME, "
        "depósitos/créditos y adeudos/pasivo; del balance se toman el activo total y el patrimonio.",
        "La cartera de alto riesgo (atrasada + refinanciada y reestructurada) la reportan solo las cajas; para "
        "bancos y financieras se reconstruye sumando ambos indicadores, para que sea comparable. Los "
        "indicadores que solo existen para las cajas (depósitos/créditos y adeudos/pasivo) no entran al modelo.",
        "Valores no numéricos o activos iguales a cero se tratan como faltantes. Los valores extremos (p. ej. "
        "ratios de capital de 300 % en entidades nuevas) se recortan a los percentiles 1 y 99 de cada ventana "
        "de entrenamiento en los modelos sensibles a la escala.",
    ])
    hist += [p("4.3 Cruce de entidades entre ambas bases", "h2"),
             p("La página de clasificaciones muestra a cada entidad con su razón social actual, mientras que los "
               "cuadros financieros usan el nombre vigente en cada mes. Se construyó una tabla de equivalencias "
               f"({len(ALIAS)} entidades) verificando las fechas en que aparece cada nombre. Los cambios de razón "
               "social o de tipo de entidad más relevantes son:")]
    hist.append(tabla([["Entidad (nombre actual)", "Nombres en los cuadros de la SBS"]] + renombres, [4.5, 11.5]))
    excl = sorted(set(ds.loc[ds["conjunto"] == "modelo", "entidad"]))
    hist.append(p("Tabla 3. Principales cambios de nombre detectados en el cruce. El detalle completo está en "
                  "data/mapeo_entidades.csv.", "leyenda"))
    hist += [p("Quedan fuera Agrobanco, COFIDE y el Banco de la Nación, que no forman parte de la banca múltiple y "
               "no figuran en los cuadros B-2401/B-2201, y los semestres en que una entidad aún no aparecía en el "
               f"boletín. En total, {len(excl)} entidades tienen ambas bases.")]
    hist += [p("4.4 Alineación temporal y prevención de fuga de datos", "h2"),
             p("Las clasificaciones de marzo se sustentan en los estados financieros a diciembre del año anterior y "
               "las de septiembre en los de junio. Para cada semestre de origen t el modelo solo usa (i) las notas "
               "publicadas hasta t y (ii) los indicadores hasta el mes de corte de t. El objetivo es la nota de "
               "t+1, que se publica seis meses después y se basa en estados financieros que el modelo no ve."),
             figura("linea_tiempo", 15.5, "Figura 2. Ejemplo de alineación temporal para un origen en marzo del año Y."),
             p("Además: las variables relativas (frente a la mediana del tipo) se calculan con las entidades del "
               "mismo mes; la imputación, el recorte de extremos, la estandarización y los pesos de clase se "
               "estiman solo con la ventana de entrenamiento de cada iteración; y la dirección del cambio se mide "
               "con las clasificadoras presentes en ambos semestres, para que la entrada o salida de una "
               "clasificadora no se confunda con un cambio de nota.")]

    # ----------------------------------------------------------- 5. variables
    cols_fin = columnas_financieras()
    hist += [p("5. Ingeniería de características", "h1"),
             p(f"Se construyeron {res['variables']} variables, agrupadas así:")]
    hist.append(tabla([
        ["Grupo", "Variables", "Qué captura"],
        ["Historia de la nota", "nota actual, nota t-1 y t-2, cambio a 1 y 2 semestres, semestres con la "
         "misma nota, n.° de clasificadoras, discrepancia, alguna subió/bajó en t", "Persistencia e inercia "
         "de la nota; señales de cambio en curso"],
        ["Niveles financieros", "capital global, pasivo/capital, morosidad, alto riesgo, cobertura de "
         "provisiones, gastos adm., gastos/margen, ingresos/activo, ROE, ROA, liquidez MN y ME, "
         "patrimonio/activo, tamaño (log activo), créditos por empleado", "Solvencia, calidad de cartera, "
         "eficiencia, rentabilidad, liquidez y escala"],
        ["Tendencias", "variación a 6 y 12 meses de 9 ratios; pendiente de 12 meses de morosidad y ROE; "
         "crecimiento del activo a 12 meses", "Deterioro o mejora reciente"],
        ["Volatilidad", "desviación estándar de 12 meses de morosidad, ROE, ROA, capital y liquidez",
         "Inestabilidad de resultados"],
        ["Relativas", "diferencia frente a la mediana del mismo tipo y mes (7 ratios); percentil de tamaño",
         "Posición competitiva; aísla el ciclo económico común"],
        ["Tipo de entidad", "indicadores de banco, financiera, caja municipal y caja rural",
         "Diferencias estructurales entre tipologías"],
    ], [3.0, 8.4, 4.6]))
    hist.append(p("Tabla 4. Grupos de variables. El diccionario completo está en el anexo A.", "leyenda"))

    # -------------------------------------------------- 6. objetivos y desbalance
    filas_tr = [["Categoría en t \\ t+1"] + obj_c["clases"]] + \
               [[r] + [str(transic.at[r, c]) for c in obj_c["clases"]] for r in obj_c["clases"]]
    hist += [p("6. Variables objetivo, desbalance y cambios de categoría", "h1"),
             figura("distribucion_objetivos", 15.5,
                    "Figura 3. Distribución de las variables objetivo por tipo de entidad (base de modelamiento)."),
             p(f"<b>Categoría en t+1.</b> Las categorías están razonablemente repartidas en conjunto "
               f"({', '.join(f'{k}: {v}' for k, v in obj_c['distribucion'].items())}), pero varían mucho por tipo: "
               f"los bancos se concentran en A y las cajas rurales en B y C. El reto es otro: la categoría casi "
               f"nunca cambia de un semestre al siguiente (Tabla 5)."),
             tabla(filas_tr, [4.0, 3.0, 3.0, 3.0]),
             p("Tabla 5. Matriz de transición de la categoría de consenso entre semestres consecutivos.", "leyenda"),
             p(f"<b>Cambio de nota en t+1.</b> Es el objetivo más desbalanceado: "
               f"{', '.join(f'{k}: {v}' for k, v in obj_m['distribucion'].items())}. Las bajadas y subidas "
               f"suman el {(dist_m.get('Baja', 0) + dist_m.get('Sube', 0)) / len(m) * 100:.1f} % de los casos."),
             p("<b>Tratamiento del desbalance.</b>")]
    hist += vinetas([
        "Pesos de clase inversos a la frecuencia (<i>balanced</i>) en todos los modelos, recalculados en cada "
        "ventana de entrenamiento (en el MLP se pasan como pesos de muestra).",
        "Ajuste del umbral de decisión: antes de elegir la clase más probable, la probabilidad de cada clase "
        "minoritaria se multiplica por un factor (1 a 6) elegido en los semestres de validación para maximizar "
        "el macro-F1. En casi todos los modelos el factor óptimo fue 1, señal de que los pesos de clase ya "
        "compensaban el desbalance.",
        "Métricas que dan el mismo peso a cada clase: macro-F1 (principal), balanced accuracy, ROC-AUC y "
        "PR-AUC macro (uno contra todos).",
        "Métricas específicas de cambios: porcentaje de cambios reales que el modelo anticipa y porcentaje de "
        "falsas alarmas (predecir un cambio que no ocurre).",
        "Comparación obligatoria con la persistencia, que en un problema tan persistente es una línea base "
        "difícil de superar.",
        "No se usó sobremuestreo sintético (SMOTE): con datos de panel crea entidades-semestre artificiales que "
        "mezclan entidades reales y debilitan la validación temporal.",
    ])

    # -------------------------------------------------------------- 7. modelos
    def mejor_param(mo, obj):
        v = met[(met["objetivo"] == obj) & (met["modelo"] == mo)]["parametros"].iloc[0]
        d = json.loads(v)
        return ", ".join(f"{k.replace('modelo__', '')}={val}" for k, val in d.items()) or "—"

    hist += [p("7. Modelos", "h1"),
             p("Se implementaron cuatro modelos que cubren enfoques lineales, ensambles de árboles y redes "
               "neuronales, más la línea base:")]
    hist.append(tabla([
        ["Modelo", "Enfoque", "Configuración", "Hiperparámetros elegidos (categoría / cambio)"],
        ["Persistencia", "Línea base ingenua", "La categoría de t+1 es la de t; la nota se mantiene", "—"],
        ["Regresión logística", "Lineal / estadístico (multinomial)", "Imputación por mediana + indicador de "
         "faltante, recorte p1–p99, estandarización, penalización L2", f"{mejor_param('Regresión logística', 'categoria')} / "
         f"{mejor_param('Regresión logística', 'cambio')}"],
        ["Random Forest", "Ensamble de árboles (bagging)", "400 árboles, pesos balanced por submuestra",
         f"{mejor_param('Random Forest', 'categoria')} / {mejor_param('Random Forest', 'cambio')}"],
        ["LightGBM", "Gradient boosting de árboles", "300 iteraciones, tasa 0.03, submuestreo 80 % de filas y "
         "70 % de columnas, L2 = 1", f"{mejor_param('LightGBM', 'categoria')} / {mejor_param('LightGBM', 'cambio')}"],
        ["Red neuronal (MLP)", "Perceptrón multicapa", "ReLU, Adam, parada temprana (15 % de validación "
         "interna), mismo preprocesamiento que la logística",
         f"{mejor_param('Red neuronal (MLP)', 'categoria')} / {mejor_param('Red neuronal (MLP)', 'cambio')}"],
    ], [2.9, 3.0, 5.0, 5.1]))
    hist.append(p("Tabla 6. Modelos comparados. La rejilla completa y su desempeño en validación está en "
                  "resultados/hiperparametros.csv.", "leyenda"))
    hist.append(p("Se eligió un MLP en lugar de una red recurrente (LSTM/GRU) porque cada entidad tiene a lo sumo "
                  "29 semestres y la dinámica temporal ya entra al modelo como variables de rezago, tendencia y "
                  "volatilidad; con tan pocas secuencias una red recurrente tiende a sobreajustar."))

    # ----------------------------------------------------------- 8. validación
    hist += [p("8. Esquema de validación", "h1"),
             figura("ventana_expansiva", 15.5, "Figura 4. Validación con ventana expansiva por semestre."),
             p(f"Para cada semestre de origen s se entrena con todos los orígenes anteriores (≤ s-1), cuyo objetivo "
               f"ya se conocía en s, y se predice el objetivo de los orígenes s. Los orígenes de "
               f"{res['inicio_validacion']} a 2017-09 sirven para elegir los hiperparámetros (máximo macro-F1, "
               f"desempate por log-loss); las métricas finales se calculan con las {sum(Mc['n'].iloc[:1])} "
               f"predicciones de los {res['semestres_prueba']} orígenes de {res['inicio_prueba']} a "
               f"{res['ultimo_origen_prueba']}, que la selección nunca ve. Los intervalos de confianza se obtienen "
               f"con un bootstrap de 1 000 réplicas que remuestrea semestres completos, para respetar la "
               f"correlación entre entidades de un mismo semestre; con las mismas réplicas se estima la "
               f"probabilidad de que cada modelo supere a la persistencia.")]

    # ------------------------------------------------------------- 9. resultados
    def fila_met(M, mo):
        r = M.loc[mo]
        return [mo, f3(r["macro_f1"]), f"{f3(r['macro_f1_ic_inf'])}–{f3(r['macro_f1_ic_sup'])}",
                f3(r["balanced_accuracy"]), f3(r["accuracy"]), f3(r["roc_auc"]), f3(r["pr_auc"]),
                pct(r["aciertos_en_cambios"]), pct(r["falsas_alarmas"], 1),
                "—" if pd.isna(r.get("prob_supera_persistencia")) else pct(r["prob_supera_persistencia"])]

    enc = ["Modelo", "Macro-F1", "IC 95 %", "Bal. acc.", "Accur.", "ROC-AUC", "PR-AUC", "Acierto cambios",
           "Falsas alarmas", "P(supera pers.)"]
    anchos = [2.75, 1.35, 2.05, 1.3, 1.25, 1.4, 1.35, 1.6, 1.55, 1.6]
    hist += [p("9. Resultados", "h1"),
             p("9.1 Comparación global", "h2"),
             figura("comparacion_modelos", 15.5,
                    "Figura 5. Macro-F1 en los semestres de prueba con intervalo de confianza al 95 %."),
             p("<b>Objetivo 1: categoría en t+1</b>"),
             tabla([enc] + [fila_met(Mc, mo) for mo in MODELOS], anchos,
                   resaltar=[MODELOS.index(mejor_c) + 1], chica=True),
             p(f"Tabla 7. Métricas de prueba, categoría en t+1 (n = {int(Mc['n'].iloc[0])}; "
               f"{int(Mc.at['Persistencia', 'n_cambios'])} cambios de categoría). Resaltado: modelo elegido en validación.", "leyenda"),
             p("<b>Objetivo 2: cambio de nota en t+1</b>"),
             tabla([enc] + [fila_met(Mm, mo) for mo in MODELOS], anchos,
                   resaltar=[MODELOS.index(mejor_m) + 1], chica=True),
             p(f"Tabla 8. Métricas de prueba, cambio de nota en t+1 (n = {int(Mm['n'].iloc[0])}; "
               f"{int(Mm.at['Persistencia', 'n_cambios'])} subidas o bajadas).", "leyenda")]

    # Interpretación automática pero prudente
    dif_c = Mc.at[mejor_c, "macro_f1"] - Mc.at["Persistencia", "macro_f1"]
    dif_m = Mm.at[mejor_m, "macro_f1"] - Mm.at["Persistencia", "macro_f1"]
    hist.append(p(
        f"<b>Lectura: categoría.</b> La persistencia acierta en el {pct(Mc.at['Persistencia', 'accuracy'], 1)} de "
        f"los casos, por lo que el margen de mejora en exactitud es casi nulo: el modelo elegido ({mejor_c}) "
        f"cambia el macro-F1 en {dif_c:+.3f}, una diferencia dentro del intervalo de confianza. Los modelos de "
        f"árboles se comportan prácticamente como la persistencia en la decisión (casi no predicen cambios de "
        f"categoría), pero sus probabilidades son mucho más informativas: el log-loss baja de "
        f"{f3(Mc.at['Persistencia', 'log_loss'])} a {f3(Mc.at[mejor_c, 'log_loss'])} y el PR-AUC sube de "
        f"{f3(Mc.at['Persistencia', 'pr_auc'])} a {f3(Mc.at[mejor_c, 'pr_auc'])}. {sens_c} es el que más se "
        f"arriesga: anticipa el {pct(Mc.at[sens_c, 'aciertos_en_cambios'])} de los {int(Mc.at[sens_c, 'n_cambios'])} "
        f"cambios de categoría, pero con {pct(Mc.at[sens_c, 'falsas_alarmas'], 1)} de falsas alarmas, lo que le "
        f"cuesta macro-F1. En un problema tan persistente, la exactitud de la categoría no es el criterio que "
        f"distingue a los modelos."))
    hist.append(p(
        f"<b>Lectura: cambio de nota.</b> Aquí la mejora es clara y estadísticamente sólida: todos los modelos "
        f"superan a la persistencia en macro-F1 en prácticamente todas las réplicas bootstrap, y el ROC-AUC de "
        f"{mejor_m} ({f3(Mm.at[mejor_m, 'roc_auc'])}) muestra que sus probabilidades ordenan bien el riesgo de "
        f"cambio. Los modelos se reparten en dos perfiles: los de árboles (Random Forest y LightGBM) son "
        f"conservadores, con pocas alertas pero más precisas (precisión en <i>Baja</i> de "
        f"{pct(Mm.at['Random Forest', 'precision_Baja'])} y {pct(Mm.at['LightGBM', 'precision_Baja'])}); la "
        f"regresión logística y la red neuronal son sensibles, detectan más de la mitad de las bajadas "
        f"(recall en <i>Baja</i> de {pct(Mm.at['Regresión logística', 'recall_Baja'])} y "
        f"{pct(Mm.at['Red neuronal (MLP)', 'recall_Baja'])}) pero generan muchas falsas alarmas. El PR-AUC "
        f"(≈ {f3(Mm.at[mejor_m, 'pr_auc'])}) recuerda que, con clases tan raras, la precisión de las alertas es "
        f"moderada. El modelo para el pronóstico se eligió con el periodo de validación, no con el de prueba."))

    hist += [p("9.2 Desempeño por tipo de entidad", "h2"),
             figura("por_tipo_categoria", 15.5, "Figura 6. Macro-F1 por tipo de entidad · categoría en t+1."),
             figura("por_tipo_cambio", 15.5, "Figura 7. Macro-F1 por tipo de entidad · cambio de nota en t+1.")]
    filas_t = [["Tipo", "n", f"Macro-F1 categoría ({mejor_c})", "Macro-F1 categoría (persist.)",
                f"Macro-F1 cambio ({mejor_m})", "Macro-F1 cambio (persist.)"]]
    for t in TIPOS:
        def v(obj, mo):
            g = mt[(mt["objetivo"] == obj) & (mt["modelo"] == mo) & (mt["tipo"] == t)]
            return g["macro_f1"].iloc[0] if len(g) else np.nan
        n_t = mt[(mt["objetivo"] == "categoria") & (mt["modelo"] == "Persistencia") & (mt["tipo"] == t)]["n"]
        filas_t.append([t, int(n_t.iloc[0]) if len(n_t) else 0, f3(v("categoria", mejor_c)),
                        f3(v("categoria", "Persistencia")), f3(v("cambio", mejor_m)), f3(v("cambio", "Persistencia"))])
    hist += [tabla(filas_t, [3.0, 1.2, 3.2, 2.9, 3.0, 2.7]),
             p("Tabla 9. Macro-F1 por tipo de entidad (semestres de prueba).", "leyenda"),
             p("Las diferencias entre tipos responden sobre todo a cuántos cambios hay en cada uno y a cuántas "
               "observaciones tiene. Las cajas rurales y las financieras, con menos entidades, más cambios de nota "
               "y salidas del mercado (liquidaciones, fusiones), son las más difíciles; los bancos, con notas muy "
               "estables, muestran el mayor acierto global pero muy pocos casos de cambio para aprender. Cuando un "
               "tipo no tiene ejemplos de alguna clase en el periodo de prueba, su macro-F1 se calcula sobre las "
               "clases presentes y debe leerse con cautela.")]

    hist += [p("9.3 Estabilidad en el tiempo", "h2"),
             figura("semestre_categoria", 15.5, "Figura 8. Macro-F1 por semestre de origen · categoría en t+1."),
             figura("semestre_cambio", 15.5, "Figura 9. Macro-F1 por semestre de origen · cambio de nota en t+1."),
             p("El desempeño varía entre semestres porque cada uno tiene pocos cambios. Los orígenes de 2019-09 a "
               "2020-09 incluyen el choque de la pandemia: las clasificadoras rebajaron notas o perspectivas en "
               "bloque, un patrón que no estaba en los datos de entrenamiento; además, las reprogramaciones de "
               "crédito autorizadas en 2020 maquillaron temporalmente la morosidad reportada.")]

    titulo_cm = p("9.4 Matrices de confusión", "h2")
    cms = Table([[Image(str(DIR_FIG / "cm_cat_persistencia.png"), 7.2 * cm, 5.8 * cm),
                  Image(str(DIR_FIG / "cm_cat_mejor.png"), 7.2 * cm, 5.8 * cm)],
                 [Image(str(DIR_FIG / "cm_cam_persistencia.png"), 7.2 * cm, 5.8 * cm),
                  Image(str(DIR_FIG / "cm_cam_mejor.png"), 7.2 * cm, 5.8 * cm)]])
    hist += [KeepTogether([titulo_cm, cms, p("Figura 10. Matrices de confusión (prueba). Arriba: categoría en t+1; abajo: "
                                  "cambio de nota. Izquierda: persistencia; derecha: mejor modelo. Porcentajes "
                                  "por fila (clase real).", "leyenda")]),
             p(f"La persistencia nunca predice un cambio. {mejor_m} redistribuye una parte de los casos hacia "
               f"<i>Baja</i> y <i>Sube</i> con pocas confusiones en los casos estables; un modelo más sensible "
               f"({sens_m}) movería muchos más casos a esas clases. En la práctica, el sistema funciona como "
               f"herramienta de alerta temprana: lo útil es ordenar a las entidades por su probabilidad de rebaja y "
               f"revisar las primeras, más que leer la clase predicha. El umbral de alerta se puede ajustar según el "
               f"costo de una falsa alarma frente al de un cambio no detectado.")]

    titulo_imp = p("9.5 Importancia de variables", "h2")
    imps = Table([[Image(str(DIR_FIG / "imp_categoria.png"), 7.6 * cm, 6.2 * cm),
                   Image(str(DIR_FIG / "imp_cambio.png"), 7.6 * cm, 6.2 * cm)]])
    top_c = imp[(imp["objetivo"] == "categoria") & (imp["modelo"] == imp_c)].nlargest(5, "importancia")["variable"]
    top_m = imp[(imp["objetivo"] == "cambio") & (imp["modelo"] == imp_m)].nlargest(5, "importancia")["variable"]
    hist += [KeepTogether([titulo_imp, imps, p("Figura 11. Las 15 variables más importantes en el modelo final. Izquierda: "
                                   "categoría en t+1; derecha: cambio de nota.", "leyenda")]),
             p(f"Para la categoría dominan {', '.join(nombre_var(v) for v in top_c)}: el nivel actual de la "
               f"nota y la posición relativa de la entidad explican la mayor parte. Para la dirección del cambio "
               f"pesan {', '.join(nombre_var(v) for v in top_m)}, lo que muestra que las tendencias y la "
               f"historia reciente de la nota aportan información que el nivel no contiene. Las importancias son "
               f"descriptivas (asociación en el modelo), no causales.")]

    # ------------------------------------------------------------ 10. pronóstico
    pa = pron[(pron["conjunto"] == "pronostico_actual") & pron["es_mejor"]]
    cat = pa[pa["objetivo"] == "categoria"].set_index("entidad")
    cam = pa[pa["objetivo"] == "cambio"].set_index("entidad")
    tab_p = pd.DataFrame({"tipo": cat["tipo"], "nota": cat["nota"], "cat": cat["categoria_t"],
                          "cat_pred": cat["prediccion"], "cambio": cam["prediccion"],
                          "p_baja": cam["p_Baja"], "p_sube": cam["p_Sube"]}).sort_values("p_baja", ascending=False)
    escala = ["E-", "E", "E+", "D-", "D", "D+", "C-", "C", "C+", "B-", "B", "B+", "A-", "A", "A+"]
    tasa_baja = (m["cambio_sig"] == "Baja").mean()
    filas_p = [["Entidad", "Tipo", "Nota " + info_p["origen"], "Categoría pronosticada", "Cambio pronosticado",
                "P(baja)", "Riesgo relativo", "P(sube)"]]
    for e, r in tab_p.head(15).iterrows():
        filas_p.append([e, r["tipo"], escala[int(r["nota"]) - 1], r["cat_pred"], r["cambio"], pct(r["p_baja"]),
                        f"{r['p_baja'] / tasa_baja:.1f}×", pct(r["p_sube"])])
    n_baja = int((tab_p["cambio"] == "Baja").sum())
    n_sube = int((tab_p["cambio"] == "Sube").sum())
    n_alta = int((tab_p["p_baja"] >= 3 * tasa_baja).sum())
    n_media = int(((tab_p["p_baja"] >= 1.5 * tasa_baja) & (tab_p["p_baja"] < 3 * tasa_baja)).sum())
    if n_baja + n_sube == 0:
        txt_reg = (f"Con la regla de decisión del modelo (la clase más probable), ninguna entidad tiene un cambio "
                   f"pronosticado, lo que es coherente con su perfil conservador. Para usarlo como alerta temprana "
                   f"se compara la probabilidad de rebaja con la frecuencia histórica de rebajas "
                   f"({pct(tasa_baja, 1)}): {n_alta} entidades la triplican o más (alerta alta) y {n_media} la "
                   f"superan en 1.5 a 3 veces (alerta media).")
    else:
        txt_reg = (f"Con esa base, {n_baja} entidades tienen rebaja pronosticada y {n_sube} mejora. Comparando la "
                   f"probabilidad de rebaja con su frecuencia histórica ({pct(tasa_baja, 1)}), {n_alta} entidades "
                   f"la triplican o más (alerta alta) y {n_media} la superan en 1.5 a 3 veces (alerta media).")
    hist += [p("10. Pronóstico vigente", "h1"),
             p(f"Con los modelos reentrenados con toda la historia, se pronostica la clasificación de {destino} para "
               f"las {info_p['entidades']} entidades clasificadas en {info_p['origen']}. El modelo se validó con el "
               f"corte de información de cada informe ({info_p['corte_estricto']} para este origen); para el "
               f"pronóstico vigente se usan además los indicadores del último mes publicado "
               f"({info_p['corte_actual']}), que es información disponible hoy y no futura. {txt_reg} La Tabla 10 "
               f"muestra las 15 entidades con mayor probabilidad de rebaja; el detalle completo y por modelo está en "
               f"la pestaña <i>Pronóstico</i> del dashboard."),
             tabla(filas_p, [3.7, 2.2, 1.4, 2.2, 2.0, 1.4, 1.6, 1.4], chica=True),
             p(f"Tabla 10. Pronóstico para {destino} (categoría: {mejor_c}; cambio: {mejor_m}). Riesgo relativo: "
               f"probabilidad de rebaja dividida entre la frecuencia histórica de rebajas. Las probabilidades "
               f"son estimaciones del modelo, no una opinión de las clasificadoras ni de la SBS.", "leyenda")]

    # ----------------------------------------------------------- 11. limitaciones
    hist += [p("11. Limitaciones prácticas", "h1")]
    hist += vinetas([
        "<b>Pocos eventos.</b> En 15 años hay pocas decenas de cambios de categoría y alrededor de 160 subidas o "
        "bajadas; los intervalos de confianza son amplios y los resultados por tipo de entidad, en especial "
        "para cajas rurales y financieras, se apoyan en muy pocos casos.",
        "<b>Persistencia fuerte.</b> Las clasificadoras cambian sus notas con cautela; un modelo que repite la "
        "nota actual es difícil de superar en exactitud global, por lo que el valor del sistema está en la "
        "alerta temprana de cambios y no en la exactitud promedio.",
        "<b>Información que el modelo no ve.</b> Las clasificadoras usan información cualitativa (gobierno "
        "corporativo, soporte del accionista, planes de negocio, perspectivas, entorno regulatorio y político) "
        "que no está en los indicadores. Los anuncios de fusión, venta o liquidación anticipan cambios que el "
        "modelo solo capta cuando se reflejan en los números.",
        "<b>Cambios estructurales.</b> La pandemia de 2020 y las reprogramaciones de crédito alteraron la relación "
        "entre indicadores y notas; las reformas de definiciones de la SBS (p. ej. el criterio de créditos "
        "atrasados) introducen discontinuidades menores en las series.",
        "<b>Supervivencia.</b> Las entidades que salieron del mercado dejan de tener nota en t+1 y salen de la "
        "muestra en ese semestre; justamente esos casos suelen ser los de mayor deterioro, por lo que el modelo "
        "subrepresenta los eventos extremos.",
        "<b>Nota de consenso.</b> Resumir varias clasificadoras en una mediana pierde las diferencias de criterio "
        "entre ellas; una alternativa es modelar cada clasificadora por separado.",
        "<b>Dependencia de las fuentes.</b> Si la SBS cambia el formato de los cuadros o de la página de "
        "clasificaciones, los lectores deben adaptarse; la descarga de clasificaciones requiere ejecutar el "
        "scraper manualmente cada semestre.",
        "<b>Uso.</b> El sistema es una herramienta académica de apoyo; no reemplaza el análisis de una "
        "clasificadora ni constituye una recomendación de inversión.",
    ])

    # ----------------------------------------------------------- 12. conclusiones
    hist += [p("12. Conclusiones y recomendaciones", "h1")]
    hist += vinetas([
        "Es posible integrar de forma reproducible y automática las clasificaciones de la SBS con sus "
        "indicadores financieros mensuales para las cuatro tipologías, con un cruce de entidades que respeta los "
        "cambios de razón social y una alineación temporal sin fuga de datos.",
        f"La categoría de riesgo del semestre siguiente es altamente predecible, pero casi toda esa "
        f"predictibilidad la captura la persistencia (macro-F1 {f3(Mc.at['Persistencia', 'macro_f1'])}); los modelos "
        f"no la superan en exactitud y su aporte está en probabilidades mejor calibradas.",
        f"Para anticipar subidas y bajadas de nota, los cuatro modelos superan a la línea base (macro-F1 "
        f"{rango_m[0]:.3f}–{rango_m[1]:.3f} frente a {f3(Mm.at['Persistencia', 'macro_f1'])}). La elección entre un "
        f"modelo conservador ({mejor_m}) y uno sensible ({sens_m}) depende del uso: supervisión prudencial "
        f"(no dejar pasar rebajas) o priorización de revisiones con recursos limitados.",
        "Para anticipar cambios, las variables financieras (tendencia y nivel de la cartera de alto riesgo, "
        "rentabilidad y solvencia) pesan más que la nota actual, lo que confirma el valor de integrar la base "
        "complementaria y de la ingeniería de características temporal.",
        "Se recomienda: (i) agregar variables cualitativas o de mercado (perspectivas de las clasificadoras, "
        "noticias, precios de bonos cuando existan); (ii) modelar cada clasificadora por separado; (iii) evaluar "
        "modelos ordinales que aprovechen el orden de la escala; y (iv) calibrar el umbral de alerta según el "
        "costo relativo de una falsa alarma frente a un cambio no detectado.",
    ])

    # ------------------------------------------------------------- anexos
    hist += [PageBreak(), p("Anexo A. Diccionario de variables", "h1")]
    filas_v = [["Variable", "Descripción"]]
    from entrenar_modelos import variables as lista_variables
    for v in lista_variables():
        filas_v.append([v, nombre_var(v)])
    hist += [tabla(filas_v, [5.0, 11.0])]

    hist += [PageBreak(), p("Anexo B. Selección de hiperparámetros", "h1"),
             p(f"Desempeño de cada combinación en los semestres de validación ({res['inicio_validacion']} a 2017-09).")]
    filas_h = [["Objetivo", "Modelo", "Parámetros", "Macro-F1 val.", "Log-loss val."]]
    for _, r in hip.iterrows():
        d = json.loads(r["parametros"])
        filas_h.append([r["objetivo"], r["modelo"], ", ".join(f"{k.replace('modelo__', '')}={v}" for k, v in d.items()),
                        f3(r["macro_f1_validacion"]), f3(r["log_loss_validacion"])])
    hist += [tabla(filas_h, [2.0, 3.3, 6.5, 2.1, 2.1])]

    hist += [PageBreak(), p("Anexo C. Reproducibilidad", "h1"),
             p(f"Todo el código y los datos están en {URL_REPO}. Para reproducir los resultados:")]
    hist += vinetas([
        "python -m venv .venv  y  .venv\\Scripts\\pip install -r requirements.txt",
        "python scraper_sbs.py (clasificaciones; abre Chrome o Edge, 20–30 minutos)",
        "python descargar_financieros.py (indicadores financieros, incremental)",
        "python preparar_dataset.py",
        "python entrenar_modelos.py (semilla fija 2026)",
        "python generar_informe.py",
        "streamlit run dashboard.py",
    ])
    hist += [p(f"Resultados de esta versión generados el {res['generado']}. Las librerías usadas son pandas, "
               "scikit-learn, LightGBM, Selenium, BeautifulSoup, Streamlit, Plotly, matplotlib y ReportLab.")]

    DIR_INF.mkdir(exist_ok=True)
    doc = Documento(str(SALIDA), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
                    bottomMargin=2 * cm, title="Predicción de clasificaciones de riesgo · Sistema financiero peruano",
                    author=", ".join(INTEGRANTES),
                    subject="Formulación, Evaluación y Gestión de Proyectos")
    doc.multiBuild(hist, onFirstPage=pie, onLaterPages=pie)
    print(f"Informe generado: {SALIDA.relative_to(BASE)}")


if __name__ == "__main__":
    main()
