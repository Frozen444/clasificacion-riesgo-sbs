"""
Dashboard: clasificación de riesgo de las empresas supervisadas por la SBS
=========================================================================

Lee data/clasificaciones_sbs.csv (generado por scraper_sbs.py) y muestra la
serie de tiempo de las notas que cada empresa clasificadora de riesgo le asigna
a cada entidad. Además muestra los indicadores financieros mensuales de la SBS
(descargar_financieros.py), la comparación de los modelos predictivos y el
pronóstico de la nota del semestre siguiente (entrenar_modelos.py).

Uso:
    streamlit run dashboard.py

Curso: Formulación, Evaluación y Gestión de Proyectos
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).resolve().parent
ARCHIVO = BASE / "data" / "clasificaciones_sbs.csv"
ARCHIVO_FIN = BASE / "data" / "financieros_sbs.csv"
ARCHIVO_MAPEO = BASE / "data" / "mapeo_entidades.csv"
DIR_RES = BASE / "resultados"
FUENTE = "https://www.sbs.gob.pe/app/iece/paginas/MostrarResumenClasificaciones.aspx"
FUENTE_FIN = "https://www.sbs.gob.pe/app/stats_net/stats/EstadisticaBoletinEstadistico.aspx?p=1"

INTEGRANTES = [
    "Arturo Moisés Becerra Delgado",
    "Bruno Alessandro Solórzano Rivera",
    "Carla Viviana García Galarza",
    "Leonardo Félix Quesada Tinco",
]

ESCALA = ["E-", "E", "E+", "D-", "D", "D+", "C-", "C", "C+",
          "B-", "B", "B+", "A-", "A", "A+"]
NUM_A_NOTA = {i + 1: nota for i, nota in enumerate(ESCALA)}
CATEGORIAS = ["A", "B", "C", "D", "E"]

# Orden fijo: el color sigue a la clasificadora, no a su posición en el filtro.
# Las tres primeras son las "destacadas" (las de mayor cobertura).
ORDEN_CLASIFICADORAS = ["Apoyo & Asociados", "Moody's Local", "PCR",
                        "Class & Asociados", "JCR LATAM", "MicroRate"]
DESTACADAS = ORDEN_CLASIFICADORAS[:3]

PROMEDIO = "Promedio de las clasificadoras"
# Entidad que se muestra al abrir el dashboard (la primera que exista en los datos).
# ALFIN BANCO tiene notas de las 3 clasificadoras destacadas y varios cambios en el tiempo.
ENTIDADES_INICIALES = ["ALFIN BANCO", "BANCO DE CREDITO", "BBVA", "INTERBANK"]

# Paleta categórica validada (claro / oscuro) y tintas del gráfico.
PALETA = {
    "light": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
              "#e87ba4", "#008300", "#6250d6", "#e34948"],
    "dark": ["#3987e5", "#d95926", "#199e70", "#c98500",
             "#d55181", "#008300", "#9085e9", "#e66767"],
}
TINTA = {
    "light": {"primaria": "#0b0b0b", "secundaria": "#52514e", "tenue": "#898781",
              "grilla": "#e1e0d9", "eje": "#c3c2b7", "fondo": "#ffffff"},
    "dark": {"primaria": "#f0efec", "secundaria": "#c3c2b7", "tenue": "#898781",
             "grilla": "#2c2c2a", "eje": "#383835", "fondo": "#0e1117"},
}
# Rampa secuencial azul (de "poco" a "mucho").
AZUL = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
        "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
# Rampa ordinal para las categorías A..E (A = la más intensa).
ORDINAL = {
    "light": {"A": "#0d366b", "B": "#1c5cab", "C": "#2a78d6", "D": "#5598e7", "E": "#86b6ef"},
    "dark": {"A": "#b7d3f6", "B": "#86b6ef", "C": "#5598e7", "D": "#2a78d6", "E": "#184f95"},
}
SUBIO_BAJO = {"light": ("#2a78d6", "#e34948"), "dark": ("#3987e5", "#e66767")}
FUENTE_UI = 'system-ui, -apple-system, "Segoe UI", sans-serif'

st.set_page_config(page_title="Clasificación de riesgo SBS", page_icon="📈", layout="wide")


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def modo() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


MODO = modo()
T = TINTA[MODO]


def color_clasificadora(nombre: str) -> str:
    paleta = PALETA[MODO]
    if nombre in ORDEN_CLASIFICADORAS:
        return paleta[ORDEN_CLASIFICADORAS.index(nombre)]
    return paleta[6 + hash(nombre) % 2]


def nota_de(valor: float) -> str:
    """Número (1-15, admite decimales) -> letra más cercana."""
    if pd.isna(valor):
        return "—"
    return NUM_A_NOTA[int(min(15, max(1, round(valor))))]


@st.cache_data(show_spinner="Cargando datos...")
def cargar(ruta: str, modificado: float) -> pd.DataFrame:
    # "modificado" (fecha del archivo) forma parte de la caché: si el CSV cambia, se relee.
    df = pd.read_csv(ruta, dtype={"periodo": str, "cod_clasificadora": str},
                     parse_dates=["fecha"])
    df["cambio"] = df["cambio"].fillna("")
    df["url_pdf"] = df["url_pdf"].fillna("")
    df["categoria"] = df["nota"].str[0].where(df["nota_num"].notna())
    return df


def estilo(fig: go.Figure, alto: int, margen_der: int = 16, unificado: bool = True) -> go.Figure:
    fig.update_layout(
        height=alto,
        margin=dict(l=8, r=margen_der, t=48, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FUENTE_UI, color=T["secundaria"], size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None,
                    font=dict(color=T["secundaria"])),
        hovermode="x unified" if unificado else "closest",
        hoverlabel=dict(font=dict(family=FUENTE_UI, size=13)),
    )
    fig.update_xaxes(showgrid=False, linecolor=T["eje"], ticks="outside",
                     tickcolor=T["eje"], tickfont=dict(color=T["tenue"]), automargin=True,
                     hoverformat="%Y-%m",
                     showspikes=unificado, spikecolor=T["eje"], spikethickness=1,
                     spikedash="solid", spikemode="across")
    fig.update_yaxes(gridcolor=T["grilla"], zeroline=False, linecolor=T["eje"],
                     tickfont=dict(color=T["tenue"]), automargin=True)
    return fig


def eje_de_notas(fig: go.Figure, valores: pd.Series) -> None:
    """Eje Y con letras (A+ ... E-) ajustado al rango de los datos."""
    v = valores.dropna()
    bajo, alto = (v.min(), v.max()) if len(v) else (10, 15)
    if alto - bajo < 4:
        centro = (alto + bajo) / 2
        bajo, alto = centro - 2, centro + 2
    bajo, alto = max(1, bajo), min(15, alto)
    fig.update_yaxes(tickvals=list(range(1, 16)), ticktext=ESCALA,
                     range=[bajo - 0.6, alto + 0.6], title=None)


def etiquetas_finales(fig: go.Figure, puntos: list[tuple[str, pd.Timestamp, float]],
                      alto: int, rango_y: tuple[float, float]) -> None:
    """Rotula el final de cada línea, separando las etiquetas que se pisan."""
    if not puntos or len(puntos) > 4:
        return
    px_por_unidad = (alto - 110) / max(rango_y[1] - rango_y[0], 1)
    separacion = 18 / px_por_unidad
    puntos = sorted(puntos, key=lambda p: p[2])
    ys = []
    for _, _, y in puntos:
        ys.append(max(y, ys[-1] + separacion) if ys else y)
    for (texto, x, _), y in zip(puntos, ys):
        fig.add_annotation(x=x, y=y, text=texto, showarrow=False, xanchor="left",
                           xshift=10, font=dict(color=T["secundaria"], size=12))


def desplazamientos(n: int, paso: float = 0.09) -> list[float]:
    """Pequeño desfase vertical para que las líneas con la misma nota no se oculten."""
    return [(i - (n - 1) / 2) * paso for i in range(n)]


def grafico_series(datos: pd.DataFrame, serie: str, colores: dict[str, str],
                   fechas: list, alto: int = 440, promedio: bool = False) -> go.Figure:
    """Serie de tiempo escalonada (la nota se mantiene hasta el siguiente informe).

    Con promedio=True se grafica la nota media de las clasificadoras (escala 1-15).
    """
    fig = go.Figure()
    fechas = [f for f in fechas if datos["fecha"].min() <= f <= datos["fecha"].max()]
    series = [s for s in colores if s in set(datos[serie])]
    puntos_finales = []
    for (nombre, desfase) in zip(series, desplazamientos(len(series))):
        d = (datos[datos[serie] == nombre].groupby("fecha")
             .agg(valor=("nota_num", "mean"), nota=("nota", "first"),
                  cambio=("cambio", "first"))
             .reindex(fechas))
        if promedio:
            detalle = [f"{nota_de(v)}  (promedio {v:.1f})" if pd.notna(v) else "—"
                       for v in d["valor"]]
            flecha = [""] * len(d)
        else:
            detalle = d["nota"].fillna("—").tolist()
            flecha = ["  ▲ subió" if c == "Subió" else "  ▼ bajó" if c == "Bajó" else ""
                      for c in d["cambio"].fillna("")]
        fig.add_trace(go.Scatter(
            x=d.index, y=d["valor"] + desfase, name=nombre, mode="lines+markers",
            line=dict(color=colores[nombre], width=2, shape="hv"),
            marker=dict(size=8, color=colores[nombre], line=dict(width=2, color=T["fondo"])),
            customdata=list(zip(detalle, flecha)),
            hovertemplate="%{customdata[0]}%{customdata[1]}<extra>" + nombre + "</extra>",
            connectgaps=False,
        ))
        validos = d["valor"].dropna()
        if len(validos):
            puntos_finales.append((nombre, validos.index[-1], validos.iloc[-1] + desfase))
    estilo(fig, alto, margen_der=150 if len(series) <= 4 else 16)
    eje_de_notas(fig, datos.groupby([serie, "fecha"])["nota_num"].mean())
    rango = fig.layout.yaxis.range
    etiquetas_finales(fig, puntos_finales, alto, (rango[0], rango[1]))
    rango_fechas(fig, fechas)
    return fig


def rango_fechas(fig: go.Figure, fechas, dtick: str = "M12") -> None:
    """Eje X de años con un pequeño margen, sin marcas fuera del periodo con datos."""
    margen = pd.Timedelta(days=60)
    fig.update_xaxes(tickformat="%Y", dtick=dtick,
                     range=[min(fechas) - margen, max(fechas) + margen])


def mostrar(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


# --------------------------------------------------------------------------- #
# Datos
# --------------------------------------------------------------------------- #
if not ARCHIVO.exists():
    st.title("Clasificación de riesgo · SBS")
    st.error("Todavía no hay datos. Primero ejecute el scraper:")
    st.code("python scraper_sbs.py", language="bash")
    st.stop()

df = cargar(str(ARCHIVO), ARCHIVO.stat().st_mtime)
if "fecha_descarga" in df.columns:  # la guarda el scraper (en la nube la fecha del archivo no sirve)
    actualizado = pd.Timestamp(df["fecha_descarga"].max()).strftime("%d/%m/%Y")
else:
    actualizado = datetime.fromtimestamp(ARCHIVO.stat().st_mtime).strftime("%d/%m/%Y")
todas_clasif = ([c for c in ORDEN_CLASIFICADORAS if c in set(df["clasificadora"])]
                + sorted(set(df["clasificadora"]) - set(ORDEN_CLASIFICADORAS)))

# --------------------------------------------------------------------------- #
# Barra lateral: filtros globales
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Filtros")
    tipos = sorted(df["tipo_entidad"].unique())
    sel_tipos = st.multiselect("Tipo de entidad", tipos, placeholder="Todos los tipos",
                               help="Déjelo vacío para incluir todos los tipos.")
    sel_clasif = st.multiselect(
        "Clasificadoras", todas_clasif,
        default=[c for c in DESTACADAS if c in todas_clasif],
        help="Por defecto se muestran las 3 clasificadoras con mayor cobertura.")
    anio_min, anio_max = int(df["anio"].min()), int(df["anio"].max())
    rango_anios = st.slider("Años", anio_min, anio_max, (anio_min, anio_max))

    st.divider()
    st.caption("**Curso:** Formulación, Evaluación y Gestión de Proyectos")
    st.caption("**Integrantes:**  \n" + "  \n".join(INTEGRANTES))
    st.caption(f"**Fuentes:** [SBS – Clasificaciones e informes semestrales]({FUENTE}) · "
               f"[SBS – Boletín estadístico, indicadores financieros por empresa]({FUENTE_FIN})  \n"
               f"Clasificaciones descargadas el {actualizado}.")

sel_tipos = sel_tipos or tipos
sel_clasif = sel_clasif or todas_clasif
dff = df[df["tipo_entidad"].isin(sel_tipos)
         & df["clasificadora"].isin(sel_clasif)
         & df["anio"].between(*rango_anios)]
colores_clasif = {c: color_clasificadora(c) for c in todas_clasif if c in sel_clasif}
fechas_filtro = sorted(dff["fecha"].unique())

# --------------------------------------------------------------------------- #
# Encabezado
# --------------------------------------------------------------------------- #
st.title("Clasificación de riesgo de las empresas supervisadas por la SBS")
st.caption(
    "Serie de tiempo de las notas que asignan las empresas clasificadoras de riesgo a "
    "bancos, cajas, financieras, aseguradoras y demás entidades (informes semestrales, "
    f"marzo y septiembre, {anio_min}–{anio_max}), y modelos que predicen la nota del semestre "
    "siguiente de bancos, financieras, cajas municipales y cajas rurales a partir de sus "
    "indicadores financieros. Las clasificaciones reflejan la opinión de cada clasificadora, "
    "no la de la SBS.")

if dff.empty:
    st.warning("No hay datos para los filtros elegidos.")
    st.stop()

ultimo = dff.loc[dff["fecha"].idxmax(), "etiqueta"]
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Periodos semestrales", dff["periodo"].nunique(), border=True)
k2.metric("Entidades", dff["entidad"].nunique(), border=True)
k3.metric("Clasificadoras", dff["clasificadora"].nunique(), border=True)
k4.metric("Notas registradas", f"{len(dff):,}".replace(",", " "), border=True)
k5.metric("Último periodo", ultimo, border=True)

(tab_ent, tab_comp, tab_sis, tab_coin, tab_fin, tab_mod, tab_pron, tab_datos) = st.tabs([
    "📈 Evolución por entidad", "⚖️ Comparar entidades", "🏦 Panorama del sistema",
    "🤝 Coincidencia entre clasificadoras", "💹 Indicadores financieros",
    "🧮 Modelos predictivos", "🔮 Pronóstico", "📄 Datos e informes"])

# --------------------------------------------------------------------------- #
# 1. Evolución por entidad
# --------------------------------------------------------------------------- #
with tab_ent:
    conteo = dff.groupby("entidad").agg(n_clasif=("clasificadora", "nunique"), n=("nota", "size"))
    entidades = sorted(conteo.index)
    preferidas = [e for e in ENTIDADES_INICIALES if e in entidades]
    por_defecto = (preferidas[0] if preferidas
                   else conteo.sort_values(["n_clasif", "n"], ascending=False).index[0])
    if st.session_state.get("entidad") not in entidades:
        st.session_state["entidad"] = por_defecto
    entidad = st.selectbox("Entidad", entidades, key="entidad")
    de = dff[dff["entidad"] == entidad].sort_values("fecha")
    tipo_ent = de["tipo_entidad"].iloc[0]
    clasifs = [c for c in colores_clasif if c in set(de["clasificadora"])]

    otras = sorted(set(df.loc[df["entidad"] == entidad, "clasificadora"]) - set(sel_clasif))
    st.caption(f"Tipo de entidad: **{tipo_ent}**"
               + (f" · También la califica: {', '.join(otras)} (actívela en el filtro)."
                  if otras else ""))

    columnas = st.columns(max(len(clasifs), 1))
    for c, col in zip(clasifs, columnas):
        s = de[de["clasificadora"] == c]
        ult = s.iloc[-1]
        previa = s.iloc[-2] if len(s) > 1 else None
        delta, color_delta, flecha = None, "normal", "auto"
        if previa is not None and pd.notna(ult["nota_num"]) and pd.notna(previa["nota_num"]):
            d = int(ult["nota_num"] - previa["nota_num"])
            if d == 0:
                delta, color_delta, flecha = "Sin cambio", "off", "off"
            else:
                delta = f"{d:+d} escalón" + ("es" if abs(d) > 1 else "")
        col.metric(f"{c} · {ult['etiqueta']}", ult["nota"], delta, delta_color=color_delta,
                   delta_arrow=flecha, border=True,
                   help=f"Nota de {c} en {ult['etiqueta']} frente al informe anterior.")

    if de["nota_num"].notna().any():
        mostrar(grafico_series(de, "clasificadora", colores_clasif, fechas_filtro))
        st.caption("La línea escalonada mantiene la nota hasta el siguiente informe. "
                   "Cuando dos clasificadoras coinciden, sus líneas se separan levemente "
                   "para que ninguna quede oculta. ▲/▼ indica que la nota subió o bajó.")
    else:
        st.info("Esta entidad no tiene notas en la escala A+…E- para los filtros elegidos.")

    tabla = (de.assign(nota_txt=de["nota"] + de["cambio"].map({"Subió": " ▲", "Bajó": " ▼"}).fillna(""))
             .pivot_table(index="etiqueta", columns="clasificadora", values="nota_txt",
                          aggfunc="first")
             .reindex(columns=clasifs).sort_index(ascending=False))
    tabla = tabla.fillna("—")
    tabla.index.name = "Periodo"
    st.markdown("**Notas por periodo**")
    st.dataframe(tabla, width="stretch", height=min(38 * (len(tabla) + 1), 420))

    with st.expander("Informes semestrales (PDF) de esta entidad"):
        st.dataframe(
            de.sort_values(["fecha", "clasificadora"], ascending=[False, True])
            [["etiqueta", "clasificadora", "nota", "cambio", "url_pdf"]],
            width="stretch", hide_index=True,
            column_config={
                "etiqueta": "Periodo", "clasificadora": "Clasificadora", "nota": "Nota",
                "cambio": "Cambio",
                "url_pdf": st.column_config.LinkColumn("Informe", display_text="Abrir PDF"),
            })

# --------------------------------------------------------------------------- #
# 2. Comparar entidades
# --------------------------------------------------------------------------- #
with tab_comp:
    c1, c2 = st.columns([1, 2])
    medida = c1.selectbox("Nota a comparar", [PROMEDIO] + list(colores_clasif),
                          help="El promedio convierte cada nota a la escala 1 (E-) – 15 (A+).")
    mismas = conteo[conteo.index.isin(dff.loc[dff["tipo_entidad"] == tipo_ent, "entidad"])]
    sugeridas = [entidad] + [e for e in mismas.sort_values("n", ascending=False).index
                             if e != entidad][:3]
    if "comparar" not in st.session_state or not set(st.session_state["comparar"]) <= set(entidades):
        st.session_state["comparar"] = sugeridas
    elegidas = c2.multiselect("Entidades (hasta 8)", entidades, key="comparar",
                              max_selections=8)

    # Cada entidad conserva su color mientras siga seleccionada.
    asignados: dict = st.session_state.setdefault("colores_entidades", {})
    for e in list(asignados):
        if e not in elegidas:
            del asignados[e]
    for e in elegidas:
        if e not in asignados:
            libres = [i for i in range(8) if i not in asignados.values()]
            asignados[e] = libres[0]
    colores_ent = {e: PALETA[MODO][asignados[e]] for e in elegidas}

    dc = dff[dff["entidad"].isin(elegidas)]
    if medida != PROMEDIO:
        dc = dc[dc["clasificadora"] == medida]
    if dc["nota_num"].notna().any():
        mostrar(grafico_series(dc, "entidad", colores_ent, fechas_filtro, alto=480,
                               promedio=medida == PROMEDIO))
        st.caption("Con el promedio, el valor entre paréntesis es la nota media en la "
                   "escala 1–15, y la letra es la nota más cercana.")
    else:
        st.info("Elija al menos una entidad con notas para la clasificadora seleccionada.")

# --------------------------------------------------------------------------- #
# 3. Panorama del sistema
# --------------------------------------------------------------------------- #
with tab_sis:
    c1, c2 = st.columns(2)
    tipos_disp = sorted(dff["tipo_entidad"].unique())
    tipo_sis = c1.selectbox("Tipo de entidad", tipos_disp,
                            index=tipos_disp.index("Banco") if "Banco" in tipos_disp else 0)
    medida_sis = c2.selectbox("Clasificadora", [PROMEDIO] + list(colores_clasif),
                              key="clasificadora_sistema")

    ds = dff[dff["tipo_entidad"] == tipo_sis]
    if medida_sis != PROMEDIO:
        ds = ds[ds["clasificadora"] == medida_sis]
    mapa = ds.pivot_table(index="entidad", columns="etiqueta", values="nota_num", aggfunc="mean")
    if mapa.empty:
        st.info("No hay notas para esta combinación.")
    else:
        mapa = mapa.loc[mapa.ffill(axis=1).iloc[:, -1].sort_values().index]
        escala = AZUL if MODO == "light" else AZUL[::-1]
        # La escala de color cubre solo el rango de notas presente, para que se vean las diferencias.
        zmin = int(min(mapa.min().min(), 14))
        marcas = list(range(zmin, 16, 1 if 15 - zmin <= 7 else 2))
        fig = go.Figure(go.Heatmap(
            z=mapa.values, x=mapa.columns, y=mapa.index,
            zmin=zmin, zmax=15, xgap=2, ygap=2,
            colorscale=[[i / (len(escala) - 1), c] for i, c in enumerate(escala)],
            text=[[nota_de(v) for v in fila] for fila in mapa.values],
            hovertemplate="%{y}<br>%{x}: <b>%{text}</b><extra></extra>",
            colorbar=dict(title=dict(text="Nota", font=dict(color=T["secundaria"])),
                          tickvals=marcas, ticktext=[NUM_A_NOTA[m] for m in marcas],
                          tickfont=dict(color=T["tenue"]), thickness=12, outlinewidth=0),
        ))
        estilo(fig, max(320, 24 * len(mapa) + 80), unificado=False)
        fig.update_layout(margin=dict(t=8))
        st.markdown(f"**Mapa de calor de notas · {tipo_sis} · {medida_sis}**")
        fig.update_xaxes(tickangle=-45, showspikes=False)
        fig.update_yaxes(showgrid=False, tickfont=dict(color=T["secundaria"]))
        mostrar(fig)
        st.caption("Más oscuro = mejor nota" if MODO == "light" else "Más claro = mejor nota")

    c3, c4 = st.columns(2)
    with c3:
        dist = ds.dropna(subset=["nota_num"]).copy()
        if medida_sis == PROMEDIO:
            dist = (dist.groupby(["fecha", "etiqueta", "entidad"])["nota_num"].mean()
                    .reset_index())
            dist["categoria"] = dist["nota_num"].map(nota_de).str[0]
        tabla_dist = (dist.groupby(["fecha", "categoria"]).size().unstack(fill_value=0)
                      .reindex(columns=CATEGORIAS, fill_value=0))
        participacion = tabla_dist.div(tabla_dist.sum(axis=1), axis=0) * 100
        fig = go.Figure()
        for cat in CATEGORIAS:
            if tabla_dist[cat].sum() == 0:
                continue
            fig.add_trace(go.Bar(
                x=participacion.index, y=participacion[cat], name=f"Categoría {cat}",
                marker=dict(color=ORDINAL[MODO][cat], line=dict(width=1, color=T["fondo"])),
                customdata=tabla_dist[cat],
                hovertemplate="%{y:.0f}% (%{customdata} entidades)<extra>" + cat + "</extra>"))
        estilo(fig, 380)
        fig.update_layout(barmode="stack", bargap=0.25)
        st.markdown("**Distribución de notas por categoría (%)**")
        fig.update_yaxes(ticksuffix="%", range=[0, 100])
        rango_fechas(fig, participacion.index, "M24")
        mostrar(fig)
    with c4:
        cambios = (dff[dff["tipo_entidad"] == tipo_sis].groupby(["fecha", "cambio"]).size()
                   .unstack(fill_value=0).reindex(columns=["Subió", "Bajó"], fill_value=0))
        sube, baja = SUBIO_BAJO[MODO]
        fig = go.Figure([
            go.Bar(x=cambios.index, y=cambios["Subió"], name="Mejoras de nota (▲)",
                   marker_color=sube, hovertemplate="%{y} mejoras<extra></extra>"),
            go.Bar(x=cambios.index, y=-cambios["Bajó"], name="Rebajas de nota (▼)",
                   marker_color=baja, customdata=cambios["Bajó"],
                   hovertemplate="%{customdata} rebajas<extra></extra>"),
        ])
        estilo(fig, 380)
        fig.update_layout(barmode="relative", bargap=0.25)
        st.markdown("**Mejoras y rebajas de nota por periodo**")
        rango_fechas(fig, cambios.index, "M24")
        fig.update_yaxes(zeroline=True, zerolinecolor=T["eje"], zerolinewidth=1)
        mostrar(fig)
    st.caption("Las mejoras y rebajas cuentan todas las clasificadoras seleccionadas "
               "en el filtro (según el indicador ▲/▼ que publica la SBS).")

# --------------------------------------------------------------------------- #
# 4. Coincidencia entre clasificadoras
# --------------------------------------------------------------------------- #
with tab_coin:
    st.markdown("¿Las clasificadoras opinan lo mismo? Para cada entidad y periodo con "
                "al menos dos notas se mide la diferencia, en escalones, entre la nota "
                "más alta y la más baja (p. ej. A frente a A- es 1 escalón).")
    rangos = (dff.dropna(subset=["nota_num"])
              .groupby(["fecha", "etiqueta", "tipo_entidad", "entidad"])["nota_num"]
              .agg(n="size", maxima="max", minima="min").reset_index())
    rangos = rangos[rangos["n"] >= 2]
    if rangos.empty:
        st.info("Seleccione al menos dos clasificadoras en el filtro para comparar.")
    else:
        rangos["diferencia"] = (rangos["maxima"] - rangos["minima"]).astype(int)
        serie = rangos.groupby("fecha").agg(
            coinciden=("diferencia", lambda s: (s == 0).mean() * 100), casos=("diferencia", "size"))
        ultima_fecha = rangos["fecha"].max()
        ult_r = rangos[rangos["fecha"] == ultima_fecha]
        m1, m2, m3 = st.columns(3)
        m1.metric(f"Coinciden exactamente ({ult_r['etiqueta'].iloc[0]})",
                  f"{(ult_r['diferencia'] == 0).mean() * 100:.0f}%", border=True)
        m2.metric("Difieren en 1 escalón", f"{(ult_r['diferencia'] == 1).mean() * 100:.0f}%",
                  border=True)
        m3.metric("Difieren en 2 o más", f"{(ult_r['diferencia'] >= 2).mean() * 100:.0f}%",
                  border=True)

        fig = go.Figure(go.Scatter(
            x=serie.index, y=serie["coinciden"], mode="lines+markers",
            line=dict(color=PALETA[MODO][0], width=2),
            marker=dict(size=8, line=dict(width=2, color=T["fondo"])),
            customdata=serie["casos"],
            hovertemplate="%{y:.0f}% de %{customdata} casos<extra></extra>"))
        estilo(fig, 340)
        fig.update_layout(margin=dict(t=8))
        st.markdown("**Casos en que todas las clasificadoras dan la misma nota (%)**")
        fig.update_yaxes(ticksuffix="%", range=[0, 105])
        rango_fechas(fig, serie.index)
        mostrar(fig)

        st.markdown(f"**Discrepancias en {ult_r['etiqueta'].iloc[0]}** (entidades cuyas notas no coinciden)")
        notas_ult = (dff[dff["fecha"] == ultima_fecha]
                     .pivot_table(index="entidad", columns="clasificadora", values="nota",
                                  aggfunc="first").reindex(columns=list(colores_clasif)))
        disc = (ult_r[ult_r["diferencia"] > 0].set_index("entidad")
                [["tipo_entidad", "diferencia"]].join(notas_ult)
                .sort_values("diferencia", ascending=False))
        if disc.empty:
            st.success("En el último periodo todas las clasificadoras coinciden.")
        else:
            disc.index.name = "Entidad"
            st.dataframe(disc.rename(columns={"tipo_entidad": "Tipo", "diferencia": "Escalones"})
                         .fillna("—"), width="stretch")

# --------------------------------------------------------------------------- #
# Datos de los modelos (salidas de descargar_financieros.py y entrenar_modelos.py)
# --------------------------------------------------------------------------- #
INDICADORES_FIN = {
    "morosidad": ("Morosidad (créditos atrasados / créditos directos)", "%"),
    "alto_riesgo": ("Cartera de alto riesgo / créditos directos", "%"),
    "rcg": ("Ratio de capital global", "%"),
    "roe": ("ROE (utilidad anualizada / patrimonio promedio)", "%"),
    "roa": ("ROA (utilidad anualizada / activo promedio)", "%"),
    "liquidez_mn": ("Ratio de liquidez en moneda nacional", "%"),
    "liquidez_me": ("Ratio de liquidez en moneda extranjera", "%"),
    "provisiones": ("Provisiones / créditos atrasados", "%"),
    "gastos_margen": ("Gastos de operación / margen financiero total", "%"),
    "pasivo_capital": ("Pasivo total / capital social y reservas", "veces"),
    "activo_total": ("Activo total", "millones de S/"),
}
NOMBRES_VARIABLES = {
    "nota": "Nota actual", "nota_t1": "Nota hace 1 semestre", "nota_t2": "Nota hace 2 semestres",
    "delta_1": "Cambio de nota en el último semestre", "delta_2": "Cambio de nota en el último año",
    "n_clasificadoras": "N.° de clasificadoras", "dispersion": "Discrepancia entre clasificadoras",
    "subio_t": "Alguna clasificadora subió la nota", "bajo_t": "Alguna clasificadora bajó la nota",
    "semestres_igual": "Semestres seguidos con la misma nota",
    "rcg": "Ratio de capital global", "pasivo_capital": "Pasivo / capital y reservas",
    "morosidad": "Morosidad", "alto_riesgo_u": "Cartera de alto riesgo", "provisiones": "Cobertura de provisiones",
    "gastos_adm": "Gastos administrativos / activo o cartera", "gastos_margen": "Gastos operativos / margen",
    "ing_fin_activo": "Ingresos financieros / activo productivo", "roe": "ROE", "roa": "ROA",
    "liquidez_mn": "Liquidez MN", "liquidez_me": "Liquidez ME", "log_activo": "Tamaño (log del activo)",
    "patrimonio_activo": "Patrimonio / activo", "log_creditos_personal": "Créditos por empleado (log)",
    "crec_activo_12": "Crecimiento del activo (12 meses)", "pct_tamano": "Percentil de tamaño en su tipo",
    "tipo_Banco": "Es banco", "tipo_Financiera": "Es financiera", "tipo_Caja Municipal": "Es caja municipal",
    "tipo_Caja Rural": "Es caja rural",
}
SUFIJOS = {"_d6": " · variación 6 meses", "_d12": " · variación 12 meses", "_vol12": " · volatilidad 12 meses",
           "_pend12": " · tendencia 12 meses", "_rel": " · frente a la mediana de su tipo"}
COLORES_CLASE = {
    "A": PALETA[MODO][0], "B": PALETA[MODO][3], "C o menor": PALETA[MODO][7],
    "Sube": SUBIO_BAJO[MODO][0], "Mantiene": T["tenue"], "Baja": SUBIO_BAJO[MODO][1],
}
ORDEN_MODELOS = ["Persistencia", "Regresión logística", "Random Forest", "LightGBM", "Red neuronal (MLP)"]


def nombre_variable(v: str) -> str:
    for suf, txt in SUFIJOS.items():
        if v.endswith(suf):
            base = v[: -len(suf)]
            return NOMBRES_VARIABLES.get(base, base) + txt
    return NOMBRES_VARIABLES.get(v, v)


def siguiente_periodo(etiqueta: str) -> str:
    anio, mes = int(etiqueta[:4]), int(etiqueta[5:7])
    return f"{anio + 1}-03" if mes == 9 else f"{anio}-09"


@st.cache_data(show_spinner="Cargando resultados de los modelos...")
def cargar_resultados(carpeta: str, modificado: float) -> dict:
    c = Path(carpeta)
    r = {n: pd.read_csv(c / f"{n}.csv", encoding="utf-8-sig") for n in
         ("metricas", "metricas_por_tipo", "metricas_por_semestre", "matrices_confusion",
          "importancia_variables", "pronostico", "predicciones_validacion")}
    import json
    r["resumen"] = json.loads((c / "resumen.json").read_text(encoding="utf-8"))
    return r


@st.cache_data(show_spinner="Cargando indicadores financieros...")
def cargar_financieros(ruta: str, ruta_mapeo: str, modificado: float) -> pd.DataFrame:
    f = pd.read_csv(ruta, encoding="utf-8-sig", parse_dates=["fecha"])
    m = pd.read_csv(ruta_mapeo, encoding="utf-8-sig")[["entidad", "tipo_sbs", "entidad_sbs"]]
    f = f.merge(m.dropna(subset=["entidad"]), on=["tipo_sbs", "entidad_sbs"], how="inner")
    f["activo_total"] = f["activo_total"] / 1000          # miles -> millones de soles
    f["alto_riesgo"] = f["alto_riesgo"].fillna(f["morosidad"] + f["refinanciados"])
    return f


hay_modelos = (DIR_RES / "resumen.json").exists()
RES = cargar_resultados(str(DIR_RES), (DIR_RES / "resumen.json").stat().st_mtime) if hay_modelos else None
hay_fin = ARCHIVO_FIN.exists() and ARCHIVO_MAPEO.exists()
FIN = cargar_financieros(str(ARCHIVO_FIN), str(ARCHIVO_MAPEO), ARCHIVO_FIN.stat().st_mtime) if hay_fin else None


def aviso_sin_modelos() -> None:
    st.info("Todavía no hay resultados de los modelos. Ejecute:")
    st.code("python descargar_financieros.py\npython preparar_dataset.py\npython entrenar_modelos.py",
            language="bash")


# --------------------------------------------------------------------------- #
# 5. Indicadores financieros
# --------------------------------------------------------------------------- #
with tab_fin:
    if FIN is None:
        aviso_sin_modelos()
    else:
        st.markdown("Indicadores financieros mensuales que publica la SBS para cada entidad "
                    "(base complementaria de los modelos). La nota de consenso de las "
                    "clasificadoras se muestra arriba para comparar.")
        ents_fin = sorted(FIN["entidad"].unique())
        c1, c2 = st.columns([1, 2])
        pref = entidad if entidad in ents_fin else ents_fin[0]
        ent_fin = c1.selectbox("Entidad", ents_fin, index=ents_fin.index(pref), key="entidad_fin")
        inds = c2.multiselect("Indicadores", list(INDICADORES_FIN),
                              default=["morosidad", "rcg", "roe", "liquidez_mn"],
                              format_func=lambda k: INDICADORES_FIN[k][0], key="indicadores_fin")
        fe = FIN[FIN["entidad"] == ent_fin].sort_values("fecha")
        limpio = fe["entidad_sbs"].str.replace(r"\*+|\d+/|\(\*\)", "", regex=True).str.strip()
        nombres = fe.assign(nombre=limpio).groupby("nombre")["fecha"].agg(["min", "max"]).sort_values("min")
        st.caption("Nombre en los cuadros de la SBS: " + " → ".join(
            f"{n} ({r['min']:%Y-%m} a {r['max']:%Y-%m})" for n, r in nombres.iterrows())
            + f" · Tipo: {', '.join(fe['tipo_sbs'].unique())}")

        notas_ent = (df[df["entidad"] == ent_fin].dropna(subset=["nota_num"])
                     .groupby("fecha")["nota_num"].median())
        if len(notas_ent):
            fig = go.Figure(go.Scatter(
                x=notas_ent.index, y=notas_ent.values, mode="lines+markers", name="Nota de consenso",
                line=dict(color=PALETA[MODO][0], width=2, shape="hv"),
                marker=dict(size=7, line=dict(width=2, color=T["fondo"])),
                text=[nota_de(v) for v in notas_ent.values],
                hovertemplate="Mediana de las clasificadoras: <b>%{text}</b><extra></extra>"))
            estilo(fig, 220)
            fig.update_layout(margin=dict(t=8), showlegend=False)
            eje_de_notas(fig, notas_ent)
            st.markdown("**Nota de consenso (mediana de las clasificadoras)**")
            mostrar(fig)

        columnas_graf = st.columns(2)
        for i, ind in enumerate(inds):
            titulo, unidad = INDICADORES_FIN[ind]
            serie = fe.set_index("fecha")[ind].dropna()
            if serie.empty:
                columnas_graf[i % 2].caption(f"{titulo}: sin datos para esta entidad.")
                continue
            tipo_e = fe["tipo_sbs"].iloc[-1]
            med = (FIN[FIN["tipo_sbs"] == tipo_e].groupby("fecha")[ind].median()
                   .loc[serie.index.min():serie.index.max()])
            fig = go.Figure([
                go.Scatter(x=med.index, y=med.values, name=f"Mediana {tipo_e.lower()}s",
                           line=dict(color=T["tenue"], width=1.5, dash="dot"),
                           hovertemplate="%{y:,.2f}<extra>Mediana del tipo</extra>"),
                go.Scatter(x=serie.index, y=serie.values, name=ent_fin,
                           line=dict(color=PALETA[MODO][1], width=2),
                           hovertemplate="%{y:,.2f}<extra>" + ent_fin + "</extra>"),
            ])
            estilo(fig, 300)
            fig.update_layout(margin=dict(t=30))
            fig.update_yaxes(title=dict(text=unidad, font=dict(color=T["tenue"], size=12)))
            with columnas_graf[i % 2]:
                st.markdown(f"**{titulo}**")
                mostrar(fig)
        st.caption(f"Fuente: [SBS – Boletín estadístico]({FUENTE_FIN}), cuadros de indicadores "
                   "financieros y balance general por empresa. Datos hasta "
                   f"{FIN['fecha'].max():%m/%Y}. La línea punteada es la mediana de las entidades del mismo tipo.")

# --------------------------------------------------------------------------- #
# 6. Modelos predictivos
# --------------------------------------------------------------------------- #
with tab_mod:
    if RES is None:
        aviso_sin_modelos()
    else:
        resumen = RES["resumen"]
        obj = st.radio("Variable objetivo", list(resumen["objetivos"]), horizontal=True,
                       format_func=lambda k: resumen["objetivos"][k]["titulo"], key="objetivo_modelos")
        info = resumen["objetivos"][obj]
        clases = info["clases"]
        st.caption(
            f"Validación con ventana expansiva: para cada semestre de origen desde {resumen['inicio_prueba']} "
            f"hasta {resumen['ultimo_origen_prueba']} ({resumen['semestres_prueba']} semestres), cada modelo se "
            "entrena solo con los semestres anteriores y predice la nota del semestre siguiente. Los "
            f"hiperparámetros se eligieron con los semestres {resumen['inicio_validacion']} a "
            f"{resumen['inicio_prueba']}, que no se usan para medir. Base: {resumen['filas_modelo']} "
            f"observaciones entidad-semestre de {resumen['entidades']} entidades y {resumen['variables']} variables. "
            f"Resultados generados el {resumen['generado']}.")

        met = RES["metricas"][RES["metricas"]["objetivo"] == obj].set_index("modelo").reindex(ORDEN_MODELOS)
        mejor = info["mejor_modelo"]
        k = st.columns(4)
        k[0].metric("Modelo elegido", mejor, border=True,
                    help="Elegido con los semestres de validación (promedio de macro-F1 y balanced accuracy).")
        k[1].metric("Macro-F1", f"{met.at[mejor, 'macro_f1']:.3f}",
                    f"{met.at[mejor, 'macro_f1'] - met.at['Persistencia', 'macro_f1']:+.3f} vs. persistencia",
                    border=True)
        k[2].metric("Balanced accuracy", f"{met.at[mejor, 'balanced_accuracy']:.3f}", border=True)
        k[3].metric("Aciertos cuando la nota cambia", f"{met.at[mejor, 'aciertos_en_cambios'] * 100:.0f}%",
                    f"{int(met.at[mejor, 'n_cambios'])} casos", delta_color="off", delta_arrow="off",
                    border=True)

        tabla = met[["macro_f1", "macro_f1_ic_inf", "macro_f1_ic_sup", "balanced_accuracy", "accuracy",
                     "roc_auc", "pr_auc", "log_loss", "aciertos_en_cambios", "falsas_alarmas",
                     "prob_supera_persistencia"]].copy()
        tabla["ic"] = [f"[{a:.3f} – {b:.3f}]" for a, b in zip(tabla["macro_f1_ic_inf"], tabla["macro_f1_ic_sup"])]
        tabla = tabla.drop(columns=["macro_f1_ic_inf", "macro_f1_ic_sup"])
        tabla.index.name = "Modelo"
        st.markdown("**Comparación de modelos (semestres de prueba)**")
        st.dataframe(
            tabla[["macro_f1", "ic", "balanced_accuracy", "accuracy", "roc_auc", "pr_auc", "log_loss",
                   "aciertos_en_cambios", "falsas_alarmas", "prob_supera_persistencia"]],
            width="stretch",
            column_config={
                "macro_f1": st.column_config.NumberColumn("Macro-F1", format="%.3f"),
                "ic": "IC 95 % macro-F1",
                "balanced_accuracy": st.column_config.NumberColumn("Balanced acc.", format="%.3f"),
                "accuracy": st.column_config.NumberColumn("Accuracy", format="%.3f"),
                "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
                "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
                "log_loss": st.column_config.NumberColumn("Log-loss", format="%.3f"),
                "aciertos_en_cambios": st.column_config.NumberColumn("Acierto en cambios", format="percent"),
                "falsas_alarmas": st.column_config.NumberColumn("Falsas alarmas", format="percent"),
                "prob_supera_persistencia": st.column_config.NumberColumn("P(supera a persistencia)",
                                                                          format="percent"),
            })
        st.caption("Macro-F1 y balanced accuracy dan el mismo peso a cada clase, por eso son las métricas "
                   "principales con clases desbalanceadas. El intervalo de confianza sale de un bootstrap de "
                   "semestres completos. *Acierto en cambios*: % de casos en que la categoría (o la nota) "
                   "realmente cambió y el modelo lo anticipó. *Falsas alarmas*: % de casos sin cambio en que "
                   "el modelo predijo uno. La persistencia (repetir la nota actual) es la línea base.")

        c1, c2 = st.columns(2)
        with c1:
            pt = RES["metricas_por_tipo"]
            pt = pt[pt["objetivo"] == obj]
            fig = go.Figure()
            for i, modelo in enumerate(ORDEN_MODELOS):
                g = pt[pt["modelo"] == modelo].set_index("tipo").reindex(
                    ["Banco", "Financiera", "Caja Municipal", "Caja Rural"])
                fig.add_trace(go.Bar(
                    x=g.index, y=g["macro_f1"], name=modelo,
                    marker_color=T["tenue"] if modelo == "Persistencia" else PALETA[MODO][i - 1],
                    customdata=g["n"], hovertemplate="%{y:.3f} (n = %{customdata})<extra>" + modelo + "</extra>"))
            estilo(fig, 380, unificado=False)
            fig.update_layout(barmode="group", bargap=0.2, margin=dict(t=60))
            fig.update_yaxes(range=[0, 1])
            st.markdown("**Macro-F1 por tipo de entidad**")
            mostrar(fig)
        with c2:
            pf = RES["metricas_por_semestre"]
            pf = pf[pf["objetivo"] == obj]
            fig = go.Figure()
            for i, modelo in enumerate(ORDEN_MODELOS):
                g = pf[pf["modelo"] == modelo]
                if modelo not in (mejor, "Persistencia"):
                    continue
                fig.add_trace(go.Scatter(
                    x=g["etiqueta"], y=g["macro_f1"], name=modelo, mode="lines+markers",
                    line=dict(color=T["tenue"] if modelo == "Persistencia" else PALETA[MODO][0], width=2,
                              dash="dot" if modelo == "Persistencia" else "solid"),
                    marker=dict(size=6), hovertemplate="%{y:.3f}<extra>" + modelo + "</extra>"))
            estilo(fig, 380)
            fig.update_layout(margin=dict(t=60))
            fig.update_xaxes(type="category", tickangle=-45, hoverformat=None)
            fig.update_yaxes(range=[0, 1.02])
            st.markdown(f"**Macro-F1 por semestre de origen · {mejor} frente a persistencia**")
            mostrar(fig)

        c3, c4 = st.columns(2)
        with c3:
            modelo_cm = st.selectbox("Matriz de confusión del modelo", ORDEN_MODELOS,
                                     index=ORDEN_MODELOS.index(mejor), key="modelo_cm")
            cm = RES["matrices_confusion"]
            cm = cm[(cm["objetivo"] == obj) & (cm["modelo"] == modelo_cm)]
            mat = cm.pivot(index="real", columns="prediccion", values="n").reindex(index=clases, columns=clases)
            fila_pct = mat.div(mat.sum(axis=1), axis=0) * 100
            escala = AZUL if MODO == "light" else AZUL[::-1]
            fig = go.Figure(go.Heatmap(
                z=fila_pct.values, x=[f"Pred. {c}" for c in clases], y=[f"Real {c}" for c in clases],
                zmin=0, zmax=100, xgap=3, ygap=3, showscale=False,
                colorscale=[[i / (len(escala) - 1), c] for i, c in enumerate(escala)],
                text=[[f"{int(n)}<br>({p:.0f}%)" for n, p in zip(fn, fp)] for fn, fp in zip(mat.values, fila_pct.values)],
                texttemplate="%{text}", textfont=dict(size=13),
                hovertemplate="%{y} → %{x}: %{text}<extra></extra>"))
            estilo(fig, 340, unificado=False)
            fig.update_layout(margin=dict(t=8))
            fig.update_yaxes(autorange="reversed", showgrid=False)
            fig.update_xaxes(showspikes=False)
            mostrar(fig)
            st.caption("Cada fila suma 100 %: muestra cómo se reparten las predicciones para cada clase real.")
        with c4:
            imp = RES["importancia_variables"]
            opciones = [m for m in ORDEN_MODELOS if m in set(imp["modelo"])]
            modelo_imp = st.selectbox("Importancia de variables del modelo", opciones,
                                      index=opciones.index(mejor) if mejor in opciones else 0, key="modelo_imp")
            g = (imp[(imp["objetivo"] == obj) & (imp["modelo"] == modelo_imp)]
                 .sort_values("importancia", ascending=False).head(15).iloc[::-1])
            fig = go.Figure(go.Bar(
                x=g["importancia"] * 100, y=[nombre_variable(v) for v in g["variable"]], orientation="h",
                marker_color=PALETA[MODO][0], hovertemplate="%{x:.1f}%<extra></extra>"))
            estilo(fig, 420, unificado=False)
            fig.update_layout(margin=dict(t=8))
            fig.update_xaxes(ticksuffix="%", showspikes=False)
            fig.update_yaxes(showgrid=False, tickfont=dict(color=T["secundaria"], size=12))
            mostrar(fig)
            st.caption("Participación de cada variable en el modelo final (ganancia en LightGBM, impureza "
                       "en Random Forest y coeficientes estandarizados en la regresión logística).")

# --------------------------------------------------------------------------- #
# 7. Pronóstico
# --------------------------------------------------------------------------- #
with tab_pron:
    if RES is None:
        aviso_sin_modelos()
    else:
        resumen = RES["resumen"]
        pr = RES["pronostico"]
        info_p = resumen["pronostico"]
        destino = siguiente_periodo(info_p["origen"])
        st.markdown(f"Pronóstico de la clasificación de **{destino}** a partir de la nota de "
                    f"**{info_p['origen']}** y de los indicadores financieros. Se usa el mejor modelo de cada "
                    "objetivo, elegido en los semestres de validación.")
        base_info = st.radio(
            "Información financiera", ["pronostico_actual", "pronostico"], horizontal=True,
            format_func=lambda k: (f"Último mes publicado ({info_p['corte_actual']})" if k == "pronostico_actual"
                                   else f"Corte del último informe ({info_p['corte_estricto']})"),
            help="Las clasificaciones de marzo usan estados financieros a diciembre y las de septiembre a junio. "
                 "El modelo se validó con ese corte; con el último mes publicado el pronóstico incorpora "
                 "información más reciente (se actualiza solo cada mes).")
        pc = pr[(pr["conjunto"] == base_info) & pr["es_mejor"]]
        cat = pc[pc["objetivo"] == "categoria"].set_index("entidad")
        cam = pc[pc["objetivo"] == "cambio"].set_index("entidad")
        tabla = pd.DataFrame({
            "Tipo": cat["tipo"],
            "Nota actual": cat["nota"].map(nota_de),
            "Categoría actual": cat["categoria_t"],
            "Categoría pronosticada": cat["prediccion"],
            "P(A)": cat["p_A"], "P(B)": cat["p_B"], "P(C o menor)": cat["p_C o menor"],
            "Cambio pronosticado": cam["prediccion"],
            "P(baja)": cam["p_Baja"], "P(sube)": cam["p_Sube"],
        })
        # Alerta: probabilidad de rebaja frente a la frecuencia histórica de rebajas.
        tasa_baja = resumen["objetivos"]["cambio"]["distribucion"]["Baja"] / resumen["filas_modelo"]
        riesgo = tabla["P(baja)"] / tasa_baja
        tabla.insert(len(tabla.columns) - 1, "Riesgo relativo de rebaja", riesgo)
        tabla.insert(0, "Alerta", pd.cut(riesgo, [-1, 1.5, 3, float("inf")], labels=["Baja", "Media", "Alta"]))
        tabla = tabla[["Tipo", "Nota actual", "Categoría actual", "Categoría pronosticada", "Alerta",
                       "P(baja)", "Riesgo relativo de rebaja", "P(sube)", "Cambio pronosticado",
                       "P(A)", "P(B)", "P(C o menor)"]]
        tabla.index.name = "Entidad"
        tipos_p = st.multiselect("Tipo de entidad", ["Banco", "Financiera", "Caja Municipal", "Caja Rural"],
                                 placeholder="Todos", key="tipos_pron")
        if tipos_p:
            tabla = tabla[tabla["Tipo"].isin(tipos_p)]
        tabla = tabla.sort_values(["P(baja)"], ascending=False)

        alertas_baja = tabla[(tabla["Cambio pronosticado"] == "Baja") |
                             (tabla["Categoría pronosticada"] != tabla["Categoría actual"])]
        k = st.columns(4)
        k[0].metric("Entidades", len(tabla), border=True)
        k[1].metric("Con rebaja pronosticada", int((tabla["Cambio pronosticado"] == "Baja").sum()), border=True)
        k[2].metric("Cambio de categoría pronosticado",
                    int((tabla["Categoría pronosticada"] != tabla["Categoría actual"]).sum()), border=True)
        k[3].metric("Alerta alta de rebaja", int((tabla["Alerta"] == "Alta").sum()), border=True,
                    help=f"Probabilidad de rebaja de al menos 3 veces la frecuencia histórica ({tasa_baja:.1%}).")

        st.dataframe(
            tabla, width="stretch", height=min(36 * (len(tabla) + 1), 620),
            column_config={
                "P(A)": st.column_config.ProgressColumn("P(A)", format="percent", min_value=0, max_value=1),
                "P(B)": st.column_config.ProgressColumn("P(B)", format="percent", min_value=0, max_value=1),
                "P(C o menor)": st.column_config.ProgressColumn("P(C o menor)", format="percent",
                                                                min_value=0, max_value=1),
                "P(baja)": st.column_config.ProgressColumn("P(baja)", format="percent", min_value=0, max_value=1),
                "P(sube)": st.column_config.ProgressColumn("P(sube)", format="percent", min_value=0, max_value=1),
                "Riesgo relativo de rebaja": st.column_config.NumberColumn(
                    "Riesgo relativo", format="%.1f×",
                    help="Probabilidad de rebaja dividida entre la frecuencia histórica de rebajas."),
            })
        mod_cat = resumen["objetivos"]["categoria"]["mejor_modelo"]
        mod_cam = resumen["objetivos"]["cambio"]["mejor_modelo"]
        st.caption(f"Categoría: {mod_cat}. Cambio de nota: {mod_cam}. Ordenado por probabilidad de rebaja. "
                   f"Alerta alta: probabilidad de rebaja ≥ 3 veces la frecuencia histórica ({tasa_baja:.1%}); media: entre 1.5 y 3 "
                   "veces. Las probabilidades son estimaciones del modelo, no una opinión de las clasificadoras ni de la SBS.")

        with st.expander("Pronóstico de cada modelo para una entidad"):
            ent_p = st.selectbox("Entidad", sorted(tabla.index), key="entidad_pron")
            todos = pr[(pr["conjunto"] == base_info) & (pr["entidad"] == ent_p)]
            filas = []
            for modelo in ORDEN_MODELOS:
                a = todos[(todos["modelo"] == modelo) & (todos["objetivo"] == "categoria")]
                b = todos[(todos["modelo"] == modelo) & (todos["objetivo"] == "cambio")]
                if a.empty:
                    continue
                filas.append({"Modelo": modelo, "Categoría": a["prediccion"].iloc[0],
                              "P(categoría)": float(a[[f"p_{c}" for c in resumen["objetivos"]["categoria"]["clases"]]].max(axis=1).iloc[0]),
                              "Cambio": b["prediccion"].iloc[0],
                              "P(baja)": float(b["p_Baja"].iloc[0]), "P(sube)": float(b["p_Sube"].iloc[0])})
            st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch",
                         column_config={k: st.column_config.NumberColumn(k, format="percent")
                                        for k in ("P(categoría)", "P(baja)", "P(sube)")})

        with st.expander("¿Qué tan bien le fue al modelo con esta entidad en el pasado?"):
            pv = RES["predicciones_validacion"]
            ent_h = st.selectbox("Entidad", sorted(pv["entidad"].unique()), key="entidad_hist")
            h = pv[(pv["entidad"] == ent_h) & (pv["objetivo"] == "categoria") & (pv["modelo"] == mod_cat)]
            h2 = pv[(pv["entidad"] == ent_h) & (pv["objetivo"] == "cambio") & (pv["modelo"] == mod_cam)]
            hist = pd.DataFrame({
                "Origen": h["etiqueta"].values, "Destino": [siguiente_periodo(e) for e in h["etiqueta"]],
                "Nota en origen": h["nota"].map(nota_de).values,
                "Categoría real": h["real"].values, "Categoría pronosticada": h["prediccion"].values,
            })
            hist = hist.merge(pd.DataFrame({"Origen": h2["etiqueta"].values, "Cambio real": h2["real"].values,
                                            "Cambio pronosticado": h2["prediccion"].values}), on="Origen", how="left")
            st.dataframe(hist.sort_values("Origen", ascending=False), hide_index=True, width="stretch")

# --------------------------------------------------------------------------- #
# 8. Datos e informes
# --------------------------------------------------------------------------- #
with tab_datos:
    buscar = st.text_input("Buscar entidad", placeholder="Ej.: INTERBANK, CMAC, Rímac...")
    vista = dff if not buscar else dff[dff["entidad"].str.contains(buscar, case=False, regex=False)]
    st.dataframe(
        vista.sort_values(["fecha", "tipo_entidad", "entidad"], ascending=[False, True, True])
        [["etiqueta", "tipo_entidad", "entidad", "clasificadora", "nota", "nota_num",
          "cambio", "url_pdf"]],
        width="stretch", hide_index=True, height=480,
        column_config={
            "etiqueta": "Periodo", "tipo_entidad": "Tipo de entidad", "entidad": "Entidad",
            "clasificadora": "Clasificadora", "nota": "Nota",
            "nota_num": st.column_config.NumberColumn("Escala 1–15", format="%d"),
            "cambio": "Cambio",
            "url_pdf": st.column_config.LinkColumn("Informe", display_text="Abrir PDF"),
        })
    st.download_button("Descargar datos filtrados (CSV)",
                       vista.to_csv(index=False).encode("utf-8-sig"),
                       file_name="clasificaciones_sbs_filtrado.csv", mime="text/csv")

    with st.expander("Metodología"):
        st.markdown(f"""
- **Fuente:** SBS, *Clasificaciones e Informes Semestrales de las Empresas Clasificadoras de
  Riesgo* ([enlace]({FUENTE})), publicada según la Res. SBS N.° 18400-2010.
- **Periodicidad:** dos informes por año (marzo y septiembre). Cada nota es un enlace al
  informe semestral en PDF de la clasificadora.
- **Escala:** fortaleza financiera de A+ (mejor) a E- (peor). Para graficar, cada nota se
  convierte a un número: E- = 1, E = 2, … , A- = 13, A = 14, A+ = 15. Un escalón es la
  distancia entre dos notas consecutivas.
- **RET:** clasificación retirada; aparece en las tablas pero no en los gráficos.
- **Clasificadoras:** la SBS muestra los nombres actuales (p. ej. Equilibrium figura como
  Moody's Local). Las tres destacadas por defecto son las de mayor cobertura.
- **Descarga:** `scraper_sbs.py` usa Selenium porque la web de la SBS tiene protección
  contra bots. Los datos de este dashboard se descargaron el {actualizado}.
""")
