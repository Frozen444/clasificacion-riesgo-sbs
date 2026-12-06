"""
Dashboard: clasificación de riesgo de las empresas supervisadas por la SBS
=========================================================================

Lee data/clasificaciones_sbs.csv (generado por scraper_sbs.py) y muestra la
serie de tiempo de las notas que cada empresa clasificadora de riesgo le asigna
a cada entidad.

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
FUENTE = "https://www.sbs.gob.pe/app/iece/paginas/MostrarResumenClasificaciones.aspx"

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
    st.caption(f"**Fuente:** [SBS – Clasificaciones e informes semestrales]({FUENTE})  \n"
               f"Datos descargados el {actualizado}.")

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
    f"marzo y septiembre, {anio_min}–{anio_max}). Las clasificaciones reflejan la opinión "
    "de cada clasificadora, no la de la SBS.")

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

tab_ent, tab_comp, tab_sis, tab_coin, tab_datos = st.tabs([
    "📈 Evolución por entidad", "⚖️ Comparar entidades", "🏦 Panorama del sistema",
    "🤝 Coincidencia entre clasificadoras", "📄 Datos e informes"])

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
# 5. Datos e informes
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
