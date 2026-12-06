# Clasificación de riesgo de las empresas supervisadas por la SBS

**Dashboard en línea:** https://clasificacion-riesgo-sbs.streamlit.app/

**Curso:** Formulación, Evaluación y Gestión de Proyectos

**Integrantes:**
- Arturo Moisés Becerra Delgado
- Bruno Alessandro Solórzano Rivera
- Carla Viviana García Galarza
- Leonardo Félix Quesada Tinco

## ¿Qué hace este proyecto?

1. **`scraper_sbs.py`** descarga de la web de la SBS todas las clasificaciones de riesgo
   publicadas en
   [Clasificaciones e Informes Semestrales de las Empresas Clasificadoras de Riesgo](https://www.sbs.gob.pe/app/iece/paginas/MostrarResumenClasificaciones.aspx):
   - 30 periodos semestrales (marzo y septiembre, desde 2012 hasta hoy).
   - Los 13 tipos de entidad: bancos, cajas municipales y rurales, financieras,
     empresas de créditos, seguros, cooperativas, fondos, etc.
   - Las 6 clasificadoras: Apoyo & Asociados, Moody's Local, PCR, Class & Asociados,
     JCR LATAM y MicroRate.
   - La nota de cada clasificadora, el indicador de si subió o bajó, y el enlace al
     PDF del informe semestral.
2. **`dashboard.py`** es un dashboard en Streamlit con la serie de tiempo de las notas.
   Por defecto muestra las 3 clasificadoras con mayor cobertura (Apoyo & Asociados,
   Moody's Local y PCR), y se pueden activar las demás desde el filtro.

## Instalación (una sola vez)

Se necesita **Python 3.10 o superior** y **Google Chrome o Microsoft Edge**
(Edge viene instalado en Windows). Desde la carpeta del proyecto:

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Esto crea el entorno `.venv` con las librerías. No lo copie al compartir el proyecto
(es propio de cada computadora y pesa mucho): cada integrante lo crea con estos dos comandos.

## Ejecutar desde Visual Studio Code

1. **Archivo > Abrir carpeta...** y elija la carpeta del proyecto.
2. **Terminal > Ejecutar tarea...** y elija:
   - **1. Descargar datos de la SBS**: corre `scraper_sbs.py`.
   - **2. Abrir dashboard**: corre `streamlit run dashboard.py` y abre el navegador.
     También se abre con **Ctrl+Shift+B**.
3. Para detener el dashboard, haga clic en el terminal de la tarea y pulse **Ctrl+C**
   (o use el ícono de la papelera).

Las tareas usan el Python de `.venv`, así que no hace falta activar nada. VS Code
recomendará instalar la extensión de Python (útil para editar el código, pero no es
necesaria para ejecutar las tareas).

## Uso desde la terminal

(Con el entorno activado: `.venv\Scripts\activate`.)

### 1. Descargar los datos

```bash
python scraper_sbs.py
```

- Se abre una ventana de Chrome o Edge controlada por el script. **No la cierre**:
  la web de la SBS tiene una protección contra bots (Incapsula) que solo deja pasar
  a un navegador real. La ventana se cierra sola al terminar.
- El servidor de la SBS tarda entre 20 y 60 segundos por consulta, así que la descarga
  completa toma entre 20 y 30 minutos.
- Es incremental: cada periodo se guarda en `data/html/`. Si se interrumpe, al volver
  a ejecutarlo continúa donde se quedó. Para un periodo nuevo (p. ej. marzo de 2027)
  basta con volver a ejecutarlo.

Resultado:

| Archivo | Contenido |
|---|---|
| `data/clasificaciones_sbs.csv` | Una fila por entidad, periodo y clasificadora (formato largo) |
| `data/clasificaciones_sbs.xlsx` | Lo mismo en Excel, con una hoja adicional de notas por clasificadora |
| `data/html/*.html` | Página original de cada periodo (respaldo) |

Opciones útiles:

```bash
python scraper_sbs.py --desde 2020           # solo desde 2020
python scraper_sbs.py --actualizar           # vuelve a descargar todo
python scraper_sbs.py --solo-procesar        # rehace el CSV con el HTML ya guardado
python scraper_sbs.py --navegador edge       # fuerza Edge (o chrome)
python scraper_sbs.py --pdfs --tipo Banco    # además baja los PDFs de los bancos
```

> Los PDFs de todas las entidades suman miles de archivos. Por eso el dashboard
> enlaza a cada informe en lugar de descargarlos todos. Con `--pdfs` se guardan en
> `data/pdfs/<periodo>/`. Si la SBS rechaza la descarga directa, el script lo avisa.

### 2. Abrir el dashboard

```bash
streamlit run dashboard.py
```

Se abre en el navegador (http://localhost:8501). Tiene cinco pestañas:

| Pestaña | Qué muestra |
|---|---|
| **Evolución por entidad** | Serie de tiempo de la nota de cada clasificadora para una entidad, la última nota con su variación y la tabla de notas por periodo con enlaces a los PDFs |
| **Comparar entidades** | Hasta 8 entidades en el mismo gráfico, con la nota de una clasificadora o el promedio de todas |
| **Panorama del sistema** | Mapa de calor de las notas (entidad × periodo), distribución por categoría (A–E) y número de mejoras y rebajas por periodo |
| **Coincidencia entre clasificadoras** | Porcentaje de casos en que las clasificadoras dan la misma nota, y las discrepancias del último periodo |
| **Datos e informes** | Tabla completa con buscador, enlaces a los PDFs y descarga en CSV |

El filtro lateral (tipo de entidad, clasificadoras y años) aplica a todas las pestañas.

## Metodología

- **Escala** (fortaleza financiera, Res. SBS N.° 18400-2010): de A+ (mejor) a E- (peor).
  Para graficar, cada nota se convierte a un número: E- = 1, E = 2, …, A- = 13, A = 14,
  A+ = 15. Un *escalón* es la distancia entre dos notas consecutivas (p. ej. A → A-).
- **RET** significa clasificación retirada. Aparece en las tablas pero no en los gráficos.
- La SBS muestra a las clasificadoras con su nombre actual (p. ej. Equilibrium aparece
  como Moody's Local).
- Las clasificaciones son la opinión de cada clasificadora, no de la SBS.

## Columnas del CSV

| Columna | Descripción |
|---|---|
| `periodo` | Código SBS del periodo (`202602` = 2026, septiembre) |
| `anio`, `mes`, `fecha`, `etiqueta` | Año, mes del informe, fecha de fin de mes y etiqueta `AAAA-MM` |
| `tipo_entidad`, `entidad` | Tipo y nombre de la empresa clasificada |
| `clasificadora` | Nombre corto de la clasificadora |
| `clasificadora_sbs` | Nombre tal como aparece en la SBS |
| `nota`, `nota_num` | Nota (A+ … E-, RET) y su valor en la escala 1–15 |
| `cambio` | `Subió` / `Bajó` frente al informe anterior (según la SBS) |
| `cod_clasificadora`, `url_pdf` | Código SBS de la clasificadora y enlace al PDF del informe |

## Problemas frecuentes

- **"No se pudo abrir Chrome ni Edge":** instale Google Chrome, o actualice Edge. Selenium
  descarga el driver solo, pero necesita internet la primera vez.
- **El script se queda esperando en el primer paso:** la verificación anti-bots no se
  completó. Ciérrelo con Ctrl+C y vuelva a ejecutarlo sin `--oculto`. El modo oculto
  (headless) suele ser bloqueado por la SBS.
- **El dashboard dice que no hay datos:** ejecute primero `python scraper_sbs.py`.
