# Predicción de la clasificación de riesgo de las entidades del sistema financiero peruano

**Dashboard en línea:** https://clasificacion-riesgo-sbs.streamlit.app/

**Informe técnico:** [`informe/Informe_Tecnico_Clasificacion_Riesgo_SBS.pdf`](informe/Informe_Tecnico_Clasificacion_Riesgo_SBS.pdf)

**Curso:** Formulación, Evaluación y Gestión de Proyectos

**Integrantes:**
- Arturo Moisés Becerra Delgado
- Bruno Alessandro Solórzano Rivera
- Carla Viviana García Galarza
- Leonardo Félix Quesada Tinco

## Objetivo

Predecir la clasificación de riesgo del semestre siguiente de bancos, financieras, cajas
municipales y cajas rurales a partir de su historial de notas (SBS, desde marzo de 2012) y
de sus indicadores financieros mensuales (solvencia, calidad de cartera, eficiencia,
rentabilidad y liquidez, también publicados por la SBS).

Se predicen dos variables:

| Objetivo | Clases | Para qué sirve |
|---|---|---|
| **Categoría en t+1** | A (A-, A, A+) · B (B-, B, B+) · C o menor | Nivel de riesgo esperado el próximo semestre |
| **Cambio de nota en t+1** | Baja · Se mantiene · Sube | Anticipar mejoras o rebajas (cambios y persistencia) |

## Arquitectura

```
 SBS · Clasificaciones semestrales          SBS · Boletín estadístico mensual
 (Selenium, página con anti-bots)           (Excel por empresa, descarga directa)
            │                                            │
     scraper_sbs.py                             descargar_financieros.py
            │                                            │
 data/clasificaciones_sbs.csv                 data/financieros_sbs.csv
            └──────────────────┬─────────────────────────┘
                     preparar_dataset.py
         (cruce de nombres, corte temporal sin fuga de datos,
          rezagos, tendencias, volatilidad, ratios relativos)
                               │
                    data/dataset_modelo.csv
                               │
                     entrenar_modelos.py
   (persistencia, regresión logística, Random Forest, LightGBM, MLP;
    ventana expansiva por semestre; métricas por tipo de entidad)
                               │
                         resultados/*.csv
                 ┌─────────────┴──────────────┐
           dashboard.py                generar_informe.py
      (Streamlit Cloud)            (informe técnico en PDF)
```

| Script | Qué hace | Resultado |
|---|---|---|
| `scraper_sbs.py` | Descarga las clasificaciones de riesgo de los 30 semestres (marzo 2012 en adelante), las 6 clasificadoras y los 13 tipos de entidad | `data/clasificaciones_sbs.csv` / `.xlsx` |
| `descargar_financieros.py` | Descarga los cuadros mensuales de la SBS: indicadores financieros (B-2401, B-3301, C-1301, C-2301) y balance general (B-2201, B-3101, C-1101, C-2101), desde diciembre de 2010 | `data/financieros_sbs.csv` |
| `preparar_dataset.py` | Integra ambas bases y construye las variables del modelo | `data/dataset_modelo.csv`, `data/mapeo_entidades.csv` |
| `entrenar_modelos.py` | Elige hiperparámetros, valida con ventana expansiva, compara modelos y genera el pronóstico | `resultados/` |
| `generar_informe.py` | Arma el informe técnico con tablas y gráficos de los resultados | `informe/*.pdf` |
| `dashboard.py` | Dashboard en Streamlit | — |

### ¿Por qué el Boletín Estadístico de la SBS como base complementaria?

- **Rigor institucional:** es la información oficial que las propias entidades reportan a su
  supervisor, con las mismas definiciones (Glosario de Términos e Indicadores de la SBS).
- **Periodicidad:** mensual, desde antes de 2012; permite construir tendencias y volatilidad
  con 6 y 12 meses de historia antes de cada clasificación.
- **Cobertura:** tiene un cuadro de indicadores y un balance por empresa para cada una de las
  cuatro tipologías (bancos, financieras, cajas municipales y cajas rurales).
- **Acceso:** los Excel se descargan sin navegador, lo que permite la actualización automática.

El BCRP publica sobre todo agregados por tipo de institución (no por empresa) y la SMV solo
cubre a las entidades que emiten valores, por eso se usan como contexto y no como fuente.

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
2. **Terminal > Ejecutar tarea...** y elija, en orden:
   1. **Descargar clasificaciones de la SBS** (`scraper_sbs.py`, 20–30 minutos).
   2. **Descargar indicadores financieros de la SBS** (`descargar_financieros.py`, 2–5 minutos la primera vez).
   3. **Preparar dataset y entrenar modelos** (`preparar_dataset.py` y `entrenar_modelos.py`, unos minutos).
   4. **Generar informe técnico (PDF)** (`generar_informe.py`).
   5. **Abrir dashboard** (`streamlit run dashboard.py`; también con **Ctrl+Shift+B**).
3. Para detener el dashboard, haga clic en el terminal de la tarea y pulse **Ctrl+C**.

Los datos y resultados ya vienen en el repositorio: para solo ver el dashboard basta con el paso 5.

## Uso desde la terminal

(Con el entorno activado: `.venv\Scripts\activate`.)

```bash
python scraper_sbs.py            # 1. clasificaciones (abre una ventana de Chrome/Edge)
python descargar_financieros.py  # 2. indicadores financieros mensuales
python preparar_dataset.py       # 3. integración y variables
python entrenar_modelos.py       # 4. modelos, validación y pronóstico
python generar_informe.py        # 5. informe técnico en PDF
streamlit run dashboard.py       # 6. dashboard en http://localhost:8501
```

### Descarga de las clasificaciones

- Se abre una ventana de Chrome o Edge controlada por el script. **No la cierre**:
  la web de la SBS tiene una protección contra bots (Incapsula) que solo deja pasar
  a un navegador real. La ventana se cierra sola al terminar.
- El servidor de la SBS tarda entre 20 y 60 segundos por consulta, así que la descarga
  completa toma entre 20 y 30 minutos.
- Es incremental: cada periodo se guarda en `data/html/`. Si se interrumpe, al volver
  a ejecutarlo continúa donde se quedó.

```bash
python scraper_sbs.py --desde 2020           # solo desde 2020
python scraper_sbs.py --actualizar           # vuelve a descargar todo
python scraper_sbs.py --solo-procesar        # rehace el CSV con el HTML ya guardado
python scraper_sbs.py --navegador edge       # fuerza Edge (o chrome)
python scraper_sbs.py --pdfs --tipo Banco    # además baja los PDFs de los bancos
```

### Descarga de los indicadores financieros

- Es incremental: solo baja los meses que faltan en `data/financieros_sbs.csv` (y vuelve a
  revisar el último, porque la SBS a veces corrige cifras). Los Excel originales quedan en
  `data/financiero_xls/` (no se suben a GitHub).
- `python descargar_financieros.py --actualizar` vuelve a procesar todos los meses.

## Actualización automática (la web se actualiza sola)

El dashboard está publicado en Streamlit Community Cloud y se vuelve a publicar, en el mismo
enlace, cada vez que cambia la rama `main` de GitHub.

- **Indicadores financieros y modelos:** la tarea de GitHub Actions
  [`.github/workflows/actualizar_datos.yml`](.github/workflows/actualizar_datos.yml) corre los
  días 5 y 20 de cada mes. Si la SBS publicó un mes nuevo, lo descarga, rehace el dataset,
  reentrena los modelos y sube los resultados; el pronóstico del dashboard pasa a usar ese mes.
  También se puede lanzar a mano desde la pestaña **Actions** del repositorio (**Run workflow**).
- **Clasificaciones (marzo y septiembre):** la página de clasificaciones de la SBS bloquea a los
  navegadores automáticos sin pantalla, así que no puede correr en GitHub. Cuando salga un nuevo
  periodo, un integrante ejecuta `python scraper_sbs.py` y sube `data/clasificaciones_sbs.csv`.
  Al subirlo, GitHub Actions reentrena los modelos automáticamente.

## Metodología (resumen)

El detalle, con resultados y limitaciones, está en el informe técnico.

- **Unidad de análisis:** entidad × semestre de clasificación. La nota de cada semestre es la
  mediana de las notas de las clasificadoras (redondeada hacia abajo ante empates).
- **Escala** (fortaleza financiera, Res. SBS N.° 18400-2010): de A+ (mejor) a E- (peor);
  E- = 1, …, A+ = 15. Un *escalón* es la distancia entre dos notas consecutivas.
- **Sin fuga de datos:** las clasificaciones de marzo usan estados financieros a diciembre y las
  de septiembre a junio. Para predecir la nota de t+1 el modelo solo ve la nota de t (y anteriores)
  y los indicadores hasta el mes de corte de t.
- **Variables (63):** nota actual y rezagos, cambios recientes, discrepancia entre clasificadoras,
  15 ratios financieros, variaciones a 6 y 12 meses, volatilidad y pendiente de 12 meses, posición
  frente a la mediana del mismo tipo de entidad y tamaño.
- **Modelos:** persistencia (línea base), regresión logística multinomial, Random Forest, LightGBM y
  red neuronal MLP. Desbalance tratado con pesos de clase inversos a la frecuencia.
- **Validación:** ventana expansiva por semestre. Hiperparámetros elegidos con los orígenes 2015-03
  a 2017-09; métricas finales con los orígenes de 2018-03 en adelante.
- **Métricas:** macro-F1 (principal), balanced accuracy, accuracy, ROC-AUC y PR-AUC (uno contra
  todos), log-loss, matriz de confusión, acierto en los casos de cambio y falsas alarmas, con
  intervalos de confianza por bootstrap de semestres y desglose por tipo de entidad.
- **Exclusiones:** Agrobanco, COFIDE y Banco de la Nación no figuran en los cuadros de banca
  múltiple de la SBS, por lo que no tienen indicadores comparables.

## Columnas principales

`data/clasificaciones_sbs.csv`: `periodo` (código SBS, `202602` = 2026-septiembre), `anio`, `mes`,
`fecha`, `etiqueta`, `tipo_entidad`, `entidad`, `clasificadora`, `nota`, `nota_num` (1–15),
`cambio` (Subió/Bajó), `url_pdf`.

`data/financieros_sbs.csv`: `fecha` (fin de mes), `tipo_sbs`, `entidad_sbs` (nombre en el cuadro
de la SBS), `rcg`, `pasivo_capital`, `morosidad`, `refinanciados`, `alto_riesgo`, `provisiones`,
`gastos_adm`, `gastos_margen`, `ing_fin_activo`, `creditos_personal`, `roe`, `roa`, `liquidez_mn`,
`liquidez_me`, `depositos_creditos`, `adeudos_pasivo` (en %, salvo `pasivo_capital` en veces),
`activo_total` y `patrimonio` (miles de soles).

`resultados/`: `metricas.csv`, `metricas_por_tipo.csv`, `metricas_por_semestre.csv`,
`matrices_confusion.csv`, `hiperparametros.csv`, `importancia_variables.csv`,
`predicciones_validacion.csv`, `pronostico.csv` y `resumen.json`.

## Problemas frecuentes

- **"No se pudo abrir Chrome ni Edge":** instale Google Chrome, o actualice Edge. Selenium
  descarga el driver solo, pero necesita internet la primera vez.
- **El scraper se queda esperando en el primer paso:** la verificación anti-bots no se
  completó. Ciérrelo con Ctrl+C y vuelva a ejecutarlo sin `--oculto`.
- **El dashboard dice que no hay datos:** ejecute primero los scripts en el orden indicado.
- **`descargar_financieros.py` dice "aún no publicado":** la SBS publica cada mes con unas
  semanas de rezago; ese mes se bajará en la siguiente ejecución.
