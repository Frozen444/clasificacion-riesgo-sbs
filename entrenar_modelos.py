"""
Entrenamiento, validación y comparación de los modelos predictivos
==================================================================

Lee data/dataset_modelo.csv (salida de preparar_dataset.py) y, para cada una de
las dos variables objetivo, entrena y compara cuatro modelos más una línea base:

  * Persistencia (línea base ingenua): la nota del semestre siguiente es igual a la actual.
  * Regresión logística multinomial (lineal, interpretable).
  * Random Forest (ensamble de árboles por bagging).
  * LightGBM (gradient boosting de árboles).
  * Red neuronal MLP (perceptrón multicapa).

Validación: ventana expansiva por semestre (expanding window). Para predecir los
semestres de origen t se entrena solo con orígenes cuyo objetivo ya se conocía en t
(orígenes ≤ t-1). Los semestres 2015-03 a 2017-09 se usan para elegir los
hiperparámetros; los resultados finales se miden en los orígenes de 2018-03 en
adelante, que el ajuste de hiperparámetros nunca ve.

Desbalance: pesos de clase inversos a la frecuencia ("balanced") en todos los
modelos, calculados en cada ventana de entrenamiento, y ajuste del umbral de
decisión: las probabilidades de cada clase se multiplican por un factor elegido
en los semestres de validación (el que maximiza el macro-F1) antes de tomar la
clase más probable.

Uso:
    python entrenar_modelos.py

Resultados en la carpeta resultados/.
"""

from __future__ import annotations

import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from preparar_dataset import CAMBIOS, CATEGORIAS, columnas_financieras

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
ARCHIVO = BASE / "data" / "dataset_modelo.csv"
DIR_RES = BASE / "resultados"

SEMILLA = 2026
INICIO_VALIDACION = "2015-03"     # orígenes para elegir hiperparámetros
INICIO_PRUEBA = "2018-03"         # orígenes para medir el desempeño final
TIPOS = ["Banco", "Financiera", "Caja Municipal", "Caja Rural"]

OBJETIVOS = {
    "categoria": {"columna": "categoria_sig", "clases": CATEGORIAS,
                  "titulo": "Categoría de la nota en t+1 (A / B / C o menor)"},
    "cambio": {"columna": "cambio_sig", "clases": CAMBIOS,
               "titulo": "Dirección del cambio de nota en t+1 (baja / se mantiene / sube)"},
}

NOTA_RATING = ["nota", "nota_t1", "nota_t2", "delta_1", "delta_2", "n_clasificadoras",
               "dispersion", "subio_t", "bajo_t", "semestres_igual"]
TIPO_DUMMIES = [f"tipo_{t}" for t in TIPOS]


def variables() -> list[str]:
    return NOTA_RATING + columnas_financieras() + TIPO_DUMMIES


class Recorte(BaseEstimator, TransformerMixin):
    """Recorta cada variable a sus percentiles 1 y 99 de entrenamiento: los ratios
    de la SBS tienen valores extremos (p. ej. capital global de 300 % en entidades
    nuevas) que distorsionan a los modelos lineales y a la red neuronal."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanpercentile(X, 1, axis=0)
        self.hi_ = np.nanpercentile(X, 99, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def modelos() -> dict[str, tuple[object, list[dict]]]:
    """Modelo base y rejilla (pequeña) de hiperparámetros."""
    def prep():
        return [("imputar", SimpleImputer(strategy="median", add_indicator=True)),
                ("recortar", Recorte()), ("escalar", StandardScaler())]
    return {
        "Regresión logística": (
            Pipeline(prep() + [("modelo", LogisticRegression(max_iter=4000, class_weight="balanced"))]),
            [{"modelo__C": c} for c in (0.05, 0.3, 2.0)]),
        "Random Forest": (
            Pipeline([("imputar", SimpleImputer(strategy="median", add_indicator=True)),
                      ("modelo", RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                                        n_jobs=-1, random_state=SEMILLA))]),
            [{"modelo__min_samples_leaf": h, "modelo__max_features": f}
             for h in (2, 8) for f in ("sqrt", 0.3)]),
        "LightGBM": (
            lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.7, class_weight="balanced", random_state=SEMILLA,
                               verbose=-1, n_jobs=4),
            [{"num_leaves": n, "min_child_samples": m, "reg_lambda": 1.0}
             for n in (7, 15) for m in (10, 30)]),
        "Red neuronal (MLP)": (
            Pipeline(prep() + [("modelo", MLPClassifier(max_iter=600, early_stopping=True,
                                                        validation_fraction=0.15, n_iter_no_change=25,
                                                        random_state=SEMILLA))]),
            [{"modelo__hidden_layer_sizes": h, "modelo__alpha": a}
             for h in ((32,), (64, 32)) for a in (1e-3, 1e-1)]),
    }


def ajustar(modelo, X, y):
    """Entrena con pesos de clase balanceados en la ventana de entrenamiento."""
    w = compute_sample_weight("balanced", y)
    if isinstance(modelo, Pipeline):
        nombre = modelo.steps[-1][0]
        if isinstance(modelo.steps[-1][1], MLPClassifier):
            return modelo.fit(X, y, **{f"{nombre}__sample_weight": w})
        return modelo.fit(X, y)
    return modelo.fit(X, y)


def probas(modelo, X, clases: list[str]) -> np.ndarray:
    """Probabilidades en el orden de `clases` (una clase ausente en entrenamiento → 0)."""
    p = modelo.predict_proba(X)
    out = np.zeros((len(X), len(clases)))
    for j, c in enumerate(modelo.classes_):
        out[:, clases.index(c)] = p[:, j]
    return out


def persistencia(df: pd.DataFrame, objetivo: str, clases: list[str]) -> np.ndarray:
    pred = df["categoria_t"] if objetivo == "categoria" else pd.Series("Mantiene", index=df.index)
    return np.eye(len(clases))[[clases.index(c) for c in pred]]


def decidir(p: np.ndarray, clases: list[str], pesos: dict | None = None) -> np.ndarray:
    """Clase elegida: la de mayor probabilidad, ponderada por los factores de umbral."""
    w = np.array([(pesos or {}).get(c, 1.0) for c in clases])
    return np.array(clases)[(p * w).argmax(1)]


def ajustar_umbral(pv: pd.DataFrame, clases: list[str]) -> dict:
    """Factores por clase (la clase más frecuente queda en 1) que maximizan el
    macro-F1 en los semestres de validación."""
    import itertools
    P = pv[[f"p_{c}" for c in clases]].values
    y = pv["real"].values
    mayor = pd.Series(y).value_counts().idxmax()
    otras = [c for c in clases if c != mayor]
    rejilla = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0]
    mejor, mejor_f1 = {c: 1.0 for c in clases}, -1.0
    for combo in itertools.product(rejilla, repeat=len(otras)):
        pesos = {mayor: 1.0, **dict(zip(otras, combo))}
        f1 = f1_score(y, decidir(P, clases, pesos), labels=clases, average="macro", zero_division=0)
        if f1 > mejor_f1 + 1e-9:
            mejor, mejor_f1 = pesos, f1
    return mejor


def metricas(y: np.ndarray, p: np.ndarray, clases: list[str], pesos: dict | None = None) -> dict:
    pred = decidir(p, clases, pesos)
    yb = np.eye(len(clases))[[clases.index(c) for c in y]]
    presentes = yb.sum(0) > 0
    out = {
        "n": int(len(y)),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, labels=clases, average="macro", zero_division=0),
    }
    try:
        out["roc_auc"] = roc_auc_score(yb[:, presentes], p[:, presentes], average="macro") \
            if presentes.sum() > 1 else np.nan
    except ValueError:
        out["roc_auc"] = np.nan
    out["pr_auc"] = float(np.mean([average_precision_score(yb[:, j], p[:, j])
                                   for j in range(len(clases)) if presentes[j]]))
    pc = np.clip(p, 1e-6, 1)
    pc = pc / pc.sum(1, keepdims=True)
    out["log_loss"] = float(-np.mean(np.log((pc * yb).sum(1))))
    for j, c in enumerate(clases):
        tp = ((pred == c) & (y == c)).sum()
        out[f"recall_{c}"] = tp / max((y == c).sum(), 1)
        out[f"precision_{c}"] = tp / max((pred == c).sum(), 1)
    return out


def ventanas(df: pd.DataFrame, desde: str, hasta: str | None = None) -> list[int]:
    s = df.loc[df["etiqueta"] >= desde, "semestre"]
    if hasta:
        s = s[df.loc[s.index, "etiqueta"] < hasta]
    return sorted(s.unique())


def validar(df, X_cols, objetivo, clases, nombre, base, params, semestres, pesos=None) -> pd.DataFrame:
    """Predicciones fuera de muestra con ventana expansiva."""
    filas = []
    for s in semestres:
        tr = df[df["semestre"] <= s - 1]
        te = df[df["semestre"] == s]
        if te.empty or tr[OBJETIVOS[objetivo]["columna"]].nunique() < 2:
            continue
        y_tr = tr[OBJETIVOS[objetivo]["columna"]].values
        if nombre == "Persistencia":
            p = persistencia(te, objetivo, clases)
        else:
            m = clone(base).set_params(**params)
            ajustar(m, tr[X_cols], y_tr)
            p = probas(m, te[X_cols], clases)
        f = te[["entidad", "tipo", "etiqueta", "semestre", "nota", "categoria_t",
                OBJETIVOS[objetivo]["columna"]]].copy()
        f = f.rename(columns={OBJETIVOS[objetivo]["columna"]: "real"})
        for j, c in enumerate(clases):
            f[f"p_{c}"] = p[:, j]
        f["prediccion"] = decidir(p, clases, pesos)
        filas.append(f)
    return pd.concat(filas, ignore_index=True)


def elegir_hiperparametros(df, X_cols, objetivo, clases, nombre, base, rejilla) -> tuple[dict, pd.DataFrame, dict]:
    sems = ventanas(df, INICIO_VALIDACION, INICIO_PRUEBA)
    resultados, preds = [], []
    for params in rejilla:
        pv = validar(df, X_cols, objetivo, clases, nombre, base, params, sems)
        preds.append(pv)
        m = metricas(pv["real"].values, pv[[f"p_{c}" for c in clases]].values, clases)
        resultados.append({"modelo": nombre, "parametros": json.dumps(params, default=str),
                           "macro_f1_validacion": m["macro_f1"],
                           "balanced_accuracy_validacion": m["balanced_accuracy"],
                           "log_loss_validacion": m["log_loss"]})
    r = pd.DataFrame(resultados).sort_values(["macro_f1_validacion", "log_loss_validacion"],
                                            ascending=[False, True])
    mejor = r.index[0]
    pesos = ajustar_umbral(preds[mejor], clases)
    mv = metricas(preds[mejor]["real"].values, preds[mejor][[f"p_{c}" for c in clases]].values, clases, pesos)
    r["elegido"] = r.index == mejor
    r["puntaje_seleccion"] = np.where(r["elegido"], (mv["macro_f1"] + mv["balanced_accuracy"]) / 2, np.nan)
    return rejilla[mejor], r, pesos


def bootstrap(pred: pd.DataFrame, clases, ref: pd.DataFrame | None, n=1000) -> dict:
    """IC 95 % del macro-F1 por bootstrap de semestres completos (respeta la
    dependencia entre entidades de un mismo semestre). Si se da `ref`, estima
    la probabilidad de que el modelo supere a la referencia."""
    rng = np.random.default_rng(SEMILLA)
    sems = pred["semestre"].unique()
    grupos = {s: pred.index[pred["semestre"] == s].values for s in sems}
    vals, mejoras = [], []
    for _ in range(n):
        idx = np.concatenate([grupos[s] for s in rng.choice(sems, len(sems))])
        a = f1_score(pred.loc[idx, "real"], pred.loc[idx, "prediccion"], labels=clases,
                     average="macro", zero_division=0)
        vals.append(a)
        if ref is not None:
            b = f1_score(ref.loc[idx, "real"], ref.loc[idx, "prediccion"], labels=clases,
                         average="macro", zero_division=0)
            mejoras.append(a > b)
    out = {"macro_f1_ic_inf": float(np.percentile(vals, 2.5)),
           "macro_f1_ic_sup": float(np.percentile(vals, 97.5))}
    if ref is not None:
        out["prob_supera_persistencia"] = float(np.mean(mejoras))
    return out


def importancias(nombre, modelo, X_cols) -> pd.Series | None:
    if nombre == "LightGBM":
        v = modelo.booster_.feature_importance("gain")
    elif nombre == "Random Forest":
        v = modelo.named_steps["modelo"].feature_importances_[:len(X_cols)]
    elif nombre == "Regresión logística":
        coef = np.abs(modelo.named_steps["modelo"].coef_)
        v = coef.mean(0)[:len(X_cols)]
    else:
        return None
    s = pd.Series(v, index=X_cols, dtype=float)
    return s / s.sum() if s.sum() else s


def main() -> None:
    t0 = time.time()
    DIR_RES.mkdir(exist_ok=True)
    df = pd.read_csv(ARCHIVO, encoding="utf-8-sig")
    for t in TIPOS:
        df[f"tipo_{t}"] = (df["tipo"] == t).astype(int)
    X_cols = variables()
    datos = df[df["conjunto"] == "modelo"].reset_index(drop=True)
    pron = df[df["conjunto"].isin(["pronostico", "pronostico_actual"])].reset_index(drop=True)
    sems_prueba = ventanas(datos, INICIO_PRUEBA)

    filas_met, filas_tipo, filas_fold, filas_conf, filas_grid, filas_imp = [], [], [], [], [], []
    predicciones, pronosticos = [], []
    resumen = {"generado": datetime.now().strftime("%Y-%m-%d %H:%M"),
               "filas_modelo": int(len(datos)), "entidades": int(datos["entidad"].nunique()),
               "variables": len(X_cols), "inicio_validacion": INICIO_VALIDACION,
               "inicio_prueba": INICIO_PRUEBA,
               "ultimo_origen_prueba": datos.loc[datos["semestre"] == max(sems_prueba), "etiqueta"].iloc[0],
               "semestres_prueba": len(sems_prueba), "objetivos": {}}

    for objetivo, cfg in OBJETIVOS.items():
        clases, col = cfg["clases"], cfg["columna"]
        print(f"\n=== {cfg['titulo']} ===")
        catalogo = {"Persistencia": (None, [{}]), **modelos()}
        pred_obj, mejores, umbrales, puntajes = {}, {}, {}, {}
        for nombre, (base, rejilla) in catalogo.items():
            t1 = time.time()
            if nombre == "Persistencia":
                params, pesos = {}, None
            else:
                params, grid, pesos = elegir_hiperparametros(datos, X_cols, objetivo, clases, nombre, base, rejilla)
                grid["objetivo"] = objetivo
                filas_grid.append(grid)
                puntajes[nombre] = float(grid["puntaje_seleccion"].max())
            mejores[nombre] = params
            umbrales[nombre] = pesos
            pv = validar(datos, X_cols, objetivo, clases, nombre, base, params, sems_prueba, pesos)
            pv["modelo"], pv["objetivo"] = nombre, objetivo
            pred_obj[nombre] = pv
            print(f"  {nombre:<22} {json.dumps(params, default=str):<66} umbral {pesos}  {time.time() - t1:5.1f} s")

        ref = pred_obj["Persistencia"]
        for nombre, pv in pred_obj.items():
            P = pv[[f"p_{c}" for c in clases]].values
            m = metricas(pv["real"].values, P, clases, umbrales[nombre])
            m.update(bootstrap(pv, clases, None if nombre == "Persistencia" else ref))
            # Casos en que la categoría (o la nota) cambia: lo difícil de anticipar
            cambia = (pv["real"] != pv["categoria_t"]) if objetivo == "categoria" else (pv["real"] != "Mantiene")
            m["n_cambios"] = int(cambia.sum())
            m["aciertos_en_cambios"] = float((pv.loc[cambia, "prediccion"] == pv.loc[cambia, "real"]).mean()) \
                if cambia.any() else np.nan
            no_cambia = ~cambia
            if objetivo == "categoria":
                falsas = pv.loc[no_cambia, "prediccion"] != pv.loc[no_cambia, "categoria_t"]
            else:
                falsas = pv.loc[no_cambia, "prediccion"] != "Mantiene"
            m["falsas_alarmas"] = float(falsas.mean()) if no_cambia.any() else np.nan
            filas_met.append({"objetivo": objetivo, "modelo": nombre,
                              "parametros": json.dumps(mejores[nombre], default=str),
                              "umbral": json.dumps(umbrales[nombre], ensure_ascii=False) if umbrales[nombre] else "",
                              **m})
            for tipo in TIPOS:
                g = pv[pv["tipo"] == tipo]
                if len(g):
                    mt = metricas(g["real"].values, g[[f"p_{c}" for c in clases]].values, clases, umbrales[nombre])
                    filas_tipo.append({"objetivo": objetivo, "modelo": nombre, "tipo": tipo,
                                       **{k: mt[k] for k in ("n", "accuracy", "balanced_accuracy",
                                                             "macro_f1", "roc_auc", "pr_auc")}})
            for s, g in pv.groupby("semestre"):
                filas_fold.append({"objetivo": objetivo, "modelo": nombre, "etiqueta": g["etiqueta"].iloc[0],
                                   "semestre": s, "n": len(g),
                                   "accuracy": accuracy_score(g["real"], g["prediccion"]),
                                   "macro_f1": f1_score(g["real"], g["prediccion"], labels=clases,
                                                        average="macro", zero_division=0)})
            cm = confusion_matrix(pv["real"], pv["prediccion"], labels=clases)
            for i, r in enumerate(clases):
                for j, c in enumerate(clases):
                    filas_conf.append({"objetivo": objetivo, "modelo": nombre, "real": r,
                                       "prediccion": c, "n": int(cm[i, j])})
            predicciones.append(pv)

        # El modelo que se usa para el pronóstico se elige con los semestres de
        # validación (promedio de macro-F1 y balanced accuracy), no con los de prueba.
        mejor = max(puntajes, key=puntajes.get)
        for f in filas_met:
            if f["objetivo"] == objetivo:
                f["puntaje_validacion"] = puntajes.get(f["modelo"], np.nan)
        resumen["objetivos"][objetivo] = {
            "titulo": cfg["titulo"], "clases": clases, "mejor_modelo": mejor,
            "distribucion": datos[col].value_counts().reindex(clases).fillna(0).astype(int).to_dict(),
        }
        print("  Modelo elegido (validación):", mejor, {k: round(v, 3) for k, v in puntajes.items()})

        # Modelos finales con todos los datos y pronóstico del semestre siguiente
        y_all = datos[col].values
        for nombre, (base, _) in catalogo.items():
            if nombre == "Persistencia":
                P = persistencia(pron, objetivo, clases)
            else:
                m = clone(base).set_params(**mejores[nombre])
                ajustar(m, datos[X_cols], y_all)
                P = probas(m, pron[X_cols], clases)
                imp = importancias(nombre, m, X_cols)
                if imp is not None:
                    filas_imp.append(pd.DataFrame({"objetivo": objetivo, "modelo": nombre,
                                                   "variable": imp.index, "importancia": imp.values}))
            f = pron[["conjunto", "entidad", "tipo", "tipo_actual", "etiqueta", "fecha_corte",
                      "nota", "categoria_t"]].copy()
            f["objetivo"], f["modelo"] = objetivo, nombre
            for j, c in enumerate(clases):
                f[f"p_{c}"] = P[:, j]
            f["prediccion"] = decidir(P, clases, umbrales[nombre])
            f["es_mejor"] = nombre == mejor
            pronosticos.append(f)

    pd.DataFrame(filas_met).to_csv(DIR_RES / "metricas.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(filas_tipo).to_csv(DIR_RES / "metricas_por_tipo.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(filas_fold).to_csv(DIR_RES / "metricas_por_semestre.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(filas_conf).to_csv(DIR_RES / "matrices_confusion.csv", index=False, encoding="utf-8-sig")
    pd.concat(filas_grid).to_csv(DIR_RES / "hiperparametros.csv", index=False, encoding="utf-8-sig")
    pd.concat(filas_imp).to_csv(DIR_RES / "importancia_variables.csv", index=False, encoding="utf-8-sig")
    pd.concat(predicciones).to_csv(DIR_RES / "predicciones_validacion.csv", index=False, encoding="utf-8-sig")
    pd.concat(pronosticos).to_csv(DIR_RES / "pronostico.csv", index=False, encoding="utf-8-sig")
    pf = pron[pron["conjunto"] == "pronostico"]
    pa = pron[pron["conjunto"] == "pronostico_actual"]
    resumen["pronostico"] = {
        "origen": pf["etiqueta"].iloc[0] if len(pf) else None,
        "corte_estricto": str(pf["fecha_corte"].iloc[0])[:7] if len(pf) else None,
        "corte_actual": str(pa["fecha_corte"].iloc[0])[:7] if len(pa) else None,
        "entidades": int(pf["entidad"].nunique()),
    }
    resumen["segundos"] = round(time.time() - t0, 1)
    (DIR_RES / "resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")

    tabla = pd.DataFrame(filas_met)[["objetivo", "modelo", "macro_f1", "balanced_accuracy",
                                     "accuracy", "roc_auc", "pr_auc", "aciertos_en_cambios"]]
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("\n", tabla.to_string(index=False))
    print(f"\nListo en {time.time() - t0:.0f} s. Resultados en {DIR_RES.name}/")


if __name__ == "__main__":
    main()
