import json
from time import perf_counter

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from src.datos import SEMILLA
from src.ensambles import crear_pipelines


ESPACIOS = {
    "Random Forest": {
        "clasificador__n_estimators": [100, 200],
        "clasificador__max_depth": [10, 20, None],
        "clasificador__min_samples_leaf": [1, 2],
    },
    "AdaBoost": {
        "clasificador__n_estimators": [100, 200],
        "clasificador__learning_rate": [0.05, 0.1, 1.0],
        "clasificador__estimator__max_depth": [1, 2],
    },
    "Gradient Boosting": {
        "clasificador__n_estimators": [50, 100],
        "clasificador__learning_rate": [0.05, 0.1],
        "clasificador__max_depth": [1, 2, 3],
    },
}


def crear_busquedas(modelo, algoritmo, folds):
    # Las dos estrategias usan los mismos candidatos y las mismas particiones.
    espacio = ESPACIOS[algoritmo]
    opciones = dict(
        cv=folds,
        scoring=["f1_macro", "accuracy"],
        refit="f1_macro",
        return_train_score=True,
        error_score="raise",
        n_jobs=1,
    )
    return {
        "Grid": GridSearchCV(clone(modelo), espacio, **opciones),
        "Random": RandomizedSearchCV(
            clone(modelo), espacio, n_iter=6, random_state=SEMILLA, **opciones
        ),
    }


def ejecutar_busqueda(busqueda, x_train, y_train, carpeta, embedding, algoritmo, estrategia):
    inicio = perf_counter()
    busqueda.fit(x_train, y_train)
    segundos = perf_counter() - inicio

    nombre = f"{embedding}_{algoritmo}_{estrategia}".replace(" ", "_")
    resultados = pd.DataFrame(busqueda.cv_results_)
    resultados.to_csv(carpeta / f"{nombre}_cv.csv", index=False)
    # La búsqueda ya ajustó el mejor modelo con TRAIN.
    joblib.dump(busqueda.best_estimator_, carpeta / f"{nombre}.joblib", compress=3)

    mejor = resultados.iloc[busqueda.best_index_]
    return {
        "base": carpeta.name,
        "embedding": embedding,
        "algoritmo": algoritmo,
        "busqueda": estrategia,
        "candidatos": len(resultados),
        "mejores_parametros": json.dumps(busqueda.best_params_),
        "f1_cv": busqueda.best_score_,
        "de_cv": mejor["std_test_f1_macro"],
        "accuracy_cv": mejor["mean_test_accuracy"],
        "tiempo_busqueda_s": segundos,
        "modelo": f"{nombre}.joblib",
    }


def buscar_hiperparametros(x_train, y_train, folds, carpeta, simultaneas=1):
    carpeta.mkdir(parents=True, exist_ok=True)
    tareas = (
        joblib.delayed(ejecutar_busqueda)(
            busqueda, x_train, y_train, carpeta, embedding, algoritmo, estrategia
        )
        for embedding, algoritmo, modelo in crear_pipelines(y_train)
        for estrategia, busqueda in crear_busquedas(modelo, algoritmo, folds).items()
    )
    resumen = []
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        ejecucion = joblib.Parallel(n_jobs=simultaneas, return_as="generator_unordered")
        for fila in ejecucion(tareas):
            fila["busquedas_simultaneas"] = simultaneas
            resumen.append(fila)
            tabla = pd.DataFrame(resumen).sort_values(["embedding", "algoritmo", "busqueda"])
            tabla.to_csv(carpeta / "resumen_cv.csv", index=False)
            print(
                f"{len(resumen)}/18 | {fila['embedding']} + {fila['algoritmo']} | "
                f"{fila['busqueda']} | Macro-F1 CV: {fila['f1_cv']:.4f} | "
                f"{fila['tiempo_busqueda_s']:.1f} s",
                flush=True,
            )
