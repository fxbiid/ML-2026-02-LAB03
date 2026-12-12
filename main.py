import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import cross_validate

from src.busquedas import buscar_hiperparametros
from src.datos import cargar_imagenes, preparar_particiones
from src.embeddings import crear_embeddings
from src.ensambles import crear_pipelines
from src.evaluacion import evaluar


def probar_embeddings(x_train, y_train, folds):
    for numero, (ajuste, validacion) in enumerate(folds, start=1):
        x_ajuste, y_ajuste = x_train[ajuste], y_train[ajuste]
        x_validacion = x_train[validacion]
        for nombre, modelo in crear_embeddings(y_ajuste).items():
            # En validación solo usamos transform.
            modelo.fit(x_ajuste, y_ajuste)
            proyeccion = modelo.transform(x_validacion)
            if not np.isfinite(proyeccion).all():
                raise ValueError(f"{nombre} generó valores no finitos en el fold {numero}.")
            fotos, componentes = proyeccion.shape
            print(f"Fold {numero} - {nombre}: {fotos} fotos, {componentes} componentes")


def probar_ensambles(x_train, y_train, folds):
    for nombre, algoritmo, modelo in crear_pipelines(y_train):
        # En cada fold se vuelven a ajustar el embedding y el clasificador.
        resultados = cross_validate(
            modelo,
            x_train,
            y_train,
            cv=folds,
            scoring=["f1_macro", "accuracy"],
            error_score="raise",
        )
        f1 = resultados["test_f1_macro"]
        accuracy = resultados["test_accuracy"].mean()
        print(
            f"{nombre} + {algoritmo} | Macro-F1 CV: {f1.mean():.4f} "
            f"± {f1.std():.4f} | Accuracy CV: {accuracy:.4f}"
        )


def preparar_base(base, resultados, args):
    salida = resultados / "particiones"
    salida.mkdir(parents=True, exist_ok=True)
    imagenes, etiquetas = cargar_imagenes(base, args.cache)
    pixeles = imagenes.reshape(len(imagenes), -1)
    train, test, folds = preparar_particiones(etiquetas)
    indices = {"train": train, "test": test}
    for numero, (ajuste, validacion) in enumerate(folds, start=1):
        indices[f"ajuste_{numero}"] = ajuste
        indices[f"validacion_{numero}"] = validacion
    np.savez_compressed(salida / f"{base}.npz", **indices)
    # Streamlit solo necesita las fotos de TEST y sus etiquetas.
    prueba = resultados / "prueba"
    prueba.mkdir(exist_ok=True)
    np.savez_compressed(prueba / f"{base}.npz", imagenes=imagenes[test], etiquetas=etiquetas[test])
    print(
        f"{base}: {len(pixeles)} fotos, {len(np.unique(etiquetas))} identidades, "
        f"{len(train)} en TRAIN y {len(test)} en TEST."
    )
    print("Fotos de validación por fold:", [len(validacion) for _, validacion in folds])
    if args.probar_embeddings:
        probar_embeddings(pixeles[train], etiquetas[train], folds)
    if args.probar_ensambles:
        probar_ensambles(pixeles[train], etiquetas[train], folds)
    if args.buscar:
        buscar_hiperparametros(
            pixeles[train], etiquetas[train], folds, resultados / "busquedas" / base, args.simultaneas
        )


def main():
    parser = argparse.ArgumentParser(description="Preparar datos y probar modelos del Laboratorio 3.")
    parser.add_argument("--base", choices=["olivetti", "lfw", "ambas"], default="ambas")
    parser.add_argument("--cache", help="Carpeta de datos de scikit-learn.")
    parser.add_argument(
        "--probar-embeddings", action="store_true", help="Probar PCA, LDA y Fisherfaces en cada fold."
    )
    parser.add_argument(
        "--probar-ensambles", action="store_true", help="Evaluar los nueve modelos en los folds de TRAIN."
    )
    parser.add_argument(
        "--buscar", action="store_true", help="Comparar GridSearchCV y RandomizedSearchCV en TRAIN."
    )
    parser.add_argument(
        "--evaluar", action="store_true", help="Evaluar los modelos guardados en TEST y generar gráficos."
    )
    parser.add_argument(
        "--simultaneas", type=int, default=1, help="Cantidad de búsquedas que se ejecutan a la vez."
    )
    args = parser.parse_args()
    if not 1 <= args.simultaneas <= 18:
        parser.error("--simultaneas debe estar entre 1 y 18.")

    resultados = Path(__file__).resolve().parent / "resultados"
    bases = ("olivetti", "lfw") if args.base == "ambas" else (args.base,)
    if not args.evaluar or args.buscar or args.probar_embeddings or args.probar_ensambles:
        for base in bases:
            preparar_base(base, resultados, args)
    if args.evaluar:
        for base in bases:
            evaluar(base, resultados, args.cache)


if __name__ == "__main__":
    main()
