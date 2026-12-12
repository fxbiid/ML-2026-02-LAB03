import argparse
from pathlib import Path

import numpy as np

from src.datos import cargar_rostros, preparar_particiones
from src.embeddings import crear_embeddings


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


def main():
    parser = argparse.ArgumentParser(description="Preparar las particiones del Laboratorio 3.")
    parser.add_argument("--base", choices=["olivetti", "lfw", "ambas"], default="ambas")
    parser.add_argument("--cache", help="Carpeta de datos de scikit-learn.")
    parser.add_argument(
        "--probar-embeddings", action="store_true", help="Probar PCA, LDA y Fisherfaces en cada fold."
    )
    args = parser.parse_args()

    salida = Path(__file__).resolve().parent / "resultados" / "particiones"
    salida.mkdir(parents=True, exist_ok=True)
    bases = ("olivetti", "lfw") if args.base == "ambas" else (args.base,)
    for base in bases:
        pixeles, etiquetas = cargar_rostros(base, args.cache)
        train, test, folds = preparar_particiones(etiquetas)
        indices = {"train": train, "test": test}
        for numero, (ajuste, validacion) in enumerate(folds, start=1):
            indices[f"ajuste_{numero}"] = ajuste
            indices[f"validacion_{numero}"] = validacion
        np.savez_compressed(salida / f"{base}.npz", **indices)
        print(
            f"{base}: {len(pixeles)} fotos, {len(np.unique(etiquetas))} identidades, "
            f"{len(train)} en TRAIN y {len(test)} en TEST."
        )
        print("Fotos de validación por fold:", [len(validacion) for _, validacion in folds])
        if args.probar_embeddings:
            probar_embeddings(pixeles[train], etiquetas[train], folds)


if __name__ == "__main__":
    main()
