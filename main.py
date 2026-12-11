import argparse
from pathlib import Path

import numpy as np

from src.datos import cargar_rostros, preparar_particiones


def main():
    parser = argparse.ArgumentParser(description="Preparar las particiones del Laboratorio 3.")
    parser.add_argument("--base", choices=["olivetti", "lfw", "ambas"], default="ambas")
    parser.add_argument("--cache", help="Carpeta de datos de scikit-learn.")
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


if __name__ == "__main__":
    main()
