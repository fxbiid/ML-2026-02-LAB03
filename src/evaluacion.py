import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.busquedas import ESPACIOS
from src.datos import cargar_rostros, preparar_particiones
from src.embeddings import crear_embeddings
from src.graficos import graficar_comparacion, graficar_matriz


def cargar_resumen(carpeta, y_train):
    archivo = carpeta / "resumen_cv.csv"
    if not archivo.is_file():
        raise FileNotFoundError(f"Falta {archivo}. Ejecuta --buscar para esta base.")
    resumen = pd.read_csv(archivo)
    esperadas = {
        (embedding, algoritmo, estrategia, cantidad)
        for embedding in crear_embeddings(y_train)
        for algoritmo in ESPACIOS
        for estrategia, cantidad in [("Grid", 12), ("Random", 6)]
    }
    columnas = ["embedding", "algoritmo", "busqueda", "candidatos"]
    obtenidas = set(resumen[columnas].itertuples(index=False, name=None))
    if obtenidas != esperadas or len(resumen) != len(esperadas):
        raise ValueError(f"Revisa las 18 búsquedas de {carpeta.name} antes de evaluar.")
    for nombre in resumen.modelo:
        if not (carpeta / nombre).is_file():
            raise FileNotFoundError(f"Falta {nombre} en {carpeta}. Ejecuta --buscar para esta base.")
    return resumen


def evaluar(base, resultados, cache):
    pixeles, etiquetas = cargar_rostros(base, cache)
    train, test, _ = preparar_particiones(etiquetas)
    with np.load(resultados / "particiones" / f"{base}.npz") as indices:
        if not np.array_equal(train, indices["train"]) or not np.array_equal(test, indices["test"]):
            raise ValueError(f"La partición de {base} cambió desde la búsqueda.")

    carpeta = resultados / "busquedas" / base
    resumen = cargar_resumen(carpeta, etiquetas[train])
    # En caso de empate en validación elegimos la búsqueda con menos candidatos.
    elegido = resumen.sort_values(["f1_cv", "candidatos"], ascending=[False, True]).index[0]
    resumen["elegido_cv"] = resumen.index == elegido
    x_test, y_test = pixeles[test], etiquetas[test]
    ids = np.unique(etiquetas)
    matrices = {}
    errores = []

    for fila in resumen.itertuples():
        modelo = joblib.load(carpeta / fila.modelo)
        parametros = json.loads(fila.mejores_parametros)
        ajustes = modelo.get_params()
        if any(ajustes[clave] != valor for clave, valor in parametros.items()):
            raise ValueError(f"Los parámetros de {fila.modelo} no coinciden con el resumen.")

        # Medimos solo la predicción, sin contar la carga del archivo.
        inicio = perf_counter()
        prediccion = modelo.predict(x_test)
        segundos = perf_counter() - inicio
        resumen.loc[fila.Index, "tiempo_prediccion_s"] = segundos
        resumen.loc[fila.Index, "accuracy_test"] = accuracy_score(y_test, prediccion)
        resumen.loc[fila.Index, "f1_test"] = f1_score(y_test, prediccion, average="macro")

        matriz = confusion_matrix(y_test, prediccion, labels=ids)
        matrices[fila.modelo] = pd.DataFrame(matriz, index=ids, columns=ids)
        fotos = matriz.sum(axis=1)
        aciertos = matriz.diagonal()
        errores.append(pd.DataFrame({
            "modelo": fila.modelo,
            "id_real": ids,
            "fotos": fotos,
            "aciertos": aciertos,
            "errores": fotos - aciertos,
            "tasa_error": (fotos - aciertos) / fotos,
        }))

    salida = resultados / "evaluacion" / base
    directorio = salida / "matrices"
    directorio.mkdir(parents=True, exist_ok=True)
    for nombre, matriz in matrices.items():
        matriz.to_csv(directorio / f"{Path(nombre).stem}.csv", index_label="id_real")
    pd.concat(errores).to_csv(salida / "errores_por_identidad.csv", index=False)
    resumen.to_csv(salida / "resumen_busquedas.csv", index=False)

    mejor = resumen.loc[elegido]
    graficar_comparacion(resumen, salida)
    graficar_matriz(matrices[mejor.modelo], mejor, salida)
    print(
        f"{base} | {mejor.embedding} + {mejor.algoritmo} ({mejor.busqueda}) | "
        f"Macro-F1 TEST: {mejor.f1_test:.4f} | Accuracy TEST: {mejor.accuracy_test:.4f}"
    )
