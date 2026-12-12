import numpy as np
from sklearn.datasets import fetch_lfw_people, fetch_olivetti_faces
from sklearn.model_selection import StratifiedKFold, train_test_split


SEMILLA = 42


def cargar_imagenes(base, cache=None):
    if base == "olivetti":
        datos = fetch_olivetti_faces(data_home=cache, shuffle=True, random_state=SEMILLA)
        return datos.images, datos.target

    if base != "lfw":
        raise ValueError(f"Base desconocida: {base}")

    datos = fetch_lfw_people(data_home=cache, min_faces_per_person=20, resize=0.5)
    ids, frecuencias = np.unique(datos.target, return_counts=True)
    orden = np.argsort(-frecuencias, kind="stable")
    seleccion = np.isin(datos.target, ids[orden[:50]])
    _, etiquetas = np.unique(datos.target[seleccion], return_inverse=True)
    return datos.images[seleccion], etiquetas


def cargar_rostros(base, cache=None):
    imagenes, etiquetas = cargar_imagenes(base, cache)
    return imagenes.reshape(len(imagenes), -1), etiquetas


def preparar_particiones(etiquetas):
    """TRAIN y TEST indexan la base. Los tres folds indexan TRAIN."""
    train, test = train_test_split(
        np.arange(len(etiquetas)), test_size=0.25, stratify=etiquetas, random_state=SEMILLA
    )
    train, test = np.sort(train), np.sort(test)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEMILLA)
    folds = list(cv.split(train, etiquetas[train]))
    return train, test, folds
