import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import Pipeline


def crear_embeddings(etiquetas):
    # Con C identidades, LDA admite hasta C - 1 componentes.
    dimensiones_lda = min(20, len(np.unique(etiquetas)) - 1)

    return {
        "PCA": PCA(n_components=20, svd_solver="full"),
        "LDA": LDA(n_components=dimensiones_lda, solver="svd"),
        # PCA reduce la imagen a 100 valores y LDA separa las identidades.
        "Fisherfaces": Pipeline([
            ("pca", PCA(n_components=100, svd_solver="full")),
            ("lda", LDA(n_components=dimensiones_lda, solver="svd")),
        ]),
    }
