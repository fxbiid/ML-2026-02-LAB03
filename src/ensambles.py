from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.datos import SEMILLA
from src.embeddings import crear_embeddings


def crear_ensambles():
    # Partimos con una configuración de la guía por modelo.
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_leaf=1,
            bootstrap=True,
            max_features="sqrt",
            n_jobs=1,
            random_state=SEMILLA,
        ),
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=SEMILLA),
            n_estimators=100,
            learning_rate=0.05,
            random_state=SEMILLA,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=50,
            learning_rate=0.05,
            max_depth=1,
            loss="log_loss",
            subsample=1.0,
            random_state=SEMILLA,
        ),
    }


def crear_pipelines(y_train):
    ensambles = crear_ensambles()
    for nombre, embedding in crear_embeddings(y_train).items():
        for algoritmo, clasificador in ensambles.items():
            # Cada combinación tiene su propia copia de los dos pasos.
            modelo = Pipeline([
                ("embedding", clone(embedding)),
                ("clasificador", clone(clasificador)),
            ])
            yield nombre, algoritmo, modelo
