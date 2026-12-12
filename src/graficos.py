import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


NOMBRES = {"olivetti": "Olivetti", "lfw": "LFW"}


def graficar_comparacion(resumen, salida):
    figura = Figure(figsize=(12.5, 6.6), layout="constrained")
    ejes = figura.subplots(1, 3, sharey=True)
    base = NOMBRES[salida.name]
    figura.suptitle(f"{base}  ·  Comparación de búsquedas", fontsize=17, weight="bold")
    metricas = [
        ("f1_cv", "Macro-F1 en validación", "%.3f"),
        ("f1_test", "Macro-F1 en TEST", "%.3f"),
        ("tiempo_busqueda_s", "Tiempo de búsqueda (s)", "%.1f"),
    ]
    orden = ["PCA", "LDA", "Fisherfaces"]
    pares = resumen[["embedding", "algoritmo"]].drop_duplicates()
    posiciones = np.arange(len(pares))
    limite_f1 = 0.5 if resumen[["f1_cv", "f1_test"]].max().max() <= 0.5 else 1.0
    for eje, (columna, titulo, formato) in zip(ejes, metricas):
        valores = resumen.pivot(index=["embedding", "algoritmo"], columns="busqueda", values=columna)
        valores = valores.reindex(orden, level="embedding")
        for metodo, color, distancia in [("Grid", "#23568c", -0.18), ("Random", "#cc591c", 0.18)]:
            barras = eje.barh(posiciones + distancia, valores[metodo], 0.32, color=color, label=metodo)
            eje.bar_label(barras, fmt=formato, padding=4, fontsize=9)
        eje.set_title(titulo, pad=12, fontsize=12)
        eje.spines[:].set_visible(False)
        eje.tick_params(length=0, pad=6)
        eje.set_axisbelow(True)
        eje.grid(axis="x", color="#e7ebef")
        if columna == "tiempo_busqueda_s":
            eje.set_xlim(0, valores.max().max() * 1.25)
        else:
            eje.set_xticks(np.linspace(0, limite_f1, 6))
            eje.set_xlim(0, limite_f1 * 1.17)
        for corte in [2.5, 5.5]:
            eje.axhline(corte, color="#bcc8d4", linewidth=0.8)

    ejes[0].set_yticks(posiciones, [f"{emb}  ·  {alg}" for emb, alg in valores.index])
    ejes[0].invert_yaxis()
    figura.legend(*ejes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    figura.savefig(salida / "comparacion.png", dpi=220, bbox_inches="tight", pad_inches=0.18)


def graficar_matriz(matriz, mejor, salida):
    # Cada fila muestra cómo se repartieron las predicciones de una persona.
    proporciones = matriz.div(matriz.sum(axis=1), axis=0)
    figura = Figure(figsize=(8.2, 7.6), layout="constrained")
    eje = figura.subplots()
    imagen = eje.imshow(proporciones, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    eje.set_title(
        f"{NOMBRES[salida.name]}  ·  Matriz de confusión en TEST\n"
        f"{mejor.embedding} + {mejor.algoritmo} ({mejor.busqueda})",
        pad=14, fontsize=14,
    )
    eje.set_xlabel("Identidad predicha")
    eje.set_ylabel("Identidad real")
    eje.set_xticks(matriz.columns, matriz.columns, rotation=90, fontsize=7)
    eje.set_yticks(matriz.index, matriz.index, fontsize=7)
    eje.tick_params(length=0)
    figura.colorbar(imagen, ax=eje, shrink=0.80, format=PercentFormatter(1), pad=0.03)
    figura.savefig(salida / "matriz_confusion.png", dpi=220, bbox_inches="tight", pad_inches=0.18)
