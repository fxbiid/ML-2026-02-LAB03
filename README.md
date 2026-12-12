# Laboratorio 3 · Reconocimiento facial con ensambles

Comparamos Random Forest, AdaBoost y Gradient Boosting con tres formas de representar cada rostro (PCA, LDA y Fisherfaces). En Olivetti y LFW medimos cuánto cambia el macro-F1 y cuánto tarda la búsqueda al probar 12 configuraciones con GridSearchCV o 6 con RandomizedSearchCV.

## Instalación

Se necesita Anaconda o Miniconda. Abre una terminal en la carpeta que contiene `main.py` y ejecuta estos comandos. En Windows puedes usar Anaconda Prompt.

```bash
conda env create -f environment.yml
conda activate lab03-ml
```

Si el entorno ya está creado, basta con activarlo. En PyCharm selecciona `lab03-ml` como intérprete del proyecto.

## Probar la aplicación

El ZIP de entrega incluye los 36 modelos y las fotos de TEST. Una vez instalado el entorno, puedes abrir la aplicación directamente.

```bash
python -m streamlit run app.py
```

Abre la dirección que aparece en la terminal, normalmente [http://localhost:8501](http://localhost:8501). Para cerrar el servidor usa `Ctrl+C`.

1. En el panel lateral elige la base, el embedding, el ensamble y la búsqueda.
2. Elige una foto o usa **Anterior** y **Siguiente**. Los filtros **Aciertos** y **Errores** permiten revisar cada caso por separado.
3. Compara el ID real con el predicho. Debajo del gráfico puedes desplegar las probabilidades de todas las identidades.

Para ver un ejemplo, elige Olivetti, LDA, Random Forest y Random. El modelo acierta en la foto 1 (ID 20). En la foto 8 confunde el ID 10 con el 22.

**Si clonaste el repositorio**, primero ejecuta `python main.py --buscar`. Git excluye los modelos y las fotos de prueba. El comando genera ambos y guarda las búsquedas de las dos bases.

## Repetir los experimentos

La primera ejecución descarga las bases con scikit-learn. Si ya las tienes, puedes agregar `--cache "ruta/a/la/cache"` a los comandos de `main.py`. Para trabajar con una sola base agrega `--base olivetti` o `--base lfw`.

| Comando | Qué hace |
| --- | --- |
| `python main.py` | Prepara las particiones y guarda las fotos de TEST para Streamlit. |
| `python main.py --probar-embeddings` | Comprueba las dimensiones de las proyecciones en cada fold. |
| `python main.py --probar-ensambles` | Prueba una configuración inicial por combinación en TRAIN. |
| `python main.py --buscar` | Ejecuta las 36 búsquedas y guarda el mejor modelo de cada una. |
| `python main.py --evaluar` | Usa los modelos guardados para evaluar TEST y generar los gráficos. |

Puedes repetir las búsquedas y la evaluación en una sola ejecución. Este comando reemplaza los resultados anteriores.

```bash
python main.py --buscar --simultaneas 8 --evaluar
```

El equipo usado para las búsquedas tenía un Intel Core i5-13450HX y Windows de 64 bits. Ejecutamos hasta ocho búsquedas a la vez, con un proceso por búsqueda. Si el equipo tiene menos recursos, omite `--simultaneas 8` para ejecutarlas de a una. Los tiempos de los CSV corresponden a cada búsqueda y pueden variar según el equipo y la carga.

## Protocolo y resultados

En LFW seleccionamos las 50 personas con más fotos entre las que tenían al menos 20. En ambas bases repartimos las fotos de cada persona entre TRAIN (75 %) y TEST (25 %) mediante una partición estratificada con semilla 42.

Usamos los mismos tres folds de TRAIN para todas las combinaciones. En cada fold el pipeline aprende el embedding y el clasificador con las fotos de ajuste. PCA y LDA entregan 20 componentes. Fisherfaces aplica PCA con 100 componentes y luego LDA con 20.

Elegimos el mayor macro-F1 promedio de validación. En caso de empate preferimos la búsqueda con menos candidatos. En ambas bases Grid y Random encontraron la misma configuración ganadora. Al terminar las búsquedas evaluamos los modelos en TEST.

| Base | TRAIN | TEST | Modelo elegido en validación | Macro-F1 CV | Macro-F1 TEST | Aciertos en TEST |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Olivetti | 300 | 100 | LDA + Random Forest | 0,9211 | 0,9652 | 96 de 100 (96,00 %) |
| LFW | 2079 | 694 | Fisherfaces + Random Forest | 0,4315 | 0,4782 | 415 de 694 (59,80 %) |

## Archivos de resultados

- `resultados/particiones/` guarda los índices de TRAIN, TEST y los tres folds. Los índices de los folds son relativos a TRAIN.
- `resultados/prueba/` contiene las imágenes y etiquetas que usa la aplicación.
- `resultados/busquedas/` contiene los modelos, los candidatos de cada búsqueda y el resumen de validación. En los archivos `*_cv.csv`, las columnas `split*_test_*` corresponden a la validación interna de cada fold.
- `resultados/evaluacion/` contiene el resumen final, los errores por identidad, las matrices de confusión y los gráficos de cada base.

| Base | Métricas y tiempos | Comparación | Matriz del modelo elegido |
| --- | --- | --- | --- |
| Olivetti | [Resumen](resultados/evaluacion/olivetti/resumen_busquedas.csv) | [Gráfico](resultados/evaluacion/olivetti/comparacion.png) | [Matriz](resultados/evaluacion/olivetti/matriz_confusion.png) |
| LFW | [Resumen](resultados/evaluacion/lfw/resumen_busquedas.csv) | [Gráfico](resultados/evaluacion/lfw/comparacion.png) | [Matriz](resultados/evaluacion/lfw/matriz_confusion.png) |
