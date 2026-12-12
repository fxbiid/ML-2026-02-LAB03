from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


RESULTADOS = Path(__file__).resolve().parent / "resultados"
st.set_page_config(page_title="Reconocimiento facial", layout="wide")


@st.cache_data(show_spinner=False, max_entries=2)
def cargar_prueba(archivo, version):
    with np.load(archivo) as datos:
        return datos["imagenes"], datos["etiquetas"]


@st.cache_data(show_spinner=False, max_entries=36)
def predecir(archivo, version, imagenes):
    # Guardamos las predicciones para poder recorrer los aciertos y errores.
    modelo = joblib.load(archivo)
    pixeles = imagenes.reshape(len(imagenes), -1)
    return modelo.predict(pixeles), modelo.predict_proba(pixeles), modelo.classes_


def elegir_modelo(resumen):
    mejor = resumen.sort_values(["f1_cv", "candidatos"], ascending=[False, True]).iloc[0]
    embeddings = ["PCA", "LDA", "Fisherfaces"]
    ensambles = ["Random Forest", "AdaBoost", "Gradient Boosting"]
    embedding = st.selectbox("Embedding", embeddings, index=embeddings.index(mejor.embedding))
    ensamble = st.selectbox("Ensamble", ensambles, index=ensambles.index(mejor.algoritmo))
    estrategia = st.segmented_control(
        "Búsqueda", ["Grid", "Random"], default=mejor.busqueda, required=True, width="stretch"
    )
    seleccion = resumen[
        (resumen.embedding == embedding)
        & (resumen.algoritmo == ensamble)
        & (resumen.busqueda == estrategia)
    ]
    if len(seleccion) != 1:
        st.warning("Falta esta combinación en el resumen de búsquedas.")
        st.stop()
    return seleccion.iloc[0]


def mover_foto(opciones, paso):
    actual = st.session_state.foto
    st.session_state.foto = opciones[(opciones.index(actual) + paso) % len(opciones)]


def elegir_foto(identidades, predicciones):
    filtro = st.segmented_control(
        "Mostrar", ["Todas", "Aciertos", "Errores"], default="Todas", required=True,
        label_visibility="collapsed", width="stretch",
    )
    aciertos = identidades == predicciones
    if filtro == "Todas":
        opciones = list(range(len(identidades)))
    else:
        opciones = np.flatnonzero(aciertos == (filtro == "Aciertos")).tolist()
    if not opciones:
        st.info("No hay fotos con ese resultado. Selecciona otra opción.")
        st.stop()

    if st.session_state.get("foto") not in opciones:
        st.session_state.foto = opciones[0]
    indice = st.selectbox(
        "Fotografía de TEST", opciones, key="foto", label_visibility="collapsed",
        format_func=lambda i: f"Foto {i + 1}  ·  ID {identidades[i]}",
    )
    anterior, siguiente = st.columns(2)
    anterior.button("← Anterior", on_click=mover_foto, args=(opciones, -1), width="stretch")
    siguiente.button("Siguiente →", on_click=mover_foto, args=(opciones, 1), width="stretch")
    return indice


def mostrar_resultado(real, predicha, clases, probabilidades):
    if real == predicha:
        st.success("Predicción correcta", icon=":material/check_circle:")
    else:
        st.error("Predicción incorrecta", icon=":material/cancel:")

    # Las columnas de predict_proba siguen el orden de las clases del modelo.
    tabla = pd.DataFrame({"Identidad": clases, "Probabilidad": probabilidades * 100})
    tabla = tabla.sort_values("Probabilidad", ascending=False, kind="stable")
    probabilidad = tabla.loc[tabla.Identidad == predicha, "Probabilidad"].iloc[0]
    col_real, col_predicha, col_prob = st.columns([0.8, 1.1, 1.65])
    col_real.metric("ID real", str(real))
    col_predicha.metric("ID predicha", str(predicha))
    col_prob.metric("Probabilidad", f"{probabilidad:.2f} %")

    st.markdown("**Cinco identidades más probables**")
    barras = []
    for fila in tabla.head(5).itertuples():
        color = "#007e79" if fila.Identidad == predicha else "#7694ab"
        barras.append(f"""
            <div style="display:flex;align-items:center;gap:12px;margin:10px 0">
              <span style="width:50px">ID {fila.Identidad}</span>
              <div style="flex:1;background:#8798a628;border-radius:4px">
                <div style="width:{fila.Probabilidad}%;height:12px;background:{color};border-radius:4px"></div>
              </div>
              <span style="width:80px;text-align:right">{fila.Probabilidad:.2f} %</span>
            </div>
        """)
    st.html("".join(barras))
    with st.expander(f"Ver las {len(clases)} identidades"):
        st.dataframe(
            tabla, hide_index=True, height=300,
            column_config={"Probabilidad": st.column_config.NumberColumn(format="%.4f %%")},
        )


def main():
    st.title("Reconocimiento facial")
    with st.sidebar:
        st.header("Modelo")
        base = st.segmented_control(
            "Base de datos", ["Olivetti", "LFW"], default="Olivetti", required=True, width="stretch"
        )
        carpeta = RESULTADOS / "busquedas" / base.lower()
        archivo = carpeta / "resumen_cv.csv"
        if not archivo.is_file():
            st.error(f"Faltan las búsquedas de {base}. Ejecuta python main.py --buscar.")
            st.stop()
        fila = elegir_modelo(pd.read_csv(archivo))
        st.divider()
        st.caption("Validación cruzada")
        st.metric("Macro-F1", f"{fila.f1_cv:.4f}")
        st.caption(f"{fila.candidatos} configuraciones · {fila.tiempo_busqueda_s:.1f} s de búsqueda")

    prueba = RESULTADOS / "prueba" / f"{base.lower()}.npz"
    modelo = carpeta / fila.modelo
    if not modelo.is_file():
        st.error(f"Falta el modelo de {base}. Ejecuta python main.py --buscar --base {base.lower()}.")
        st.stop()
    if not prueba.is_file():
        st.error(f"Faltan las fotos de prueba. Ejecuta python main.py --base {base.lower()}.")
        st.stop()

    with st.spinner("Cargando las predicciones…"):
        imagenes, etiquetas = cargar_prueba(prueba, prueba.stat().st_mtime_ns)
        predicciones, probabilidades, clases = predecir(modelo, modelo.stat().st_mtime_ns, imagenes)

    st.caption(
        f"{base} · {fila.embedding} + {fila.algoritmo} · {fila.busqueda} · "
        f"{len(imagenes)} fotos de TEST · {len(clases)} identidades"
    )
    izquierda, derecha = st.columns([1, 1.5], gap="medium")
    with izquierda:
        st.subheader("Foto de prueba")
        indice = elegir_foto(etiquetas, predicciones)
        with st.container(horizontal_alignment="center"):
            st.image(imagenes[indice], width=245, clamp=True, output_format="PNG")
    with derecha:
        st.subheader("Resultado")
        mostrar_resultado(etiquetas[indice], predicciones[indice], clases, probabilidades[indice])


main()
