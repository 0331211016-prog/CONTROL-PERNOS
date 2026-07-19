"""
Aplicación de Visión Artificial para conteo y clasificación de pernos
Curso: Laboratorio de Automatización
Examen Final - Procesamiento Digital de Imágenes Aplicado a la Ingeniería Industrial

Funcionalidad:
1. Carga de imágenes (una o varias)
2. Procesamiento: escala de grises -> umbralización (Otsu) -> detección de contornos
3. Extracción de métricas por objeto: ID, área, ancho, alto, longitud
4. Clasificación automática por tamaño: corto / mediano / largo
5. Visualización en Streamlit (original, gris, umbral, detección)
6. Tabla de conteo por tamaño
7. Inserción de resultados en Supabase (tabla conteo_pernos)
"""

import io
import datetime
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import streamlit as st

# ------------------------------------------------------------------
# Configuración de página
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Conteo y Clasificación de Pernos",
    page_icon="🔩",
    layout="wide",
)

st.title("🔩 Sistema de Conteo y Clasificación de Pernos")
st.caption(
    "Laboratorio de Automatización · Procesamiento Digital de Imágenes "
    "Aplicado a la Ingeniería Industrial"
)

# ------------------------------------------------------------------
# Conexión a Supabase (opcional, se activa si hay credenciales)
# ------------------------------------------------------------------
def get_supabase_client():
    """Crea el cliente de Supabase usando st.secrets o valores ingresados
    manualmente en la barra lateral. Devuelve None si no hay credenciales."""
    try:
        from supabase import create_client
    except ImportError:
        return None

    url = st.session_state.get("supabase_url", "")
    key = st.session_state.get("supabase_key", "")

    if not url or not key:
        return None
    try:
        return create_client(url, key)
    except Exception as e:
        st.sidebar.error(f"No se pudo conectar a Supabase: {e}")
        return None


with st.sidebar:
    st.header("⚙️ Configuración")

    st.subheader("Conexión a Supabase")
    st.text_input(
        "SUPABASE_URL",
        key="supabase_url",
        value=st.secrets.get("SUPABASE_URL", "") if hasattr(st, "secrets") else "",
        help="URL del proyecto de Supabase (Project Settings > API).",
    )
    st.text_input(
        "SUPABASE_KEY",
        key="supabase_key",
        type="password",
        value=st.secrets.get("SUPABASE_KEY", "") if hasattr(st, "secrets") else "",
        help="anon/public key o service_role key del proyecto.",
    )
    guardar_supabase = st.checkbox("Guardar resultados en Supabase", value=False)

    st.divider()
    st.subheader("Parámetros de procesamiento")
    invertir_umbral = st.checkbox(
        "Fondo claro / objeto oscuro (invertir umbral)", value=True,
        help="Actívalo si los pernos se ven más oscuros que el fondo."
    )
    area_min = st.slider(
        "Área mínima para considerar un objeto (px²)", 50, 5000, 300, step=50,
        help="Filtra ruido pequeño para que no se cuente como un perno."
    )

    st.divider()
    st.subheader("Clasificación por tamaño")
    st.caption(
        "La 'longitud' de un perno se toma como la mayor dimensión de su "
        "bounding box (alto o ancho)."
    )
    modo_clasificacion = st.radio(
        "Modo de clasificación",
        options=["Automático (recomendado)", "Manual (umbrales en píxeles)"],
        help=(
            "Automático: agrupa los pernos detectados EN CADA IMAGEN según sus "
            "tamaños relativos (funciona sin importar la resolución de la foto). "
            "Manual: usa umbrales fijos en píxeles, útil si ya calibraste con "
            "tus propias fotos."
        ),
    )
    usar_automatico = modo_clasificacion.startswith("Automático")

    if usar_automatico:
        st.info(
            "El sistema agrupará los pernos de cada foto en hasta 3 tamaños "
            "relativos (corto/mediano/largo) comparándolos entre sí, sin "
            "depender de un valor fijo de píxeles."
        )
        lim_corto = None
        lim_mediano = None
    else:
        lim_corto = st.number_input("Máximo para 'corto' (<=) en píxeles", value=260, step=5)
        lim_mediano = st.number_input("Máximo para 'mediano' (<=) en píxeles", value=350, step=5)
        st.caption("Todo lo que supere 'mediano' se clasifica como 'largo'.")
        st.caption(
            "⚠️ Estos valores dependen de la resolución de tus fotos. Si "
            "cambias de cámara o resolución, revisa la columna 'Longitud (px)' "
            "en la pestaña 'Detalle por perno' y ajusta estos números."
        )


# ------------------------------------------------------------------
# Funciones de procesamiento de imágenes
# ------------------------------------------------------------------
def detectar_objetos(imagen_bgr, invertir, area_minima):
    """Aplica escala de grises, umbralización (Otsu) y detección de contornos.
    Devuelve: gris, umbral_limpio, lista de dicts con x, y, w, h, area, longitud
    (todavía SIN clasificar por tamaño).
    """
    gris = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2GRAY)
    gris_suave = cv2.GaussianBlur(gris, (5, 5), 0)

    tipo_umbral = cv2.THRESH_BINARY_INV if invertir else cv2.THRESH_BINARY
    _, umbral = cv2.threshold(
        gris_suave, 0, 255, tipo_umbral + cv2.THRESH_OTSU
    )

    kernel = np.ones((3, 3), np.uint8)
    umbral_limpio = cv2.morphologyEx(umbral, cv2.MORPH_OPEN, kernel, iterations=1)
    umbral_limpio = cv2.morphologyEx(umbral_limpio, cv2.MORPH_CLOSE, kernel, iterations=2)

    contornos, _ = cv2.findContours(
        umbral_limpio, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    objetos = []
    for c in contornos:
        area = cv2.contourArea(c)
        if area < area_minima:
            continue
        x, y, w, h = cv2.boundingRect(c)
        objetos.append({"x": x, "y": y, "w": w, "h": h, "area": area, "longitud": max(w, h)})

    return gris, umbral_limpio, objetos


def clasificar_kmeans_1d(longitudes, k=3, iteraciones=50):
    """Agrupa una lista de longitudes en hasta k clústeres (k-means en 1D,
    sin dependencias externas). Devuelve (etiquetas_por_indice, centroides_ordenados)
    donde las etiquetas ya están reindexadas de menor a mayor centroide (0=menor)."""
    valores = np.array(longitudes, dtype=float)
    n_unicos = len(np.unique(valores))
    k_efectivo = max(1, min(k, n_unicos))

    if k_efectivo == 1:
        return np.zeros(len(valores), dtype=int), np.array([valores.mean()])

    centroides = np.percentile(valores, np.linspace(15, 85, k_efectivo))
    for _ in range(iteraciones):
        distancias = np.abs(valores[:, None] - centroides[None, :])
        etiquetas = np.argmin(distancias, axis=1)
        nuevos = np.array([
            valores[etiquetas == i].mean() if np.any(etiquetas == i) else centroides[i]
            for i in range(k_efectivo)
        ])
        if np.allclose(nuevos, centroides):
            break
        centroides = nuevos

    # Reordenar clústeres de menor a mayor centroide
    orden = np.argsort(centroides)
    mapa = {viejo: nuevo for nuevo, viejo in enumerate(orden)}
    etiquetas_ordenadas = np.array([mapa[e] for e in etiquetas])
    return etiquetas_ordenadas, centroides[orden]


def nombres_para_k(k_efectivo):
    """Devuelve la lista de nombres de tamaño según cuántos grupos distintos
    se detectaron realmente (1, 2 o 3)."""
    if k_efectivo == 1:
        return ["Único tamaño"]
    if k_efectivo == 2:
        return ["Corto", "Largo"]
    return ["Corto", "Mediano", "Largo"]


def clasificar_objetos(objetos, automatico, lim_corto=None, lim_mediano=None):
    """Asigna 'Tamaño' a cada objeto detectado, usando modo automático
    (clustering relativo a esa imagen) o modo manual (umbrales fijos en px)."""
    if not objetos:
        return objetos

    longitudes = [o["longitud"] for o in objetos]

    if automatico:
        etiquetas, _ = clasificar_kmeans_1d(longitudes, k=3)
        # Remapear a rangos contiguos por si algún clúster quedó vacío
        etiquetas_presentes = sorted(set(etiquetas.tolist()))
        rango = {viejo: nuevo for nuevo, viejo in enumerate(etiquetas_presentes)}
        etiquetas_compactas = [rango[e] for e in etiquetas.tolist()]
        nombres = nombres_para_k(len(etiquetas_presentes))
        for o, etq in zip(objetos, etiquetas_compactas):
            o["Tamaño"] = nombres[etq]
    else:
        for o in objetos:
            l = o["longitud"]
            if l <= lim_corto:
                o["Tamaño"] = "Corto"
            elif l <= lim_mediano:
                o["Tamaño"] = "Mediano"
            else:
                o["Tamaño"] = "Largo"

    return objetos


COLORES_TAMANO = {
    "Corto": (0, 255, 0),        # verde
    "Mediano": (0, 165, 255),    # naranja
    "Largo": (0, 0, 255),        # rojo
    "Único tamaño": (255, 140, 0),  # celeste/naranja oscuro
}


def dibujar_y_tabular(imagen_bgr, objetos):
    """Dibuja bounding boxes numerados sobre la imagen y arma el DataFrame final."""
    imagen_resultado = imagen_bgr.copy()
    registros = []
    for i, o in enumerate(objetos, start=1):
        color = COLORES_TAMANO.get(o["Tamaño"], (200, 200, 200))
        x, y, w, h = o["x"], o["y"], o["w"], o["h"]
        cv2.rectangle(imagen_resultado, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            imagen_resultado, str(i), (x, max(y - 8, 12)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
        )
        registros.append({
            "ID": i,
            "Área (px²)": int(o["area"]),
            "Ancho (px)": int(w),
            "Alto (px)": int(h),
            "Longitud (px)": int(o["longitud"]),
            "Tamaño": o["Tamaño"],
        })
    return imagen_resultado, pd.DataFrame(registros)


def guardar_en_supabase(client, nombre_imagen, conteo_por_tamano):
    """Inserta una fila por cada tamaño detectado en la tabla conteo_pernos."""
    fecha = datetime.datetime.now().isoformat()
    filas = []
    for tamano, cantidad in conteo_por_tamano.items():
        filas.append({
            "fecha": fecha,
            "imagen": nombre_imagen,
            "tamaño": tamano,
            "cantidad": int(cantidad),
        })
    if filas:
        client.table("conteo_pernos").insert(filas).execute()
    return filas


# ------------------------------------------------------------------
# Carga de imágenes
# ------------------------------------------------------------------
archivos = st.file_uploader(
    "Cargar imágenes de pernos (jpg/png) — puedes seleccionar varias a la vez",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
)

if not archivos:
    st.info("⬆️ Sube una o más imágenes para comenzar el procesamiento.")
    st.stop()

supabase_client = get_supabase_client() if guardar_supabase else None
if guardar_supabase and supabase_client is None:
    st.sidebar.warning(
        "No se pudo inicializar Supabase. Verifica SUPABASE_URL y SUPABASE_KEY, "
        "y que la librería 'supabase' esté instalada."
    )

resumen_general = []

for archivo in archivos:
    st.divider()
    st.subheader(f"📷 {archivo.name}")

    # Leer imagen
    bytes_datos = np.frombuffer(archivo.read(), np.uint8)
    imagen_bgr = cv2.imdecode(bytes_datos, cv2.IMREAD_COLOR)
    if imagen_bgr is None:
        st.error("No se pudo leer esta imagen. Verifica el formato.")
        continue

    gris, umbral, objetos = detectar_objetos(imagen_bgr, invertir_umbral, area_min)
    objetos = clasificar_objetos(
        objetos, automatico=usar_automatico, lim_corto=lim_corto, lim_mediano=lim_mediano
    )
    imagen_boxes, df = dibujar_y_tabular(imagen_bgr, objetos)

    # Mostrar las 4 imágenes solicitadas
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.image(cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)
    with col2:
        st.image(gris, caption="Escala de grises", use_container_width=True)
    with col3:
        st.image(umbral, caption="Umbralizada (Otsu)", use_container_width=True)
    with col4:
        st.image(cv2.cvtColor(imagen_boxes, cv2.COLOR_BGR2RGB), caption="Objetos detectados", use_container_width=True)

    if df.empty:
        st.warning("No se detectaron pernos con los parámetros actuales. Ajusta el área mínima o el modo de umbral.")
        continue

    st.markdown(f"**Total de pernos detectados: {len(df)}**")

    tab1, tab2 = st.tabs(["Detalle por perno", "Conteo por tamaño"])
    with tab1:
        st.dataframe(df, use_container_width=True, hide_index=True)

    with tab2:
        categorias_presentes = list(dict.fromkeys(df["Tamaño"].tolist()))
        orden_preferido = ["Corto", "Mediano", "Largo", "Único tamaño"]
        categorias_ordenadas = [c for c in orden_preferido if c in categorias_presentes]
        conteo = df["Tamaño"].value_counts().reindex(categorias_ordenadas).fillna(0).astype(int)
        tabla_conteo = conteo.reset_index()
        tabla_conteo.columns = ["Tamaño", "Cantidad"]
        st.dataframe(tabla_conteo, use_container_width=True, hide_index=True)

        for tamano, cantidad in conteo.items():
            resumen_general.append({"Imagen": archivo.name, "Tamaño": tamano, "Cantidad": int(cantidad)})

        if guardar_supabase and supabase_client is not None:
            try:
                guardar_en_supabase(supabase_client, archivo.name, conteo.to_dict())
                st.success("✅ Resultados insertados en Supabase (tabla conteo_pernos).")
            except Exception as e:
                st.error(f"Error al insertar en Supabase: {e}")

# ------------------------------------------------------------------
# Resumen general de todas las imágenes procesadas
# ------------------------------------------------------------------
if resumen_general:
    st.divider()
    st.header("📊 Resumen general de todas las imágenes")
    df_resumen = pd.DataFrame(resumen_general)
    pivote = df_resumen.pivot_table(
        index="Imagen", columns="Tamaño", values="Cantidad", fill_value=0, aggfunc="sum"
    )
    for col in ["Corto", "Mediano", "Largo"]:
        if col not in pivote.columns:
            pivote[col] = 0
    pivote = pivote[["Corto", "Mediano", "Largo"]]
    pivote["Total"] = pivote.sum(axis=1)
    st.dataframe(pivote, use_container_width=True)

    csv = df_resumen.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Descargar resumen en CSV", data=csv,
        file_name="resumen_conteo_pernos.csv", mime="text/csv"
    )
