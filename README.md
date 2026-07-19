# Sistema de Conteo y Clasificación de Pernos (Visión Artificial)

Aplicación en Python + Streamlit + OpenCV + Supabase para el examen final del
curso Laboratorio de Automatización.

## Archivos

- `app.py` — Aplicación Streamlit (procesamiento de imágenes, detección,
  clasificación y guardado en Supabase).
- `requirements.txt` — Dependencias de Python.
- `supabase_setup.sql` — Script SQL para crear la tabla `conteo_pernos` en Supabase.

## 1. Probar en tu computadora (local)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Se abrirá en `http://localhost:8501`.

## 2. Crear el proyecto en Supabase

1. Entra a https://supabase.com y crea un proyecto gratuito.
2. Ve a **SQL Editor** → pega el contenido de `supabase_setup.sql` → **Run**.
   Esto crea la tabla `conteo_pernos (id, fecha, imagen, tamaño, cantidad)`.
3. Ve a **Project Settings → API** y copia:
   - `Project URL` → es tu `SUPABASE_URL`
   - `anon public key` → es tu `SUPABASE_KEY`

## 3. Configurar las credenciales en la app

En la barra lateral de la aplicación, pega `SUPABASE_URL` y `SUPABASE_KEY`,
y activa la casilla **"Guardar resultados en Supabase"**.

Para no escribirlas cada vez, puedes crear el archivo
`.streamlit/secrets.toml` (no se sube a git) con:

```toml
SUPABASE_URL = "https://xxxxx.supabase.co"
SUPABASE_KEY = "tu-anon-key"
```

## 4. Publicar la aplicación (Streamlit Community Cloud, gratis)

1. Sube esta carpeta a un repositorio de GitHub (público o privado).
2. Entra a https://share.streamlit.io → **New app** → conecta tu repo.
3. Selecciona `app.py` como archivo principal.
4. En **Advanced settings → Secrets**, pega el mismo contenido de
   `secrets.toml` (SUPABASE_URL y SUPABASE_KEY).
5. Deploy. Streamlit te dará una URL pública, por ejemplo:
   `https://tu-app.streamlit.app`

Esa URL es la que debes entregar junto con el acceso a las tablas de Supabase
(puedes compartir el proyecto de Supabase con tu docente como colaborador, o
enviar capturas del **Table Editor**).

## 5. Cómo funciona el procesamiento (resumen técnico)

1. **Escala de grises**: `cv2.cvtColor(..., COLOR_BGR2GRAY)`.
2. **Umbralización automática**: método de **Otsu**
   (`cv2.threshold(..., THRESH_BINARY[_INV] + THRESH_OTSU)`), que calcula el
   umbral óptimo sin necesidad de ajustarlo manualmente para cada imagen.
3. **Limpieza morfológica**: apertura + cierre para eliminar ruido y unir
   bordes fragmentados del perno.
4. **Detección de contornos**: `cv2.findContours` sobre la imagen binaria.
5. **Filtrado por área mínima**: descarta manchas pequeñas que no son pernos.
6. **Extracción de métricas**: `cv2.boundingRect` da ancho, alto y posición;
   `cv2.contourArea` da el área en píxeles.
7. **Clasificación por longitud**: se usa la mayor dimensión del bounding box
   (ancho o alto) y se compara contra dos umbrales configurables
   (corto / mediano / largo).
8. **Persistencia**: se agregan los conteos por tamaño y se insertan como
   filas en la tabla `conteo_pernos` de Supabase.

## Notas para llevarlo a un caso real

Los umbrales de longitud (píxeles) dependen de la distancia y resolución de
la cámara. Para un sistema real se recomienda calibrar píxeles → milímetros
usando un objeto de referencia de tamaño conocido en la escena (ver
"mejoras propuestas" en el documento de respuestas del examen).
