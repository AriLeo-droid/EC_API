"""
Universidad Politécnica de Querétaro
Herramientas de Visualización · IDIA224 · Unidad III
Evaluación: Tablero publicado con tu propia API
"""
import requests
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
import streamlit as st
# ==============================================================================
# CONFIGURACIÓN Y PALETA DEL CURSO
# ==============================================================================
COLOR_CONTEXTO = '#B9C3D1'      # Gris para datos de contexto
COLOR_DESTACADO = '#1C4C9A'     # Azul para lo que se destaca
COLOR_SECUNDARIO = '#0072B2'    # Azul secundario de la paleta del curso
SIMBOLO = 'IBM'
FUNCION_API = 'TIME_SERIES_WEEKLY'
LLAVE_TABLA = 'Weekly Time Series'
SEMANAS_POR_DEFECTO = 400
ORDEN_MESES = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun',
               'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
MESES_ESPANOL = {
    1: 'Ene', 2: 'Feb', 3: 'Mar', 4: 'Abr', 5: 'May', 6: 'Jun',
    7: 'Jul', 8: 'Ago', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dic'
}
# ==============================================================================
# FASE 3: LECTURA SEGURA DEL TOKEN DESDE st.secrets
# ==============================================================================
def leer_y_validar_token():
    """
    Lee el token directamente desde:
    ./.streamlit/secrets.toml
    """

    ruta_token = "./.streamlit/secrets.toml"

    try:
        with open(ruta_token, "r", encoding="utf-8") as f:
            token = f.read().strip()

    except FileNotFoundError:
        st.error(
            f"No se encontró el archivo '{ruta_token}'."
        )
        st.stop()

    except Exception as e:
        st.error(
            f"Error al leer el token: {e}"
        )
        st.stop()

    if len(token) < 5:
        st.error(
            "El archivo existe pero el token parece inválido."
        )
        st.stop()

    return token
# ==============================================================================
# FASE 2: CONSULTA CON CACHÉ (@st.cache_data) Y VALIDACIÓN DE RESPUESTA
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def consultar_api_alpha_vantage(token, simbolo=SIMBOLO, funcion=FUNCION_API):
    """Consulta Alpha Vantage y cachea la respuesta JSON para no agotar la cuota."""
    url = (
        f"https://www.alphavantage.co/query"
        f"?function={funcion}&symbol={simbolo}&apikey={token}"
    )
    try:
        respuesta = requests.get(url, timeout=20)
    except requests.RequestException as exc:
        raise RuntimeError(f"No se pudo conectar con Alpha Vantage: {exc}") from exc
    if respuesta.status_code == 401:
        raise RuntimeError("Error 401 (No autorizado): el token de la API no es válido.")
    if respuesta.status_code == 400:
        raise RuntimeError("Error 400 (Petición incorrecta): revisa los parámetros de consulta.")
    if respuesta.status_code == 429:
        raise RuntimeError("Error 429: se excedió el límite de peticiones de la API.")
    if respuesta.status_code != 200:
        raise RuntimeError(f"La API respondió con código HTTP inesperado: {respuesta.status_code}.")
    content_type = respuesta.headers.get('Content-Type') or ''
    if 'json' not in content_type.lower():
        raise RuntimeError("La respuesta recibida no tiene formato JSON válido.")
    try:
        datos = respuesta.json()
    except ValueError as exc:
        raise RuntimeError(f"No se pudo interpretar el JSON de la API: {exc}") from exc
    if 'Error Message' in datos:
        raise RuntimeError(f"Alpha Vantage devolvió un error: {datos['Error Message']}")
    if 'Information' in datos and LLAVE_TABLA not in datos:
        raise RuntimeError(f"Límite de cuota alcanzado en Alpha Vantage: {datos['Information']}")
    if 'Note' in datos and LLAVE_TABLA not in datos:
        raise RuntimeError(f"Aviso de frecuencia de Alpha Vantage: {datos['Note']}")
    if LLAVE_TABLA not in datos:
        raise RuntimeError(f"La respuesta JSON no contiene la llave esperada '{LLAVE_TABLA}'.")
    return datos
# ==============================================================================
# LIMPIEZA Y PREPARACIÓN DE DATOS
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def procesar_y_limpiar_datos(datos):
    """Convierte el JSON de series semanales en un DataFrame limpio y enriquecido."""
    serie_dict = datos.get(LLAVE_TABLA, {})
    if not serie_dict:
        return pd.DataFrame()
    df_raw = pd.DataFrame.from_dict(serie_dict, orient='index')
    df_raw.index.name = 'fecha'
    df_raw = df_raw.reset_index()
    df = df_raw.rename(columns={
        '1. open': 'apertura',
        '2. high': 'maximo',
        '3. low': 'minimo',
        '4. close': 'cierre',
        '5. volume': 'volumen'
    }).copy()
    df['fecha'] = pd.to_datetime(df['fecha'], errors='coerce')
    cols_numericas = ['apertura', 'maximo', 'minimo', 'cierre', 'volumen']
    for col in cols_numericas:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna().sort_values('fecha').reset_index(drop=True)
    if df.empty:
        return df
    # Variables analíticas derivadas
    df['rendimiento_semanal'] = ((df['cierre'] - df['apertura']) / df['apertura']) * 100.0
    df['rango_semanal'] = df['maximo'] - df['minimo']
    df['volumen_millones'] = df['volumen'] / 1_000_000.0
    df['mes_num'] = df['fecha'].dt.month
    df['mes_nombre'] = df['mes_num'].map(MESES_ESPANOL)
    df['media_movil_30'] = df['cierre'].rolling(window=30).mean()
    return df.tail(SEMANAS_POR_DEFECTO).copy().reset_index(drop=True)

# CONSTRUCCIÓN DE LAS CUATRO GRÁFICAS (PALETA DEL CURSO Y TÍTULOS CON HALLAZGO)
# ==============================================================================
def graficar_distribucion(df):
    """Gráfica 1 (Distribución): Histograma, KDE, mediana y percentiles 5 y 95."""
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    datos = df['rendimiento_semanal'].dropna()
    mediana = float(np.median(datos))
    p5 = float(np.percentile(datos, 5))
    p95 = float(np.percentile(datos, 95))
    ax.hist(datos, bins=min(30, max(5, len(datos) // 4)), color=COLOR_CONTEXTO,
            edgecolor='white', alpha=0.9, density=True)
    legend_elements = [
        Patch(facecolor=COLOR_CONTEXTO, edgecolor='white', label='Distribución observada'),
    ]
    if len(datos) >= 3 and datos.std() > 0:
        kde = gaussian_kde(datos)
        x_vals = np.linspace(datos.min(), datos.max(), 300)
        ax.plot(x_vals, kde(x_vals), color=COLOR_DESTACADO, linewidth=2.2)
        legend_elements.append(
            Line2D([0], [0], color=COLOR_DESTACADO, lw=2.2, label='Densidad estimada (KDE)')
        )
    ax.axvline(mediana, color=COLOR_DESTACADO, linestyle='--', linewidth=1.8)
    ax.axvline(p5, color=COLOR_SECUNDARIO, linestyle=':', linewidth=1.5)
    ax.axvline(p95, color=COLOR_SECUNDARIO, linestyle=':', linewidth=1.5)
    legend_elements.extend([
        Line2D([0], [0], color=COLOR_DESTACADO, linestyle='--', lw=1.8,
               label=f'Mediana ({mediana:+.2f}%)'),
        Line2D([0], [0], color=COLOR_SECUNDARIO, linestyle=':', lw=1.5,
               label=f'Percentiles 5 y 95 ({p5:.1f}% a {p95:+.1f}%)'),
    ])
    ax.set_title(
        f'El 90% de las semanas oscila entre {p5:+.1f}% y {p95:+.1f}%, con mediana en {mediana:+.2f}%',
        fontsize=11, fontweight='bold', pad=14, color='#1A1A1A'
    )
    ax.set_xlabel('Rendimiento semanal ((Cierre - Apertura) / Apertura) (%)', fontsize=10, labelpad=8)
    ax.set_ylabel('Densidad de probabilidad (frecuencia relativa)', fontsize=10, labelpad=8)
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    ax.legend(
        handles=legend_elements,
        title='Elementos de la gráfica',
        frameon=True, facecolor='white', edgecolor='lightgray', loc='upper left'
    )
    fig.tight_layout()
    return fig
def graficar_comparacion(df):
    """Gráfica 2 (Comparación): Volumen medio semanal por mes del año."""
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    vol_mes = df.groupby('mes_nombre')['volumen_millones'].mean().reindex(ORDEN_MESES).dropna()
    meses_presentes = list(vol_mes.index)
    mes_max = vol_mes.idxmax()
    val_max = float(vol_mes.max())
    mes_min = vol_mes.idxmin()
    val_min = float(vol_mes.min())
    colores = [COLOR_DESTACADO if m == mes_max else COLOR_CONTEXTO for m in meses_presentes]
    barras = ax.bar(meses_presentes, vol_mes.values, color=colores, width=0.65, edgecolor='none')
    for barra in barras:
        altura = barra.get_height()
        es_max = np.isclose(altura, val_max)
        ax.annotate(
            f'{altura:.1f}M',
            xy=(barra.get_x() + barra.get_width() / 2, altura),
            xytext=(0, 4), textcoords='offset points',
            ha='center', va='bottom', fontsize=9,
            color=COLOR_DESTACADO if es_max else '#4A5568',
            fontweight='bold' if es_max else 'normal'
        )
    legend_elements = [
        Patch(facecolor=COLOR_DESTACADO, label=f'Mes con mayor volumen ({mes_max})'),
        Patch(facecolor=COLOR_CONTEXTO, label='Resto de los meses'),
    ]
    if len(meses_presentes) > 1:
        titulo = (
            f'{mes_max} lidera la negociación ({val_max:.1f} M/sem) frente al mínimo en {mes_min} ({val_min:.1f} M/sem)'
        )
    else:
        titulo = f'{mes_max} promedia {val_max:.1f} millones de acciones negociadas por semana'
    ax.set_title(titulo, fontsize=11, fontweight='bold', pad=14, color='#1A1A1A')
    ax.set_xlabel('Mes del año (grupos categóricos)', fontsize=10, labelpad=8)
    ax.set_ylabel('Volumen promedio semanal (millones de acciones)', fontsize=10, labelpad=8)
    ax.set_ylim(0, val_max * 1.18)
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    ax.legend(
        handles=legend_elements,
        title='Comparativa mensual',
        frameon=True, facecolor='white', edgecolor='lightgray', loc='upper right'
    )
    fig.tight_layout()
    return fig
def graficar_relacion(df):
    """Gráfica 3 (Relación): Rango semanal de precios vs. volumen operado."""
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    x = df['rango_semanal']
    y = df['volumen_millones']
    ax.scatter(x, y, color=COLOR_CONTEXTO, alpha=0.7, edgecolors='none', s=45)
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COLOR_CONTEXTO,
               markersize=8, alpha=0.8, label='Semana observada')
    ]
    if len(x) >= 2 and x.nunique() >= 2:
        coef = np.polyfit(x, y, 1)
        poly1d_fn = np.poly1d(coef)
        x_line = np.linspace(x.min(), x.max(), 100)
        ax.plot(x_line, poly1d_fn(x_line), color=COLOR_DESTACADO, linewidth=2.5)
        corr = float(x.corr(y))
        titulo = (
            f'Mayor amplitud semanal eleva el volumen (+{coef[0]:.2f} M por USD; r = {corr:.2f})'
            if coef[0] >= 0
            else f'Relación entre amplitud semanal y volumen ({coef[0]:.2f} M por USD; r = {corr:.2f})'
        )
        legend_elements.append(
            Line2D([0], [0], color=COLOR_DESTACADO, lw=2.5,
                   label=f'Tendencia lineal (pendiente: {coef[0]:+.2f})')
        )
    else:
        titulo = 'Distribución de rango de precios y volumen en el subconjunto seleccionado'
    ax.set_title(titulo, fontsize=11, fontweight='bold', pad=14, color='#1A1A1A')
    ax.set_xlabel('Rango de precios semanal (Máximo - Mínimo) (USD)', fontsize=10, labelpad=8)
    ax.set_ylabel('Volumen semanal negociado (millones de acciones)', fontsize=10, labelpad=8)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(
        handles=legend_elements,
        title='Elementos de la gráfica',
        frameon=True, facecolor='white', edgecolor='lightgray', loc='upper left'
    )
    fig.tight_layout()
    return fig

def graficar_evolucion(df):
    """Gráfica 4 (Evolución): Precio de cierre semanal y media móvil de 30 semanas."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(df['fecha'], df['cierre'], color=COLOR_CONTEXTO, linewidth=1.4)
    ax.plot(df['fecha'], df['media_movil_30'], color=COLOR_DESTACADO, linewidth=2.4)
    ax.fill_between(df['fecha'], df['cierre'].min(), df['cierre'], color=COLOR_CONTEXTO, alpha=0.15)
    precio_ini = float(df['cierre'].iloc[0])
    precio_fin = float(df['cierre'].iloc[-1])
    var_pct = ((precio_fin - precio_ini) / precio_ini) * 100.0 if precio_ini else 0.0
    max_cierre = float(df['cierre'].max())
    legend_elements = [
        Line2D([0], [0], color=COLOR_CONTEXTO, lw=1.6, label='Precio de cierre semanal (USD)'),
        Line2D([0], [0], color=COLOR_DESTACADO, lw=2.4, label='Media móvil 30 semanas (SMA 30)'),
        Patch(facecolor=COLOR_CONTEXTO, alpha=0.25, label='Área bajo el precio'),
    ]
    ax.set_title(
        f'El cierre pasó de ${precio_ini:.2f} a ${precio_fin:.2f} USD ({var_pct:+.1f}%), con pico en ${max_cierre:.2f} USD',
        fontsize=11, fontweight='bold', pad=14, color='#1A1A1A'
    )
    ax.set_xlabel('Fecha de cierre semanal (Año)', fontsize=10, labelpad=8)
    ax.set_ylabel('Precio de cierre semanal (USD)', fontsize=10, labelpad=8)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(
        handles=legend_elements,
        title='Series temporales',
        frameon=True, facecolor='white', edgecolor='lightgray', loc='upper left'
    )
    fig.tight_layout()
    return fig
# ==============================================================================
# APLICACIÓN PRINCIPAL DE STREAMLIT
# ==============================================================================
def main():
    st.set_page_config(
        page_title="Análisis Financiero IBM",
        page_icon="📈",
        layout="wide"
    )
    st.title("📈 Análisis Financiero Semanal de IBM")
    st.markdown(
        "Tablero interactivo de **Herramientas de Visualización** conectado en vivo a la API de "
        "**Alpha Vantage** (`TIME_SERIES_WEEKLY`)."
    )
    token = leer_y_validar_token()
    with st.spinner("Consultando API de Alpha Vantage y limpiando serie histórica..."):
        try:
            datos = consultar_api_alpha_vantage(token)
        except RuntimeError as exc:
            st.error(f"Error al consultar la API: {exc}")
            st.stop()
        df_limpio = procesar_y_limpiar_datos(datos)
    if df_limpio.empty:
        st.error("La API no devolvió registros numéricos válidos después de la limpieza.")
        st.stop()
    # --------------------------------------------------------------------------
    # CONTROLES INTERACTIVOS EN LA BARRA LATERAL (MÍNIMO 2 QUE CAMBIAN TODO)
    # --------------------------------------------------------------------------
    st.sidebar.header("Filtros de análisis")
    fecha_min = df_limpio['fecha'].min().date()
    fecha_max = df_limpio['fecha'].max().date()
    rango_fechas = st.sidebar.date_input(
        "Rango de fechas",
        value=(fecha_min, fecha_max),
        min_value=fecha_min,
        max_value=fecha_max
    )
    if not isinstance(rango_fechas, (tuple, list)) or len(rango_fechas) != 2:
        st.info("Selecciona la fecha inicial y final en la barra lateral para actualizar el tablero.")
        st.stop()
    fecha_inicio, fecha_fin = rango_fechas
    if fecha_inicio > fecha_fin:
        st.warning("La fecha de inicio no puede ser posterior a la fecha final.")
        st.stop()
    meses_seleccionados = st.sidebar.multiselect(
        "Meses a incluir",
        options=ORDEN_MESES,
        default=ORDEN_MESES
    )
    tipo_semana = st.sidebar.radio(
        "Dirección del rendimiento semanal",
        options=[
            "Todas las semanas",
            "Solo alcistas (rendimiento ≥ 0%)",
            "Solo bajistas (rendimiento < 0%)"
        ]
    )
    # Aplicar filtros al DataFrame
    mascara = (
        (df_limpio['fecha'].dt.date >= fecha_inicio)
        & (df_limpio['fecha'].dt.date <= fecha_fin)
        & (df_limpio['mes_nombre'].isin(meses_seleccionados))
    )
    if tipo_semana == "Solo alcistas (rendimiento ≥ 0%)":
        mascara &= df_limpio['rendimiento_semanal'] >= 0
    elif tipo_semana == "Solo bajistas (rendimiento < 0%)":
        mascara &= df_limpio['rendimiento_semanal'] < 0
    df_filtrado = df_limpio.loc[mascara].copy().reset_index(drop=True)
    if df_filtrado.empty:
        st.warning(
            "No hay registros para la combinación de fechas, meses y dirección seleccionada. "
            "Ajusta los filtros en la barra lateral."
        )
        st.stop()
    st.sidebar.caption(
        f"Mostrando **{len(df_filtrado)}** de {len(df_limpio)} semanas disponibles."
    )
    # --------------------------------------------------------------------------
    # INDICADORES PRINCIPALES (st.metric)
    # --------------------------------------------------------------------------
    st.subheader("Resumen del periodo seleccionado")
    col1, col2, col3, col4 = st.columns(4)
    primer_cierre = float(df_filtrado['cierre'].iloc[0])
    ultimo_cierre = float(df_filtrado['cierre'].iloc[-1])
    cambio_periodo = ((ultimo_cierre - primer_cierre) / primer_cierre) * 100.0 if primer_cierre else 0.0
    col1.metric("Semanas mostradas", f"{len(df_filtrado):,}")
    col2.metric("Último cierre", f"${ultimo_cierre:.2f} USD", f"{cambio_periodo:+.1f}% en rango")
    col3.metric("Volumen promedio semanal", f"{df_filtrado['volumen_millones'].mean():.2f} M")
    col4.metric("Rendimiento semanal mediano", f"{df_filtrado['rendimiento_semanal'].median():+.2f}%")
    st.divider()
        # --------------------------------------------------------------------------
    # CUATRO GRÁFICAS (4 TIPOS DE PREGUNTA)
    # --------------------------------------------------------------------------
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Distribución de rendimientos")
        st.pyplot(graficar_distribucion(df_filtrado), use_container_width=True)
    with c2:
        st.subheader("2. Comparación mensual de volumen")
        st.pyplot(graficar_comparacion(df_filtrado), use_container_width=True)
    c3, c4 = st.columns(2)
    with c3:
        st.subheader("3. Relación amplitud-volumen")
        st.pyplot(graficar_relacion(df_filtrado), use_container_width=True)
    with c4:
        st.subheader("4. Evolución temporal del cierre")
        st.pyplot(graficar_evolucion(df_filtrado), use_container_width=True)
    with st.expander("Vista previa de los últimos registros filtrados"):
        st.dataframe(df_filtrado.tail(20), use_container_width=True)
if __name__ == '__main__':
    main()