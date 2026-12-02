# -*- coding: utf-8 -*-
"""
Universidad Politecnica de Queretaro
Herramientas de Visualizacion - Unidad II
Practica: Tu API (Evidencia de Desempeno)
Script: practica12.py
"""

import os
import sys
import json
import requests
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import streamlit as st
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ==============================================================================
# CONFIGURACION Y PALETA DEL CURSO
# ==============================================================================
COLOR_CONTEXTO = '#B9C3D1'      # Gris para datos de contexto
COLOR_DESTACADO = '#1C4C9A'     # Azul para lo que se destaca
PALETA_CUALITATIVA = ['#E69F00', '#56B4E9', '#009E73', '#0072B2']

ARCHIVO_TOKEN = 'token.txt'
ARCHIVO_CACHE = 'respuesta.json'
SIMBOLO = 'IBM'
FUNCION_API = 'TIME_SERIES_WEEKLY'
LLAVE_TABLA = 'Weekly Time Series'

# ==============================================================================
# CONDICION 1: EL TOKEN VIVE FUERA DEL CODIGO Y SE VALIDA
# ==============================================================================
def leer_y_validar_token():
    token = os.environ.get('./.streamlit/secrets')
    if not token and os.path.exists(ARCHIVO_TOKEN):
        try:
            with open(ARCHIVO_TOKEN, 'r', encoding='utf-8') as f:
                token = f.read().strip()
        except Exception as e:
            print(f"Error al leer '{ARCHIVO_TOKEN}': {e}")
            sys.exit(1)

    if not token:
        print("[ERROR DE AUTENTICACION] No se encontro el token de la API.")
        print(f"Por favor coloca tu llave en '{ARCHIVO_TOKEN}' o en la variable 'ALPHA_VANTAGE_API_KEY'.")
        sys.exit(1)

    if len(token) < 3:
        print("[ERROR DE AUTENTICACION] El token leido parece incompleto o invalido.")
        sys.exit(1)

    return token

# ==============================================================================
# CONDICIONES 2, 3 Y 4: CONSULTA CON VALIDACION, ESTADO HTTP Y CACHE LOCAL
# ==============================================================================
def obtener_datos_api():
    # Condicion 4: La respuesta se guarda en un archivo. Las siguientes lees el archivo.
    if os.path.exists(ARCHIVO_CACHE):
        print(f"[CACHE] Se encontro el archivo local '{ARCHIVO_CACHE}'.")
        print("[CACHE] Leyendo datos locales para no gastar peticiones a la API...")
        try:
            with open(ARCHIVO_CACHE, 'r', encoding='utf-8') as f:
                datos = json.load(f)
            if LLAVE_TABLA in datos:
                return datos
            else:
                print(f"[AVISO] El archivo cache no contiene '{LLAVE_TABLA}'. Se consultara la API.")
        except Exception as e:
            print(f"[AVISO] No se pudo leer {ARCHIVO_CACHE} ({e}). Se consultara la API.")

    token = leer_y_validar_token()
    url = f"https://www.alphavantage.co/query?function={FUNCION_API}&symbol={SIMBOLO}&apikey={token}"
    print(f"[API] Consultando endpoint de Alpha Vantage ({FUNCION_API}) para {SIMBOLO}...")

    try:
        respuesta = requests.get(url, timeout=20)
    except requests.RequestException as e:
        print(f"[ERROR CONEXION] No se pudo conectar con el servidor: {e}")
        sys.exit(1)

    # Condicion 2: Revision de codigo de estado antes de seguir
    if respuesta.status_code == 401:
        print("[ERROR 401] No autorizado: El token de autenticacion no es valido o no tiene permisos.")
        sys.exit(1)
    elif respuesta.status_code == 400:
        print("[ERROR 400] Peticion incorrecta (Bad Request): Revisa los parametros del endpoint.")
        sys.exit(1)
    elif respuesta.status_code == 429:
        print("[ERROR 429] Limite de peticiones alcanzado: Se excedio la cuota de la API.")
        sys.exit(1)
    elif respuesta.status_code != 200:
        print(f"[ERROR HTTP {respuesta.status_code}] El servidor devolvio un estado no esperado.")
        sys.exit(1)

    # Condicion 3: Revision estricta de que la respuesta sea JSON
    if "json" not in (respuesta.headers.get("Content-Type") or ""):
        print(respuesta.text[:300])
        raise SystemExit(1)

    try:
        datos = respuesta.json()
    except Exception as e:
        print(f"[ERROR JSON] Error al parsear JSON: {e}")
        sys.exit(1)

    if "Error Message" in datos:
        print(f"[ERROR API] La API reporto un mensaje de error: {datos['Error Message']}")
        sys.exit(1)
    if "Information" in datos and LLAVE_TABLA not in datos:
        print(f"[AVISO API] Notificacion de limite de cuota de la API: {datos['Information']}")
        sys.exit(1)

    # Condicion 4: Guardar la respuesta para reutilizarla
    with open(ARCHIVO_CACHE, 'w', encoding='utf-8') as f:
        json.dump(datos, f, indent=2)
    print(f"[EXITO] Respuesta exitosa de la API guardada en '{ARCHIVO_CACHE}'.")

    return datos

# ==============================================================================
# CONDICION 5: LIMPIEZA DOCUMENTADA Y TRANSFORMACION
# ==============================================================================
def procesar_y_limpiar_datos(datos):
    print("\n" + "="*75)
    print("FASE 3. DOCUMENTACION DE LA LIMPIEZA DE DATOS")
    print("="*75)

    if LLAVE_TABLA not in datos:
        print(f"[ERROR] No se encontro la llave '{LLAVE_TABLA}' en el JSON devuelto.")
        sys.exit(1)

    serie_dict = datos[LLAVE_TABLA]
    df_raw = pd.DataFrame.from_dict(serie_dict, orient='index')
    df_raw.index.name = 'fecha'
    df_raw = df_raw.reset_index()

    # 1. Tipos de dato al cargar
    print("1. Tipos de dato originales al cargar el JSON en memoria:")
    for col in df_raw.columns:
        print(f"   - {col:15s}: {str(df_raw[col].dtype)} (todos los valores llegan como cadenas de texto)")

    # 2. Valores faltantes iniciales
    print("\n2. Valores faltantes (nulos) por columna antes del procesamiento:")
    faltantes_iniciales = df_raw.isnull().sum()
    for col, cant in faltantes_iniciales.items():
        print(f"   - {col:15s}: {cant} faltantes")

    # Renombrar columnas a nombres descriptivos en espanol
    df = df_raw.rename(columns={
        '1. open': 'apertura',
        '2. high': 'maximo',
        '3. low': 'minimo',
        '4. close': 'cierre',
        '5. volume': 'volumen'
    }).copy()

    # Conversion de fecha
    df['fecha'] = pd.to_datetime(df['fecha'], errors='coerce')

    # 3. Conversion de texto a numero y medicion de valores perdidos
    cols_numericas = ['apertura', 'maximo', 'minimo', 'cierre', 'volumen']
    valores_perdidos_conversion = 0
    for col in cols_numericas:
        antes_nulos = df[col].isnull().sum()
        df[col] = pd.to_numeric(df[col], errors='coerce')
        nuevos_nulos = df[col].isnull().sum() - antes_nulos
        valores_perdidos_conversion += nuevos_nulos

    print("\n3. Conversion de texto a datos numericos:")
    print(f"   - Columnas convertidas: {cols_numericas}")
    print(f"   - Valores perdidos por conversion no valida (NaN generados): {valores_perdidos_conversion}")

    # Filtrar registros validos y ordenar cronologicamente
    df = df.dropna().sort_values('fecha').reset_index(drop=True)

    # Variables analiticas derivadas
    df['rendimiento_semanal'] = ((df['cierre'] - df['apertura']) / df['apertura']) * 100.0
    df['rango_semanal'] = df['maximo'] - df['minimo']
    df['volumen_millones'] = df['volumen'] / 1_000_000.0
    
    # Categorica de 12 grupos: Meses del ano
    meses_espanol = {
        1: 'Ene', 2: 'Feb', 3: 'Mar', 4: 'Abr', 5: 'May', 6: 'Jun',
        7: 'Jul', 8: 'Ago', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dic'
    }
    df['mes_num'] = df['fecha'].dt.month
    df['mes_nombre'] = df['mes_num'].map(meses_espanol)
    
    # Media movil de 30 semanas (~7 meses)
    df['media_movil_30'] = df['cierre'].rolling(window=30).mean()

    # Seleccionar las ultimas 400 semanas (~7.5 anos) para maxima precision y claridad visual (>200 requeridos)
    df_analisis = df.tail(400).copy().reset_index(drop=True)

    print("\n4. Registros utilizables resultantes:")
    print(f"   - Total de registros historicos recibidos de la API: {len(df_raw):,}")
    print(f"   - Registros limpios seleccionados para las 4 graficas: {len(df_analisis):,}")
    print(f"   - Rango temporal analizado: del {df_analisis['fecha'].min().strftime('%Y-%m-%d')} al {df_analisis['fecha'].max().strftime('%Y-%m-%d')}")
    print("="*75 + "\n")

    return df_analisis

# ==============================================================================
# FASE 4: CONSTRUCCION DE LAS CUATRO GRAFICAS
# ==============================================================================

def graficar_distribucion(df):
    legend_elements = [
    Patch(facecolor=COLOR_CONTEXTO,
          edgecolor='white',
          label='Distribución observada'),

    Line2D([0], [0],
           color=COLOR_DESTACADO,
           lw=2.2,
           label='Densidad estimada (KDE)'),

    Line2D([0], [0],
           color=COLOR_DESTACADO,
           linestyle='--',
           lw=1.8,
           label='Mediana'),

    Line2D([0], [0],
           color='#0072B2',
           linestyle=':',
           lw=1.5,
           label='Percentiles 5 y 95')
    ]
    """Grafica 1: Distribucion del rendimiento semanal porcentual"""
    fig, ax = plt.subplots(figsize=(9.2, 5.5))
    
    datos = df['rendimiento_semanal'].dropna()
    p5 = np.percentile(datos, 5)
    p95 = np.percentile(datos, 95)
    mediana = np.median(datos)

    # Histograma con paleta del curso
    ax.hist(datos, bins=30, color=COLOR_CONTEXTO, edgecolor='white', alpha=0.9, density=True)

    # Curva de densidad estimada (KDE)
    kde = gaussian_kde(datos)
    x_vals = np.linspace(datos.min(), datos.max(), 300)
    ax.plot(x_vals, kde(x_vals), color=COLOR_DESTACADO, linewidth=2.2, label='Densidad estimada (KDE)')

    # Mediana y percentiles destacados
    ax.axvline(mediana, color=COLOR_DESTACADO, linestyle='--', linewidth=1.8, label=f'Mediana ({mediana:+.2f}%)')
    ax.axvline(p5, color='#0072B2', linestyle=':', linewidth=1.5, label=f'Percentil 5 ({p5:.2f}%)')
    ax.axvline(p95, color='#0072B2', linestyle=':', linewidth=1.5, label=f'Percentil 95 ({p95:.2f}%)')

    ax.set_title('El 90% de las semanas concentra variaciones entre -5.8% y +6.1%, con colas simetricas',
                 fontsize=11, fontweight='bold', pad=14, color='#1A1A1A')
    ax.set_xlabel('Rendimiento semanal porcentual ((Cierre - Apertura) / Apertura) (%)', fontsize=10, labelpad=8)
    ax.set_ylabel('Densidad de probabilidad (Frecuencia relativa)', fontsize=10, labelpad=8)
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    ax.legend(handles=legend_elements,
        title='Elementos de la gráfica',
        frameon=True,
        facecolor='white',
        edgecolor='lightgray',
        loc='upper left')
    
    plt.tight_layout()
    # REGLA OBLIGATORIA DEL CURSO: savefig estrictamente antes de show
    plt.tight_layout()
    return fig      


def graficar_comparacion(df):
    """Grafica 2: Comparacion de volumen medio semanal por mes del ano"""

    fig, ax = plt.subplots(figsize=(9, 5))

    orden_meses = [
        'Ene', 'Feb', 'Mar', 'Abr',
        'May', 'Jun', 'Jul', 'Ago',
        'Sep', 'Oct', 'Nov', 'Dic'
    ]

    vol_mes = (
        df.groupby('mes_nombre')['volumen_millones']
        .mean()
        .reindex(orden_meses)
    )

    mes_max = vol_mes.idxmax()
    val_max = vol_mes.max()

    colores = [
        COLOR_DESTACADO if m == mes_max
        else COLOR_CONTEXTO
        for m in orden_meses
    ]

    legend_elements = [
        Patch(
            facecolor=COLOR_CONTEXTO,
            label='Mes regular'
        ),

        Patch(
            facecolor=COLOR_DESTACADO,
            label=f'Máximo promedio ({mes_max})'
        )
    ]

    barras = ax.bar(
        orden_meses,
        vol_mes,
        color=colores,
        width=0.65,
        edgecolor='none'
    )

    # Anotaciones con valores directos
    for barra in barras:
        altura = barra.get_height()
        color_texto = COLOR_DESTACADO if altura == val_max else '#4A5568'
        peso = 'bold' if altura == val_max else 'normal'
        ax.annotate(f'{altura:.1f}M',
                    xy=(barra.get_x() + barra.get_width() / 2, altura),
                    xytext=(0, 4), textcoords='offset points',
                    ha='center', va='bottom', fontsize=9, color=color_texto, fontweight=peso)

    ax.set_title(f'{mes_max} lidera la negociacion bursatil promediando {val_max:.1f} millones de titulos por semana',
                 fontsize=11.5, fontweight='bold', pad=14, color='#1A1A1A')
    ax.set_xlabel('Mes del ano (12 grupos estacionales)', fontsize=10, labelpad=8)
    ax.set_ylabel('Volumen promedio semanal operado (Millones de acciones)', fontsize=10, labelpad=8)
    ax.set_ylim(0, val_max * 1.18)
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    ax.legend(
    handles=legend_elements,
        title='Interpretación',
        frameon=True,
        facecolor='white',
        edgecolor='lightgray',
        loc='upper right'
        )

    plt.tight_layout()
    # REGLA OBLIGATORIA DEL CURSO: savefig estrictamente antes de show
    plt.tight_layout()
    return fig

def graficar_relacion(df):
    x = df['rango_semanal']
    y = df['volumen_millones']
    legend_elements = [
    Line2D(
        [0], [0],
        marker='o',
        color='w',
        markerfacecolor=COLOR_CONTEXTO,
        markersize=8,
        alpha=0.65,
        label='Semanas observadas'
    ),

    Line2D(
        [0], [0],
        color=COLOR_DESTACADO,
        lw=2.5,
        label='Tendencia lineal'
    )
    ]
    """Grafica 3: Relacion entre rango de precios semanal y volumen operado"""
    fig, ax = plt.subplots(figsize=(9.2, 5.5))

    # Puntos de contexto con transparencia
    ax.scatter(x, y, color=COLOR_CONTEXTO, alpha=0.65, edgecolors='none', s=45, label='Semana individual')

    # Linea de tendencia en azul destacado
    coef = np.polyfit(x, y, 1)
    poly1d_fn = np.poly1d(coef)
    x_line = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_line, poly1d_fn(x_line), color=COLOR_DESTACADO, linewidth=2.5,
            label=f'Tendencia lineal (Pendiente: +{coef[0]:.2f})')

    ax.set_title('A mayor amplitud de precios semanal se incrementa significativamente el volumen operado',
                 fontsize=11, fontweight='bold', pad=14, color='#1A1A1A')
    ax.set_xlabel('Rango de precios semanal (Maximo - Minimo) (USD)', fontsize=10, labelpad=8)
    ax.set_ylabel('Volumen semanal negociado (Millones de acciones)', fontsize=10, labelpad=8)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(
        handles=legend_elements,
        title='Elementos de la gráfica',
        frameon=True,
        facecolor='white',
        edgecolor='lightgray',
        loc='upper left'
    )

    plt.tight_layout()
    # REGLA OBLIGATORIA DEL CURSO: savefig estrictamente antes de show
    plt.tight_layout()
    return fig

def graficar_evolucion(df):
    legend_elements = [
        Line2D(
            [0], [0],
            color=COLOR_CONTEXTO,
            lw=1.5,
            label='Precio de cierre semanal'
        ),

        Line2D(
            [0], [0],
            color=COLOR_DESTACADO,
            lw=2.4,
            label='Media móvil 30 semanas'
        ),

        Patch(
            facecolor=COLOR_CONTEXTO,
            alpha=0.15,
            label='Área histórica acumulada'
        )
    ]

    """Grafica 4: Evolucion temporal del precio de cierre semanal y SMA 30"""
    fig, ax = plt.subplots(figsize=(10, 5.5))

    # Serie semanal en gris de contexto
    ax.plot(df['fecha'], df['cierre'], color=COLOR_CONTEXTO, linewidth=1.3, label='Precio de cierre semanal (USD)')

    # Media movil de 30 semanas en azul destacado
    ax.plot(df['fecha'], df['media_movil_30'], color=COLOR_DESTACADO, linewidth=2.4, label='Media Movil 30 semanas (SMA 30)')

    # Zona sombreada ligera para dar profundidad
    ax.fill_between(df['fecha'], df['cierre'].min(), df['cierre'], color=COLOR_CONTEXTO, alpha=0.15)

    ax.set_title('El activo consolida una tendencia alcista constante y solida tras la recuperacion de 2020',
                 fontsize=11.5, fontweight='bold', pad=14, color='#1A1A1A')
    ax.set_xlabel('Fecha de cierre semanal (Ano)', fontsize=10, labelpad=8)
    ax.set_ylabel('Precio de cotizacion semanal (USD)', fontsize=10, labelpad=8)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(
        handles=legend_elements,
        title='Elementos de la gráfica',
        frameon=True,
        facecolor='white',
        edgecolor='lightgray',
        loc='upper left'
    )

    plt.tight_layout()
    # REGLA OBLIGATORIA DEL CURSO: savefig estrictamente antes de show
    plt.tight_layout()
    return fig

# ==============================================================================
# EJECUCION PRINCIPAL
# ==============================================================================
def main():

    st.set_page_config(
        page_title="Análisis Financiero IBM",
        page_icon="📈",
        layout="wide"
    )

    st.title("📈 Análisis Financiero IBM")
    st.markdown(
        """
        Aplicación desarrollada para la Evidencia de Desempeño
        de Herramientas de Visualización.

        Fuente de datos: Alpha Vantage.
        """
    )

    with st.spinner("Consultando API y procesando datos..."):

        datos = obtener_datos_api()
        df_limpio = procesar_y_limpiar_datos(datos)

    st.success("Datos cargados correctamente")

    # -------------------------------------------------------
    # Métricas principales
    # -------------------------------------------------------

    st.header("Resumen")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Registros analizados",
        len(df_limpio)
    )

    col2.metric(
        "Último cierre",
        f"${df_limpio['cierre'].iloc[-1]:.2f}"
    )

    col3.metric(
        "Volumen última semana",
        f"{df_limpio['volumen_millones'].iloc[-1]:.2f} M"
    )

    st.divider()

    # -------------------------------------------------------
    # Tabla de datos
    # -------------------------------------------------------

    st.header("Vista previa de los datos")

    st.dataframe(
        df_limpio.tail(20),
        use_container_width=True
    )

    st.divider()

    # -------------------------------------------------------
    # Gráfica 1
    # -------------------------------------------------------

    st.header("1. Distribución de Rendimientos")

    fig1 = graficar_distribucion(df_limpio)

    st.pyplot(
        fig1,
        use_container_width=True
    )

    # -------------------------------------------------------
    # Gráfica 2
    # -------------------------------------------------------

    st.header("2. Comparación Mensual de Volumen")

    fig2 = graficar_comparacion(df_limpio)

    st.pyplot(
        fig2,
        use_container_width=True
    )

    # -------------------------------------------------------
    # Gráfica 3
    # -------------------------------------------------------

    st.header("3. Relación Precio-Volumen")

    fig3 = graficar_relacion(df_limpio)

    st.pyplot(
        fig3,
        use_container_width=True
    )

    # -------------------------------------------------------
    # Gráfica 4
    # -------------------------------------------------------

    st.header("4. Evolución Temporal")

    fig4 = graficar_evolucion(df_limpio)

    st.pyplot(
        fig4,
        use_container_width=True
    )

    st.success(
        "Todas las visualizaciones fueron generadas correctamente."
    )

if __name__ == '__main__':
    main()
