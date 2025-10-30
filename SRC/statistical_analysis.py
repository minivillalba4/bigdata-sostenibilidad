"""
Análisis estadístico y correlaciones en PySpark
Funciones para estadísticas univariantes, correlaciones, análisis categórico y joins
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.functions import skewness, kurtosis
from typing import List, Dict, Tuple
import pandas as pd
from itertools import combinations

# Importaciones desde otros módulos
from data_quality import check_nulls_efficient


# ==========================================
# ANÁLISIS ESTADÍSTICO (100% SPARK NATIVO)
# ==========================================

def univariate_statistics_spark(df: DataFrame, numeric_columns: List[str]) -> DataFrame:
    """
    Calcula estadísticas univariantes completas usando 100% Spark nativo.
    NO convierte a pandas - mantiene procesamiento distribuido.

    Args:
        df: DataFrame de PySpark
        numeric_columns: Lista de columnas numéricas a analizar

    Returns:
        DataFrame de Spark con estadísticas descriptivas extendidas
    """
    return df.select(numeric_columns).summary(
        "count", "mean", "stddev", "min", "25%", "50%", "75%", "max"
    )


def correlation_spark_native(df: DataFrame, column_pairs: List[Tuple[str, str]]) -> Dict[Tuple[str, str], float]:
    """
    Calcula correlaciones exactas entre pares específicos de columnas usando Spark nativo.
    Usa 100% de los datos (sin sampling) para máxima precisión.

    Args:
        df: DataFrame de PySpark
        column_pairs: Lista de tuplas con pares de columnas (col1, col2)

    Returns:
        Diccionario con correlaciones {(col1, col2): valor_correlacion}

    Example:
        >>> corr = correlation_spark_native(df, [('consumo_energia', 'emisiones_co2')])
        >>> print(corr[('consumo_energia', 'emisiones_co2')])
    """
    correlations = {}

    for col1, col2 in column_pairs:
        # F.corr() usa 100% de los datos - sin sampling
        corr_value = df.select(F.corr(col1, col2)).collect()[0][0]
        correlations[(col1, col2)] = corr_value

    return correlations


def correlation_matrix_spark(df: DataFrame, numeric_columns: List[str],
                             sample_fraction: float = 0.05, seed: int = 42) -> pd.DataFrame:
    """
    Calcula matriz de correlación completa usando sample pequeño.
    Para visualización, no análisis de precisión (usar correlation_spark_native para eso).

    Args:
        df: DataFrame de PySpark
        numeric_columns: Lista de columnas numéricas
        sample_fraction: Fracción de datos a muestrear (default 0.05 = 5%)
        seed: Semilla para reproducibilidad

    Returns:
        DataFrame de Pandas con matriz de correlación
    """
    # Sample pequeño - solo para visualización de matriz completa
    df_sample = df.select(numeric_columns).sample(False, sample_fraction, seed=seed).toPandas()
    return df_sample.corr()


def analyze_all_correlations(df: DataFrame, numeric_columns: List[str],
                              sample_fraction: float = 0.05, seed: int = 42,
                              show_heatmap: bool = True) -> Dict[str, any]:
    """
    Análisis completo de correlaciones: correlaciones clave exactas + matriz visual.
    Combina correlation_spark_native() y correlation_matrix_spark() en una sola función.

    Args:
        df: DataFrame de PySpark
        numeric_columns: Lista de columnas numéricas a analizar
        sample_fraction: Fracción de datos para matriz visual (default 0.05 = 5%)
        seed: Semilla para reproducibilidad
        show_heatmap: Si True, genera heatmap automáticamente

    Returns:
        Diccionario con:
            - 'key_correlations': Correlaciones exactas de pares clave (100% datos)
            - 'correlation_matrix': Matriz completa (con sampling)
            - 'column_pairs': Pares de columnas analizados

    Example:
        >>> result = analyze_all_correlations(df_empresas, ['consumo_energia', 'emisiones_co2', 'certificacion_iso14001'])
        >>> print(result['key_correlations'])
    """
    # 1. Generar todos los pares posibles
    column_pairs = list(combinations(numeric_columns, 2))

    # 2. Calcular correlaciones exactas (100% datos) con Spark nativo
    print(f"\nCORRELACIONES CLAVE:")
    print("-" * 70)

    key_correlations = correlation_spark_native(df, column_pairs)

    for (col1, col2), corr_value in key_correlations.items():
        print(f"   • {col1} vs {col2}: {corr_value:.4f}")
        if abs(corr_value) < 0.3:
            strength = "DÉBIL"
        elif abs(corr_value) < 0.7:
            strength = "MODERADA"
        else:
            strength = "FUERTE"
        print(f"     Correlación {strength}")

    # 3. Matriz completa (con sampling para visualización)
    print(f"\n\nMATRIZ DE CORRELACIÓN (sample {sample_fraction*100}% - solo para heatmap):")
    print("-" * 70)

    correlation_matrix = correlation_matrix_spark(df, numeric_columns, sample_fraction, seed)

    print("\nMatriz de Correlación:")
    print(correlation_matrix.round(3))

    # 4. Visualización automática (opcional)
    if show_heatmap:
        # Importar aquí para evitar dependencia circular
        from visualization import plot_correlation_heatmap
        plot_correlation_heatmap(correlation_matrix, title="Matriz de Correlación")

    return {
        'key_correlations': key_correlations,
        'correlation_matrix': correlation_matrix,
        'column_pairs': column_pairs
    }


# ==========================================
# ANÁLISIS CATEGÓRICO
# ==========================================

def analyze_categorical_distribution(df: DataFrame, categorical_column: str,
                                     show_top_n: int = 10, order_by: str = "count") -> pd.DataFrame:
    """
    Analiza la distribución de una variable categórica con conteos y porcentajes.
    Reemplaza el código repetitivo de groupBy + withColumn("porcentaje").

    Args:
        df: DataFrame de PySpark
        categorical_column: Nombre de la columna categórica a analizar
        show_top_n: Número de categorías top a mostrar (None = todas)
        order_by: Ordenar por "count" o "percentage" (descendente)

    Returns:
        DataFrame de Pandas con distribución (count y porcentaje)

    Example:
        >>> dist_sectores = analyze_categorical_distribution(df_empresas, 'sector')
        >>> print(dist_sectores)
    """
    # Calcular total de filas
    total_rows = df.count()

    # Agrupar y contar
    dist_df = df.groupBy(categorical_column) \
        .count() \
        .withColumn("porcentaje", (F.col("count") / total_rows) * 100)

    # Ordenar según parámetro
    if order_by == "count":
        dist_df = dist_df.orderBy(F.col("count").desc())
    elif order_by == "percentage":
        dist_df = dist_df.orderBy(F.col("porcentaje").desc())

    # Limitar resultados si se especifica
    if show_top_n:
        dist_df = dist_df.limit(show_top_n)

    # Convertir a pandas y formatear
    result = dist_df.toPandas()
    result['porcentaje'] = result['porcentaje'].round(2)

    return result


def basic_data_profile(df: DataFrame, name: str = "Dataset") -> None:
    """
    Genera un perfil básico de calidad de datos.

    Args:
        df: DataFrame de PySpark
        name: Nombre del dataset para el reporte
    """
    print(f"\n{'='*60}")
    print(f"PERFIL DE DATOS: {name}")
    print(f"{'='*60}\n")

    # Conteo de filas
    total_rows = df.count()
    print(f"Total de filas: {total_rows:,}")
    print(f"Total de columnas: {len(df.columns)}")
    print(f"Particiones: {df.rdd.getNumPartitions()}")

    # Schema
    print(f"\nSchema:")
    df.printSchema()

    # Estadísticas descriptivas
    print(f"\nEstadísticas descriptivas:")
    df.describe().show()

    # Verificación de nulos
    print(f"\nVerificación de valores nulos:")
    null_report = check_nulls_efficient(df)
    if null_report.empty or null_report['null_count'].sum() == 0:
        print("OK - No se encontraron valores nulos")
    else:
        print(null_report)


# ==========================================
# ESTADÍSTICAS AVANZADAS (SKEWNESS Y KURTOSIS)
# ==========================================

def calculate_skewness_kurtosis(df: DataFrame, numeric_columns: List[str]) -> pd.DataFrame:
    """
    Calcula skewness (asimetría) y kurtosis para columnas numéricas.

    Args:
        df: DataFrame de PySpark
        numeric_columns: Lista de columnas numéricas

    Returns:
        DataFrame de Pandas con skewness y kurtosis por columna
    """
    results = []
    for col in numeric_columns:
        skew_kurt = df.select(
            F.lit(col).alias('column'),
            skewness(col).alias('skewness'),
            kurtosis(col).alias('kurtosis')
        ).collect()[0]

        results.append({
            'column': skew_kurt['column'],
            'skewness': round(skew_kurt['skewness'], 4) if skew_kurt['skewness'] is not None else None,
            'kurtosis': round(skew_kurt['kurtosis'], 4) if skew_kurt['kurtosis'] is not None else None
        })

    return pd.DataFrame(results)


# ==========================================
# ANÁLISIS CROSS-DATASET (JOINS)
# ==========================================

def join_analysis_companies_projects(df_empresas: DataFrame, df_proyectos: DataFrame) -> Dict[str, any]:
    """
    Análisis de relaciones entre empresas y proyectos mediante JOIN.

    Args:
        df_empresas: DataFrame de empresas
        df_proyectos: DataFrame de proyectos

    Returns:
        Diccionario con múltiples análisis
    """
    # JOIN empresas con proyectos
    df_joined = df_empresas.join(df_proyectos, "empresa_id", "left")

    # 1. Empresas con más proyectos
    projects_per_company = df_joined.groupBy("empresa_id", "nombre", "sector") \
        .agg(F.count("proyecto_id").alias("num_proyectos")) \
        .orderBy(F.desc("num_proyectos"))

    # 2. Costo promedio por sector
    cost_by_sector = df_joined.groupBy("sector") \
        .agg(
            F.mean("costo_proyecto").alias("costo_promedio"),
            F.count("proyecto_id").alias("num_proyectos")
        ) \
        .orderBy(F.desc("costo_promedio"))

    # 3. Tipo de energía más común por sector
    energy_by_sector = df_joined.groupBy("sector", "tipo_energia") \
        .agg(F.count("proyecto_id").alias("count")) \
        .orderBy("sector", F.desc("count"))

    return {
        'projects_per_company': projects_per_company,
        'cost_by_sector': cost_by_sector,
        'energy_by_sector': energy_by_sector,
        'joined_df': df_joined
    }


def join_analysis_countries_regulations(df_empresas: DataFrame, df_regulaciones: DataFrame) -> Dict[str, any]:
    """
    Análisis de impacto regulatorio por país mediante JOIN.

    Args:
        df_empresas: DataFrame de empresas
        df_regulaciones: DataFrame de regulaciones

    Returns:
        Diccionario con análisis de impacto regulatorio
    """
    # JOIN empresas con regulaciones por país
    df_joined = df_empresas.join(df_regulaciones, "pais", "left")

    # 1. Emisiones promedio por nivel de regulación
    emissions_by_regulation = df_joined.groupBy("pais") \
        .agg(
            F.mean("emisiones_co2").alias("emisiones_promedio"),
            F.mean("limite_emisiones").alias("limite_emisiones"),
            F.mean("impuesto_carbono").alias("impuesto_carbono_promedio"),
            F.count("empresa_id").alias("num_empresas")
        ) \
        .orderBy(F.desc("emisiones_promedio"))

    # 2. Impacto de certificación ISO por país
    iso_impact = df_joined.groupBy("pais", "certificacion_iso14001") \
        .agg(F.mean("emisiones_co2").alias("emisiones_promedio")) \
        .orderBy("pais", "certificacion_iso14001")

    return {
        'emissions_by_regulation': emissions_by_regulation,
        'iso_impact': iso_impact,
        'joined_df': df_joined
    }
