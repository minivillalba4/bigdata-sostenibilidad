"""
Utilidades para validación y limpieza de calidad de datos en PySpark
Funciones para detección de nulos, outliers, winsorización y validación de datos
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from typing import List, Dict, Tuple
import pandas as pd


# ==========================================
# VERIFICACIÓN DE NULOS
# ==========================================

def check_nulls_efficient(df: DataFrame) -> pd.DataFrame:
    """
    Verifica valores nulos de manera eficiente usando agregaciones.

    Args:
        df: DataFrame de PySpark

    Returns:
        DataFrame de Pandas con conteo de nulos por columna
    """
    null_counts = df.select([
        F.count(F.when(F.col(c).isNull(), c)).alias(c)
        for c in df.columns
    ])

    # Convertir a formato más legible
    result = null_counts.toPandas().T
    result.columns = ['null_count']
    result['percentage'] = (result['null_count'] / df.count() * 100).round(2)

    return result[result['null_count'] > 0] if result['null_count'].sum() > 0 else result


# ==========================================
# DETECCIÓN DE OUTLIERS
# ==========================================

def detect_outliers_iqr(df: DataFrame, numeric_columns: List[str],
                        multiplier: float = 1.5) -> Dict[str, Tuple[float, float]]:
    """
    Detecta outliers usando el método IQR (Intercuartile Range).

    Args:
        df: DataFrame de PySpark
        numeric_columns: Lista de columnas numéricas a analizar
        multiplier: Multiplicador para IQR (default 1.5 para outliers, 3.0 para outliers extremos)

    Returns:
        Diccionario con límites inferior y superior para cada columna
    """
    outlier_bounds = {}

    for col in numeric_columns:
        # Calcular Q1 y Q3 en una sola operación
        quantiles = df.approxQuantile(col, [0.25, 0.75], 0.01)
        q1, q3 = quantiles[0], quantiles[1]
        iqr = q3 - q1

        lower_bound = q1 - multiplier * iqr
        upper_bound = q3 + multiplier * iqr

        outlier_bounds[col] = (lower_bound, upper_bound)

    return outlier_bounds


def count_outliers_iqr(df: DataFrame, numeric_columns: List[str],
                       multiplier: float = 1.5) -> pd.DataFrame:
    """
    Cuenta el número de outliers por columna usando método IQR.

    Args:
        df: DataFrame de PySpark
        numeric_columns: Lista de columnas numéricas a analizar
        multiplier: Multiplicador para IQR

    Returns:
        DataFrame de Pandas con conteo de outliers por columna
    """
    outlier_bounds = detect_outliers_iqr(df, numeric_columns, multiplier)

    outlier_counts = []
    total_rows = df.count()

    for col, (lower, upper) in outlier_bounds.items():
        count = df.filter(
            (F.col(col) < lower) | (F.col(col) > upper)
        ).count()

        outlier_counts.append({
            'column': col,
            'lower_bound': round(lower, 2),
            'upper_bound': round(upper, 2),
            'outliers_count': count,
            'outliers_percentage': round(count / total_rows * 100, 2)
        })

    return pd.DataFrame(outlier_counts)


def detect_outliers_percentile(df: DataFrame, numeric_columns: List[str] = None,
                               lower_percentile: float = 0.20, upper_percentile: float = 0.80) -> DataFrame:
    """
    Detecta outliers usando percentiles personalizados (más flexible que IQR).
    Retorna un DataFrame unificado con todos los outliers encontrados.

    Args:
        df: DataFrame de PySpark
        numeric_columns: Lista de columnas numéricas (si None, detecta automáticamente)
        lower_percentile: Percentil inferior (default 0.20 = 20%)
        upper_percentile: Percentil superior (default 0.80 = 80%)

    Returns:
        DataFrame con todos los outliers (filas que exceden percentiles en cualquier columna)

    Example:
        >>> outliers_df = detect_outliers_percentile(df_empresas, lower_percentile=0.01, upper_percentile=0.99)
        >>> print(f"Total outliers: {outliers_df.count()}")
    """
    if numeric_columns is None:
        numeric_columns = get_numeric_columns(df)

    outliers = []

    for column in numeric_columns:
        # Calcular percentiles
        percentiles = df.approxQuantile(column, [lower_percentile, upper_percentile], 0.01)
        p_lower, p_upper = percentiles[0], percentiles[1]

        # Filtrar outliers fuera de los percentiles
        column_outliers = df.filter(
            (F.col(column) < p_lower) | (F.col(column) > p_upper)
        )

        # Añadir a la lista si hay outliers
        if column_outliers.count() > 0:
            outliers.append(column_outliers)

    # Unificar todos los outliers encontrados
    if outliers:
        all_outliers = outliers[0]
        for outlier_df in outliers[1:]:
            all_outliers = all_outliers.union(outlier_df).distinct()
        return all_outliers
    else:
        # Retornar DataFrame vacío con el mismo esquema
        return df.limit(0)


# ==========================================
# WINSORIZACIÓN
# ==========================================

def winsorize_columns(df: DataFrame, numeric_columns: List[str],
                      lower_percentile: float = 0.01,
                      upper_percentile: float = 0.99) -> DataFrame:
    """
    Aplica winsorización a columnas numéricas (limita valores extremos en percentiles).

    Args:
        df: DataFrame de PySpark
        numeric_columns: Lista de columnas a winsorizar
        lower_percentile: Percentil inferior (default 0.01 = 1%)
        upper_percentile: Percentil superior (default 0.99 = 99%)

    Returns:
        DataFrame con columnas winsorizadas
    """
    df_winsorized = df

    for col in numeric_columns:
        # Calcular límites en una sola operación
        bounds = df.approxQuantile(col, [lower_percentile, upper_percentile], 0.01)
        lower_bound, upper_bound = bounds[0], bounds[1]

        # Aplicar winsorización
        df_winsorized = df_winsorized.withColumn(
            col,
            F.when(F.col(col) < lower_bound, lower_bound)
            .when(F.col(col) > upper_bound, upper_bound)
            .otherwise(F.col(col))
        )

    return df_winsorized


# Alias para compatibilidad con código existente
winsorize_dataframe = winsorize_columns


# ==========================================
# CÁLCULO EFICIENTE DE PERCENTILES
# ==========================================

def calculate_all_percentiles(df: DataFrame, numeric_columns: List[str],
                              percentiles: List[float] = [0.01, 0.25, 0.5, 0.75, 0.99]) -> Dict[str, List[float]]:
    """
    Calcula múltiples percentiles para todas las columnas numéricas en una sola operación.

    Args:
        df: DataFrame de PySpark
        numeric_columns: Lista de columnas numéricas
        percentiles: Lista de percentiles a calcular (default [0.01, 0.25, 0.5, 0.75, 0.99])

    Returns:
        Diccionario con percentiles para cada columna
    """
    percentile_results = {}

    for col in numeric_columns:
        percentile_results[col] = df.approxQuantile(col, percentiles, 0.01)

    return percentile_results


def display_percentiles(percentile_dict: Dict[str, List[float]],
                        percentile_labels: List[str] = ["1%", "25%", "50%", "75%", "99%"]) -> pd.DataFrame:
    """
    Muestra percentiles en formato tabular legible.

    Args:
        percentile_dict: Diccionario con percentiles por columna
        percentile_labels: Etiquetas para los percentiles

    Returns:
        DataFrame de Pandas con percentiles formateados
    """
    df_percentiles = pd.DataFrame(percentile_dict, index=percentile_labels).T
    return df_percentiles.round(2)


# ==========================================
# VALIDACIÓN DE CALIDAD DE DATOS
# ==========================================

def check_primary_key_uniqueness(df: DataFrame, key_column: str) -> Dict[str, any]:
    """
    Verifica la unicidad de una columna de clave primaria.

    Args:
        df: DataFrame de PySpark
        key_column: Nombre de la columna de clave primaria

    Returns:
        Diccionario con resultados de la verificación
    """
    total_rows = df.count()
    unique_keys = df.select(key_column).distinct().count()
    duplicates = df.groupBy(key_column).count().filter("count > 1")
    duplicate_count = duplicates.count()

    result = {
        'column': key_column,
        'total_rows': total_rows,
        'unique_values': unique_keys,
        'is_unique': total_rows == unique_keys,
        'duplicate_keys': duplicate_count
    }

    if duplicate_count > 0:
        result['duplicate_examples'] = duplicates.limit(5).toPandas()

    return result


def get_numeric_columns(df: DataFrame) -> List[str]:
    """
    Obtiene lista de columnas numéricas de un DataFrame.

    Args:
        df: DataFrame de PySpark

    Returns:
        Lista de nombres de columnas numéricas
    """
    return [col for col, dtype in df.dtypes if dtype in ("int", "double", "float", "bigint", "smallint")]
