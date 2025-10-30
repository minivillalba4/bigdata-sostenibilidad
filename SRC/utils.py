"""
================================================================================
MÓDULO DE UTILIDADES GENÉRICAS - PROYECTO SOSTENIBILIDAD EMPRESARIAL
================================================================================

PROPÓSITO:
----------
Contiene funciones genéricas y reutilizables para cualquier proyecto PySpark.
Estas utilidades pueden ser copiadas a otros proyectos sin modificación.

FUNCIONES INCLUIDAS:
--------------------
- get_spark_session(): Inicialización de sesión Spark con configuración
- load_parquet(): Cargar archivos Parquet con manejo de errores
- save_parquet(): Guardar DataFrames en formato Parquet
- load_csv_with_schema(): Cargar archivos CSV con esquema definido
- ensure_directory_exists(): Crear directorios de forma segura

VENTAJAS:
---------
- Reutilizable en cualquier proyecto PySpark
- Manejo centralizado de errores
- Configuración consistente de Spark
- Código DRY (Don't Repeat Yourself)

USO:
----
    from utils import get_spark_session, load_parquet, save_parquet
    from config import Config

    spark = get_spark_session("MiApp", Config)
    df = load_parquet(spark, Config.get_clean_data_path("datos.parquet"))
    save_parquet(df_resultado, Config.get_final_data_path("resultado.parquet"))

AUTOR: Ismael Villalba & Lucía Merinero
FECHA: 2025
================================================================================
"""

import os
from typing import Optional
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.types import StructType


def get_spark_session(app_name: str, config: Optional[object] = None) -> SparkSession:
    """
    Inicializa y retorna una sesión de Spark con configuración optimizada.

    Esta función centraliza la creación de sesiones Spark, aplicando configuraciones
    estándar y permitiendo personalizaciones a través del objeto config.

    Args:
        app_name: Nombre de la aplicación Spark
        config: Objeto de configuración (opcional). Si se proporciona, debe tener
                atributos SPARK_DRIVER_MEMORY, SPARK_EXECUTOR_MEMORY, etc.

    Returns:
        SparkSession configurada y lista para usar

    Example:
        >>> from config import Config
        >>> spark = get_spark_session("MiAnalisis", Config)
        >>> print(spark.version)
    """
    print(f"[INFO] Inicializando Spark session: {app_name}")

    builder = SparkSession.builder.appName(app_name).master("local[*]")

    # Aplicar configuraciones si se proporciona un objeto config
    if config is not None:
        if hasattr(config, 'SPARK_DRIVER_MEMORY'):
            builder = builder.config("spark.driver.memory", config.SPARK_DRIVER_MEMORY)
            print(f"[INFO] Driver memory: {config.SPARK_DRIVER_MEMORY}")

        if hasattr(config, 'SPARK_EXECUTOR_MEMORY'):
            builder = builder.config("spark.executor.memory", config.SPARK_EXECUTOR_MEMORY)
            print(f"[INFO] Executor memory: {config.SPARK_EXECUTOR_MEMORY}")

        if hasattr(config, 'SPARK_SHUFFLE_PARTITIONS'):
            builder = builder.config("spark.sql.shuffle.partitions", config.SPARK_SHUFFLE_PARTITIONS)

    # Crear o recuperar sesión existente
    spark = builder.getOrCreate()

    # Configurar nivel de log si se especifica en config
    if config is not None and hasattr(config, 'SPARK_LOG_LEVEL'):
        spark.sparkContext.setLogLevel(config.SPARK_LOG_LEVEL)
        print(f"[INFO] Log level: {config.SPARK_LOG_LEVEL}")

    print(f"[SUCCESS] Spark {spark.version} inicializado correctamente")
    return spark


def load_parquet(spark: SparkSession, path: str, verbose: bool = True) -> DataFrame:
    """
    Carga un archivo Parquet con manejo de errores y validación.

    Args:
        spark: Sesión de Spark activa
        path: Ruta al archivo o directorio Parquet
        verbose: Si True, imprime información de carga (default: True)

    Returns:
        DataFrame de PySpark con los datos cargados

    Raises:
        FileNotFoundError: Si el archivo no existe
        Exception: Si hay errores al leer el archivo

    Example:
        >>> df = load_parquet(spark, "../Data/datos_clean.parquet")
        >>> df.show(5)
    """
    if verbose:
        print(f"[INFO] Cargando Parquet desde: {path}")

    # Verificar que el archivo o directorio existe
    if not os.path.exists(path):
        error_msg = f"[ERROR] Archivo no encontrado: {path}"
        print(error_msg)
        raise FileNotFoundError(error_msg)

    try:
        df = spark.read.parquet(path)

        if verbose:
            count = df.count()
            columns = len(df.columns)
            print(f"[SUCCESS] Parquet cargado: {count:,} filas, {columns} columnas")

        return df

    except Exception as e:
        error_msg = f"[ERROR] Error al cargar Parquet desde {path}: {str(e)}"
        print(error_msg)
        raise Exception(error_msg)


def save_parquet(df: DataFrame, path: str, mode: str = "overwrite", verbose: bool = True) -> None:
    """
    Guarda un DataFrame en formato Parquet con manejo de errores.

    Args:
        df: DataFrame de PySpark a guardar
        path: Ruta donde guardar el archivo Parquet
        mode: Modo de escritura ('overwrite', 'append', 'ignore', 'error')
              Default: 'overwrite'
        verbose: Si True, imprime información de guardado (default: True)

    Raises:
        Exception: Si hay errores al escribir el archivo

    Example:
        >>> save_parquet(df_resultado, "../Data/resultado.parquet")
        >>> save_parquet(df_incremental, "../Data/datos.parquet", mode="append")
    """
    if verbose:
        count = df.count()
        columns = len(df.columns)
        print(f"[INFO] Guardando Parquet en: {path}")
        print(f"[INFO] Datos: {count:,} filas, {columns} columnas")

    try:
        # Asegurar que el directorio padre existe
        parent_dir = os.path.dirname(path)
        if parent_dir and not os.path.exists(parent_dir):
            os.makedirs(parent_dir, exist_ok=True)
            if verbose:
                print(f"[INFO] Directorio creado: {parent_dir}")

        # Guardar DataFrame
        df.write.mode(mode).parquet(path)

        if verbose:
            print(f"[SUCCESS] Parquet guardado exitosamente en: {path}")

    except Exception as e:
        error_msg = f"[ERROR] Error al guardar Parquet en {path}: {str(e)}"
        print(error_msg)
        raise Exception(error_msg)


def load_csv_with_schema(spark: SparkSession, path: str, schema: StructType,
                          header: bool = True, delimiter: str = ",",
                          verbose: bool = True) -> DataFrame:
    """
    Carga un archivo CSV con un esquema predefinido.

    Args:
        spark: Sesión de Spark activa
        path: Ruta al archivo CSV
        schema: Esquema (StructType) a aplicar al CSV
        header: Si el CSV tiene encabezados (default: True)
        delimiter: Delimitador del CSV (default: ",")
        verbose: Si True, imprime información de carga (default: True)

    Returns:
        DataFrame de PySpark con los datos cargados

    Raises:
        FileNotFoundError: Si el archivo no existe
        Exception: Si hay errores al leer el archivo

    Example:
        >>> from data_schemas import DataSchemas
        >>> df = load_csv_with_schema(
        ...     spark,
        ...     "../Data/empresas.csv",
        ...     DataSchemas.SCHEMA_EMPRESAS
        ... )
    """
    if verbose:
        print(f"[INFO] Cargando CSV desde: {path}")

    # Verificar que el archivo existe
    if not os.path.exists(path):
        error_msg = f"[ERROR] Archivo no encontrado: {path}"
        print(error_msg)
        raise FileNotFoundError(error_msg)

    try:
        df = spark.read.csv(
            path,
            schema=schema,
            header=header,
            sep=delimiter
        )

        if verbose:
            count = df.count()
            columns = len(df.columns)
            print(f"[SUCCESS] CSV cargado: {count:,} filas, {columns} columnas")

        return df

    except Exception as e:
        error_msg = f"[ERROR] Error al cargar CSV desde {path}: {str(e)}"
        print(error_msg)
        raise Exception(error_msg)


def ensure_directory_exists(path: str, verbose: bool = True) -> None:
    """
    Crea un directorio si no existe, incluyendo directorios padres.

    Args:
        path: Ruta del directorio a crear
        verbose: Si True, imprime información (default: True)

    Example:
        >>> ensure_directory_exists("../Data/output/final")
    """
    if not os.path.exists(path):
        try:
            os.makedirs(path, exist_ok=True)
            if verbose:
                print(f"[INFO] Directorio creado: {path}")
        except Exception as e:
            error_msg = f"[ERROR] No se pudo crear directorio {path}: {str(e)}"
            print(error_msg)
            raise Exception(error_msg)
    else:
        if verbose:
            print(f"[INFO] Directorio ya existe: {path}")


# ============================================================================
# FUNCIONES AUXILIARES ADICIONALES
# ============================================================================

def cache_dataframe(df: DataFrame, name: str = "DataFrame", verbose: bool = True) -> DataFrame:
    """
    Cachea un DataFrame en memoria con mensaje informativo.

    Args:
        df: DataFrame a cachear
        name: Nombre descriptivo del DataFrame (para logging)
        verbose: Si True, imprime información

    Returns:
        DataFrame cacheado

    Example:
        >>> df_cached = cache_dataframe(df, "Empresas")
    """
    df_cached = df.cache()
    if verbose:
        print(f"[INFO] {name} cacheado en memoria")
    return df_cached


def unpersist_dataframe(df: DataFrame, name: str = "DataFrame", verbose: bool = True) -> None:
    """
    Libera un DataFrame de la memoria caché.

    Args:
        df: DataFrame a liberar
        name: Nombre descriptivo del DataFrame (para logging)
        verbose: Si True, imprime información

    Example:
        >>> unpersist_dataframe(df, "Empresas")
    """
    df.unpersist()
    if verbose:
        print(f"[INFO] {name} liberado de memoria")


# ============================================================================
# EJEMPLO DE USO
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("MÓDULO DE UTILIDADES - Ejemplo de uso")
    print("=" * 80)

    # Ejemplo: Crear sesión Spark
    from config import Config
    spark = get_spark_session("TestUtils", Config)

    # Ejemplo: Mostrar configuración
    Config.print_config()

    print("\n[INFO] Utilidades listas para usar")
    print("=" * 80)
