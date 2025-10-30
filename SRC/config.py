"""
================================================================================
MÓDULO DE CONFIGURACIÓN - PROYECTO SOSTENIBILIDAD EMPRESARIAL
================================================================================

PROPÓSITO:
----------
Centraliza toda la configuración del proyecto incluyendo rutas de datos,
configuración de Spark y detección automática de entorno (Local vs Colab).

VENTAJAS:
---------
- Cambiar rutas en UN solo lugar
- Detección automática de entorno
- Fácil adaptación a diferentes estructuras de carpetas
- Configuración centralizada de Spark

USO:
----
    from config import Config

    # Acceder a rutas
    spark = SparkSession.builder.config("spark.driver.memory", Config.SPARK_DRIVER_MEMORY)
    df = spark.read.parquet(Config.get_clean_data_path("df_empresas_clean.parquet"))

AUTOR: Ismael Villalba & Lucía Merinero
FECHA: 2025
================================================================================
"""

import os
import sys


class Config:
    """
    Clase de configuración centralizada para el proyecto de sostenibilidad empresarial.

    Detecta automáticamente el entorno (Google Colab vs Local) y configura las rutas
    de datos y parámetros de Spark apropiadamente.
    """

    # ============================================================================
    # DETECCIÓN DE ENTORNO
    # ============================================================================

    # Detecta si estamos en Google Colab
    IS_COLAB = 'COLAB_GPU' in os.environ or 'google.colab' in sys.modules

    # ============================================================================
    # CONFIGURACIÓN DE RUTAS
    # ============================================================================

    # Directorio base del proyecto
    if IS_COLAB:
        # En Colab, esperamos que el drive esté montado
        BASE_PATH = "/content/drive/MyDrive/Big Data Reto 1 Sostenibilidad Empresarial"
    else:
        # En local, calculamos la ruta relativa desde el directorio SRC
        # SRC está un nivel abajo del directorio principal
        SRC_DIR = os.path.dirname(os.path.abspath(__file__))
        BASE_PATH = os.path.dirname(SRC_DIR)  # Sube un nivel desde SRC

    # Directorio de datos
    DATA_PATH = os.path.join(BASE_PATH, "Data")

    # Subdirectorios de datos (si existen en el futuro)
    DATA_PATH_RAW = os.path.join(DATA_PATH, "")  # Archivos CSV originales
    DATA_PATH_CLEAN = DATA_PATH  # Parquet limpios (actualmente en raíz de Data)
    DATA_PATH_FINAL = os.path.join(DATA_PATH, "Output")  # Parquet finales en Data/Output/

    # ============================================================================
    # CONFIGURACIÓN DE SPARK
    # ============================================================================

    # Memoria para el driver de Spark
    SPARK_DRIVER_MEMORY = "4g"

    # Memoria para los ejecutores de Spark
    SPARK_EXECUTOR_MEMORY = "4g"

    # Número de particiones para operaciones de shuffle
    SPARK_SHUFFLE_PARTITIONS = "200"

    # Nivel de log de Spark (ERROR, WARN, INFO, DEBUG)
    SPARK_LOG_LEVEL = "ERROR"

    # ============================================================================
    # NOMBRES DE ARCHIVOS
    # ============================================================================

    # Archivos CSV originales
    CSV_EMPRESAS = "Empresas_Sostenibilidad.csv"
    CSV_PROYECTOS = "Proyectos_Energeticos.csv"
    CSV_REGULACIONES = "Regulaciones_Ambientales.csv"

    # Archivos Parquet limpios
    PARQUET_EMPRESAS_CLEAN = "df_empresas_clean.parquet"
    PARQUET_PROYECTOS_CLEAN = "df_proyectos_clean.parquet"
    PARQUET_REGULACIONES_CLEAN = "df_regulaciones_clean.parquet"

    # Archivos Parquet finales
    PARQUET_BENEFICIOS_PROYECTOS = "beneficios_proyectos.parquet"
    PARQUET_IMPACTO_AMBIENTAL = "impacto_ambiental.parquet"

    # ============================================================================
    # MÉTODOS DE UTILIDAD
    # ============================================================================

    @classmethod
    def get_csv_path(cls, filename: str) -> str:
        """
        Obtiene la ruta completa de un archivo CSV.

        Args:
            filename: Nombre del archivo CSV

        Returns:
            Ruta completa al archivo CSV
        """
        return os.path.join(cls.DATA_PATH_RAW, filename)

    @classmethod
    def get_clean_data_path(cls, filename: str) -> str:
        """
        Obtiene la ruta completa de un archivo parquet limpio.

        Args:
            filename: Nombre del archivo parquet

        Returns:
            Ruta completa al archivo parquet limpio
        """
        return os.path.join(cls.DATA_PATH_CLEAN, filename)

    @classmethod
    def get_final_data_path(cls, filename: str) -> str:
        """
        Obtiene la ruta completa de un archivo parquet final.

        Args:
            filename: Nombre del archivo parquet

        Returns:
            Ruta completa al archivo parquet final
        """
        return os.path.join(cls.DATA_PATH_FINAL, filename)

    @classmethod
    def print_config(cls):
        """
        Imprime la configuración actual para debugging.
        """
        print("=" * 80)
        print("CONFIGURACIÓN DEL PROYECTO")
        print("=" * 80)
        print(f"Entorno: {'Google Colab' if cls.IS_COLAB else 'Local'}")
        print(f"Base Path: {cls.BASE_PATH}")
        print(f"Data Path: {cls.DATA_PATH}")
        print(f"Spark Driver Memory: {cls.SPARK_DRIVER_MEMORY}")
        print(f"Spark Executor Memory: {cls.SPARK_EXECUTOR_MEMORY}")
        print("=" * 80)


# ============================================================================
# EJEMPLO DE USO
# ============================================================================

if __name__ == "__main__":
    # Imprimir configuración actual
    Config.print_config()

    # Ejemplos de uso
    print("\nEjemplos de rutas:")
    print(f"CSV Empresas: {Config.get_csv_path(Config.CSV_EMPRESAS)}")
    print(f"Parquet Empresas Clean: {Config.get_clean_data_path(Config.PARQUET_EMPRESAS_CLEAN)}")
    print(f"Parquet Impacto Ambiental: {Config.get_final_data_path(Config.PARQUET_IMPACTO_AMBIENTAL)}")
