"""
Esquemas explícitos para DataFrames de PySpark
Definiciones de schemas reutilizables para datasets de sostenibilidad
"""

from pyspark.sql.types import StructType, StructField, StringType, IntegerType, FloatType


# ==========================================
# SCHEMAS EXPLÍCITOS
# ==========================================

def get_empresas_schema() -> StructType:
    """
    Schema explícito para el dataset de Empresas Sostenibilidad
    """
    return StructType([
        StructField("empresa_id", StringType(), False),
        StructField("nombre", StringType(), False),
        StructField("sector", StringType(), False),
        StructField("pais", StringType(), False),
        StructField("consumo_energia", FloatType(), False),
        StructField("emisiones_co2", FloatType(), False),
        StructField("certificacion_iso14001", IntegerType(), False)
    ])


def get_proyectos_schema() -> StructType:
    """
    Schema explícito para el dataset de Proyectos Energéticos
    """
    return StructType([
        StructField("proyecto_id", StringType(), False),
        StructField("empresa_id", StringType(), False),
        StructField("tipo_energia", StringType(), False),
        StructField("capacidad_generacion", FloatType(), False),
        StructField("reduccion_emisiones", FloatType(), False),
        StructField("costo_proyecto", FloatType(), False),
        StructField("estado_proyecto", StringType(), False)
    ])


def get_regulaciones_schema() -> StructType:
    """
    Schema explícito para el dataset de Regulaciones Ambientales
    """
    return StructType([
        StructField("regulacion_id", StringType(), False),
        StructField("pais", StringType(), False),
        StructField("limite_emisiones", FloatType(), False),
        StructField("subsidios_renovables", IntegerType(), False),
        StructField("impuesto_carbono", FloatType(), False)
    ])
