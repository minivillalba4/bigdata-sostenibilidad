from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, count, sum, rank, percent_rank, explode, split, collect_list, lower, when
from pyspark.sql.window import Window
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, FloatType, LongType, DoubleType, NumericType

import matplotlib.pyplot as plt
import pandas as pd

# Importar módulos del proyecto
from config import Config
from utils import get_spark_session, load_parquet, save_parquet

# Inicializar Spark usando utilidades
spark = get_spark_session("Parcial_2", Config)
spark

"""# Indice
## Tabla 1 Impacto_Ambiental
### empresa_id
### nombre
### emisiones_netas
### cumple_normativa
### costo_impuesto


## Tabla 2 Beneficios_Proyectos

### empresa_id
### tipo enegia
### total_inversion
### energia_generada_total
### emisiones_evitas_total
### retorno_estimado

## Leer Fichero
"""

# Cargar datos limpios usando utilidades y configuración centralizada
print("\n" + "=" * 80)
print("CARGANDO DATOS LIMPIOS")
print("=" * 80)

df_empresas = load_parquet(spark, Config.get_clean_data_path(Config.PARQUET_EMPRESAS_CLEAN))
df_proyectos = load_parquet(spark, Config.get_clean_data_path(Config.PARQUET_PROYECTOS_CLEAN))
df_regulaciones = load_parquet(spark, Config.get_clean_data_path(Config.PARQUET_REGULACIONES_CLEAN))

"""## Descripción de los campos"""

df_empresas.show(truncate=False)
df_proyectos.show(truncate=False)
df_regulaciones.show(truncate=False)

"""# Descripciones generales de las tablas

"""

df_empresas.describe().show()
df_empresas.printSchema()

df_proyectos.describe().show()
df_proyectos.printSchema()

df_regulaciones.describe().show()
df_regulaciones.printSchema()

"""## Tabla 1: Impacto_Ambiental"""

tasa_impuesto_por_pais = df_regulaciones.groupBy("pais").agg(
    F.max("impuesto_carbono").alias("tasa_impuesto")
)

df_empresas_transformado = df_empresas.withColumn(
    "cumple_normativa", when(col("certificacion_iso14001") == 1, True).otherwise(False)
).withColumnRenamed("emisiones_co2", "emisiones_netas")

df_joined = df_empresas_transformado.join(
    tasa_impuesto_por_pais, on="pais", how="left"
)

df_final = df_joined.withColumn(
    "costo_impuesto",
    when(col("cumple_normativa") == False, col("emisiones_netas") * col("tasa_impuesto"))
    .otherwise(F.lit(0))
)

impacto_ambiental = df_final.select(
    "empresa_id", "nombre", "emisiones_netas", "cumple_normativa", "costo_impuesto"
)

impacto_ambiental.show()

"""## Tabla 2 Beneficios_Proyectos"""

# Hacer un join con proyectos y empresa por ID
df_joined = df_proyectos.join(df_empresas, on='empresa_id', how='inner')

# groupby por empresa_id y tipo_energia para hacer las sumas
beneficios_proyectos = df_joined.groupBy("empresa_id", "tipo_energia").agg(
    F.sum("costo_proyecto").alias("total_inversion"),
    F.sum("capacidad_generacion").alias("energia_generada_total"),
    F.sum("reduccion_emisiones").alias("emisiones_evitas_total")
)

# retorno_estimado
beneficios_proyectos = beneficios_proyectos.withColumn("retorno_estimado",
    F.col("total_inversion") / F.col("emisiones_evitas_total")
)

beneficios_proyectos.show()

"""## Guardar los datos"""

# Guardar resultados finales usando utilidades
print("\n" + "=" * 80)
print("GUARDANDO RESULTADOS FINALES")
print("=" * 80)

# Validación visual de TABLA 1: impacto_ambiental
print("\n" + "=" * 80)
print("VALIDACIÓN: TABLA 'impacto_ambiental'")
print("=" * 80)
print("\nPrimeros 5 registros:")
impacto_ambiental.show(5, truncate=False)
print("\nEstadísticas descriptivas:")
impacto_ambiental.describe().show()
print(f"\nTotal de registros: {impacto_ambiental.count()}")

save_parquet(impacto_ambiental, Config.get_final_data_path(Config.PARQUET_IMPACTO_AMBIENTAL))

# Validación visual de TABLA 2: beneficios_proyectos
print("\n" + "=" * 80)
print("VALIDACIÓN: TABLA 'beneficios_proyectos'")
print("=" * 80)
print("\nPrimeros 5 registros:")
beneficios_proyectos.show(5, truncate=False)
print("\nEstadísticas descriptivas:")
beneficios_proyectos.describe().show()
print(f"\nTotal de registros: {beneficios_proyectos.count()}")

save_parquet(beneficios_proyectos, Config.get_final_data_path(Config.PARQUET_BENEFICIOS_PROYECTOS))

print("\n" + "=" * 80)
print("PROCESO COMPLETADO EXITOSAMENTE")
print("=" * 80)