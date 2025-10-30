"""
Funciones de visualización y gráficos en PySpark
Utilidades para generar histogramas, boxplots, scatter plots, heatmaps y más
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from typing import List, Dict, Tuple
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Importaciones desde otros módulos
from statistical_analysis import analyze_categorical_distribution, correlation_spark_native


# ==========================================
# HEATMAPS Y MATRICES DE CORRELACIÓN
# ==========================================

def plot_correlation_heatmap(correlation_matrix: pd.DataFrame, title: str = "Matriz de Correlación",
                             figsize: Tuple[int, int] = (8, 6)):
    """
    Genera heatmap de matriz de correlación (función reutilizable).
    Separa la lógica de visualización del cálculo.

    Args:
        correlation_matrix: Matriz de correlación (pandas DataFrame)
        title: Título del gráfico
        figsize: Tamaño de la figura
    """
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(correlation_matrix, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')

    # Etiquetas
    ax.set_xticks(np.arange(len(correlation_matrix.columns)))
    ax.set_yticks(np.arange(len(correlation_matrix.columns)))
    ax.set_xticklabels(correlation_matrix.columns, rotation=45, ha='right')
    ax.set_yticklabels(correlation_matrix.columns)

    # Añadir valores en las celdas
    for i in range(len(correlation_matrix.columns)):
        for j in range(len(correlation_matrix.columns)):
            text = ax.text(j, i, f"{correlation_matrix.iloc[i, j]:.2f}",
                          ha="center", va="center", color="black", fontsize=10)

    ax.set_title(title, fontsize=14, pad=20)
    plt.colorbar(im, ax=ax, label='Correlación')
    plt.tight_layout()
    plt.show()


# ==========================================
# VISUALIZACIONES OPTIMIZADAS
# ==========================================

def plot_distributions_spark(df: DataFrame, numeric_columns: List[str],
                             bins: int = 30, sample_fraction: float = 0.01,
                             seed: int = 42, figsize: Tuple[int, int] = (15, 5)):
    """
    Visualiza distribuciones de columnas numéricas usando muestreo eficiente.
    SOLO PARA VISUALIZACIÓN - No para análisis estadístico (usar univariate_statistics_spark).

    Args:
        df: DataFrame de PySpark
        numeric_columns: Lista de columnas a visualizar
        bins: Número de bins para histogramas
        sample_fraction: Fracción de datos a muestrear (default 0.01 = 1% - suficiente para gráficos)
        seed: Semilla para reproducibilidad
        figsize: Tamaño de la figura
    """
    n_cols = len(numeric_columns)
    fig, axes = plt.subplots(1, n_cols, figsize=figsize)

    # Asegurar que axes sea iterable
    if n_cols == 1:
        axes = [axes]

    # Muestrear una sola vez
    df_sample = df.select(numeric_columns).sample(False, sample_fraction, seed=seed).toPandas()

    # Calcular estadísticas exactas con 100% de datos
    for col in numeric_columns:
        stats = df.select(
            F.mean(col).alias('mean'),
            F.expr(f'percentile_approx({col}, 0.5)').alias('median')
        ).collect()[0]

        # Guardar estadísticas en dict para usar después
        if not hasattr(plot_distributions_spark, 'stats_cache'):
            plot_distributions_spark.stats_cache = {}
        plot_distributions_spark.stats_cache[col] = {
            'mean': stats['mean'],
            'median': stats['median']
        }

    for i, col in enumerate(numeric_columns):
        # Histograma
        n, bins_edges, patches = axes[i].hist(df_sample[col], bins=bins, edgecolor='black',
                                               alpha=0.7, color='steelblue')

        # Líneas de referencia: media y mediana
        stats = plot_distributions_spark.stats_cache[col]
        axes[i].axvline(stats['mean'], color='red', linestyle='--', linewidth=2,
                       label=f"Media: {stats['mean']:.2f}")
        axes[i].axvline(stats['median'], color='green', linestyle='--', linewidth=2,
                       label=f"Mediana: {stats['median']:.2f}")

        axes[i].set_title(f"Distribución de {col}", fontsize=12, fontweight='bold')
        axes[i].set_xlabel(col, fontsize=11)
        axes[i].set_ylabel("Frecuencia", fontsize=11)
        axes[i].legend(fontsize=9)
        axes[i].grid(alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.show()


def plot_boxplots_spark(df: DataFrame, numeric_columns: List[str],
                        sample_fraction: float = 0.05, seed: int = 42,
                        figsize: Tuple[int, int] = (15, 5)):
    """
    Genera boxplots para múltiples columnas numéricas usando sampling.
    CRÍTICO: Usa sampling para evitar convertir datasets grandes completos a pandas.

    Args:
        df: DataFrame de PySpark
        numeric_columns: Lista de columnas a visualizar
        sample_fraction: Fracción de datos a muestrear (default 0.05 = 5%)
        seed: Semilla para reproducibilidad
        figsize: Tamaño de la figura
    """
    n_cols = len(numeric_columns)
    fig, axes = plt.subplots(1, n_cols, figsize=figsize)

    if n_cols == 1:
        axes = [axes]

    # CRÍTICO: Aplicar sampling ANTES de convertir a pandas
    df_pandas = df.select(numeric_columns).sample(False, sample_fraction, seed=seed).toPandas()

    # Calcular medias exactas con 100% de datos para líneas de referencia
    means = {}
    for col in numeric_columns:
        mean_val = df.select(F.mean(col)).collect()[0][0]
        means[col] = mean_val

    for i, col in enumerate(numeric_columns):
        bp = df_pandas.boxplot(column=col, ax=axes[i], patch_artist=True,
                                boxprops=dict(facecolor='lightblue', alpha=0.7))

        # Línea de referencia: media
        axes[i].axhline(means[col], color='red', linestyle='--', linewidth=2,
                       label=f"Media: {means[col]:.2f}")

        axes[i].set_title(f"Boxplot de {col}", fontsize=12, fontweight='bold')
        axes[i].set_ylabel(col, fontsize=11)
        axes[i].tick_params(axis='x', rotation=45)
        axes[i].legend(fontsize=9)
        axes[i].grid(alpha=0.3, linestyle='--', axis='y')

    plt.tight_layout()
    plt.show()


# ==========================================
# ANÁLISIS BIVARIANTE
# ==========================================

def plot_scatter_with_regression(df: DataFrame, x_col: str, y_col: str,
                                  sample_fraction: float = 0.05, seed: int = 42,
                                  figsize: Tuple[int, int] = (10, 6)):
    """
    Genera scatter plot con línea de regresión y R² entre dos variables numéricas.

    Args:
        df: DataFrame de PySpark
        x_col: Columna para eje X
        y_col: Columna para eje Y
        sample_fraction: Fracción de datos a muestrear
        seed: Semilla para reproducibilidad
        figsize: Tamaño de la figura
    """
    # Muestrear datos
    df_sample = df.select(x_col, y_col).sample(False, sample_fraction, seed=seed).toPandas()

    # Calcular correlación exacta con 100% de datos
    corr_value = df.select(F.corr(x_col, y_col)).collect()[0][0]
    r_squared = corr_value ** 2

    # Crear scatter plot
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(df_sample[x_col], df_sample[y_col], alpha=0.5, edgecolors='k', s=50)

    # Línea de regresión
    z = np.polyfit(df_sample[x_col], df_sample[y_col], 1)
    p = np.poly1d(z)
    ax.plot(df_sample[x_col], p(df_sample[x_col]), "r--", linewidth=2,
            label=f'Regresión (R² = {r_squared:.4f})')

    ax.set_xlabel(x_col, fontsize=12)
    ax.set_ylabel(y_col, fontsize=12)
    ax.set_title(f'Relación: {x_col} vs {y_col}\nCorrelación: {corr_value:.4f}', fontsize=14)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_categorical_vs_numeric(df: DataFrame, cat_col: str, num_col: str,
                                 sample_fraction: float = 0.1, seed: int = 42,
                                 figsize: Tuple[int, int] = (12, 6), plot_type: str = 'boxplot'):
    """
    Genera visualización de variable categórica vs numérica (boxplot o violin).

    Args:
        df: DataFrame de PySpark
        cat_col: Columna categórica
        num_col: Columna numérica
        sample_fraction: Fracción de datos a muestrear
        seed: Semilla para reproducibilidad
        figsize: Tamaño de la figura
        plot_type: 'boxplot' o 'violin'
    """
    # Muestrear datos
    df_sample = df.select(cat_col, num_col).sample(False, sample_fraction, seed=seed).toPandas()

    # Calcular estadísticas por categoría (100% datos)
    stats = df.groupBy(cat_col).agg(
        F.mean(num_col).alias('mean'),
        F.stddev(num_col).alias('stddev'),
        F.count(num_col).alias('count')
    ).orderBy(F.desc('mean'))

    print(f"\nEstadísticas de {num_col} por {cat_col}:")
    print("-" * 70)
    stats.show(truncate=False)

    # Crear visualización
    fig, ax = plt.subplots(figsize=figsize)

    if plot_type == 'boxplot':
        df_sample.boxplot(column=num_col, by=cat_col, ax=ax, patch_artist=True)
    elif plot_type == 'violin':
        import seaborn as sns
        sns.violinplot(data=df_sample, x=cat_col, y=num_col, ax=ax)

    ax.set_title(f'{num_col} por {cat_col}', fontsize=14)
    ax.set_xlabel(cat_col, fontsize=12)
    ax.set_ylabel(num_col, fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.suptitle('')  # Eliminar título automático de pandas
    plt.tight_layout()
    plt.show()


def plot_categorical_bar_chart(df: DataFrame, cat_col: str,
                                top_n: int = None, figsize: Tuple[int, int] = (10, 6)):
    """
    Genera gráfico de barras para distribución de variable categórica.

    Args:
        df: DataFrame de PySpark
        cat_col: Columna categórica
        top_n: Número de categorías top a mostrar (None = todas)
        figsize: Tamaño de la figura
    """
    # Obtener distribución
    dist = analyze_categorical_distribution(df, cat_col, show_top_n=top_n, order_by="count")

    # Crear gráfico de barras
    fig, ax = plt.subplots(figsize=figsize)

    bars = ax.bar(range(len(dist)), dist['count'], color='steelblue', edgecolor='black', alpha=0.7)
    ax.set_xticks(range(len(dist)))
    ax.set_xticklabels(dist[cat_col], rotation=45, ha='right')
    ax.set_xlabel(cat_col, fontsize=12)
    ax.set_ylabel('Frecuencia', fontsize=12)
    ax.set_title(f'Distribución de {cat_col}', fontsize=14)

    # Añadir porcentajes encima de las barras
    for i, (bar, percentage) in enumerate(zip(bars, dist['porcentaje'])):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{percentage:.1f}%',
                ha='center', va='bottom', fontsize=10)

    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_crosstab_heatmap(df: DataFrame, cat_col1: str, cat_col2: str,
                           normalize: bool = False, figsize: Tuple[int, int] = (10, 8)):
    """
    Genera heatmap de tabulación cruzada entre dos variables categóricas.

    Args:
        df: DataFrame de PySpark
        cat_col1: Primera columna categórica
        cat_col2: Segunda columna categórica
        normalize: Si True, muestra porcentajes en lugar de conteos
        figsize: Tamaño de la figura
    """
    # Crear crosstab
    crosstab = df.groupBy(cat_col1, cat_col2).count().toPandas()
    crosstab_pivot = crosstab.pivot(index=cat_col1, columns=cat_col2, values='count').fillna(0)

    if normalize:
        crosstab_pivot = crosstab_pivot.div(crosstab_pivot.sum(axis=1), axis=0) * 100

    # Crear heatmap
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(crosstab_pivot, cmap='YlOrRd', aspect='auto')

    # Configurar etiquetas
    ax.set_xticks(np.arange(len(crosstab_pivot.columns)))
    ax.set_yticks(np.arange(len(crosstab_pivot.index)))
    ax.set_xticklabels(crosstab_pivot.columns, rotation=45, ha='right')
    ax.set_yticklabels(crosstab_pivot.index)

    # Añadir valores en celdas
    for i in range(len(crosstab_pivot.index)):
        for j in range(len(crosstab_pivot.columns)):
            value = crosstab_pivot.iloc[i, j]
            text_val = f'{value:.1f}%' if normalize else f'{int(value)}'
            ax.text(j, i, text_val, ha="center", va="center",
                   color="white" if value > crosstab_pivot.values.max()/2 else "black",
                   fontsize=10)

    title = f'Tabulación Cruzada: {cat_col1} vs {cat_col2}'
    if normalize:
        title += ' (% por fila)'
    ax.set_title(title, fontsize=14, pad=20)
    ax.set_xlabel(cat_col2, fontsize=12)
    ax.set_ylabel(cat_col1, fontsize=12)

    plt.colorbar(im, ax=ax, label='Porcentaje' if normalize else 'Frecuencia')
    plt.tight_layout()
    plt.show()

    return crosstab_pivot


def analyze_multiple_scatters(df: DataFrame, column_pairs: List[Tuple[str, str]],
                               sample_fraction: float = 0.05, seed: int = 42,
                               figsize: Tuple[int, int] = (15, 5)):
    """
    Genera múltiples scatter plots en una sola figura.

    Args:
        df: DataFrame de PySpark
        column_pairs: Lista de tuplas con pares de columnas [(x1, y1), (x2, y2), ...]
        sample_fraction: Fracción de datos a muestrear
        seed: Semilla para reproducibilidad
        figsize: Tamaño de la figura
    """
    n_plots = len(column_pairs)
    fig, axes = plt.subplots(1, n_plots, figsize=figsize)

    if n_plots == 1:
        axes = [axes]

    # Muestrear una vez
    all_cols = list(set([col for pair in column_pairs for col in pair]))
    df_sample = df.select(all_cols).sample(False, sample_fraction, seed=seed).toPandas()

    # Calcular todas las correlaciones de una vez
    correlations = correlation_spark_native(df, column_pairs)

    for idx, (x_col, y_col) in enumerate(column_pairs):
        ax = axes[idx]

        # Scatter plot
        ax.scatter(df_sample[x_col], df_sample[y_col], alpha=0.5, edgecolors='k', s=30)

        # Línea de regresión
        z = np.polyfit(df_sample[x_col], df_sample[y_col], 1)
        p = np.poly1d(z)
        ax.plot(df_sample[x_col], p(df_sample[x_col]), "r--", linewidth=2)

        # Correlación
        corr = correlations[(x_col, y_col)]
        r_squared = corr ** 2

        ax.set_xlabel(x_col, fontsize=10)
        ax.set_ylabel(y_col, fontsize=10)
        ax.set_title(f'{x_col} vs {y_col}\nr={corr:.3f}, R²={r_squared:.3f}', fontsize=11)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
