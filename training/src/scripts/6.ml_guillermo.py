# python scripts/6.ml_guillermo.py --rnaseq ../data/EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.parquet --metadata ../data/Survival_SupplementalTable_S1_20171025_xena_sp.parquet  --source  ../data/TCGA_phenotype_denseDataOnlyDownload.tsv.parquet --cancer_type KIRC --evaluation_metric1 tumor_status  --evaluation_metric2  gender


import os
import sys
import textwrap
import argparse

import numpy as np
import pandas as pd
import polars as pl

import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("Agg")  # Usa Qt para compatibilidad con Wayland
import seaborn as sns
from scipy.stats import gaussian_kde
from scipy.signal import argrelextrema

from sklearn.linear_model import LassoCV
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder, OrdinalEncoder

from diptest import diptest 
from processor import FileProcessor
from EDA import  ExploratioryDataAnalsys

VERBOSE = True 

def run(info_df, counts_df, source_df, cancer_type, eval_metric1, eval_metric2):
    """ """

    # print(info_df)  columns: metadata row: data
    # print(info_df.shape) # (12591, 34)

    # print(counts_df) unit: log2(norm_count+1) columns: samples row: genes
    # print(counts_df.shape) # (20531, 11070)

    # print(source_df)
    # print(source_df.shape) # (12804, 4)

    #-------------------------------------------------
    #  DATASET PREPROCESSING
    #-------------------------------------------------

    processor = FileProcessor()

    metrics = [eval_metric1, eval_metric2]


    # Preprocessing: Remove duplicates
    #-------------------------------------------------


    # df_samples = counts_df.iloc[:, 1:]

    # # Aplicamos la función inversa a cada valor
    # df_samples_original = (2 ** df_samples) - 1

    # # Paso 2: Filtrar genes con TPM > 0.1 en al menos el 20% de las muestras
    # # Calculamos el número de muestras
    # num_samples = df_samples_original.shape[1]

    # # Definimos el umbral del 20% de las muestras
    # threshold = 0.2 * num_samples

    # # Creamos una máscara booleana para las filas que cumplen la condición
    # mask = (df_samples_original > 0.1).sum(axis=1) >= threshold

    # # Aplicamos la máscara al DataFrame original para obtener el DataFrame filtrado
    # filtered_df = counts_df[mask]

    # print(filtered_df)

    print(f"-----------------------------------")


    # Contar duplicados antes de eliminarlos
    num_dups_info = info_df.duplicated(subset=['sample']).sum()
    num_dups_source = source_df.duplicated(subset=['sample']).sum()
    num_dups_counts = counts_df.duplicated(subset=['sample']).sum() 
    

    dups_cancer_info_df = info_df.drop_duplicates(subset=['sample'])
    dups_cancer_counts_df = counts_df.drop_duplicates(subset=['sample'])
    dups_cancer_source_df = source_df.drop_duplicates(subset=['sample'])

    print(f"[ PREPROCESSING: Remove duplicates ] Removing duplicated sample entires")
    print(f"  - Duplicados eliminados en info_df: {num_dups_info}")
    print(f"  - Duplicados eliminados en source_df: {num_dups_source}")
    print(f"  - Duplicados eliminados en counts_df (genes): {num_dups_counts}")

    print(f"-----------------------------------\n")


    # Preprocessing: Impute medians
    #-------------------------------------------------

    print(f"-----------------------------------")

    # Setting genes as index
    dups_cancer_counts_df = dups_cancer_counts_df.copy()
    dups_cancer_counts_df['genes'] = dups_cancer_counts_df["sample"].tolist()
    dups_cancer_counts_df.set_index('genes', inplace=True)
    expression_data = dups_cancer_counts_df.iloc[:, 1:]


    # print(expression_data)

    # print(expression_data.dropna())

    # Count genes with NaNs 
    percent_nans_per_gene = expression_data.isna().mean(axis=1) * 100
    num_genes_with_nans1 = (percent_nans_per_gene > 0).sum()

    print(f"[ PREPROCESSING: Impute medians ] Total genes with at least a NaN: {num_genes_with_nans1}/{len(percent_nans_per_gene)}")

    # Remove genes with > 10% NaNs and impute median
    threshold = 10
    genes_to_keep = percent_nans_per_gene < threshold
    print(len(genes_to_keep))
    expression_data = expression_data[genes_to_keep].apply(lambda x: x.fillna(x.median()), axis=1)

    # Check if Imputation was done
    percent_nans_per_gene = expression_data.isna().mean(axis=1) * 100
    num_genes_with_nans2 = (percent_nans_per_gene > 0).sum()
    if num_genes_with_nans2 == 0:
        print(f"[ PREPROCESSING: Impute medians ] Median imputation of {num_genes_with_nans1}")

    print(expression_data)

    print(f"-----------------------------------\n")


    # Preprocessing: Filter low expression genes
    #-------------------------------------------------

    print(f"-----------------------------------")

    #
    gene_means = expression_data.mean(axis=1)

    #
    plt.figure(figsize=(8, 5))
    sns.histplot(gene_means, kde=True, bins=50, color='gray', alpha=0.6)
    plt.xlabel("Expresión Media log(norm_counts + 1)")
    plt.ylabel("Densidad")
    plt.title("Distribución de expresión media por gen")
    plt.show()
    plt.savefig('../results/6.ml_guillermo/Mean_distribution_by_gene.png', dpi=300, bbox_inches='tight')
    plt.close()

    #
    dip_stat, dip_pvalue = diptest(gene_means.values)
    print(f"[ PREPROCESSING: Filter low expression genes ] Dip Test Statistic: {dip_stat:.4f}, p-value: {np.format_float_scientific(dip_pvalue, precision=3)}")

    # 🔹 Si el p-valor < 0.05, significa que la distribución NO es unimodal
    if dip_pvalue < 0.05:
        print("[ PREPROCESSING: Filter low expression genes ] La distribución es multimodal (posible bimodalidad o más).")
        
        # 🔹 Aplicamos Gaussian Mixture Model (GMM) para detectar baja expresión
        gmm = GaussianMixture(n_components=2, random_state=123)
        gmm.fit(gene_means.values.reshape(-1, 1))
        means = np.sort(gmm.means_.flatten())  # Ordenamos las medias estimadas
        threshold_gmm = (means[0] + means[1]) / 2  # Punto medio entre los dos grupos
        
        print(f"[ PREPROCESSING: Filter low expression genes ] Umbral basado en GMM: {threshold_gmm:.3f}")
        
        # 🔹 Graficar umbral en la distribución
        plt.figure(figsize=(8, 5))
        sns.histplot(gene_means, kde=True, bins=50, color='gray', alpha=0.6)
        plt.axvline(threshold_gmm, color='red', linestyle='--', label=f"Umbral GMM: {threshold_gmm:.3f}")
        plt.xlabel("Expresión Media log(norm_counts + 1)")
        plt.ylabel("Densidad")
        plt.legend()
        plt.title("Distribución de Expresión Media con Umbral GMM")
        plt.show()
        plt.savefig('../results/6.ml_guillermo/Mean_distribution_by_gene_GMM.png', dpi=300, bbox_inches='tight')
        plt.close()

        #
        high_expression_data = expression_data.loc[gene_means >= threshold_gmm]

        
    else:
        print("[ PREPROCESSING: Filter low expression genes ] La distribución es unimodal, no se puede definir claramente un umbral con GMM.")

        # 🔹 Usamos percentil 5 como umbral alternativo
        threshold_percentile = np.percentile(gene_means, 5)
        print(f"[ PREPROCESSING: Filter low expression genes ] Umbral alternativo (percentil 5): {threshold_percentile:.3f}")

        # 🔹 KDE + derivada para detectar cambio brusco
        kde = gaussian_kde(gene_means)
        x = np.linspace(gene_means.min(), gene_means.max(), 1000)
        y = kde(x)
        dy = np.gradient(y, x)
        # threshold_index = np.argmax(dy > 0.1)  # Ajusta el 0.1 según tu distribución
        # threshold_derivative = x[threshold_index]

        # Encontrar mínimos locales en la derivada
        minima_indices = argrelextrema(dy, np.less)[0]

        if len(minima_indices) > 0:
            threshold_derivative = x[minima_indices[0]]  # Tomamos el primer mínimo
        else:
            threshold_derivative = np.percentile(gene_means, 5)  # Alternativa segura


        print(f"[ PREPROCESSING: Filter low expression genes ] Umbral basado en derivada de KDE: {threshold_derivative:.3f}")

        # 🔹 Graficar umbrales en la distribución
        plt.figure(figsize=(8, 5))
        sns.histplot(gene_means, kde=True, bins=50, color='gray', alpha=0.6)
        plt.axvline(threshold_percentile, color='blue', linestyle='--', label=f"Umbral Percentil 5: {threshold_percentile:.3f}")
        plt.axvline(threshold_derivative, color='green', linestyle='--', label=f"Umbral KDE: {threshold_derivative:.3f}")
        plt.xlabel("Expresión Media log(norm_counts + 1)")
        plt.ylabel("Densidad")
        plt.legend()
        plt.title("Distribución de Expresión Media con Diferentes Umbrales")
        plt.show()
        plt.savefig('../results/6.ml_guillermo/Mean_distribution_by_gene_kde.png', dpi=300, bbox_inches='tight')
        plt.close()


        #
        high_expression_data = expression_data.loc[gene_means >= threshold_gmm]


    print(f"-----------------------------------\n")

    # variance_threshold = VarianceThreshold(threshold=0.1)  # Ajusta el umbral según tus datos
    # high_expression_data = pd.DataFrame(variance_threshold.fit_transform(high_expression_data), 
    #                          columns=high_expression_data.columns[variance_threshold.get_support()])

    # print(high_expression_data)

    # # Calcular la varianza de cada gen
    # variances = high_expression_data.var(axis=1)

    # # Definir un umbral (p.ej., percentil 10)
    # threshold = np.percentile(variances, 10)

    # # Filtrar genes con varianza baja
    # low_variance_genes = high_expression_data[variances < threshold]
    # print(f"Genes con poca variación: {low_variance_genes.shape[0]}")

    # print(low_variance_genes)


    variances = high_expression_data.var(axis=1)


    threshold = np.percentile(variances, 90)


    high_variance_genes = high_expression_data.loc[variances > threshold]


    print(f"Genes con alta variabilidad: {high_variance_genes.shape[0]}")

  
    plt.hist(variances, bins=50, color='skyblue', edgecolor='black')
    plt.axvline(threshold, color='red', linestyle='dashed', linewidth=2)
    plt.title('Distribución de Varianzas de Expresión Génica')
    plt.xlabel('Varianza')
    plt.ylabel('Frecuencia')
    plt.show()
    plt.savefig('../results/6.ml_guillermo/Variance_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()


    cancer_samples = dups_cancer_info_df.loc[dups_cancer_info_df["cancer type abbreviation"] == 'KIRC'][['sample', '_PATIENT']]
    
    clean_source_df = source_df[source_df['sample_type'].notna()]

    cancer_source_df = clean_source_df.loc[clean_source_df['sample'].isin(cancer_samples['sample'].tolist())]

    print(cancer_source_df)

    # # Transponer los datos para que las muestras sean las filas y los genes las columnas
    # data_transposed = high_variance_genes.T

    # # Estandarizar los datos (media 0 y desviación estándar 1)
    # scaler = StandardScaler()
    # data_scaled = scaler.fit_transform(data_transposed)

    # # Aplicar PCA
    # pca = PCA()
    # pca.fit(data_scaled)

    # # Obtener la varianza explicada por cada componente principal
    # explained_variance = pca.explained_variance_ratio_

    # # Calcular la varianza explicada acumulada
    # cumulative_variance = np.cumsum(explained_variance)

    # # Graficar la varianza explicada acumulada
    # plt.figure(figsize=(10, 6))
    # plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o', linestyle='--')
    # plt.title('Varianza Explicada Acumulada por Componentes Principales')
    # plt.xlabel('Número de Componentes Principales')
    # plt.ylabel('Varianza Explicada Acumulada')
    # plt.grid(True)
    # plt.show()
    # plt.savefig('../results/6.ml_guillermo/components.png', dpi=300, bbox_inches='tight')
    # plt.close()














    # threshold = np.percentile(gene_means, 5)  # Umbral del percentil 5
    # print(f"Umbral de expresión mínima: {threshold}")


    # kde = gaussian_kde(gene_means)
    # x = np.linspace(gene_means.min(), gene_means.max(), 1000)
    # y = kde(x)
    # dy = np.gradient(y, x)
    # threshold_index = np.argmax(dy > 0.1)  # Ajusta el valor 0.1 según tu distribución
    # threshold_derivative = x[threshold_index]
    # print(f"Umbral (derivada): {threshold_derivative}")

    # # 6. Filtrar genes
    # min_expression = np.expm1(threshold_derivative)  # Convierte de nuevo a la escala original
    # data_filtered = data.loc[:, mean_expression >= min_expression]
    # print(f"Genes filtrados: {data_filtered.shape[1]}")


    # NOTE: there is not NANs, in Metadata and Tissue samples
    # print(dups_cancer_info_df["sample"].isna().value_counts())
    # print(dups_cancer_source_df["sample"].isna().value_counts())


    # percentage_above_5 = (expression_data > 5).sum(axis=1) / expression_data.shape[1] * 100

    # print((percentage_above_5 > 0).value_counts())

    # percentage_above_10 = (expression_data > 10).sum(axis=1) / expression_data.shape[1] * 100

    # print((percentage_above_10 > 0).value_counts())


    # # Calculamos la mediana de expresión por cada gen (mediana por fila)
    # mediana_expr = expression_data.median(axis=1)

    # # Calculamos la media de las medianas
    # media_de_medianas = mediana_expr.mean()

    # # Mostramos la media de las medianas
    # print(f"La media de las medianas de expresión de todos los genes es: {media_de_medianas}")

    # percentiles = expression_data.quantile([0.25, 0.5, 0.75], axis=1)

    # # Mostramos los percentiles
    # print("Percentiles de expresión por gen (25%, 50%, 75%):")
    # print(percentiles)


    # percentil_25 = percentiles.loc[0.25, :]

    # # Establecer un umbral para definir genes de baja expresión (por ejemplo, el valor más bajo del percentil 25)
    # umbral = percentil_25.quantile(0.25)  # Puedes ajustar este valor según lo que consideres "bajo"

    # # Filtramos los genes con valores por debajo de este umbral
    # genes_baja_exp = percentil_25[percentil_25 < umbral]

    # # Mostramos los genes de menor expresión
    # print("Genes de menor expresión (percentil 25 por debajo del umbral):")
    # print(genes_baja_exp)


    # genes_baja_exp.sort_values().plot(kind='bar', figsize=(10, 6), color='lightblue')
    # plt.title('Genes de Menor Expresión (Percentil 25)')
    # plt.xlabel('Genes')
    # plt.ylabel('Valor de Expresión')



    # primer_gen = expression_data.iloc[0, :]

    # # Generamos el boxplot
    # plt.figure(figsize=(6, 4))
    # plt.boxplot(primer_gen)
    # plt.title("Boxplot del Primer Gen")
    # plt.xlabel("Muestras")
    # plt.ylabel("Expresión normalizada")
    # plt.show()


    # plt.savefig('../results/6.ml_guillermo/boxgene.png', dpi=300, bbox_inches='tight')
    # plt.close()  #

    
    # gene_means = expression_data.mean(axis=1)
    # counts, bin_edges = np.histogram(expression_data, bins=100, density=True)
    # cdf = np.cumsum(counts)
    # cdf = cdf / cdf[-1]  # Normalizar a 1

    # plt.figure(figsize=(10, 6))
    # sns.histplot(gene_means, bins=50, kde=True)
    # plt.xlabel('Media de expresión por gen (lecturas)')
    # plt.ylabel('Frecuencia')
    # plt.title('Distribución de la expresión génica (media)')
 
    # umbral = 10  # Ejemplo: 10 lecturas
    # plt.axvline(x=umbral, color='r', linestyle='--', label=f'Umbral = {umbral}')
    # plt.legend()
    
    # plt.savefig('../results/6.ml_guillermo/distribucion_expresion.png', dpi=300, bbox_inches='tight')
    # plt.close()  #


    # print(expression_data.sum(axis=1))
    # print(expression_data.sum(axis=1) > 0.9 * len(expression_data.columns))



def main():

    # Main variables
    #--------------------------------------

    # 
    parser = argparse.ArgumentParser(description=" ")

    # 
    parser.add_argument("--rnaseq", type=str, required=True, help="Ruta al archivo RNA-Seq.")
    parser.add_argument("--metadata", type=str, required=True, help="Ruta al archivo de metadatos.")
    parser.add_argument("--source", type=str, required=True, help="")
    parser.add_argument("--cancer_type", type=str, required=True, help="Tipo de cáncer a analizar.")
    parser.add_argument("--evaluation_metric1", type=str, required=True, help="")
    parser.add_argument("--evaluation_metric2", type=str, required=True, help="")

    # 
    args = parser.parse_args()


    #  Variables Validation
    #---------------------------------------
    # - Convert to parquet format
    # - Check if variables are valid


    processor = FileProcessor()

    if args.rnaseq:
        if not args.rnaseq or not os.path.exists(args.rnaseq):
            print(f"Error with: {args.rnaseq}")
            sys.exit(1)
        else:
            parquet_rnaseq = processor.covert2parquet(args.rnaseq)
            normalized_counts = pl.read_parquet(parquet_rnaseq).to_pandas()
            
    if args.metadata:
        if not args.metadata or not os.path.exists(args.metadata):
            print(f"Error with: {args.metadata}")
            sys.exit(1)
        else:
            parquet_metadata = processor.covert2parquet(args.metadata)
            sample_info = pl.read_parquet(parquet_metadata).to_pandas()
    

    if args.source:
        if not args.source or not os.path.exists(args.source):
            print(f"Error with: {args.source}")
            sys.exit(1)
        else:
            parquet_source = processor.covert2parquet(args.source)
            source_info = pl.read_parquet(parquet_source).to_pandas()
     

    if args.cancer_type:
        if not sample_info["cancer type abbreviation"].isin([args.cancer_type]).any():
            sys.exit(1)


    if args.evaluation_metric1:
        if not args.evaluation_metric1 in sample_info.columns: 
            print(f"Error with: {args.evaluation_metric1}")
            sys.exit(1)

    if args.evaluation_metric2:
        if not args.evaluation_metric2 in sample_info.columns: 
            print(f"Error with: {args.evaluation_metric2}")
            sys.exit(1)
    

    if VERBOSE: 
        print(textwrap.dedent(f"""
            TCGA Machine Learning model:
            ------------------------------
            Archivo RNA-Seq: {parquet_rnaseq}
            Archivo de metadatos: {parquet_metadata}
            Archivo de tejido: {parquet_source}
            Tipo de cáncer: {args.cancer_type}
            Métrica de evaluación1: {args.evaluation_metric1}
            Métrica de evaluación2: {args.evaluation_metric2}
            """))


    run(sample_info, normalized_counts, source_info, args.cancer_type, args.evaluation_metric1, args.evaluation_metric2)

if __name__=="__main__":
    main()
