# python scripts/3.ml_nosmote_tumor_status_gender.py --rnaseq ../data/EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.parquet --metadata ../data/Survival_SupplementalTable_S1_20171025_xena_sp.parquet --cancer_type KIRC --evaluation_metric1 tumor_status  --evaluation_metric2  gender

import os
import sys
import textwrap
import argparse

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb


import seaborn as sns
import matplotlib.pyplot as plt

from scipy.stats import beta

from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from sklearn.neighbors import NearestNeighbors
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import make_scorer, roc_auc_score, accuracy_score
from sklearn.metrics import recall_score, precision_score, f1_score, accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder, OrdinalEncoder
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV

from xgboost import XGBClassifier
from xgboost import plot_importance


from skopt import BayesSearchCV
from skopt.space import Real, Categorical, Integer

from processor import FileProcessor




class ExploratioryDataAnalsys:

    @staticmethod
    def get_counts(df, metrics):
        """ """
        return df[metrics].astype(str).agg(' '.join, axis=1)
        

    @staticmethod
    def histogram(df, colname):
        """ """
        df[colname].hist()
        plt.title(colname)
        plt.xlabel("Value Counts")
        plt.ylabel("Frecuency")

        plt.savefig("../results/3.ml_nosmote_tumor_status_gender/histogram.png")
        plt.close()

    @staticmethod
    def multiple_histograms(df):

        # 10 samples
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        fig.tight_layout(pad=4.0)
        
        # 
        for i, col in enumerate(df.columns):
            ax = axes[i // 5, i % 5]  
            df[col].hist(ax=ax, bins=30)  
            ax.set_title(col)  

        plt.savefig("../results/3.ml_nosmote_tumor_status_gender/multiple_histograms.png")
        plt.close()
    
    @staticmethod
    def boxplot(df, eval_metric, biomarker):
        sns.boxplot(x=eval_metric, y=biomarker, data=df)
        plt.savefig("../results/3.ml_nosmote_tumor_status_gender/boxplot.png")
        plt.close()
    
    @staticmethod
    def scatterplot(df, eval_metric, male_biomarkers, female_biomarkers):
        sns.scatterplot(x=female_biomarkers, y=male_biomarkers, data=df, hue=eval_metric)
        plt.savefig("../results/3.ml_nosmote_tumor_status_gender/scatterplot.png")
        plt.close()

    @staticmethod
    def pca(X, y, eval_metric):
        """ """

        # pca = PCA(n_components=75)  
        # X_pca = pca.fit_transform(X)

        # # Crear un nuevo DataFrame con los componentes principales y la categoría
        # pca_df = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'])
        # pca_df[eval_metric] = y.values

        # # Visualizar los dos primeros componentes en un gráfico 2D
        # plt.figure(figsize=(10, 6))
        # sns.scatterplot(data=pca_df, x='PC1', y='PC2', hue=eval_metric, palette='viridis', s=100, alpha=0.7)
        # plt.title('PCA de Expresión Génica (PC1 vs PC2)')
        # plt.xlabel('Componente Principal 1')
        # plt.ylabel('Componente Principal 2')
        # plt.legend(title=f"{eval_metric}")
        # plt.grid(True)
        # plt.savefig("../results/3.ml_nosmote_tumor_status_gender/pca_75.png")
        # plt.show()


        pca = PCA(n_components=2)  
        X_pca = pca.fit_transform(X)

        # Crear un nuevo DataFrame con los componentes principales y la categoría
        pca_df = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'])
        pca_df[eval_metric] = y.values

        # Visualizar los dos primeros componentes en un gráfico 2D
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=pca_df, x='PC1', y='PC2', hue=eval_metric, palette='viridis', s=100, alpha=0.7)
        plt.title('PCA de Expresión Génica (PC1 vs PC2)')
        plt.xlabel('Componente Principal 1')
        plt.ylabel('Componente Principal 2')
        plt.legend(title=f"{eval_metric}")
        plt.grid(True)
        plt.savefig("../results/3.ml_nosmote_tumor_status_gender/pca_2.png")
        plt.close()
    # def get_counts(self, df, metric1, metric2):
    #     """ """
    #     df = df.with_columns(
    #         (df[metric1] + " " + df[metric2]).alias(f"{metric1}_{metric2}")
    #     )

    #     total_counts = (
    #         df
    #         .group_by(f"{metric1}_{metric2}")  # Agrupar por 'tumor_status_gender'
    #         .agg(pl.len().alias('count'))  # Contar las ocurrencias
    #     )

    #     print(f"Total counts for {metric1} and {metric2} ({total_counts['count'].sum()}):\n{total_counts}")
    #     return total_counts

from EDA import  ExploratioryDataAnalsys

from scipy.stats import ttest_ind, mannwhitneyu, shapiro

VERBOSE = True 


def create_gold_standard(df, metric1, metric2, max_entries, seed=42):
    """ """
    # 
    np.random.seed(seed)

    combinaciones = df[[metric1, metric2]].drop_duplicates()

    # 
    subsets = []
    
    #  
    for _, (val1, val2) in combinaciones.iterrows():

        #  
        subset = df[(df[metric1] == val1) & (df[metric2] == val2)]
    
        #  
        if len(subset) >= 9:
            subset_sample = subset.sample(n=max_entries, random_state=42)

        else:
            print(f"Advertencia: La combinación ({val1}, {val2}) tiene menos de {max_entries} filas.")
            subset_sample = subset  # Seleccionar todas las filas si no hay suficientes
        
        #  
        subsets.append(subset_sample)

    #  
    subset_df = pd.concat(subsets)
    
    return subset_df



def run(info_df, counts_df, cancer_type, eval_metric1, eval_metric2):
    """ """

    #  DATASET PREPARATION
    #-------------------------------------------------

    processor = FileProcessor()


    # Remove missing values

    metrics = [eval_metric1, eval_metric2]

    nomissing_info_df = processor.clean_missingness(info_df, metrics)
    nomissing_counts_df = counts_df.dropna(axis=1)

    # Remove duplicates

    dups_cancer_info_df = nomissing_info_df.drop_duplicates(subset=['sample'])
    dups_cancer_counts_df = nomissing_counts_df.drop_duplicates(subset=['sample'])


    # Select cancer subset
    cancer_info_df = dups_cancer_info_df.loc[dups_cancer_info_df["cancer type abbreviation"] == cancer_type]

    # List of cancer samples
    cancer_columns = ["sample"] + cancer_info_df["sample"].tolist()

    # Check common columns
    common_columns = [col for col in cancer_columns if col in dups_cancer_counts_df.columns]
    
    # Select cancer counts
    cancer_counts_df = dups_cancer_counts_df[common_columns]

    # Select common samples with counts
    cancer_info_df = cancer_info_df.loc[info_df["sample"].isin(cancer_counts_df.columns)]

    print(textwrap.dedent(f"""
    DATASET PREPARATION
    -------------------------------------------------
    Detected {len(cancer_info_df['sample'])} samples for {cancer_type}
    """))
   

    # GOLD STANDARD (GS)
    #-------------------------------------------------

    eda = ExploratioryDataAnalsys()

    # Subset cancer metadata
    subset_cancer_info_df = cancer_info_df[["sample", "_PATIENT"] + metrics]

    # Get patients with more than one sample: 136 
    patients_higher_samples_df = subset_cancer_info_df.groupby("_PATIENT").filter(lambda x: len(x) > 1)
    
    pairs_by_patient = patients_higher_samples_df.groupby('_PATIENT')['sample'].apply(list).reset_index()

    for samples_pair in pairs_by_patient['sample'].tolist():
      
      
        filtered_df = cancer_counts_df.loc[:, cancer_counts_df.columns.isin(samples_pair)]
        stat1, p1 = shapiro(filtered_df.iloc[:, 0])
        stat2, p2 = shapiro(filtered_df.iloc[:, -1])

        # Elegir prueba según normalidad
        if p1 > 0.05 and p2 > 0.05:
            # Prueba t de Student (datos normales)
            stat, p_value = ttest_ind(filtered_df.iloc[:, 0], filtered_df.iloc[:, -1])
            print(f"Prueba t p-value: {p_value}")
            
            if p_value < 0.05: 
                print("significantivo")
            else:
                print("no significavitvo")

        else:
            # Prueba de Mann-Whitney U (datos no normales)
            stat, p_value = mannwhitneyu(filtered_df.iloc[:, 0], filtered_df.iloc[:, -1])
            print(f"Mann-Whitney U p-value: {p_value}")

            if p_value < 0.05: 
                print("significantivo")
            else:
                print("no significavitvo")


        # Filtrar las filas en cancer_counts_df donde 'sample' esté en samples_pair
        # filtered_df = cancer_counts_df[cancer_counts_df['sample'].isin(samples_pair)]
        # print(filtered_df)
   



    # Group patients with more than one sample (metadata:[sample, _PATIENT, tumor_status, gender])
    grupped_patients_higher_samples_df = patients_higher_samples_df.groupby('_PATIENT', as_index=False).agg({
        'sample': lambda x:  f"{list(x)[0][:-2]}{ '-'.join([s[-2:] for s in list(x)])}",
        eval_metric1: lambda x: list(set(x))[0],  
        eval_metric2: lambda x: list(set(x))[0]
    })

    # Get patients with just one sample
    remaining_patients_df = subset_cancer_info_df.loc[
        ~subset_cancer_info_df["_PATIENT"].isin(grupped_patients_higher_samples_df["_PATIENT"])
    ]
    
    # Concat new patients with the rest of the patients: All patients with new patients IDs  
    final_subset_df = pd.concat([grupped_patients_higher_samples_df, remaining_patients_df], ignore_index=True)
   
    # Max number of elements to create the GS: (TUMOR FREE FEMALE: 9)
    grupped_max_entries_gs = eda.get_counts(grupped_patients_higher_samples_df,metrics).value_counts().min()

    # Create gold standard (info)
    gs_info_df = create_gold_standard(grupped_patients_higher_samples_df, eval_metric1, eval_metric2, grupped_max_entries_gs)
    
    # Remove gs from subset of metadata
    def_cancer_info_df = final_subset_df.loc[~final_subset_df["_PATIENT"].isin(gs_info_df["_PATIENT"])]
   
    # Filter relevant data
    pair_sample_cancer_counts_df = cancer_counts_df[patients_higher_samples_df["sample"].tolist()]

    # Sufix dictionary
    samples_ext = {}
    for col in pair_sample_cancer_counts_df.columns:
        prefix = col[:-2]  
        samples_ext.setdefault(prefix, []).append(col[-2:])

    # Iterate over the prefixes and their extensions to calculate the mean and assign it to a new column
    for prefix, exts in samples_ext.items():
        cols_with_prefix = [col for col in pair_sample_cancer_counts_df.columns if col.startswith(prefix)]
        cancer_counts_df = cancer_counts_df.assign(
            **{f"{prefix}{'-'.join(exts)}": pair_sample_cancer_counts_df[cols_with_prefix].mean(axis=1)}
        )
        cancer_counts_df = cancer_counts_df.drop(columns=cols_with_prefix)

    # Create gold standard (counts)
    gs_cancer_counts_df = cancer_counts_df[["sample"] + gs_info_df["sample"].tolist()]
   
    # Filter samples in counts df
    def_cancer_counts_df = cancer_counts_df.drop(columns=gs_info_df["sample"].tolist())

    # Preserve patients with more than 2 samples for training
    pair_samples = grupped_patients_higher_samples_df.loc[~grupped_patients_higher_samples_df["_PATIENT"].isin(gs_info_df['_PATIENT'])]


    print(textwrap.dedent(f"""
    GOLD STANDARD (GS)
    -------------------------------------------------
    GS samples: {len(gs_info_df["sample"])}
    Corpus sample: {len(def_cancer_info_df["sample"])}
    """))


    # COMBINE DATASETS
    #-------------------------------------------------

    ## Gold Standard
    
    gs_info_df['_'.join(metrics)] = eda.get_counts(gs_info_df, metrics)

    # Relation between samples and categories
    sample2category = dict(zip(gs_info_df['sample'], gs_info_df['_'.join(metrics)]))

    # Rename columns from expression data
    renamed_gs_counts_df = gs_cancer_counts_df.rename(columns=sample2category)

    # Set genes as index and transpose genes and samples [columns: genes, index: metrics]
    transformed_gs_counts_df = renamed_gs_counts_df.set_index('sample').transpose()

    # Create future target column
    transformed_gs_counts_df['_'.join(metrics)] = transformed_gs_counts_df.index

    # Set sample as index 
    em12_ml_gs_counts_df = transformed_gs_counts_df.reset_index(drop=True).set_index(gs_cancer_counts_df.columns[1:])

    print(em12_ml_gs_counts_df)
    # save to csv
    em12_ml_gs_counts_df.to_csv("../results/3.ml_nosmote_tumor_status_gender/gs_tumor_not_gender_for_BAIHA.csv", sep=",", index=True, index_label="ID")


    ## Rest entries

    # Combine metric1 and metric2
    def_cancer_info_df['_'.join(metrics)] = eda.get_counts(def_cancer_info_df, metrics)

    # Relation between samples and categories
    sample2category = dict(zip(def_cancer_info_df['sample'], def_cancer_info_df['_'.join(metrics)]))

    # Rename columns from expression data
    renamed_counts_df = def_cancer_counts_df.rename(columns=sample2category)

    # Set genes as index and transpose genes and samples [columns: genes, index: metrics]
    transformed_counts_df = renamed_counts_df.set_index('sample').transpose()

    # Create future target column
    transformed_counts_df['_'.join(metrics)] = transformed_counts_df.index

    # Set sample as index 
    em12_ml_counts_df = transformed_counts_df.reset_index(drop=True).set_index(def_cancer_counts_df.columns[1:])

    print(em12_ml_counts_df)

    # save to csv
    em12_ml_counts_df.to_csv("../results/3.ml_nosmote_tumor_status_gender/all_tumor_not_gender_for_BAIHA.csv", sep=",", index=True, index_label="ID")
    

    # EXPLORATORY DATA ANALYSIS (EDA) 
    #-------------------------------------------------

    # Step5: Descriptive analysis

    # Print Samples by metrics distributions
    eda.histogram(em12_ml_counts_df, '_'.join(metrics))

    #Print 10 fist genes (features) to check 0s distribution
    subset_em12_ml_counts_df = em12_ml_counts_df.iloc[:, 1:11]
    eda.multiple_histograms(subset_em12_ml_counts_df)

    ### Comment: 0s frecuency does not looks like 

    # Identification of atypical data
    em12_ml_counts_df["maleMarker"] = em12_ml_counts_df["RPS4Y1"] +em12_ml_counts_df["EIF1AY"] +em12_ml_counts_df["DDX3Y"] +em12_ml_counts_df["KDM5D"]
    
    # Distribution for eval_metric2 biomarker
    eda.boxplot(em12_ml_counts_df,  '_'.join(metrics), "XIST")

    # Distribution for eval_metric2 biomarkers
    eda.boxplot(em12_ml_counts_df,  '_'.join(metrics), "maleMarker")
    
    # Distribution of eval_metric2
    eda.scatterplot(em12_ml_counts_df,  '_'.join(metrics), "maleMarker", "XIST")

    # PCA
    features = em12_ml_counts_df.drop(columns=['_'.join(metrics)])
    target = em12_ml_counts_df['_'.join(metrics)]
    eda.pca(features,target,'_'.join(metrics))
            
    # Correlation of variables (?)


     # FEATURE SELECTION 
    #-------------------------------------------------

    ## Step6: Remove weird samples

    ## COMMENT THIS PROCESS HAS BEEN CHECKED MANUALLY FOR GS TOO

    weird_females = em12_ml_counts_df[
        (em12_ml_counts_df['tumor_status_gender'].str.contains(' FEMALE')) & 
        (
            (em12_ml_counts_df['XIST'] < em12_ml_counts_df['RPS4Y1']) & 
            (em12_ml_counts_df['XIST'] < em12_ml_counts_df['EIF1AY']) & 
            (em12_ml_counts_df['XIST'] < em12_ml_counts_df['DDX3Y']) & 
            (em12_ml_counts_df['XIST'] < em12_ml_counts_df['KDM5D'])
        )
    ]

    weird_males = em12_ml_counts_df[
        (em12_ml_counts_df['tumor_status_gender'].str.contains(' MALE')) & 
        (
            (em12_ml_counts_df['XIST'] > em12_ml_counts_df['RPS4Y1']) & 
            (em12_ml_counts_df['XIST'] > em12_ml_counts_df['EIF1AY']) & 
            (em12_ml_counts_df['XIST'] > em12_ml_counts_df['DDX3Y']) & 
            (em12_ml_counts_df['XIST'] > em12_ml_counts_df['KDM5D']) 
        )
    ]

    
    # Remove wrong entries
    print(f"fweirdfemales:{list(weird_females.index)}")
    print(f"fweirdmales:{list(weird_males.index)}")
    em12_ml_counts_noweird_df = em12_ml_counts_df.drop(weird_females.index).drop(weird_males.index)
    em12_ml_counts_noweird_df = em12_ml_counts_noweird_df.drop(columns=['maleMarker'])
    # # print([sample for sample in list(em12_ml_counts_df.index) if sample not in list(em12_ml_counts_noweird_df.index)])
    # # print([sample for sample in list(pair_samples.index) if sample not in list(em12_ml_counts_noweird_df.index)])
    # # print([sample for sample in list(pair_samples.index) if sample not in list(em12_ml_counts_df.index)])


    # Check inside pair_samples to identify double samples with possible transciption inconsitencies. 
    weird_females_list = list(weird_females.index)
    weird_males_list = list(weird_males.index)

    # Remove entries from the list [TO-DO]
    weird_samples = list(weird_females.index) + list(weird_males.index)
    rejected_pair_samples = [sample for sample in list(pair_samples.index) if sample in weird_samples]
    updated_pair_samples = pair_samples.drop(rejected_pair_samples)


    # XGBOOST
    #-------------------------------------------------

    print("Init XGBoost model:")

    # Convert all float64 columns to numeric (Training)
    numeric_cols = em12_ml_counts_noweird_df.select_dtypes(include=['float64']).columns.tolist()
    em12_ml_counts_noweird_df[numeric_cols] = em12_ml_counts_noweird_df[numeric_cols].apply(pd.to_numeric, errors='coerce')

    # Convert all Object columns to categorical (Training)
    categorical_cols = em12_ml_counts_noweird_df.select_dtypes(include=['object']).columns.tolist()
    em12_ml_counts_noweird_df[categorical_cols] = em12_ml_counts_noweird_df[categorical_cols].astype('category')

    # Convert all float64 columns to numeric (GS):",
    numeric_cols = em12_ml_gs_counts_df.select_dtypes(include=['float64']).columns.tolist()
    em12_ml_gs_counts_df[numeric_cols] = em12_ml_gs_counts_df[numeric_cols].apply(pd.to_numeric, errors='coerce')

    # Convert all Object columns to categorical (GS)
    categorical_cols = em12_ml_gs_counts_df.select_dtypes(include=['object']).columns.tolist()
    em12_ml_gs_counts_df[categorical_cols] = em12_ml_gs_counts_df[categorical_cols].astype('category')

    print("Convert types to numeric and category")

    # Separation of features and target
    X = em12_ml_counts_noweird_df.drop(columns=['_'.join(metrics)])  
    y = em12_ml_counts_noweird_df['_'.join(metrics)]


    # Add bayesian noise feature 
    noise_column = np.random.normal(0, 1, size=len(X)) 
    noise_df = pd.DataFrame({'bayesian_noise': noise_column}, index=X.index)
    X = pd.concat([X, noise_df], axis=1)

    print("Add bayesian noise feature.")

    # print(em12_ml_counts_noweird_df.loc[em12_ml_counts_noweird_df["_PATIENT"]=="TCGA-B0-5697"])
    
    # Separar los 44 individuos en el conjunto de entrenamiento
    X_reserved = X.loc[updated_pair_samples["sample"]]  # Los 44 individuos seleccionados
    y_reserved = y.loc[updated_pair_samples["sample"]]

    # Resto de los datos
    X_rest = X.drop(updated_pair_samples["sample"])
    y_rest = y.drop(updated_pair_samples["sample"])

    # Dividir los 461 individuos restantes en entrenamiento y prueba
    X_train_rest, X_test, y_train_rest, y_test = train_test_split(
        X_rest, y_rest, test_size=101, random_state=42
    )

    # Dividir el conjunto de entrenamiento restante (306) para obtener entrenamiento (306 - 100) y validación (100)
    X_train_final, X_val, y_train_final, y_val = train_test_split(
        X_train_rest, y_train_rest, test_size=100, random_state=42
    )

    # Combinar los 44 individuos reservados con el conjunto de entrenamiento final
    X_train = pd.concat([X_reserved, X_train_final])
    y_train = pd.concat([y_reserved, y_train_final])

     # save to csv
    y_train.to_frame().to_csv("../results/3.ml_nosmote_tumor_status_gender/train_tumor_not_gender_for_BAIHA.csv", sep=",", index=True, index_label="ID")
    y_val.to_frame().to_csv("../results/3.ml_nosmote_tumor_status_gender/validation_tumor_not_gender_for_BAIHA.csv", sep=",", index=True, index_label="ID")
    y_test.to_frame().to_csv("../results/3.ml_nosmote_tumor_status_gender/test_tumor_not_gender_for_BAIHA.csv", sep=",", index=True, index_label="ID")


    # Unify subsets by index ID
    joined_train_df = X_train.join(y_train)
    joined_test_df = X_test.join(y_test)
    joined_val_df = X_val.join(y_val)


    joined_train_df = joined_train_df.merge(final_subset_df[["sample", eval_metric2]], left_index=True, right_on='sample')
    joined_train_df.index = joined_train_df["sample"]
    joined_train_df = joined_train_df.drop(columns="sample")


    # Save subset to be evaluated by BAIHA
    joined_train_df.to_csv("../results/3.ml_nosmote_tumor_status_gender/train_tumor_not_gender_subset.csv", sep=",", index=True, index_label="ID")
    joined_test_df.to_csv("../results/3.ml_nosmote_tumor_status_gender/test_tumor_not_gender_subset.csv", sep=",", index=True, index_label="ID")
    joined_val_df.to_csv("../results/3.ml_nosmote_tumor_status_gender/validation_tumor_not_gender_subset.csv", sep=",", index=True, index_label="ID")


    # Recode 
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train.reset_index(drop=True).astype('category'))
    y_val_encoded = label_encoder.fit_transform(y_val.reset_index(drop=True).astype('category'))
    y_test_encoded = label_encoder.fit_transform(y_test.reset_index(drop=True).astype('category'))

    print("LabelEncoder: Recoding the target encoder to 0 and 1.")

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train.reset_index(drop=True)), columns=X.columns)
    X_val_scaled = pd.DataFrame(scaler.fit_transform(X_val.reset_index(drop=True)), columns=X.columns)
    X_test_scaled = pd.DataFrame(scaler.fit_transform(X_test.reset_index(drop=True)), columns=X.columns)


    print("StandardScaler: Standarize features.")


   
    # 
    pca = PCA()
    X_train_pca = pca.fit_transform(X_train_scaled)

    # Calcular la varianza explicada acumulada
    explained_variance = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)

    # Graficar la varianza explicada acumulada
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o', linestyle='--')
    plt.xlabel('Número de Componentes Principales')
    plt.ylabel('Varianza Explicada Acumulada')
    plt.title('Varianza Explicada Acumulada vs Número de Componentes Principales')
    plt.grid(True)

    # Marcar el punto donde la varianza acumulada alcanza un umbral (por ejemplo, 95%)
    umbral = 0.95
    componentes_umbral = np.argmax(cumulative_variance >= umbral) + 1
    plt.axvline(x=componentes_umbral, color='r', linestyle='--', label=f'{umbral*100}% Varianza (Componentes: {componentes_umbral})')
    plt.axhline(y=umbral, color='r', linestyle='--')
    plt.legend()

    # Guardar el gráfico en un archivo
    plt.savefig('../results/3.ml_nosmote_tumor_status_gender/pca_variance_explained.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Aplicar PCA con el número de componentes adecuados
    pca_reducida = PCA(n_components=componentes_umbral)
    X_train_pca_reducido = pca_reducida.fit_transform(X_train_scaled)
    X_test_pca_reducido = pca_reducida.transform(X_test_scaled)
    X_val_pca_reducido = pca_reducida.transform(X_val_scaled)

    # Mostrar las dimensiones originales y reducidas
    print(f"Dimensiones originales de X_train: {X_train.shape}")
    print(f"Dimensiones de X_train después de PCA: {X_train_pca_reducido.shape}")

    # # Convertir a DataFrame para una mejor visualización (opcional)
    # X_train_pca_reducido_df = pd.DataFrame(X_train_pca_reducido, columns=[f"PC{i+1}" for i in range(X_train_pca_reducido.shape[1])])
    # print(len(X_train_pca_reducido))
    # print(X_train_scaled)
    # print(y_train_encoded)

    estimators = [ ('clf', XGBClassifier()) ] # Solo el clasificador, ya que PCA ya transformó los datos ]

    pipe = Pipeline(steps=estimators)

    #
    search_space = {
        'clf__max_depth': Integer(2,8),
        'clf__learning_rate': Real(0.001,1.0, prior='log-uniform'),
        'clf__subsample': Real(0.5, 1.0),
        'clf__colsample_bytree': Real(0.5, 1.0),
        'clf__colsample_bynode': Real(0.5, 1.0),
        'clf__reg_alpha':  Real(0.0, 1.0),
        'clf__reg_lambda':  Real(0.0, 10.0),
        'clf__gamma':  Real(0.0, 10.0)
    }

    # model = xgb.XGBClassifier(**search_space, use_label_encoder=False)
    # model.fit(X_train_pca_reducido, y_train_encoded)
    # y_pred = model.predict(X_test_pca)

    scorer = make_scorer(roc_auc_score, multi_class='ovr', response_method='predict_proba')
    opt = BayesSearchCV(pipe, search_space, cv=4, n_iter=100, scoring=scorer, random_state=8,  verbose=3, n_jobs=-1)


    # Train the model
    opt.fit(X_train_pca_reducido, y_train_encoded)
    
    best_model = opt.best_estimator_
    print("Best Hyperparameters:", opt.best_params_)
    print("Best scores of CV (ROC AUC):", opt.best_score_)


     # Visualization of important caracteristics 
    xgb_model = best_model.named_steps['clf']
    plot_importance(xgb_model, max_num_features=50, importance_type='weight')
    plt.title('Importancia de Características en XGBoost')
    plt.savefig('../results/3.ml_nosmote_tumor_status_gender/tumor_not_gender_feature_importance_xgboost_50.png', bbox_inches='tight')
    plt.close()

    xgb_model = best_model.named_steps['clf']
    plot_importance(xgb_model, max_num_features=1000, importance_type='weight')
    plt.title('Importancia de Características en XGBoost')
    plt.savefig('../results/3.ml_nosmote_tumor_status_gender/tumor_not_gender_feature_importance_xgboost_1000.png', bbox_inches='tight')
    plt.close()

     # Obtener la importancia de las características
    importance = xgb_model.get_booster().get_score(importance_type='weight')

    # Convertir a DataFrame para mejor visualización
    importance_df = pd.DataFrame(list(importance.items()), columns=['Feature', 'Importance'])

    # Ordenar por importancia (de mayor a menor)
    importance_df = importance_df.sort_values(by='Importance', ascending=False)

    # Verifica si hay características con importancia 0
    print(importance_df)

    # Mostrar todas las características, incluso si tienen importancia 0
    # Esto debería mostrar todas las características, incluso aquellas que no fueron seleccionadas por el modelo
    importance_df = importance_df.reset_index(drop=True)

    # Guardar el ranking completo a un archivo CSV
    importance_df.to_csv('../results/3.ml_nosmote_tumor_status_gender/tumor_not_gender_feature_importance_xgboost_ranking.csv', index=False)


    # Test evaluation
    y_pred_test = best_model.predict(X_test_pca_reducido)
    y_proba_test = best_model.predict_proba(X_test_pca_reducido)
    roc_auc_test = roc_auc_score(y_test_encoded, y_proba_test,multi_class='ovr')
    accuracy_test = accuracy_score(y_test_encoded, y_pred_test)

    print(f'XGBoost Best Hyperparameters Test: {opt.best_params_}')
    print(f'XGBoost ROC AUC Score Test: {roc_auc_test}')
    print(f'XGBoost Accuracy Test: {accuracy_test}')
    print(f'Test set evaluation:\n{classification_report(y_test_encoded, y_pred_test)}')

    test_results = pd.DataFrame({
        'True Labels (Test)': y_test_encoded,
        'Predicted Labels (Test)': y_pred_test,
        'Predicted Probabilities (Test)': y_proba_test[:, 1]  # Probabilidad de la clase positiva
    })

    # Guardar los resultados del conjunto de test en un archivo CSV
    test_results.to_csv('../results/3.ml_nosmote_tumor_status_gender/test_predictions.csv')

    # y_pred_test = best_model.predict(X_test_smote)
    # y_proba_test = best_model.predict_proba(X_test_smote)
    # roc_auc_test = roc_auc_score(y_test_smote, y_proba_test[:, 1])
    # accuracy_test = accuracy_score(y_test_smote, y_pred_test)

    # print(f'XGBoost Best Hyperparameters Test: {opt.best_params_}')
    # print(f'XGBoost ROC AUC Score Test: {roc_auc_test}')
    # print(f'XGBoost Accuracy Test: {accuracy_test}')
    # print(f'Test set evaluation:\n{classification_report(y_test_smote, y_pred_test)}')


    # Validation evaluation
    y_pred_val = best_model.predict(X_val_pca_reducido)
    y_proba_val = best_model.predict_proba(X_val_pca_reducido)
    roc_auc_val = roc_auc_score(y_val_encoded, y_proba_val,multi_class='ovr')
    accuracy_val = accuracy_score(y_val_encoded, y_pred_val)

    print(f'XGBoost Best Hyperparameters Test: {opt.best_params_}')
    print(f'XGBoost ROC AUC Score Test: {roc_auc_val}')
    print(f'XGBoost Accuracy Test: {accuracy_val}')
    print(f'Test set evaluation:\n{classification_report(y_val_encoded, y_pred_val)}')

    val_results = pd.DataFrame({
        'True Labels (Validation)': y_val_encoded,
        'Predicted Labels (Validation)': y_pred_val,
        'Predicted Probabilities (Validation)': y_proba_val[:, 1]  # Probabilidad de la clase positiva
    })

    # Guardar los resultados del conjunto de validación en un archivo CSV
    val_results.to_csv('../results/3.ml_nosmote_tumor_status_gender/validation_predictions.csv')
    # y_pred_val = best_model.predict(X_val_smote)
    # y_proba_val = best_model.predict_proba(X_val_smote)
    # roc_auc_val = roc_auc_score(y_val_smote, y_proba_val[:, 1])
    # accuracy_val = accuracy_score(y_val_smote, y_pred_val)

    # print(f'XGBoost Best Hyperparameters Test: {opt.best_params_}')
    # print(f'XGBoost ROC AUC Score Test: {roc_auc_val}')
    # print(f'XGBoost Accuracy Test: {accuracy_val}')
    # print(f'Test set evaluation:\n{classification_report(y_val_smote, y_pred_val)}')


    # Definir el archivo de salida
    test_results_file = '../results/3.ml_nosmote_tumor_status_gender/tumor_not_gender_test_results.txt'

    # Abre el archivo de test para escritura
    with open(test_results_file, 'w') as f:
        # Escribir los resultados del modelo en el archivo
        f.write(f'XGBoost Best Hyperparameters Test: {opt.best_params_}\n')
        f.write(f'XGBoost ROC AUC Score Test: {roc_auc_test}\n')
        f.write(f'XGBoost Accuracy Test: {accuracy_test}\n')
        #f.write(f'Test set evaluation:\n{classification_report(y_test_smote, y_pred_test)}\n')
        f.write(f'Test set evaluation:\n{classification_report(y_test_encoded, y_pred_test)}\n')


    val_results_file = '../results/3.ml_nosmote_tumor_status_gender/tumor_not_gender_validation_results.txt'
    # Si también deseas guardar los resultados de validación (con y_pred_val y roc_auc_val como ejemplo)
    with open(val_results_file, 'w') as f:
        # Escribir los resultados del modelo para el conjunto de validación
        f.write(f'XGBoost Best Hyperparameters Validation: {opt.best_params_}\n')
        f.write(f'XGBoost ROC AUC Score Validation: {roc_auc_val}\n')
        f.write(f'XGBoost Accuracy Validation: {accuracy_val}\n')
        #f.write(f'Validation set evaluation:\n{classification_report(y_val_smote, y_pred_val)}\n')
        f.write(f'Validation set evaluation:\n{classification_report(y_val_encoded, y_pred_val)}\n')

    print(f'Results saved in {test_results_file} and {val_results_file}')


    # Prepare your features and true labels from the gold standard DataFrame
    X_gs = em12_ml_gs_counts_df.drop(columns=['_'.join(metrics)])  
    y_gs = em12_ml_gs_counts_df[['_'.join(metrics)]]

    # Añadir la columna de ruido bayesiano si no está presente
    if 'bayesian_noise' not in X_gs.columns:
        # Asegúrate de que el tamaño de la columna de ruido coincida con X_gs
        noise_column = np.random.normal(0, 1, size=X_gs.shape[0])  
        # Crear el DataFrame de ruido
        noise_df = pd.DataFrame({'bayesian_noise': noise_column}, index=X_gs.index)  
        # Concatenar el DataFrame de ruido a X_gs
        X_gs = pd.concat([X_gs, noise_df], axis=1)


    # Aplicar la misma transformación PCA al gold standard
    X_gs_transformed = pca_reducida.transform(X_gs)  # Transformar el gold standard

    # Hacer predicciones usando el modelo entrenado
    y_pred_gs = best_model.predict(X_gs_transformed)
    y_proba_gs = best_model.predict_proba(X_gs_transformed)  # Opcional, si deseas incluir probabilidades

    # Combinar las etiquetas verdaderas y las predicciones en un DataFrame
    results_df = pd.DataFrame({
        'True Values': y_gs['_'.join(metrics)].to_numpy().flatten(),  # Asegurar la forma correcta
        'Predictions': label_encoder.inverse_transform(y_pred_gs),
        'Probabilities': y_proba_gs.max(axis=1),  # Probabilidad de la clase predicha
    })

    # Opcionalmente, puedes incluir el índice o los IDs de las muestras si están disponibles en tu DataFrame original
    results_df['sample'] = em12_ml_gs_counts_df.index  # Asumiendo que el índice es el ID de la muestra

    # Combinar con otra información si es necesario
    results_df = results_df.merge(final_subset_df[["sample", eval_metric2]], left_on='sample', right_on='sample')
    results_df.index = results_df["sample"]

    # Guardar el DataFrame en un archivo CSV
    results_df.to_csv('../results/3.ml_nosmote_tumor_status_gender/gold_standard_tumor_not_gender_predictions.csv', index=False)
    print("Predictions saved to '../results/3.ml_nosmote_tumor_status_gender/gold_standard_tumor_not_gender_predictions.csv'.")

    print("done")


def main():

    # Main variables
    #--------------------------------------

    # 
    parser = argparse.ArgumentParser(description=" ")

    # 
    parser.add_argument("--rnaseq", type=str, required=True, help="Ruta al archivo RNA-Seq.")
    parser.add_argument("--metadata", type=str, required=True, help="Ruta al archivo de metadatos.")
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
            Tipo de cáncer: {args.cancer_type}
            Métrica de evaluación1: {args.evaluation_metric1}
            Métrica de evaluación2: {args.evaluation_metric2}
            """))


    run(sample_info, normalized_counts, args.cancer_type, args.evaluation_metric1, args.evaluation_metric2)

if __name__=="__main__":
    main()
