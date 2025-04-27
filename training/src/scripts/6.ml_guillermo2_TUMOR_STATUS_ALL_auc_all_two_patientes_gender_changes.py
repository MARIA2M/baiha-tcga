# python scripts/6.ml_guillermo2_TUMOR_STATUS_ALL_auc_all_two_patientes_gender_changes.py --rnaseq ../data/EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.parquet --metadata ../data/Survival_SupplementalTable_S1_20171025_xena_sp.parquet  --source  ../data/TCGA_phenotype_denseDataOnlyDownload.tsv.parquet --cancer_type KIRC --evaluation_metric1 tumor_status  --evaluation_metric2  gender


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
import multiprocessing
from scipy.stats import gaussian_kde
from scipy.signal import argrelextrema

from sklearn.linear_model import LassoCV
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder, OrdinalEncoder
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
from sklearn.metrics import mean_squared_error, r2_score, confusion_matrix
from sklearn.metrics import recall_score, precision_score, f1_score, accuracy_score, roc_auc_score, log_loss


from diptest import diptest 
from processor import FileProcessor
from EDA import  ExploratioryDataAnalsys

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report


import xgboost as xgb
import optuna
import shap

VERBOSE = True 
N_JOBS = os.cpu_count() - 5



def create_gold_standard(df, metric1, metric2, max_entries, seed=42):
    """
    Crea un subconjunto de datos balanceado según las combinaciones de metric1 y metric2.
    Devuelve dos DataFrames:
    - subset_df: Filas seleccionadas para el subconjunto.
    - remaining_df: Filas no seleccionadas.
    """
    np.random.seed(seed)

    # 
    combinaciones = df[[metric1, metric2]].drop_duplicates()
    
    #  
    subsets = []
    selected_indices = set()  

    #  
    for _, (val1, val2) in combinaciones.iterrows():
        #  
        subset = df[(df[metric1] == val1) & (df[metric2] == val2)]

        #  
        if len(subset) >= max_entries:
            subset_sample = subset.sample(n=max_entries, random_state=seed)
        else:
            print(f"Advertencia: La combinación ({val1}, {val2}) tiene menos de {max_entries} filas.")
            subset_sample = subset   
        # 
        subsets.append(subset_sample)
        selected_indices.update(subset_sample.index)  

    # 
    subset_df = pd.concat(subsets)

    #
    remaining_df = df[~df.index.isin(selected_indices)]

    return subset_df, remaining_df


def train_xgboost(X_train, y_train, X_test, y_test, n_trials=50, seed=42):
    
    # class_counts = y_train.value_counts()
    # minority_class = class_counts.idxmin()
    # majority_class = class_counts.idxmax()

    # scale_pos_weight = class_counts[majority_class] / class_counts[minority_class]
    # print(f"\nClass ratio - {minority_class}: {class_counts[minority_class]}, "
    #       f"{majority_class}: {class_counts[majority_class]}, "
    #       f"scale_pos_weight: {scale_pos_weight:.2f}")
    
    def objective(trial):
        param = {
            'objective': 'multi:softprob',  # o 'multi:softprob' para obtener probabilidades
            'num_class': 4,
            'eval_metric':'mlogloss',
            'booster': trial.suggest_categorical('booster', ['gbtree', 'dart']),
            'lambda': trial.suggest_float('lambda', 1e-8, 1.0, log=True),
            'alpha': trial.suggest_float('alpha', 1e-8, 1.0, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 9),
            'eta': trial.suggest_float('eta', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            #'scale_pos_weight': trial.suggest_float('scale_pos_weight', 1, 10),
            # 'tree_method': 'hist',
            # 'scale_pos_weight': trial.suggest_float(
            #     'scale_pos_weight',
            #     max(scale_pos_weight*0.5, 1),
            #     scale_pos_weight*2
            # ),
            'tree_method': 'hist',  # Método optimizado para CPU
            'n_jobs': -1,  # Usar 4 núcleos de CPU # Forzar uso de CPU
            'seed': seed,
            'max_bin': 256,  # Reducir para ahorrar memori
            # 'device': 'cuda',
            # #'n_jobs': 4,
            # 'seed': seed,
            # 'tree_method': 'hist',  
            #'device': 'cuda'  # Usa todas las GPUs disponibles
            # 'predictor': 'gpu_predictor',
            # 'sampling_method': 'gradient_based',
            
            # Opcionales (optimización multi-GPU)
            # 'n_gpus': 2,  # Número exacto de GPUs (opcional)
            # 'max_bin': 256,  # Reduce para más velocidad
            # 'single_precision_histogram': True,  # float32 en lugar de float6
            }
        
        dtrain = xgb.DMatrix(X_train, label=y_train)
        dvalid = xgb.DMatrix(X_test, label=y_test)
        
        pruning_callback = optuna.integration.XGBoostPruningCallback(trial, 'validation-mlogloss')
        
        model = xgb.train(
            param, 
            dtrain,
            evals=[(dvalid, "validation")],
            num_boost_round=1000,
            early_stopping_rounds=50,
            verbose_eval=False,
            callbacks=[pruning_callback]
        )
        
        preds = model.predict(dvalid)
        pred_labels = preds.argmax(axis=1)
       
        # Guardar el log loss y el mejor modelo
        accuracy = accuracy_score(y_test, pred_labels)
        trial.set_user_attr('log_loss', log_loss(y_test, preds))
        trial.set_user_attr('accuracy', accuracy_score(y_test, pred_labels))


        model.save_model("best_xgboost_model.json")
        trial.set_user_attr('best_model_path', "best_xgboost_model.json")
        # trial.set_user_attr('best_model', model.save_raw(raw_format='ubj'))

        return accuracy

    # Optimización con Optuna
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction='maximize', sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    # Cargar mejor modelo
    best_model = xgb.Booster()
    best_model.load_model(study.best_trial.user_attrs['best_model_path'])

    # Evaluación en conjunto de test
    def evaluate_model(model, X, y, set_name):
        dmat = xgb.DMatrix(X)
        probs = model.predict(dmat)
        preds = probs.argmax(axis=1)
        
        print("\n" + "="*50)
        print(f"Evaluación en {set_name}")
        print("="*50)
        print(f"ROC AUC (OvR): {roc_auc_score(y, probs, multi_class='ovr'):.4f}")
        print(f"Accuracy: {accuracy_score(y, preds):.4f}")
        print(f"Log Loss: {log_loss(y, probs):.4f}")
        print(f"Precision (weighted): {precision_score(y, preds, average='weighted'):.4f}")
        print(f"Recall (weighted): {recall_score(y, preds, average='weighted'):.4f}")
        print(f"F1-Score (weighted): {f1_score(y, preds, average='weighted'):.4f}")
        
        print("\nMatriz de Confusión:")
        print(confusion_matrix(y, preds))
        
        print("\nReporte de Clasificación:")
        print(classification_report(y, preds, target_names=[
            'TUMOR FREE FEMALE', 'WITH TUMOR FEMALE',
            'TUMOR FREE MALE', 'WITH TUMOR MALE'
        ]))

    # Evaluar en todos los conjuntos
    evaluate_model(best_model, X_train, y_train, "Training")
    #evaluate_model(best_model, X_val, y_val, "Validation")
    evaluate_model(best_model, X_test, y_test, "Test")

    # Feature importance
    print("\nImportancia de características:")
    importance = best_model.get_score(importance_type='weight')
    for feat, score in sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"{feat}: {score}")

    # print(X_test)
    # 
    # 
    # print("\nComputing SHAP values...")
    # n_components = X_test.shape[1]
    # feature_names = [f"PC{i+1}" for i in range(n_components)]
    # X_test_df = pd.DataFrame(X_test, columns=feature_names)  # Convertir a DataFrame

    # # 2. Crear el explainer (para multiclase, SHAP maneja automáticamente los valores por clase)
    # explainer = shap.Explainer(best_model)
    # shap_values = explainer(X_test_df)  # Usar el DataFrame, no el array NumPy

    # # 3. Generar el summary plot para multiclase
    # plt.figure()

    # # Opción 1: Resumen global (promedia el impacto de características por clase)
    # shap.summary_plot(shap_values, X_test_df, show=False)

    # plt.savefig('../results/6.ml_guillermo2/TCGA_all_cancers_only_patients_with_two_samples/auc/gender/shap_summary.png', dpi=300, bbox_inches='tight')
    # plt.close()
    
    return best_model, study
    
    # print("\n" + "="*50)
    # print("=== Reporte Final del Modelo ===")
    # print("="*50)
    
    # preds = final_model.predict_proba(X_valid)[:, 1]
    # pred_labels = (preds > 0.5).astype(int)

    # print(f"\nROC AUC: {roc_auc_score(y_valid, preds):.4f}")
    # print(f"Accuracy: {accuracy_score(y_valid, pred_labels):.4f}")
    # print(f"Precision: {precision_score(y_valid, pred_labels):.4f}")
    # print(f"Recall/Sensitivity: {recall_score(y_valid, pred_labels):.4f}")
    # print(f"F1 Score: {f1_score(y_valid, pred_labels):.4f}")

    
    # # print("\nMatriz de Confusión:")
    # # print(confusion_matrix(y_valid, pred_labels))
    
    # unique, counts = np.unique(y_valid, return_counts=True)
    # print(f"\nClass Distribution: {dict(zip(unique, counts))}")
    
    # print("\nClassification Report:")
    # print(classification_report(y_valid, pred_labels, target_names=['TUMOR FREE', 'WITH TUMOR']))

    
    # return final_model, study, explainer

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


    # Preprocessing: Cancer selection
    #-------------------------------------------------

    # # Select samples from KIRC
    # kirc_info_df = info_df.loc[info_df['cancer type abbreviation']=='KIRC']

    # List of cancer samples
    cancer_columns = ["sample"] + info_df["sample"].tolist()

    # Check common columns
    common_columns = [col for col in cancer_columns if col in counts_df.columns]
    
    # Select cancer counts
    cancer_norm_counts_df = counts_df[common_columns]

     # Select cancer counts
    cancer_source_df = source_df.loc[source_df['sample'].isin(common_columns)]

    # Select common samples with counts
    cancer_info_df = info_df.loc[info_df["sample"].isin(cancer_norm_counts_df.columns)]


    
    # Preprocessing: Format Tissue Source and gene index
    #-------------------------------------------------

    # Subset cancer metadata
    subset_cancer_info_df = cancer_info_df[["sample", "_PATIENT", "gender", "tumor_status"]].copy()
    subset_cancer_source_df = cancer_source_df[["sample", "sample_type"]].copy()
    subset_cancer_source_df = subset_cancer_source_df.loc[subset_cancer_source_df["sample_type"].isin(["Primary Tumor","Solid Tissue Normal"])]

    # Map names
    rename_dict = {
        "Primary Tumor": "WITH TUMOR",
        # "Additional - New Primary": "WITH TUMOR",
        "Solid Tissue Normal": "TUMOR FREE",
        # "Metastatic": "WITH TUMOR",
        # "Recurrent Tumor": "WITH TUMOR",
        # "Additional Metastatic": "WITH TUMOR",
        # "Primary Blood Derived Cancer - Peripheral Blood": "WITH TUMOR"
    }

    # Apply change using .loc to avoid SettingWithCopyWarning
    subset_cancer_source_df.loc[:, "sample_type"] = subset_cancer_source_df["sample_type"].replace(rename_dict)

    # Merge data
    new_cancer_info_df = pd.merge(subset_cancer_info_df, subset_cancer_source_df, on="sample", how="inner")

    # Setting genes as index
    subset_cancer_norm_counts_df = cancer_norm_counts_df.copy()
    subset_cancer_norm_counts_df['genes'] = subset_cancer_norm_counts_df["sample"].tolist()
    subset_cancer_norm_counts_df.set_index('genes', inplace=True)
    new_cancer_norm_counts_df = subset_cancer_norm_counts_df.iloc[:, 1:]


    # Preprocessing: Remove duplicates
    #-------------------------------------------------

    # Count duplicated samples
    num_dups_counts = new_cancer_norm_counts_df.index.duplicated().sum()
    num_dups_info = new_cancer_info_df.duplicated(subset=['sample']).sum() 
 
    # Remove duplicated samples
    nodups_cancer_counts_df = new_cancer_norm_counts_df[~new_cancer_norm_counts_df.index.duplicated(keep='first')]
    nodups_cancer_info_df = new_cancer_info_df.drop_duplicates(subset=['sample'])      

    
    print(f"-----------------------------------")
    print(f"[ PREPROCESSING: Remove duplicates ] Removing duplicated sample entires")
    print(f"  - Duplicados eliminados en info_df: {num_dups_info}")
    print(f"  - Duplicados eliminados en counts_df (genes): {num_dups_counts}")
    print(f"-----------------------------------\n")


    # Preprocessing: Remove genes with 20% > NaNs/0s
    #-------------------------------------------------
    
    # Infer NaNs as 0 
    nodups_cancer_counts_df = nodups_cancer_counts_df.apply(lambda x: x.fillna(0), axis=1)
    percent_0_per_gene = (nodups_cancer_counts_df.eq(0).sum(axis=1) / nodups_cancer_counts_df.shape[1]) * 100

    # Plot 0s percentage expresssion 
    plt.figure(figsize=(8, 5))
    plt.hist((nodups_cancer_counts_df.eq(0).sum(axis=1) / nodups_cancer_counts_df.shape[1]) * 100, bins=100, edgecolor='black', alpha=0.7)
    plt.xlabel('0/NaNs Percentage by gene')
    plt.ylabel('Frecuency')
    plt.title('Distribution of the percentage of zeros by gene')
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.show()
    plt.savefig('../results/6.ml_guillermo2/TCGA_all_cancers_only_patients_with_two_samples/auc/gender/Mean_distribution_0s_percentage_by_gene.png', dpi=300, bbox_inches='tight')
    plt.close()


    # Filter genes with > 90% 0s
    percent_expression_threshold = 90
    genes_with_mostly_0s = (percent_0_per_gene > percent_expression_threshold)
    cancer_counts_df_without_0s = nodups_cancer_counts_df[~genes_with_mostly_0s]

    # Plot 0s percentage expresssion 
    plt.figure(figsize=(8, 5))
    plt.hist((cancer_counts_df_without_0s.eq(0).sum(axis=1) / cancer_counts_df_without_0s.shape[1]) * 100, bins=100, edgecolor='black', alpha=0.7)
    plt.xlabel('0/NaNs Percentage by gene')
    plt.ylabel('Frecuency')
    plt.title('Distribution of the percentage of zeros by gene')
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.show()
    plt.savefig('../results/6.ml_guillermo2/TCGA_all_cancers_only_patients_with_two_samples/auc/gender/Mean_distribution_0s_percentage_by_gene.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"-----------------------------------")
    print(f"[ PREPROCESSING: Removing 0 expression ] Removing not detected expression genes ({percent_expression_threshold}% of 0/NaNs): {cancer_counts_df_without_0s.shape[0]}-{genes_with_mostly_0s.sum()} = {cancer_counts_df_without_0s.shape[0]}")
    print(f"-----------------------------------\n")


    # # Preprocessing: Removing not presented genes in most of samples
    # #-------------------------------------------------

    # # Set the log-scale threshold corresponding to TPM >= 0.1.
    # log_threshold = np.log(1.1)  # ~0.0953

    # # Define the minimum fraction of samples that must meet the threshold.
    # min_fraction = 0.2
    # min_samples = round(min_fraction * cancer_counts_df_without_0s.shape[1])

    # # For each gene (row), count how many samples have expression >= log_threshold.
    # min_expressed_genes = (cancer_counts_df_without_0s >= log_threshold).sum(axis=1) >= min_samples
    
    # # Filter the DataFrame to keep only genes that pass the filter.
    # min_expression_genes_df = cancer_counts_df_without_0s.loc[min_expressed_genes]

    # # Calculate the number of genes that do not pass the filter.
    # genes_removed = cancer_counts_df_without_0s.shape[0] - min_expressed_genes.sum()


    # print(f"-----------------------------------")
    # print(f"[ PREPROCESSING: Removing not presented genes in most of samples ] Number of genes after filtering: {cancer_counts_df_without_0s.shape[0]}-{genes_removed} = {min_expression_genes_df.shape[0]}")
    # print(f"-----------------------------------\n")


    # # Preprocessing: Removing low expression mean genes
    # #-------------------------------------------------

    # # Gene expression mean
    # mean_expression = min_expression_genes_df.mean(axis=1)
   
    # # Threshold based on mean (e.g., bottom 20%)  
    # low_expression_threshold = np.percentile(min_expression_genes_df, 20)

    # # Plot mean
    # plt.figure(figsize=(8, 5))
    # ax = sns.histplot(mean_expression, kde=True, bins=50, color='gray', alpha=0.6)
    # ax.axvline(low_expression_threshold, color='red', linestyle='--', linewidth=1.5,label=f"Umbral (20% inferior): {low_expression_threshold:.2f}")
    # plt.xlabel("Mean expression log(norm_counts + 1)")
    # plt.ylabel("Density")
    # plt.title("Mean expression distribution by gene")
    # plt.show()
    # plt.savefig('../results/6.ml_guillermo2/Mean_distribution_by_gene.png', dpi=300, bbox_inches='tight')
    # plt.close()

    # # 
    # high_expression_genes = mean_expression >= low_expression_threshold
    # high_expression_genes_df = min_expression_genes_df[high_expression_genes]
    
    # # Calculate the number of genes that do not pass the filter.
    # genes_removed = min_expression_genes_df.shape[0] - high_expression_genes.sum()


    # print(f"-----------------------------------")
    # print(f"[ PREPROCESSING: Removing low expression mean genes ] Number of genes after filtering: {min_expression_genes_df.shape[0]}-{genes_removed} = {high_expression_genes_df.shape[0]}")
    # print(f"-----------------------------------\n")


    # # Preprocessing: Removing low expression variance genes
    # #-------------------------------------------------

    # # Gene expression variance
    # gene_variance = high_expression_genes_df.var(axis=1)

    # # Threshold based on variance (e.g., bottom 20%)
    # low_variance_threshold = np.percentile(gene_variance, 20)


    # high_var_genes = gene_variance >= low_variance_threshold 
    # high_var_genes_df = high_expression_genes_df[high_var_genes]  

    # # Calculate the number of genes that do not pass the filter.
    # genes_removed = high_expression_genes_df.shape[0] - high_var_genes.sum()


    # print(f"-----------------------------------")
    # print(f"[ PREPROCESSING: Removing low expression variance genes ] Number of genes after filtering: {high_expression_genes_df.shape[0]}-{genes_removed} = {high_var_genes_df.shape[0]}")
    # print(f"-----------------------------------\n")

    high_var_genes_df = cancer_counts_df_without_0s

    # GOLD STANDARD (GS)
    #-------------------------------------------------

    # print(high_var_genes_df)
    # print(nodups_cancer_info_df)

    # Count how many samples has each patient
    sample_counts = nodups_cancer_info_df["_PATIENT"].value_counts()
  
    # Get patients with more than one sample
    multiple_samples_patients = sample_counts[sample_counts > 1].index
    patients_with_multiple_samples = nodups_cancer_info_df[nodups_cancer_info_df["_PATIENT"].isin(multiple_samples_patients)]
    multi_sample_means = high_var_genes_df[patients_with_multiple_samples['sample'].tolist()].mean(axis=1)

    plt.figure(figsize=(8, 5))
    sns.histplot(multi_sample_means, kde=True, bins=50, color='grey', alpha=0.6)
    plt.title('Distribution of mean gene expression in patients with single sample')
    plt.xlabel('EDistribution of mean gene expression in patients with single sample', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.savefig('../results/6.ml_guillermo2/TCGA_all_cancers_only_patients_with_two_samples/auc/gender/Mean_distribution_multiple_samples_GS.png', dpi=300, bbox_inches='tight')
    plt.close()


    # print(source_df.loc[source_df['sample'].isin(['TCGA-DV-A4W0-05'])])
    # print(source_df.loc[source_df['sample'].isin(['TCGA-DV-A4W0-01'])])
    
    # Get patients with only one sample
    single_sample_patients = sample_counts[sample_counts == 1].index
    patients_with_one_sample = nodups_cancer_info_df[nodups_cancer_info_df["_PATIENT"].isin(single_sample_patients)]
    single_sample_means = high_var_genes_df[patients_with_one_sample['sample'].tolist()].mean(axis=1)

    plt.figure(figsize=(8, 5))
    sns.histplot(single_sample_means, kde=True, bins=50, color='grey', alpha=0.6)
    plt.title('Distribution of mean gene expression in patients with single sample')
    plt.xlabel('Distribution of mean gene expression in patients with single sample')
    plt.ylabel('Density')
    plt.savefig('../results/6.ml_guillermo2/TCGA_all_cancers_only_patients_with_two_samples/auc/gender/Mean_distribution_single_sample_GS.png', dpi=300, bbox_inches='tight')
    plt.close()


    # Make Gold standard with patients with more than one sample. 
    patients_for_gs, patients_with_two_samples = create_gold_standard(patients_with_multiple_samples, "gender", "sample_type", 20)

    #
    norm_counts_for_gs = high_var_genes_df[patients_for_gs['sample'].tolist()]
    norm_counts_with_two_samples = high_var_genes_df[patients_with_two_samples['sample'].tolist()]
    norm_counts_with_one_sample = high_var_genes_df[patients_with_one_sample['sample'].tolist()]


    # COMBINE DATASETS
    #-------------------------------------------------

    # Gold Standard
    # patients_for_gs

    # Relation between samples and categories
    sample2category = dict(zip(patients_for_gs['sample'], patients_for_gs["sample_type"]))
    sample2gender = dict(zip(patients_for_gs['sample'], patients_for_gs["gender"]))
    #
    transposed_norm_counts_for_gs = norm_counts_for_gs.transpose()

    #
    transposed_norm_counts_for_gs['Target'] = transposed_norm_counts_for_gs.index.map(sample2category)
    transposed_norm_counts_for_gs['Gender'] = transposed_norm_counts_for_gs.index.map(sample2gender)
    transposed_norm_counts_for_gs['Target'] = transposed_norm_counts_for_gs['Target'] + ' ' + transposed_norm_counts_for_gs['Gender']
   
    # 
    transposed_norm_counts_for_gs.index.name = "sample"

    # Paso 3: Guardar el DataFrame en un archivo CSV
    transposed_norm_counts_for_gs.to_csv('../results/6.ml_guillermo2/TCGA_all_cancers_only_patients_with_two_samples/auc/gender/gs_original.csv', sep=";", index=True)
    transposed_norm_counts_for_gs.drop(columns=['Gender'], inplace=True)


    # # Rest of patients with two samples
    # patients_with_two_samples

    sample2category = dict(zip(patients_with_two_samples['sample'], patients_with_two_samples["sample_type"]))
    sample2gender = dict(zip(patients_with_two_samples['sample'], patients_with_two_samples["gender"]))
    #
    transposed_norm_counts_with_two_samples = norm_counts_with_two_samples.transpose()

    #
    transposed_norm_counts_with_two_samples['Target'] = transposed_norm_counts_with_two_samples.index.map(sample2category)
    transposed_norm_counts_with_two_samples['Gender'] = transposed_norm_counts_with_two_samples.index.map(sample2gender)
    transposed_norm_counts_with_two_samples['Target'] = transposed_norm_counts_with_two_samples['Target'] + ' ' + transposed_norm_counts_with_two_samples['Gender']
    # 
    transposed_norm_counts_with_two_samples.index.name = "sample"
    transposed_norm_counts_with_two_samples.drop(columns=['Gender'], inplace=True)


    # # Patientes with one sample
    # patients_with_one_sample

    sample2category = dict(zip(patients_with_one_sample['sample'], patients_with_one_sample["sample_type"]))
    sample2gender = dict(zip(patients_with_one_sample['sample'], patients_with_one_sample["gender"]))
    #
    transposed_norm_counts_with_one_sample = norm_counts_with_one_sample.transpose()

    #
    transposed_norm_counts_with_one_sample['Target'] = transposed_norm_counts_with_one_sample.index.map(sample2category)
    transposed_norm_counts_with_one_sample['Gender'] = transposed_norm_counts_with_one_sample.index.map(sample2gender)
    transposed_norm_counts_with_one_sample['Target'] = transposed_norm_counts_with_one_sample['Target'] + ' ' + transposed_norm_counts_with_one_sample['Gender']

    # 
    transposed_norm_counts_with_one_sample.index.name = "sample"
    transposed_norm_counts_with_one_sample.drop(columns=['Gender'], inplace=True)


    # PCA Distribution
    #-------------------------------------------------
    sample2category = dict(zip(nodups_cancer_info_df['sample'],nodups_cancer_info_df["sample_type"]))
    sample2study = dict(zip(nodups_cancer_info_df['sample'], nodups_cancer_info_df["gender"]))
    transposed_cancer_counts_df_without_0s = cancer_counts_df_without_0s.transpose()
    transposed_cancer_counts_df_without_0s['Target'] = transposed_cancer_counts_df_without_0s.index.map(sample2category)
    transposed_cancer_counts_df_without_0s['Sex'] = transposed_cancer_counts_df_without_0s.index.map(sample2study)
    transposed_cancer_counts_df_without_0s.index.name = "sample"

    
    # Escalar los datos antes del PCA
    data_for_pca = transposed_cancer_counts_df_without_0s.drop(columns=["Target", "Sex"])
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data_for_pca)

    # PCA con 2 componentes
    pca_2 = PCA(n_components=2)
    pca_results_2 = pca_2.fit_transform(scaled_data)
    pca_df_2 = pd.DataFrame(pca_results_2, columns=["PC1", "PC2"], index=transposed_cancer_counts_df_without_0s.index)
    pca_df_2["Sex"] = transposed_cancer_counts_df_without_0s["Sex"]
    pca_df_2["Target"] = transposed_cancer_counts_df_without_0s["Target"]

    # PCA con 3 componentes
    pca_3 = PCA(n_components=3)
    pca_results_3 = pca_3.fit_transform(scaled_data)
    pca_df_3 = pd.DataFrame(pca_results_3, columns=["PC1", "PC2", "PC3"], index=transposed_cancer_counts_df_without_0s.index)
    pca_df_3["Sex"] = transposed_cancer_counts_df_without_0s["Sex"]
    pca_df_3["Target"] = transposed_cancer_counts_df_without_0s["Target"]

    # Crear la figura para los 4 gráficos
    fig = plt.figure(figsize=(16, 12))

    # PCA (2D) - PC1 vs PC2 con Sex
    ax1 = fig.add_subplot(2, 2, 1)
    sns.scatterplot(data=pca_df_2, x="PC1", y="PC2", hue="Sex", palette="viridis", alpha=0.7, ax=ax1)
    ax1.set_title("PCA (2D): Batch Effect (Sex)")
    ax1.set_xlabel(f"PC1 ({pca_2.explained_variance_ratio_[0]*100:.2f}%)")
    ax1.set_ylabel(f"PC2 ({pca_2.explained_variance_ratio_[1]*100:.2f}%)")

    # PCA (2D) - PC1 vs PC2 con Target
    ax2 = fig.add_subplot(2, 2, 2)
    sns.scatterplot(data=pca_df_2, x="PC1", y="PC2", hue="Target", palette="Set2", alpha=0.7, ax=ax2)
    ax2.set_title("PCA (2D): Tumor vs No Tumor")
    ax2.set_xlabel(f"PC1 ({pca_2.explained_variance_ratio_[0]*100:.2f}%)")
    ax2.set_ylabel(f"PC2 ({pca_2.explained_variance_ratio_[1]*100:.2f}%)")

    # PCA (3D) - PC1 vs PC2 vs PC3 con Sex
    ax3 = fig.add_subplot(2, 2, 3, projection="3d")
    sc = ax3.scatter(pca_df_3["PC1"], pca_df_3["PC2"], pca_df_3["PC3"], c=pca_df_3["Sex"].astype("category").cat.codes, cmap="coolwarm", alpha=0.7)
    ax3.set_title("PCA (3D): Batch Effect (Sex)")
    ax3.set_xlabel(f"PC1 ({pca_3.explained_variance_ratio_[0]*100:.2f}%)")
    ax3.set_ylabel(f"PC2 ({pca_3.explained_variance_ratio_[1]*100:.2f}%)")
    ax3.set_zlabel(f"PC3 ({pca_3.explained_variance_ratio_[2]*100:.2f}%)")
    fig.colorbar(sc, ax=ax3, label="Sex")

    # PCA (3D) - PC1 vs PC2 vs PC3 con Target
    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    sc = ax4.scatter(pca_df_3["PC1"], pca_df_3["PC2"], pca_df_3["PC3"], c=pca_df_3["Target"].astype("category").cat.codes, cmap="Set2", alpha=0.7)
    ax4.set_title("PCA (3D): Tumor vs No Tumor")
    ax4.set_xlabel(f"PC1 ({pca_3.explained_variance_ratio_[0]*100:.2f}%)")
    ax4.set_ylabel(f"PC2 ({pca_3.explained_variance_ratio_[1]*100:.2f}%)")
    ax4.set_zlabel(f"PC3 ({pca_3.explained_variance_ratio_[2]*100:.2f}%)")
    fig.colorbar(sc, ax=ax4, label="Target")

    # Guardar y mostrar
    plt.tight_layout()
    plt.savefig('../results/6.ml_guillermo2/TCGA_all_cancers_only_patients_with_two_samples/auc/gender/pca_batch_effect_tcga.png', dpi=300, bbox_inches='tight')
    plt.show()


    # EXPLORATORY DATA ANALYSIS (EDA) 
    #-------------------------------------------------

    eda = ExploratioryDataAnalsys()

    save_dir = "../results/6.ml_guillermo2/TCGA_all_cancers_only_patients_with_two_samples/auc/gender/"

    # Histogramas
    eda.histogram(transposed_norm_counts_for_gs, "Target", "gs", save_dir)
    eda.histogram(transposed_norm_counts_with_two_samples, "Target", "multiple_samples", save_dir)
    eda.histogram(transposed_norm_counts_with_one_sample, "Target", "single_patients", save_dir)

    # Boxplots
    transposed_norm_counts_for_gs["maleMarker"] = transposed_norm_counts_for_gs["RPS4Y1"] +transposed_norm_counts_for_gs["EIF1AY"] +transposed_norm_counts_for_gs["DDX3Y"] +transposed_norm_counts_for_gs["KDM5D"]
    eda.boxplot(transposed_norm_counts_for_gs, 'Target', "XIST", "gs", save_dir)
    eda.boxplot(transposed_norm_counts_for_gs, 'Target', "maleMarker", "gs", save_dir)

    transposed_norm_counts_with_two_samples["maleMarker"] = transposed_norm_counts_with_two_samples["RPS4Y1"] +transposed_norm_counts_with_two_samples["EIF1AY"] +transposed_norm_counts_with_two_samples["DDX3Y"] +transposed_norm_counts_with_two_samples["KDM5D"]
    eda.boxplot(transposed_norm_counts_with_two_samples, 'Target', "XIST", "multiple_samples", save_dir)
    eda.boxplot(transposed_norm_counts_with_two_samples, 'Target', "maleMarker", "multiple_samples", save_dir)

    transposed_norm_counts_with_one_sample["maleMarker"] = transposed_norm_counts_with_one_sample["RPS4Y1"] +transposed_norm_counts_with_one_sample["EIF1AY"] +transposed_norm_counts_with_one_sample["DDX3Y"] +transposed_norm_counts_with_one_sample["KDM5D"]
    eda.boxplot(transposed_norm_counts_with_one_sample, 'Target', "XIST", "single_patients", save_dir)
    eda.boxplot(transposed_norm_counts_with_one_sample, 'Target', "maleMarker", "single_patients", save_dir)

    # Scatterplots
    eda.scatterplot(transposed_norm_counts_for_gs, 'Target', "maleMarker", "XIST", "gs")
    eda.scatterplot(transposed_norm_counts_with_two_samples, 'Target', "maleMarker", "XIST", "multiple_samples")
    eda.scatterplot(transposed_norm_counts_with_one_sample, 'Target', "maleMarker", "XIST", "single_patients")

   


    # FILTER GENES
    #-------------------------------------------------

    # Gold Standard
    sample2category = dict(zip(patients_for_gs['sample'], patients_for_gs["gender"]))
    transposed_norm_counts_for_gs['gender'] = transposed_norm_counts_for_gs.index.map(sample2category)

    # Get weird sexual transcript genes from genes for females
    female_index = transposed_norm_counts_for_gs[transposed_norm_counts_for_gs['gender'] == "FEMALE"].index.tolist()
    weird_females = transposed_norm_counts_for_gs.loc[transposed_norm_counts_for_gs.index.isin(female_index) & 
        (transposed_norm_counts_for_gs['XIST'] < transposed_norm_counts_for_gs['RPS4Y1']) & 
        (transposed_norm_counts_for_gs['XIST'] < transposed_norm_counts_for_gs['EIF1AY']) & 
        (transposed_norm_counts_for_gs['XIST'] < transposed_norm_counts_for_gs['DDX3Y']) & 
        (transposed_norm_counts_for_gs['XIST'] < transposed_norm_counts_for_gs['KDM5D'])
    ]

    # Get weird sexual transcript genes from genes for males
    male_index = transposed_norm_counts_for_gs[transposed_norm_counts_for_gs['gender'] == "MALE"].index.tolist()
    weird_males = transposed_norm_counts_for_gs.loc[transposed_norm_counts_for_gs.index.isin(male_index) & 
        (
            (transposed_norm_counts_for_gs['XIST'] > transposed_norm_counts_for_gs['RPS4Y1']) & 
            (transposed_norm_counts_for_gs['XIST'] > transposed_norm_counts_for_gs['EIF1AY']) & 
            (transposed_norm_counts_for_gs['XIST'] > transposed_norm_counts_for_gs['DDX3Y']) & 
            (transposed_norm_counts_for_gs['XIST'] > transposed_norm_counts_for_gs['KDM5D']) 
        )
    ]

    #
    transposed_norm_counts_noweird_for_gs = transposed_norm_counts_for_gs.drop(weird_females.index).drop(weird_males.index)
    transposed_norm_counts_noweird_for_gs = transposed_norm_counts_noweird_for_gs.drop(columns=['maleMarker', 'gender'])



    # Rest of patients with two samples
    sample2category = dict(zip(patients_with_two_samples['sample'], patients_with_two_samples["gender"]))
    transposed_norm_counts_with_two_samples['gender'] = transposed_norm_counts_with_two_samples.index.map(sample2category)

    # Get weird sexual transcript genes from genes for females
    female_index = transposed_norm_counts_with_two_samples[transposed_norm_counts_with_two_samples['gender'] == "FEMALE"].index.tolist()
    weird_females = transposed_norm_counts_with_two_samples.loc[transposed_norm_counts_with_two_samples.index.isin(female_index) & 
        (transposed_norm_counts_with_two_samples['XIST'] < transposed_norm_counts_with_two_samples['RPS4Y1']) & 
        (transposed_norm_counts_with_two_samples['XIST'] < transposed_norm_counts_with_two_samples['EIF1AY']) & 
        (transposed_norm_counts_with_two_samples['XIST'] < transposed_norm_counts_with_two_samples['DDX3Y']) & 
        (transposed_norm_counts_with_two_samples['XIST'] < transposed_norm_counts_with_two_samples['KDM5D'])
    ]

    # Get weird sexual transcript genes from genes for males
    male_index = transposed_norm_counts_with_two_samples[transposed_norm_counts_with_two_samples['gender'] == "MALE"].index.tolist()
    weird_males = transposed_norm_counts_with_two_samples.loc[transposed_norm_counts_with_two_samples.index.isin(male_index) & 
        (
            (transposed_norm_counts_with_two_samples['XIST'] > transposed_norm_counts_with_two_samples['RPS4Y1']) & 
            (transposed_norm_counts_with_two_samples['XIST'] > transposed_norm_counts_with_two_samples['EIF1AY']) & 
            (transposed_norm_counts_with_two_samples['XIST'] > transposed_norm_counts_with_two_samples['DDX3Y']) & 
            (transposed_norm_counts_with_two_samples['XIST'] > transposed_norm_counts_with_two_samples['KDM5D']) 
        )
    ]

    #
    transposed_norm_counts_with_two_samples_noweird = transposed_norm_counts_with_two_samples.drop(weird_females.index).drop(weird_males.index)
    transposed_norm_counts_with_two_samples_noweird = transposed_norm_counts_with_two_samples_noweird.drop(columns=['maleMarker', 'gender'])



    # Patientes with one sample
    sample2category = dict(zip(patients_with_one_sample['sample'], patients_with_one_sample["gender"]))
    transposed_norm_counts_with_one_sample['gender'] = transposed_norm_counts_with_one_sample.index.map(sample2category)

    # Get weird sexual transcript genes from genes for females
    female_index = transposed_norm_counts_with_one_sample[transposed_norm_counts_with_one_sample['gender'] == "FEMALE"].index.tolist()
    weird_females = transposed_norm_counts_with_one_sample.loc[transposed_norm_counts_with_one_sample.index.isin(female_index) & 
        (transposed_norm_counts_with_one_sample['XIST'] < transposed_norm_counts_with_one_sample['RPS4Y1']) & 
        (transposed_norm_counts_with_one_sample['XIST'] < transposed_norm_counts_with_one_sample['EIF1AY']) & 
        (transposed_norm_counts_with_one_sample['XIST'] < transposed_norm_counts_with_one_sample['DDX3Y']) & 
        (transposed_norm_counts_with_one_sample['XIST'] < transposed_norm_counts_with_one_sample['KDM5D'])
    ]

    # Get weird sexual transcript genes from genes for males
    male_index = transposed_norm_counts_with_one_sample[transposed_norm_counts_with_one_sample['gender'] == "MALE"].index.tolist()
    weird_males = transposed_norm_counts_with_one_sample.loc[transposed_norm_counts_with_one_sample.index.isin(male_index) & 
        (
            (transposed_norm_counts_with_one_sample['XIST'] > transposed_norm_counts_with_one_sample['RPS4Y1']) & 
            (transposed_norm_counts_with_one_sample['XIST'] > transposed_norm_counts_with_one_sample['EIF1AY']) & 
            (transposed_norm_counts_with_one_sample['XIST'] > transposed_norm_counts_with_one_sample['DDX3Y']) & 
            (transposed_norm_counts_with_one_sample['XIST'] > transposed_norm_counts_with_one_sample['KDM5D']) 
        )
    ]

    #
    transposed_norm_counts_with_one_sample_noweird = transposed_norm_counts_with_one_sample.drop(weird_females.index).drop(weird_males.index)
    transposed_norm_counts_with_one_sample_noweird = transposed_norm_counts_with_one_sample_noweird.drop(columns=['maleMarker', 'gender'])



    # XGBOOST
    #-------------------------------------------------

    print("Init XGBoost model:")

    # Convert all float64 columns to numeric (GS)
    numeric_cols = transposed_norm_counts_noweird_for_gs.select_dtypes(include=['float64']).columns.tolist()
    transposed_norm_counts_noweird_for_gs[numeric_cols] = transposed_norm_counts_noweird_for_gs[numeric_cols].apply(pd.to_numeric, errors='coerce')

    # Convert all Object columns to categorical (GS)
    categorical_cols = transposed_norm_counts_noweird_for_gs.select_dtypes(include=['object']).columns.tolist()
    transposed_norm_counts_noweird_for_gs[categorical_cols] = transposed_norm_counts_noweird_for_gs[categorical_cols].astype('category')



    # Convert all float64 columns to numeric  
    numeric_cols = transposed_norm_counts_with_two_samples_noweird.select_dtypes(include=['float64']).columns.tolist()
    transposed_norm_counts_with_two_samples_noweird[numeric_cols] = transposed_norm_counts_with_two_samples_noweird[numeric_cols].apply(pd.to_numeric, errors='coerce')

    # Convert all Object columns to categorical  
    categorical_cols = transposed_norm_counts_with_two_samples_noweird.select_dtypes(include=['object']).columns.tolist()
    transposed_norm_counts_with_two_samples_noweird[categorical_cols] = transposed_norm_counts_with_two_samples_noweird[categorical_cols].astype('category')



    # Convert all float64 columns to numeric  
    numeric_cols = transposed_norm_counts_with_one_sample_noweird.select_dtypes(include=['float64']).columns.tolist()
    transposed_norm_counts_with_one_sample_noweird[numeric_cols] = transposed_norm_counts_with_one_sample_noweird[numeric_cols].apply(pd.to_numeric, errors='coerce')

    # Convert all Object columns to categorical  
    categorical_cols = transposed_norm_counts_with_one_sample_noweird.select_dtypes(include=['object']).columns.tolist()
    transposed_norm_counts_with_one_sample_noweird[categorical_cols] = transposed_norm_counts_with_one_sample_noweird[categorical_cols].astype('category')

    
    #
    X_two_samples = transposed_norm_counts_with_two_samples_noweird.drop(columns=['Target']) 
    Y_two_samples = transposed_norm_counts_with_two_samples_noweird['Target']

    X_one_sample = transposed_norm_counts_with_one_sample_noweird.drop(columns=['Target']) 
    Y_one_sample = transposed_norm_counts_with_one_sample_noweird['Target']

    X = pd.concat([X_two_samples, X_one_sample], axis=0)
    y = pd.concat([Y_two_samples, Y_one_sample], axis=0)

    print("Dimensiones originales:")
    print(f"X_two_samples: {X_two_samples.shape}, Y_two_samples: {Y_two_samples.shape}")
    print(f"X_one_sample: {X_one_sample.shape}, Y_one_sample: {Y_one_sample.shape}")


    print("\nDimensiones después de concatenar:")
    print(f"X: {X.shape}, y: {y.shape}")

    #
    X_train, X_test, Y_train, Y_test = train_test_split(
        X_two_samples, Y_two_samples, 
        test_size=0.2, 
        random_state=42, 
        stratify=Y_two_samples)



    sample2study = dict(zip(nodups_cancer_info_df['sample'], nodups_cancer_info_df["gender"]))
    df_train = pd.concat([pd.DataFrame(X_train, columns=X_two_samples.columns), Y_train], axis=1)
    df_train['Gender'] = df_train.index.map(sample2study)
    df_train.to_csv('../results/6.ml_guillermo2/TCGA_all_cancers_only_patients_with_two_samples/auc/gender/train.csv', sep=";", index=True)


    # X_train, X_test, Y_train, Y_test = train_test_split(
    #     X, y, 
    #     test_size=0.2, 
    #     random_state=42, 
    #     stratify=y)


    # 
    X_gs = transposed_norm_counts_noweird_for_gs.drop(columns=['Target']) 
    Y_gs = transposed_norm_counts_noweird_for_gs['Target']


    print(Y_train.value_counts())
    print(Y_test.value_counts())
    print(Y_gs.value_counts())

    #  Balanceo de clases

    # # (a) Calcular el peso de clases para XGBoost
    # scale_pos_weight = Y_train.value_counts()['WITH TUMOR'] / Y_train.value_counts()['TUMOR FREE']
    # print(f"Scale Pos Weight: {scale_pos_weight:.2f}")

    # Encoder
    # label_encoder = LabelEncoder()
    # Y_train_encoded = label_encoder.fit_transform(Y_train)
    # Y_gs_encoded = label_encoder.fit_transform(Y_gs)
    # Mapear los targets a valores binarios (por ejemplo, 0: TUMOR FREE, 1: WITH TUMOR)
    mapping = {
        'TUMOR FREE MALE': 0,
        'TUMOR FREE FEMALE': 1,
        'WITH TUMOR MALE': 2,
        'WITH TUMOR FEMALE': 3
    }

    # Aplicar el mapeo a las series de entrenamiento y prueba
    Y_train_encoded = Y_train.map(mapping)
    Y_test_encoded = Y_test.map(mapping)
    Y_gs_encoded = Y_gs.map(mapping)

    # Verificar valores únicos
    valores_unicos = set(Y_train_encoded.unique())
    assert valores_unicos == {0, 1, 2, 3}, f"Invalid errors: {valores_unicos}"


    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train) 
    X_test_scaled = scaler.transform(X_test)  # Use transform, not fit_transform
    X_gs_scaled = scaler.transform(X_gs)  

    # PCA on training data
    pca_full = PCA(random_state=42).fit(X_train_scaled)
    cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)

    # Plot cumulative variance (same as before)
    plt.figure(figsize=(8, 6))
    plt.plot(range(1, len(cumulative_variance)+1), cumulative_variance, marker='o', linestyle='--')
    plt.axhline(y=0.95, color='r', linestyle='--', label='95% Varianza')
    plt.xlabel('Number of Principal Components')
    plt.ylabel('Cumulative variance')
    plt.title('Cumulative variance vs Components')
    plt.legend()
    plt.show()
    plt.savefig('../results/6.ml_guillermo2/TCGA_all_cancers_only_patients_with_two_samples/auc/gender/Acumulative_Variance_vs_PCA.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Select number of components to retain 95% variance
    n_components = np.argmax(cumulative_variance >= 0.95) + 1

    # Fit PCA on training data and transform test and GS data
    pca = PCA(n_components=n_components, random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)  # Use transform here
    X_gs_pca = pca.transform(X_gs_scaled)

    print(f"Componentes seleccionados: {n_components}")
    print(f"Dimensión entrenamiento: {X_train_pca.shape}")
    print(f"Dimensión test: {X_test_pca.shape}")
    print(f"Dimensión GS: {X_gs_pca.shape}")

    # XGBoost
    xgb_model, study = train_xgboost(X_train_pca, Y_train_encoded, X_test_pca, Y_test_encoded)
    
    # Obtener probabilidades y predicciones CORREGIDO
    dgs = xgb.DMatrix(X_gs_pca)
    gs_preds_proba = xgb_model.predict(dgs)  # Probabilidades (shape: n_samples × 4)
    gs_preds = gs_preds_proba.argmax(axis=1)  # Clases predichas (0 a 3)

    # Calcular métricas (usar gs_preds y gs_preds_proba directamente)
    print("\n" + "="*50)
    print("Evaluación en Conjunto GS")
    print(f"ROC AUC (OvR): {roc_auc_score(Y_gs_encoded, gs_preds_proba, multi_class='ovr'):.4f}")
    print(f"Accuracy: {accuracy_score(Y_gs_encoded, gs_preds):.4f}")
    print(f"Log Loss: {log_loss(Y_gs_encoded, gs_preds_proba):.4f}")
    print(f"Precision (weighted): {precision_score(Y_gs_encoded, gs_preds, average='weighted'):.4f}")
    print(f"Recall (weighted): {recall_score(Y_gs_encoded, gs_preds, average='weighted'):.4f}")
    print(f"F1-Score (weighted): {f1_score(Y_gs_encoded, gs_preds, average='weighted'):.4f}")
    
    # # Matriz de confusión
    # print("\nMatriz de Confusión:")
    # print(confusion_matrix(Y_gs_encoded, gs_preds))

    # # Reporte de clasificación
    # print("\nReporte de Clasificación:")
    # print(classification_report(Y_gs_encoded, gs_preds, 
    #                         target_names=['TUMOR FREE FEMALE', 'WITH TUMOR FEMALE',
    #                                     'TUMOR FREE MALE', 'WITH TUMOR MALE']))

    # Confusion Matrix
    print("\nConfusion Matrix:")
    print(confusion_matrix(Y_gs_encoded, gs_preds))

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(Y_gs_encoded, gs_preds, target_names=['TUMOR FREE FEMALE', 'WITH TUMOR FEMALE', 'TUMOR FREE MALE', 'WITH TUMOR MALE']))

    # #
    # preds_gs = xgb_model.predict(X_gs_pca)
    # preds_gs_proba = xgb_model.predict_proba(X_gs_pca)[:, 1]  # Probabilidades para log loss

    # Calcular métricas
    accuracy = accuracy_score(Y_gs_encoded, gs_preds)
    logloss = log_loss(Y_gs_encoded, gs_preds_proba)
    

    # Mapeo inverso
    inverse_mapping = {
        0: 'TUMOR FREE MALE',
        1: 'TUMOR FREE FEMALE',
        2: 'WITH TUMOR MALE',
        3: 'WITH TUMOR FEMALE'
    }

    # 
    gs_results_df = pd.DataFrame({
        'Sample ID': Y_gs_encoded.index,  # Índice de las muestras
        'Original status': Y_gs_encoded.map(inverse_mapping),
        'Predicted status ':pd.Series(gs_preds, index=Y_gs_encoded.index).map(inverse_mapping),
        'Accuracy': accuracy,
        'Logloss': logloss
    })

    # Paso 3: Guardar el DataFrame en un archivo CSV
    gs_results_df.to_csv('../results/6.ml_guillermo2/TCGA_all_cancers_only_patients_with_two_samples/auc/gender/predicciones_gs.csv', sep=";", index=True)


    # NEW: Identificación de genes importantes en PC1
    #-------------------------------------------------    
    # Obtener nombres de genes originales (antes de PCA)
    gene_names = X_train.columns.tolist()  # Asumiendo que X_train es un DataFrame

    # Cargas de PCA para PC1 (primer componente)
    loadings = pca.components_[0]  # Shape: (n_genes,)

    # Seleccionar top 10 genes con mayor carga absoluta
    top_n = 50
    sorted_idx = np.argsort(np.abs(loadings))[::-1][:top_n]
    top_genes = [gene_names[i] for i in sorted_idx]
    top_loadings = loadings[sorted_idx]

    # Guardar resultados en CSV
    df_pc1 = pd.DataFrame({
        'Gen': top_genes,
        'Carga_PC1': top_loadings,
        'Carga_Absoluta': np.abs(top_loadings)
    })
    df_pc1.to_csv('../results/6.ml_guillermo2/TCGA_all_cancers_only_patients_with_two_samples/auc/gender/pc1_top_genes.csv', index=False)

    # Visualización
    plt.figure(figsize=(10, 6))
    plt.barh(top_genes, top_loadings, color='skyblue')
    plt.xlabel('Charge in PC1', fontsize=12)
    plt.ylabel('Gen', fontsize=12)
    plt.title('Top 10 Genes Contributing to PC1', fontsize=14)
    plt.gca().invert_yaxis()  # Gen más importante arriba
    plt.grid(axis='x', alpha=0.3)
    plt.savefig('../results/6.ml_guillermo2/TCGA_all_cancers_only_patients_with_two_samples/auc/gender/pc1_gene_loadings.png', 
                dpi=300, bbox_inches='tight')
    plt.close()

    print("\n=== Genes más importantes en PC1 ===")
    print(df_pc1[['Gen', 'Carga_PC1']].to_string(index=False))

    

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






#    # Determinar la cantidad de la clase minoritaria (asumiendo que 0 corresponde a "TUMOR FREE")
#     minority_count = np.sum(Y_train_encoded == 0)
#     # Definir que la clase mayoritaria (1) se recorte a, por ejemplo, el doble de la minoritaria.
#     desired_majority = 2 * minority_count

#     # (a) Undersampling: Recortar la clase mayoritaria
#     undersampler = RandomUnderSampler(sampling_strategy={1: minority_count}, random_state=42)
#     X_train_under, Y_train_under = undersampler.fit_resample(X_train_scaled, Y_train_encoded)

#     print("Después de undersampling:")
#     print(pd.Series(Y_train_under).value_counts())

#     # (b) Oversampling con SMOTE: Levantar la clase minoritaria hasta igualar la mayoritaria.
#     # En este caso, se generan muestras sintéticas para la clase 0 hasta tener 'desired_majority' muestras.
#     smote = SMOTE(sampling_strategy={1: desired_majority}, random_state=42)
#     X_train_bal, Y_train_bal = smote.fit_resample(X_train_under, Y_train_under)

#     print("Después de SMOTE:")
#     print(pd.Series(Y_train_bal).value_counts())

#     # --------------------------
#     # 6. Análisis de Varianza y PCA
#     # Se aplica PCA sobre el conjunto de entrenamiento balanceado.

#     # (a) Ajustar PCA completo para visualizar la varianza acumulada.
#     pca_full = PCA(random_state=42)
#     pca_full.fit(X_train_bal)

#     cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)
#     plt.figure(figsize=(8, 6))
#     plt.plot(range(1, len(cumulative_variance)+1), cumulative_variance, marker='o', linestyle='--')
#     plt.axhline(y=0.95, color='r', linestyle='--', label='95% Varianza')
#     plt.xlabel('Número de Componentes Principales')
#     plt.ylabel('Varianza Acumulada')
#     plt.title('Varianza Acumulada vs Componentes')
#     plt.legend()
#     plt.savefig('../results/6.ml_guillermo2/Acumulative_Variance_vs_PCA.png', dpi=300, bbox_inches='tight')
#     plt.show()
#     plt.close()

#     # (b) Seleccionar el número de componentes que retengan al menos el 95% de la varianza.
#     n_components = np.argmax(cumulative_variance >= 0.95) + 1
#     print(f"Componentes seleccionados: {n_components}")

#     # (c) Ajustar PCA con el número de componentes seleccionado y transformar los datos.
#     pca = PCA(n_components=n_components, random_state=42)
#     X_train_pca = pca.fit_transform(X_train_bal)
#     X_gs_pca = pca.transform(X_gs_scaled)  # Se usa GS escalado

#     print(f"Dimensión entrenamiento (PCA): {X_train_pca.shape}")
#     print(f"Dimensión GS (PCA): {X_gs_pca.shape}")
