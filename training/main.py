# -*- coding: utf-8 -*-

import os
import sys
# import math
# import magic
import textwrap
import argparse
import polars as pl
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.pipeline import Pipeline
from collections import Counter
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.preprocessing import MaxAbsScaler
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from processor import FileProcessor
from EDA import  ExploratioryDataAnalsys
from category_encoders.target_encoder import TargetEncoder
from xgboost import XGBClassifier
from xgboost import plot_importance
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from skopt import BayesSearchCV
from skopt.space import Real, Categorical, Integer
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
# import shap
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_curve, roc_auc_score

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
        if len(subset) >= max_entries:
            subset_sample = subset.sample(n=max_entries)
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

    processor = FileProcessor()

    eda = ExploratioryDataAnalsys()

    # DATASET PREPARATION
    #-------------------------------------------------

    ## Step1: Detection and treatment of missing data: removing

    metrics = [eval_metric1, eval_metric2]

    nomissing_info_df = processor.clean_missingness(info_df, metrics)
    nomissing_counts_df = counts_df.dropna(axis=1)

    ## Should I remove genes with all 0s?


    ##  Step2: Remove duplicates

    dups_cancer_info_df = nomissing_info_df.drop_duplicates(subset=['sample'])
    dups_cancer_counts_df = nomissing_counts_df.drop_duplicates(subset=['sample'])


    # dups_cancer_info_df = info_df.drop_duplicates(subset=['sample'])
    # dups_cancer_counts_df =  counts_df.drop_duplicates(subset=['sample'])
    


    ## Step3: Subset data from selected cancer

    # Select cancer subset
    cancer_info_df = dups_cancer_info_df.loc[dups_cancer_info_df["cancer type abbreviation"] == cancer_type]

    # List of cancer samples
    cancer_columns = ["sample"] + cancer_info_df["sample"].tolist()

    # Check comon columns
    common_columns = [col for col in cancer_columns if col in dups_cancer_counts_df.columns]
    
    # Select cancer counts
    cancer_counts_df = dups_cancer_counts_df[common_columns]

    # Select common samples with counts
    cancer_info_df = cancer_info_df.loc[info_df["sample"].isin(cancer_counts_df.columns)]

    
    # Create Gold Standard (GS)
    #-------------------------------------------------

    # Subset cancer metadata
    subset_cancer_info_df = cancer_info_df[["sample", "_PATIENT"] + metrics]

    # Get Patients with more than one sample
    patients_higher_samples_df = subset_cancer_info_df.groupby("_PATIENT").filter(lambda x: len(x) > 1)
    
    # Max number of elements to create the GS
    max_entries_gs = eda.get_counts(patients_higher_samples_df,metrics).value_counts().values.min()
    
    # Create gold standard (info)
    gs_info_df = create_gold_standard(patients_higher_samples_df, eval_metric1, eval_metric2, max_entries_gs)
    
    # Remove gs from subset of metadata
    def_cancer_info_df = subset_cancer_info_df.drop(gs_info_df.index)

    # Create gold standard (counts)
    gs_cancer_counts_df = cancer_counts_df[["sample"] + gs_info_df["sample"].tolist()]

    # Filter samples in counts df
    def_cancer_counts_df = cancer_counts_df.drop(columns=gs_info_df["sample"].tolist())

    # save gs_dfs


    # Combine datasets: eval_metric1 tumors
    #-------------------------------------------------

    #
    sample2category = dict(zip(def_cancer_info_df['sample'], def_cancer_info_df["tumor_status"]))

    #
    renamed_counts_df = def_cancer_counts_df.rename(columns=sample2category)

    #
    transformed_counts_df = renamed_counts_df.set_index('sample').transpose()

    #
    transformed_counts_df["tumor_status"] = transformed_counts_df.index

    #
    em1_counts_df = transformed_counts_df.reset_index(drop=True)
        
    print(em1_counts_df)


    # EXPLORATORY DATA ANALYSIS (EDA) tumors
    #-------------------------------------------------

    # # Descriptive analysis

    # Print Samples by metrics distributions
    eda.histogram(em1_counts_df, eval_metric1)

    # Print 10 fist genes (features) to check 0s distribution
    subset_em1_counts_df = em1_counts_df.iloc[:, 1:11]
    eda.multiple_histograms(subset_em1_counts_df)

    # # Identification of atypical data

    # Identification of atypical data
    em1_counts_df["tumorMarker"] = em1_counts_df["TCL6"] +em1_counts_df["FASLG"] +em1_counts_df["ABAT"] +em1_counts_df["ADCY2"] +em1_counts_df["TRPM8"] 

    # Distribution for eval_metric2 biomarkers
    eda.boxplot(em1_counts_df, eval_metric1, "tumorMarker")
    
    # # Distribution of eval_metric2
    # eda.scatterplot(em2_counts_df, eval_metric1, "tumorMarker", )
    
    # COMMENT: Identify markers for KIRC Tumors


    # MODEL TRAINING
    #-------------------------------------------------
    # Correlation of variables
    # em1_counts_df[eval_metric1] = em1_counts_df[eval_metric1].astype('category')

    # # Separar las características y la variable objetivo
    # X = em1_counts_df.drop(columns=[eval_metric1])  
    # y = em1_counts_df[eval_metric1]  

    # # PCA
    # eda.pca(X,y,eval_metric1)

    

    # # Correlation of variables


    # Combine datasets: eval_metric2 gender
    #-------------------------------------------------

    #
    sample2category = dict(zip(def_cancer_info_df['sample'], def_cancer_info_df["gender"]))

    #
    renamed_counts_df = def_cancer_counts_df.rename(columns=sample2category)

    #
    transformed_counts_df = renamed_counts_df.set_index('sample').transpose()

    #
    transformed_counts_df["gender"] = transformed_counts_df.index

    #
    em2_counts_df = transformed_counts_df.reset_index(drop=True)
        
    print(em2_counts_df)


    # EXPLORATORY DATA ANALYSIS (EDA) gender
    #-------------------------------------------------

    # # Descriptive analysis

    # Print Samples by metrics distributions
    eda.histogram(em2_counts_df, eval_metric2)

    # Print 10 fist genes (features) to check 0s distribution
    subset_em2_counts_df = em2_counts_df.iloc[:, 1:11]
    eda.multiple_histograms(subset_em2_counts_df)

    # Identification of atypical data
    em2_counts_df["maleMarker"] = em2_counts_df["RPS4Y1"] +em2_counts_df["EIF1AY"] +em2_counts_df["DDX3Y"] +em2_counts_df["KDM5D"]
    
    # Distribution for eval_metric2 biomarker
    eda.boxplot(em2_counts_df, eval_metric2, "XIST")

    # Distribution for eval_metric2 biomarkers
    eda.boxplot(em2_counts_df, eval_metric2, "maleMarker")
    
    # Distribution of eval_metric2
    eda.scatterplot(em2_counts_df, eval_metric2, "maleMarker", "XIST")


    # # Correlation of variables


    # MODEL TRAINING
    #-------------------------------------------------
    # Correlation of variables
    em2_counts_df[eval_metric2] = em2_counts_df[eval_metric2].astype('category')

    # 
    X = em2_counts_df.drop(columns=[eval_metric2,'maleMarker'])  
    y = em2_counts_df[eval_metric2]  

    le = LabelEncoder()
    y = le.fit_transform(y)

    # PCA
    # Normalización previa
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    #eda.pca(X_scaled,y,eval_metric2)

    # Split the data into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # Split the training set into training and validation sets
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.25)

    # Apply SMOTE in training (optional)
    smote = SMOTE()
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    
    #
    estimators = [
        ('encoder', TargetEncoder()),
        ('clf', XGBClassifier(renamed_state=8))
    ]

    pipe=Pipeline(steps=estimators)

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

    #
    opt = BayesSearchCV(pipe, search_space, cv=5, n_iter=30, scoring='roc_auc', random_state=8, verbose=3)

    # Train the model
    opt.fit(X_train_smote, y_train_smote)

    best_model = opt.best_estimator_
    print("Mejores hiperparámetros:", opt.best_params_)
    print("Mejor puntuación de CV (ROC AUC):", opt.best_score_)

    # Visualization of important caracteristics 
    xgb_model = best_model.named_steps['clf']
    plot_importance(xgb_model, max_num_features=10, importance_type='weight')
    plt.title('Importancia de Características en XGBoost')
    plt.show()

    # Validation evaluation
    y_val_pred = best_model.predict(X_val)
    print(classification_report(y_val, y_val_pred))
    print(confusion_matrix(y_val, y_val_pred))
    test_auc = roc_auc_score(y_test, y_test_pred)
    print("AUC en conjunto de prueba:", test_auc)

    # Test evaluation
    y_test_pred = best_model.predict(X_test)
    print("Evaluación en el conjunto de prueba:")
    print(classification_report(y_test, y_test_pred))
    print(confusion_matrix(y_test, y_test_pred))

    

    # # Interpretability with SHAP
    # explainer = shap.Explainer(xgb_model)
    # shap_values = explainer(X_val)
    # shap.summary_plot(shap_values, X_val, plot_type="bar")


    # Combine datasets: 
    #-------------------------------------------------

    #
    def_cancer_info_df['_'.join(metrics)] = eda.get_counts(cancer_info_df, metrics)

    #
    sample2category = dict(zip(def_cancer_info_df['sample'], def_cancer_info_df['_'.join(metrics)]))

    #
    renamed_counts_df = def_cancer_counts_df.rename(columns=sample2category)

    #
    transformed_counts_df = renamed_counts_df.set_index('sample').transpose()

    #
    transformed_counts_df['_'.join(metrics)] = transformed_counts_df.index

    #
    em12_ml_counts_df = transformed_counts_df.reset_index(drop=True)

    print(em12_ml_counts_df)

    # EXPLORATORY DATA ANALYSIS (EDA) 
    #-------------------------------------------------

    # # Descriptive analysis

    # Print Samples by metrics distributions
    eda.histogram(em12_ml_counts_df, '_'.join(metrics))

    # Print 10 fist genes (features) to check 0s distribution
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

    
    # Correlation of variables
    

    # MODEL TRAINING
    #-------------------------------------------------

    # Correlation of variables
    em12_ml_counts_df['_'.join(metrics)] = em12_ml_counts_df['_'.join(metrics)].astype('category')

    # Separar las características y la variable objetivo
    X = em12_ml_counts_df.drop(columns=['_'.join(metrics)])  
    y = em12_ml_counts_df['_'.join(metrics)]  

    # PCA
    eda.pca(X,y,'_'.join(metrics))


    # # # Normalizar los datos
    # # scaler = StandardScaler()
    # # X_scaled = scaler.fit_transform(X)
    # pipeline = Pipeline([
    # ('smote', SMOTE(random_state=42)),  # Paso de sobremuestreo
    # ('classifier', RandomForestClassifier(random_state=42))  # Clasificador
    # ])

    # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5)  

    


    # Cross-validation
    #-------------------------------------------------



    # Feature Selection and Dimensonality Reduction
    #-------------------------------------------------


    # Evaluation
    #-------------------------------------------------
    
    
    # #
    # processor = FileProcessor()

    # #
    # cancer = Cancer(cancer_type)
    
    # # step 1: Data preprocessing 
    # # ---------------------------------------

    # kirc_metadata = cancer.filter_type_selection(info_df)
    # cancer.get_gender_counts(kirc_metadata, evaluation_metric)

    # # Filtering missingness
    # kirc_metadata = processor.clean_missingness(kirc_metadata, evaluation_metric)
    # test = cancer.get_gender_counts(kirc_metadata, evaluation_metric)


    # common_metadata = kirc_metadata.filter(kirc_metadata['sample'].is_in(counts_df.columns))
    # common_counts = counts_df.select(['sample'] + common_metadata['sample'].to_list())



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
        if not args.metadata in os.listdir("."):
            print(f"Error with: {args.rnaseq}")
            sys.exit(1)
        else:
            parquet_rnaseq = processor.covert2parquet(args.rnaseq)
            normalized_counts = pl.read_parquet(parquet_rnaseq).to_pandas()
            
    if args.metadata:
        if not args.metadata in os.listdir("."):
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





#em12_ml_counts_df["maleMarker"] = em12_ml_counts_df["RPS4Y1"] +em12_ml_counts_df["EIF1AY"] +em12_ml_counts_df["DDX3Y"] +em12_ml_counts_df["KDM5D"]

    # print(em12_ml_counts_df["maleMarker"] )
    # sns.boxplot(x="tumor_status_gender", y="XIST", data=em12_ml_counts_df)
    # plt.show()
    # sns.boxplot(x="tumor_status_gender", y="maleMarker", data=em12_ml_counts_df)
    # plt.show()
    # sns.scatterplot(x="XIST", y="maleMarker", data=em12_ml_counts_df, hue="tumor_status_gender")
    # plt.show()    
    