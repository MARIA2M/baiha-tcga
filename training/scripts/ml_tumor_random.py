import os
import sys
import magic
import textwrap
import argparse

import numpy as np
import pandas as pd
import polars as pl

import seaborn as sns
import matplotlib.pyplot as plt

from scipy.stats import beta

from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import make_scorer, roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder, OrdinalEncoder
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV

from xgboost import XGBClassifier
from xgboost import plot_importance


from skopt import BayesSearchCV
from skopt.space import Real, Categorical, Integer


from processor import FileProcessor
from EDA import  ExploratioryDataAnalsys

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

    #  DATASET PREPARATION
    #-------------------------------------------------

    processor = FileProcessor()

    ## Step1: Detection and treatment of missing data: removing

    metrics = [eval_metric1, eval_metric2]

    nomissing_info_df = processor.clean_missingness(info_df, metrics)
    nomissing_counts_df = counts_df.dropna(axis=1)

    ##  Step2: Remove duplicates

    dups_cancer_info_df = nomissing_info_df.drop_duplicates(subset=['sample'])
    dups_cancer_counts_df = nomissing_counts_df.drop_duplicates(subset=['sample'])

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

    

    # GOLD STANDARD (GS)
    #-------------------------------------------------

    ## Step4: Create Gold Standard

    eda = ExploratioryDataAnalsys()

    # Subset cancer metadata
    subset_cancer_info_df = cancer_info_df[["sample", "_PATIENT"] + metrics]

    # Get Patients with more than one sample: 136 
    patients_higher_samples_df = subset_cancer_info_df.groupby("_PATIENT").filter(lambda x: len(x) > 1)

    # Max number of elements to create the GS: 18 TUMOR FREE FEMALE / 18 WITH TUMOR FEMALE
    max_entries_gs = eda.get_counts(patients_higher_samples_df,metrics).value_counts().values.min()

    # Create gold standard (info)
    gs_info_df = create_gold_standard(patients_higher_samples_df, eval_metric1, eval_metric2, max_entries_gs)
    
    # Remove gs from subset of metadata
    def_cancer_info_df = subset_cancer_info_df.drop(gs_info_df.index)

    # Create gold standard (counts)
    gs_cancer_counts_df = cancer_counts_df[["sample"] + gs_info_df["sample"].tolist()]

    # Filter samples in counts df
    def_cancer_counts_df = cancer_counts_df.drop(columns=gs_info_df["sample"].tolist())

    # Preserve patients with more than 2 samples for training
    pair_samples = def_cancer_info_df.groupby("_PATIENT").filter(lambda x: len(x) > 1)
    


    # COMBINE DATASETS
    #-------------------------------------------------

    ## Gold Standard

    gs_info_df['_'.join(metrics)] = eda.get_counts(cancer_info_df, metrics)
    
    sample2category = dict(zip(gs_info_df['sample'], gs_info_df[eval_metric1]))

    renamed_gs_counts_df = gs_cancer_counts_df.rename(columns=sample2category)

    transformed_gs_counts_df = renamed_gs_counts_df.set_index('sample').transpose()

    transformed_gs_counts_df[eval_metric1] = transformed_gs_counts_df.index

    em12_ml_gs_counts_df = transformed_gs_counts_df.reset_index(drop=True).set_index(gs_cancer_counts_df.columns[1:])

    print(em12_ml_gs_counts_df)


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
