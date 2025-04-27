import os
import sys
import textwrap
import argparse

import numpy as np
import pandas as pd
import polars as pl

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
    Detected {len(cancer_info_df['sample'])} sampeles for {cancer_type}
    """))


    # GOLD STANDARD (GS)
    #-------------------------------------------------

    eda = ExploratioryDataAnalsys()

    # Subset cancer metadata
    subset_cancer_info_df = cancer_info_df[["sample", "_PATIENT"] + metrics]

    # Get patients with more than one sample: 136 
    patients_higher_samples_df = subset_cancer_info_df.groupby("_PATIENT").filter(lambda x: len(x) > 1)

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


     # # COMBINE DATASETS
    #-------------------------------------------------

    ## Gold Standard
    
    # Relation between samples and categories
    sample2category = dict(zip(gs_info_df['sample'], gs_info_df[eval_metric1]))

    # Rename columns from expression data
    renamed_gs_counts_df = gs_cancer_counts_df.rename(columns=sample2category)

    # Set genes as index and transpose genes and samples [columns: genes, index: metrics]
    transformed_gs_counts_df = renamed_gs_counts_df.set_index('sample').transpose()

    # Create future target column
    transformed_gs_counts_df[eval_metric1] = transformed_gs_counts_df.index

    # Set sample as index 
    em12_ml_gs_counts_df = transformed_gs_counts_df.reset_index(drop=True).set_index(gs_cancer_counts_df.columns[1:])
    print(em12_ml_gs_counts_df)
    # # save to csv
    # em12_ml_gs_counts_df.to_csv("./results_davide_meeting/causistica1/gs_tumor_not_gender_for_BAIHA.csv", sep=",", index=True, index_label="ID")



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
