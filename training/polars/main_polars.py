import os
import sys
import magic
import textwrap
import argparse
import polars as pl
import numpy as np
import pandas as pd
import seaborn as sns
from collections import Counter
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import MaxAbsScaler
from tcga_ml import TCGA_ML
from cancer import Cancer
from processor import FileProcessor
from EDA import  ExploratioryDataAnalsys

VERBOSE = True 


def run(info_df, counts_df, cancer_type, eval_metric1, eval_metric2):
    """ """

    # Dataset Preparation 
    #-------------------------------------------------

    processor = FileProcessor()

    ## Clean datasets
    clean_info_df = processor.clean_missingness(info_df, [eval_metric1, eval_metric2])
    clean_counts_df = counts_df.drop_nulls()


    ## Change sample -> genes
    renamed_count_df = clean_counts_df.rename({"sample": "genes"})


    ## Select Cancer type
    cancer_info_df = clean_info_df.filter(pl.col('cancer type abbreviation') == cancer_type) 

    ## Unify samples in info and counts
    cancer_samples = cancer_info_df["sample"].to_list()
    common_samples = ["genes"] + [sample for sample in clean_counts_df.columns if sample in cancer_samples]
    cancer_counts_df = renamed_count_df.select(common_samples)
    cancer_info_df = cancer_info_df.filter(pl.col("sample").is_in(cancer_counts_df.columns))

    ## Duplicated samples
    if not clean_info_df.filter(clean_info_df.select("sample").is_duplicated()).is_empty():        
        without_dup_samples_info_df = cancer_info_df
    else:
        without_dup_samples_info_df = cancer_info_df

    # TOD0: check column list of counts_df
    
    if not cancer_counts_df.filter(cancer_counts_df.select("genes").is_duplicated()).is_empty():

        ### List of duplicated genes
        dup_genes = cancer_counts_df.filter(cancer_counts_df.select("genes").is_duplicated())["genes"].to_list()
        
        ### Counts withour duplicated genes
        without_dup_genes_counts_df = cancer_counts_df.filter(~pl.col('genes').is_in(list(set(dup_genes))))


        for gene in list(set(dup_genes)):

            ### Identify all repetitions of genes            
            dups_by_gene = cancer_counts_df.filter(pl.col('genes') == gene)

            ### Preserve gene entry with higher counts
            total_counts = dups_by_gene.with_columns(
                pl.sum_horizontal(pl.all().exclude("genes")).alias("total")
            )   
            max_entry = total_counts.select(pl.max("total")).item()
            best_row = total_counts.filter(pl.col('total') == max_entry)[:, :-1]

            ### Concat best entry with counts wihtout duplicated genes
            without_dup_genes_counts_df = without_dup_genes_counts_df.vstack(best_row)
    else:
        without_dup_genes_counts_df = cancer_counts_df

    # Create Gold Standard
    #-------------------------------------------------




    # ## Trasnpose genes and samples
    # cancer_genes = cancer_counts_df["genes"].to_list()
    # print(cancer_counts_df.transpose(include_header=False, column_names=cancer_genes)




    # Exploratory Data Analysis (EDA)
    #-------------------------------------------------

    eda = ExploratioryDataAnalsys()

    eda.get_counts(without_dup_samples_info_df, eval_metric1, '_PATIENT')

    print(f"Clinical data dimensions: {info_df.shape}")
    print(f"RNA-seq normalized counts dimensions: {counts_df.shape}")

    #
    # print(eda.get_counts(nonulls, eval_metric1, eval_metric2))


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
            normalized_counts = pl.read_parquet(parquet_rnaseq)


    if args.metadata:
        if not args.metadata in os.listdir("."):
            print(f"Error with: {args.metadata}")
            sys.exit(1)
        else:
            parquet_metadata = processor.covert2parquet(args.metadata)
            sample_info = pl.read_parquet(parquet_metadata)
        

    if args.cancer_type:
        if not sample_info["cancer type abbreviation"].is_in([args.cancer_type]).any():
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

