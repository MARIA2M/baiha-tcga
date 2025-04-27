#!/bin/bash

#SBATCH --job-name=tcga_auc_cancer
#SBATCH --chdir=.
#SBATCH --output=tcga_auc_%j.out
#SBATCH --error=tcga_auc_%j.err
#SBATCH --cpus-per-task=25
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
###SBATCH --qos=gp_bscls
#SBATCH --qos=gp_debug
#SBATCH --exclusive

source ~/.bashrc
ulimit -c unlimited
conda activate tcga_ml_env

python scripts/6.ml_guillermo2_TUMOR_STATUS_ALL_auc.py \
    --rnaseq ../data/EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.parquet \
    --metadata ../data/Survival_SupplementalTable_S1_20171025_xena_sp.parquet  \
    --source  ../data/TCGA_phenotype_denseDataOnlyDownload.tsv.parquet \
    --cancer_type KIRC \
    --evaluation_metric1 tumor_status  \
    --evaluation_metric2  gender





