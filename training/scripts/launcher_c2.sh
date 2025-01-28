#!/bin/bash
#SBATCH --job-name=c1_100iter
#SBATCH --chdir=/gpfs/scratch/bsc64/MN4/bsc64/bsc64212/tcga/TCGA
#SBATCH --output=scripts/c1_%j.out
#SBATCH --error=scripts/c1_%j.err
##SBATCH --cpus-per-task=4
##SBATCH --ntasks=25
#SBATCH  -c 30 
##SBATCH --qos=gp_debug
#SBATCH --time=02:00:00
#SBATCH --qos=gp_bscls
##SBATCH --exclusive

source ~/.bashrc
conda activate tcga_ml_env
python scripts/causistica_2.py --rnaseq ../data/EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.parquet --metadata ../data/Survival_SupplementalTable_S1_20171025_xena_sp.parquet --cancer_type KIRC --evaluation_metric1 tumor_status  --evaluation_metric2  gender


