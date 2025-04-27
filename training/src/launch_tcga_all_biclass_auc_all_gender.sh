#!/bin/bash
#!/bin/bash

#SBATCH --job-name=tcga_auc_cancer
#SBATCH --chdir=.
#SBATCH --output=../results/6.ml_guillermo2/TCGA_all_cancers_tumor_status/auc/gender/tcga_auc_gender_%j.out
#SBATCH --error=../results/6.ml_guillermo2/TCGA_all_cancers_tumor_status/auc/gender/tcga_auc_gender_%j.err
#SBATCH --cpus-per-task=25
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
###SBATCH --qos=gp_bscls
#SBATCH --qos=acc_debug
#SBATCH --exclusive
#SBATCH --gres=gpu:3

sourc
source ~/.bashrc
ulimit -c unlimited
conda activate tcga_ml_env


# echo "=== PRE-CONDA ACTIVATION ==="
# conda env list
# which python
# python --version

# conda activate tcga_ml_env

# echo "=== POST-CONDA ACTIVATION ==="
# conda env list
# which python
# python --version
# conda list | grep xgboost  # Ver paquete clave
# echo "Entorno activo: $CONDA_DEFAULT_ENV"

python scripts/6.ml_guillermo2_TUMOR_STATUS_ALL_auc_all_gender.py \
    --rnaseq ../data/EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.parquet \
    --metadata ../data/Survival_SupplementalTable_S1_20171025_xena_sp.parquet  \
    --source  ../data/TCGA_phenotype_denseDataOnlyDownload.tsv.parquet \
    --cancer_type KIRC \
    --evaluation_metric1 tumor_status  \
    --evaluation_metric2  gender





