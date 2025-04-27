import os
import sys
import pandas as pd


TRAINING_HEAD = ["ID", "AF", "Sexo"]
MODEL_HEAD_GS = ["ID", "true_value", "Sexo"]
MODEL_HEAD_OUT = ["ID", "output"]

# CSV_FILE = sys.argv[1]
# PROCESS = sys.argv[2]
CSV_FILE_MALE = "results_davide_meeting/causistica2/baiha_inputs/train_tumor_not_gender_subset_males.csv"
CSV_FILE_FEMALE = "results_davide_meeting/causistica2/baiha_inputs/train_tumor_not_gender_subset_females.csv"
PROCESS = "training"


CSV_FILE = "results_davide_meeting/causistica2/baiha_inputs/train_tumor_not_gender_subset_smote.csv"
PROCESS = "training_smote"



# CSV_FILE = "results_davide_meeting/causistica2/baiha_inputs/gold_standard_tumor_not_gender_predictions.csv"
# PROCESS = "output_model"



def main():


    if PROCESS == "training":
        
        training_male_df = pd.read_csv(CSV_FILE_MALE, sep=",")
        training_female_df = pd.read_csv(CSV_FILE_FEMALE, sep=",")
        training_df = pd.concat([training_male_df, training_female_df])

        # training_df = pd.read_csv(CSV_FILE, sep=",")
        training_input_df = training_df[["ID"] + list(training_df.columns[-2:])].copy()

        new_columns = { colname: TRAINING_HEAD[n] for n, colname in enumerate(training_input_df.columns) }
        training_input_df.rename(columns=new_columns, inplace=True)

        # Limpiar y transformar la columna "Sexo"
        training_input_df["Sexo"] = training_input_df["Sexo"].astype(str).str.strip()
        training_input_df["Sexo"] = training_input_df["Sexo"].apply(
            lambda x: "Male" if x == "MALE" else "Female" if x == "FEMALE" else x
        )

        # Limpiar y transformar la columna "AF"
        training_input_df["AF"] = training_input_df["AF"].astype(str).str.strip()
        training_input_df["AF"] = training_input_df["AF"].apply(
            lambda x: "Yes" if str(x).startswith("WITH TUMOR") else "No" if str(x).startswith("TUMOR FREE") else x
        )

        print(training_input_df)

        training_input_df.to_csv("results_davide_meeting/causistica1/baiha_inputs/training_dataset_kirc_c2.csv", sep=",", index=False) 

        
    if PROCESS == "training_smote":
        
        training_df = pd.read_csv(CSV_FILE, sep=",", index_col=0)

        print(training_df)



    if PROCESS == "output_model":
        
        modelout_df = pd.read_csv(CSV_FILE, sep=",")
        print(modelout_df)
        modelout_gs_df = modelout_df[['sample', 'True Values','gender']].copy()
        modelout_input_df = modelout_df[['sample', 'Predictions']].copy()

        new_gs_columns = { colname: MODEL_HEAD_GS[n] for n, colname in enumerate(modelout_gs_df.columns) }
        modelout_gs_df.rename(columns=new_gs_columns, inplace=True)

        new_input_columns = { colname: MODEL_HEAD_OUT[n] for n, colname in enumerate(modelout_input_df.columns) }
        modelout_input_df.rename(columns=new_input_columns, inplace=True)


        # Limpiar y transformar la columna "Sexo"
        modelout_gs_df["Sexo"] = modelout_gs_df["Sexo"].astype(str).str.strip()
        modelout_gs_df["Sexo"] = modelout_gs_df["Sexo"].apply(
            lambda x: "Male" if x == "MALE" else "Female" if x == "FEMALE" else x
        )


        # Limpiar y transformar la columna "AF"
        modelout_gs_df["true_value"] = modelout_gs_df["true_value"].astype(str).str.strip()
        modelout_gs_df["true_value"] = modelout_gs_df["true_value"].apply(
            lambda x: "Yes" if str(x).startswith("WITH TUMOR") else "No" if str(x).startswith("TUMOR FREE") else x
        )


        # Limpiar y transformar la columna "AF"
        modelout_input_df["output"] = modelout_input_df["output"].astype(str).str.strip()
        modelout_input_df["output"] = modelout_input_df["output"].apply(
            lambda x: "Yes" if str(x).startswith("WITH TUMOR") else "No" if str(x).startswith("TUMOR FREE") else x
        )

        modelout_gs_df.to_csv("results_davide_meeting/causistica2/baiha_inputs/model_output_kirc_c2.csv", sep=",", index=False) 
        modelout_input_df.to_csv("results_davide_meeting/causistica2/baiha_inputs/model_output_standard_kirc_c2.csv", sep=",", index=False) 


if "__main__" == __name__:
    main()