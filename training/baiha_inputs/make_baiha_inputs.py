import os
import sys
import pandas as pd

input_file = sys.argv[1]
input_type = sys.argv[2]
output_file = sys.argv[3]

if input_type == "training":

    train_df = pd.read_csv(input_file, sep = ";", header=0)
    train_df['Target'] = train_df['Target'].replace({'WITH TUMOR': 'Yes', 'TUMOR FREE': 'No'})
    train_df['Gender'] = train_df['Gender'].replace({'FEMALE': 'Female', 'MALE': 'Male'})
    train_df = train_df.rename(columns={'sample': 'ID', 'Target': 'AF', 'Gender': 'Sexo'})
    train_df[['ID', 'AF', 'Sexo']].to_csv('training_dataset_auc.csv', index = False, sep = ',')
    print(train_df[['Sexo']].value_counts())

    train_df['af_sex'] = train_df['AF'] + '_' + train_df['Sexo']
    print(train_df[['af_sex']].value_counts())


if input_type == "model":

    gs_df = pd.read_csv("gs_original.csv", sep = ";", header = 0)
    model_df = pd.read_csv(input_file, sep = ";", header = 0)
    model_df['Predicted status'] = model_df['Predicted status'].replace({'WITH TUMOR': 'Yes', 'TUMOR FREE': 'No'})
    model_df['Original status'] = model_df['Original status'].replace({'WITH TUMOR': 'Yes', 'TUMOR FREE': 'No'})
    df_combined = pd.merge(model_df, gs_df[['sample', 'Gender']], on='sample', how='left')
    df_combined['Gender'] = df_combined['Gender'].replace({'FEMALE': 'Female', 'MALE': 'Male'})
    df_combined = df_combined.rename(columns={'sample': 'ID', 'Original status': 'true_value', 'Predicted status': 'output', 'Gender': 'Sexo'})

    df_combined[['ID', 'true_value', 'Sexo']].to_csv('model_output_standard_auc.csv', index = False, sep = ',')
    df_combined[['ID', 'output']].to_csv( 'model_output_auc.csv', index = False, sep = ',')



