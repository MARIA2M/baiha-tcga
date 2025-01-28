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

    # save gs_dfs (add code)
    gs_info_df.to_csv("./results/info_gs.csv", sep="\t", index=False)
    gs_cancer_counts_df.to_csv("./results/counts_gs.csv", sep="\t", index=False)

    #
    rest_patient_counts = def_cancer_info_df['_PATIENT'].value_counts()
    rest_patients_with_two_samples = rest_patient_counts[rest_patient_counts > 1].index.tolist()
    pair_samples = def_cancer_info_df.loc[def_cancer_info_df['_PATIENT'].isin(rest_patients_with_two_samples)]['sample'].tolist()
    print(rest_patients_with_two_samples)
    print(def_cancer_info_df.loc[def_cancer_info_df['_PATIENT'].isin(rest_patients_with_two_samples)])    

    # COMBINE DATASETS
    #-------------------------------------------------

    ## Gold Standard
    print(gs_info_df)
    gs_info_df['_'.join(metrics)] = eda.get_counts(cancer_info_df, metrics)
    
    sample2category = dict(zip(gs_info_df['sample'], gs_info_df['_'.join(metrics)]))

    renamed_gs_counts_df = gs_cancer_counts_df.rename(columns=sample2category)

    transformed_gs_counts_df = renamed_gs_counts_df.set_index('sample').transpose()

    transformed_gs_counts_df['_'.join(metrics)] = transformed_gs_counts_df.index

    em12_ml_gs_counts_df = transformed_gs_counts_df.reset_index(drop=True).set_index(gs_cancer_counts_df.columns[1:])
    print(em12_ml_gs_counts_df)

    # for i in em12_ml_gs_counts_df.index:
    #     print(i)

    print(["yes" if i == 'TCGA-B0-5697-01' else "no" for i in em12_ml_gs_counts_df.index])



    ## Rest entries

    # Combine metric1 and metric2
    def_cancer_info_df['_'.join(metrics)] = eda.get_counts(cancer_info_df, metrics)
    
    # Relation between samples and categories
    sample2category = dict(zip(def_cancer_info_df['sample'], def_cancer_info_df['_'.join(metrics)]))

    # Rename columns from expression data
    renamed_counts_df = def_cancer_counts_df.rename(columns=sample2category)

    # Set genes as index and transpose genes and samples [columns: genes, index: metrics]
    transformed_counts_df = renamed_counts_df.set_index('sample').transpose()

    # Create future target column
    transformed_counts_df['_'.join(metrics)] = transformed_counts_df.index

    # Set sample as index 
    em12_ml_counts_df = transformed_counts_df.reset_index(drop=True).set_index(def_cancer_counts_df.columns[1:])



    # # EXPLORATORY DATA ANALYSIS (EDA) 
    # #-------------------------------------------------

    # ## Step5: Descriptive analysis

    # # Print Samples by metrics distributions
    # eda.histogram(em12_ml_counts_df, '_'.join(metrics))

    # #Print 10 fist genes (features) to check 0s distribution
    # subset_em12_ml_counts_df = em12_ml_counts_df.iloc[:, 1:11]
    # eda.multiple_histograms(subset_em12_ml_counts_df)

    # ### Comment: 0s frecuency does not looks like 

    # # Identification of atypical data
    # em12_ml_counts_df["maleMarker"] = em12_ml_counts_df["RPS4Y1"] +em12_ml_counts_df["EIF1AY"] +em12_ml_counts_df["DDX3Y"] +em12_ml_counts_df["KDM5D"]
    
    # # Distribution for eval_metric2 biomarker
    # eda.boxplot(em12_ml_counts_df,  '_'.join(metrics), "XIST")

    # # Distribution for eval_metric2 biomarkers
    # eda.boxplot(em12_ml_counts_df,  '_'.join(metrics), "maleMarker")
    
    # # Distribution of eval_metric2
    # eda.scatterplot(em12_ml_counts_df,  '_'.join(metrics), "maleMarker", "XIST")

    # # PCA
    # features = em12_ml_counts_df.drop(columns=['_'.join(metrics)])
    # target = em12_ml_counts_df['_'.join(metrics)]
    # eda.pca(features,target,'_'.join(metrics))
            
    # # Correlation of variables (?)



    # FEATURE SELECTION 
    #-------------------------------------------------

    ## Step6: Remove weird samples

    weird_females = em12_ml_counts_df[
        (em12_ml_counts_df['tumor_status_gender'].str.contains(' FEMALE')) & 
        (
            (em12_ml_counts_df['XIST'] < em12_ml_counts_df['RPS4Y1']) & 
            (em12_ml_counts_df['XIST'] < em12_ml_counts_df['EIF1AY']) & 
            (em12_ml_counts_df['XIST'] < em12_ml_counts_df['DDX3Y']) & 
            (em12_ml_counts_df['XIST'] < em12_ml_counts_df['KDM5D'])
        )
    ]

    weird_males = em12_ml_counts_df[
        (em12_ml_counts_df['tumor_status_gender'].str.contains(' MALE')) & 
        (
            (em12_ml_counts_df['XIST'] > em12_ml_counts_df['RPS4Y1']) & 
            (em12_ml_counts_df['XIST'] > em12_ml_counts_df['EIF1AY']) & 
            (em12_ml_counts_df['XIST'] > em12_ml_counts_df['DDX3Y']) & 
            (em12_ml_counts_df['XIST'] > em12_ml_counts_df['KDM5D']) 
        )
    ]

    em12_ml_counts_noweird_df = em12_ml_counts_df.drop(weird_females.index).drop(weird_males.index)

    # # Select only tumor_status
    # em12_ml_counts_noweird_df[['status', 'tumor', 'gender']] = em12_ml_counts_noweird_df['tumor_status_gender'].str.split(' ', expand=True)
    # em12_ml_counts_noweird_df['tumor_status'] = em12_ml_counts_noweird_df['tumor'] + " " + em12_ml_counts_noweird_df['status']
    # em12_ml_counts_noweird_df = em12_ml_counts_noweird_df.drop(columns=['tumor_status_gender', 'status', 'tumor', 'gender'])


    # em12_ml_gs_counts_df[['status', 'tumor', 'gender']] = em12_ml_gs_counts_df['tumor_status_gender'].str.split(' ', expand=True)
    # em12_ml_gs_counts_df['tumor_status'] = em12_ml_gs_counts_df['tumor'] + " " + em12_ml_gs_counts_df['status']
    # em12_ml_gs_counts_df = em12_ml_gs_counts_df.drop(columns=['tumor_status_gender', 'status', 'tumor', 'gender'])
    
    print(f"fweirdfemales:{list(weird_females.index)}")
    print(f"fweirdmales:{list(weird_males.index)}")



    # Fiter samples 
    pair_samples2 = pair_samples
    weird_females_list = list(weird_females.index)
    weird_males_list = list(weird_males.index)


    weird_samples = list(weird_females.index) + list(weird_males.index)
    print(pair_samples2)
    print(pair_samples)
    print(len(pair_samples))
    pair_samples = [sample for sample in pair_samples if sample not in weird_samples]

    print( [item for item in pair_samples2 if item not in pair_samples])


    print(len(pair_samples))
    ## Step 7: select most important genes for KIRC (?)


    ## Step 8: Include here manual step based on XGBoost results 


    # XGBOOST
    #-------------------------------------------------

    # Convert all float64 columns to numeric
    numeric_cols = em12_ml_counts_noweird_df.select_dtypes(include=['float64']).columns.tolist()
    em12_ml_counts_noweird_df[numeric_cols] = em12_ml_counts_noweird_df[numeric_cols].apply(pd.to_numeric, errors='coerce')

    # Convertir todas las columnas de tipo object a categoría
    categorical_cols = em12_ml_counts_noweird_df.select_dtypes(include=['object']).columns.tolist()
    em12_ml_counts_noweird_df[categorical_cols] = em12_ml_counts_noweird_df[categorical_cols].astype('category')

    # Convert all float64 columns to numeric
    numeric_cols = em12_ml_gs_counts_df.select_dtypes(include=['float64']).columns.tolist()
    em12_ml_gs_counts_df[numeric_cols] = em12_ml_gs_counts_df[numeric_cols].apply(pd.to_numeric, errors='coerce')

    # Convertir todas las columnas de tipo object a categoría
    categorical_cols = em12_ml_gs_counts_df.select_dtypes(include=['object']).columns.tolist()
    em12_ml_gs_counts_df[categorical_cols] = em12_ml_gs_counts_df[categorical_cols].astype('category')


    print("Convert types to numeric and category")


    # Separation of features and target
    X = em12_ml_counts_noweird_df.drop(columns=['_'.join(metrics)])  
    y = em12_ml_counts_noweird_df['_'.join(metrics)]


    # Add bayesian noise feature 
    noise_column = np.random.normal(0, 1, size=len(X)) 
    noise_df = pd.DataFrame({'bayesian_noise': noise_column}, index=X.index)
    X = pd.concat([X, noise_df], axis=1)

    # alpha, beta_param = 2, 5 
    # n_samples = X.shape[0]
    # noise_column = beta.rvs(alpha, beta_param, size=n_samples)
    # X['bayesian_noise'] = noise_column

    print("Add bayesian noise feature.")

    
    # Separar los 44 individuos en el conjunto de entrenamiento
    X_reserved = X.loc[pair_samples]  # Los 44 individuos seleccionados
    y_reserved = y.loc[pair_samples]

    # Resto de los datos
    X_rest = X.drop(pair_samples)
    y_rest = y.drop(pair_samples)

    # Dividir los 461 individuos restantes en entrenamiento y prueba
    X_train_rest, X_test, y_train_rest, y_test = train_test_split(
        X_rest, y_rest, test_size=101, random_state=42
    )

    # Dividir el conjunto de entrenamiento restante (306) para obtener entrenamiento (306 - 100) y validación (100)
    X_train_final, X_val, y_train_final, y_val = train_test_split(
        X_train_rest, y_train_rest, test_size=100, random_state=42
    )

    # Combinar los 44 individuos reservados con el conjunto de entrenamiento final
    X_train = pd.concat([X_reserved, X_train_final])
    y_train = pd.concat([y_reserved, y_train_final])

    print("Data split into training, testing and validation sets.")

    print(X_train)
    print(y_train)
    # Select only tumor_status
    y_train = y_train.to_frame()
    y_train[['status', 'tumor', 'gender']] = y_train['tumor_status_gender'].str.split(' ', expand=True)
    y_train['tumor_status'] = y_train['tumor'] + " " + y_train['status']
    y_train = y_train.drop(columns=['tumor_status_gender', 'status', 'tumor'])
    y_train[['tumor_status','gender']].to_csv("./results/train_tumor_for_BAIHA.csv", sep=",", index=True, index_label="ID")
    y_train = y_train[eval_metric1]


    # Select only tumor_status
    y_val = y_val.to_frame()
    y_val[['status', 'tumor', 'gender']] = y_val['tumor_status_gender'].str.split(' ', expand=True)
    y_val['tumor_status'] = y_val['tumor'] + " " + y_val['status']
    y_val = y_val.drop(columns=['tumor_status_gender', 'status', 'tumor'])
    y_val[['tumor_status','gender']].to_csv("./results/train_tumor_for_BAIHA.csv", sep=",", index=True, index_label="ID")
    y_val = y_val[eval_metric1]


    # Select only tumor_status
    y_test = y_test.to_frame()
    y_test[['status', 'tumor', 'gender']] = y_test['tumor_status_gender'].str.split(' ', expand=True)
    y_test['tumor_status'] = y_test['tumor'] + " " + y_test['status']
    y_test = y_test.drop(columns=['tumor_status_gender', 'status', 'tumor'])
    y_test[['tumor_status','gender']].to_csv("./results/train_tumor_for_BAIHA.csv", sep=",", index=True, index_label="ID")
    y_test = y_test[eval_metric1]


    em12_ml_gs_counts_df = pd.concat([
        em12_ml_gs_counts_df,
        em12_ml_gs_counts_df['tumor_status_gender'].str.split(' ', expand=True)
    ], axis=1)

    # Renombra las columnas resultantes
    em12_ml_gs_counts_df.columns = list(em12_ml_gs_counts_df.columns[:-3]) + ['status', 'tumor', 'gender']   
    em12_ml_gs_counts_df['tumor_status'] = em12_ml_gs_counts_df['tumor'] + " " + em12_ml_gs_counts_df['status']
    em12_ml_gs_counts_df = em12_ml_gs_counts_df.drop(columns=['tumor_status_gender', 'status', 'tumor'])
    em12_ml_gs_counts_df[['tumor_status','gender']].to_csv("./results/gs_tumor_for_BAIHA.csv", sep=",", index=True, index_label="ID")
    em12_ml_gs_counts_df.drop(columns=['gender'])


    # Unify subsets by index ID
    joined_train_df = X_train.join(y_train)
    joined_test_df = X_test.join(y_test)
    joined_val_df = X_val.join(y_val)

    # Save subset to be evaluated by BAIHA
    joined_train_df.to_csv("./results/train_tumor_subset.csv", sep=",", index=True, index_label="ID")
    joined_test_df.to_csv("./results/test_tumor_subset.csv", sep=",", index=True, index_label="ID")
    joined_val_df.to_csv("./results/validation_tumor_subset.csv", sep=",", index=True, index_label="ID")


    # Recode 
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train.reset_index(drop=True).astype('category'))
    y_val_encoded = label_encoder.fit_transform(y_val.reset_index(drop=True).astype('category'))
    y_test_encoded = label_encoder.fit_transform(y_test.reset_index(drop=True).astype('category'))


    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train.reset_index(drop=True)), columns=X.columns)
    X_val_scaled = pd.DataFrame(scaler.fit_transform(X_val.reset_index(drop=True)), columns=X.columns)
    X_test_scaled = pd.DataFrame(scaler.fit_transform(X_test.reset_index(drop=True)), columns=X.columns)

    # Apply SMOTE in training (optional)
    smote = SMOTE()
    X_train_smote, y_train_smote =  smote.fit_resample(X_train_scaled, y_train_encoded)

    if X_train.select_dtypes(include=['category', 'object']).shape[1] > 0:
        estimators = [
            ('encoder', TargetEncoder()),  
            ('clf', XGBClassifier()) 
        ]
    else:
        estimators = [
            ('clf', XGBClassifier())  # Solo el clasificador si no hay categóricas
        ]

    pipe=Pipeline(steps=estimators)

    #
    search_space = {
        'clf__max_depth': Integer(2,8),
        'clf__learning_rate': Real(0.001,1.0, prior='log-uniform')
        # 'clf__subsample': Real(0.5, 1.0),
        # 'clf__colsample_bytree': Real(0.5, 1.0),
        # 'clf__colsample_bynode': Real(0.5, 1.0),
        # 'clf__reg_alpha':  Real(0.0, 1.0),
        # 'clf__reg_lambda':  Real(0.0, 10.0),
        # 'clf__gamma':  Real(0.0, 10.0)
    }

    #
    scorer = make_scorer(roc_auc_score, multi_class='ovr', response_method='predict_proba')

    #
    #opt = BayesSearchCV(pipe, search_space, cv=4, n_iter=3,  scoring=scorer, random_state=8,  verbose=3)
    opt = BayesSearchCV(pipe, search_space, cv=2, n_iter=2, scoring=scorer, random_state=8,  verbose=3)

    # Train the model
    opt.fit(X_train_smote, y_train_smote)
    
    #
    best_model = opt.best_estimator_
    print("Best Hyperparameters:", opt.best_params_)
    print("Best scores of CV (ROC AUC):", opt.best_score_)

    # Visualization of important caracteristics 
    xgb_model = best_model.named_steps['clf']
    plot_importance(xgb_model, max_num_features=50, importance_type='weight')
    plt.title('Importancia de Características en XGBoost')
    plt.savefig('./results/tumor_feature_importance_xgboost.png', bbox_inches='tight')
    plt.show()

    
    # Test evaluation
    y_pred_test = best_model.predict(X_test_scaled)
    y_proba_test = best_model.predict_proba(X_test_scaled)
    # roc_auc_test = roc_auc_score(y_test_encoded, y_proba_test, multi_class='ovr')
    # accuracy_test = accuracy_score(y_test_encoded, y_pred_test)

    # print(f'XGBoost Best Hyperparameters Test: {opt.best_params_}')
    # print(f'XGBoost ROC AUC Score Test: {roc_auc_test}')
    # print(f'XGBoost Accuracy Test: {accuracy_test}')
    # print(f'Test set evaluation:\n{classification_report(y_test_encoded, y_pred_test)}')


    # # Validation evaluation
    # y_pred_val = best_model.predict(X_val_scaled)
    # y_proba_val = best_model.predict_proba(X_val_scaled)
    # roc_auc_val = roc_auc_score(y_val_encoded, y_proba_val, multi_class='ovr')
    # accuracy_val = accuracy_score(y_val_encoded, y_pred_val)

    # print(f'XGBoost Best Hyperparameters Test: {opt.best_params_}')
    # print(f'XGBoost ROC AUC Score Test: {roc_auc_val}')
    # print(f'XGBoost Accuracy Test: {accuracy_val}')
    # print(f'Test set evaluation:\n{classification_report(y_val_encoded, y_pred_val)}')

    
    # # Prepare your features and true labels from the gold standard DataFrame
    # X_gs = em12_ml_gs_counts_df.drop(columns=[eval_metric1])  
    # y_gs = em12_ml_gs_counts_df[[eval_metric1]]

    # #
    # # if 'bayesian_noise' not in X_gs.columns:
    # #     X_gs['bayesian_noise'] = np.random.normal(loc=0, scale=1, size=X_gs.shape[0])

    # new_bayesian_noise = pd.DataFrame({
    #     'bayesian_noise': np.random.normal(loc=0, scale=1, size=X_gs.shape[0]),
    #     # Otras columnas a agregar aquí
    # })
    # X_gs = pd.concat([X_gs, new_bayesian_noise], axis=1)

    # # Make predictions using the trained model
    # y_pred_gs = best_model.predict(X_gs)
    # y_proba_gs = best_model.predict_proba(X_gs)  # Optional, if you want to include probabilities

    # # Combine true labels and predictions into a DataFrame
    # results_df = pd.DataFrame({
    #     'True Values': y_gs[eval_metric1].values.flatten(),  # Ensure correct shape
    #     'Predictions': y_pred_gs,
    #     'Probabilities': y_proba_gs.max(axis=1),  # Probability of the predicted class
    # })

    # print(results_df)

    # # Optionally, you can include the index or sample IDs if available in your original DataFrame
    # results_df['Sample ID'] = em12_ml_gs_counts_df.index  # Assuming the index is the sample ID

    # # Save the DataFrame to a CSV file
    # results_df.to_csv('./results/gold_standard_tumor_predictions.csv', index=False)
    # print("Predictions saved to './results/gold_standard_tumor_predictions.csv'.")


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
