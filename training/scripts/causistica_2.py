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
from sklearn.neighbors import NearestNeighbors
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import make_scorer, roc_auc_score, accuracy_score
from sklearn.metrics import recall_score, precision_score, f1_score, accuracy_score, roc_auc_score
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

# def create_gold_standard(df, metric1, metric2, max_entries, seed=42):

#     np.random.seed(seed)

#     counts = df.groupby(['tumor_status', 'gender']).size().reset_index(name='counts') 
#     result = counts['counts'] >= max_entries 
#     # Imprimir el resultado de la comparación print(result) 
#     # Añadir la comparación como una nueva columna al DataFrame de conteos 
#     counts['sufficient'] = result # Imprimir el DataFrame actualizado 
#     print(counts)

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

    # Max number of elements to create the GS: 
    grupped_max_entries_gs = eda.get_counts(grupped_patients_higher_samples_df,metrics).value_counts().min()

    # Create gold standard (info)
    gs_info_df = create_gold_standard(grupped_patients_higher_samples_df, eval_metric1, eval_metric2, grupped_max_entries_gs)
    
    # Remove gs from subset of metadata
    def_cancer_info_df = final_subset_df.loc[~final_subset_df["_PATIENT"].isin(gs_info_df["_PATIENT"])]

    # Filtrar los datos relevantes
    pair_sample_cancer_counts_df = cancer_counts_df[patients_higher_samples_df["sample"].tolist()]

    # Crear un diccionario con los sufijos
    samples_ext = {}
    for col in pair_sample_cancer_counts_df.columns:
        prefix = col[:-2]  
        samples_ext.setdefault(prefix, []).append(col[-2:])

    # Iterar sobre los prefijos y sus extensiones para calcular la media y asignarla a una nueva columna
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

    # save to csv
    em12_ml_gs_counts_df.to_csv("./results_davide_meeting/causistica2/gs_tumor_not_gender_for_BAIHA.csv", sep=",", index=True, index_label="ID")

    #print(em12_ml_gs_counts_df)


    ## Rest entries

    # Relation between samples and categories
    sample2category = dict(zip(def_cancer_info_df['sample'], def_cancer_info_df[eval_metric1]))

    # Rename columns from expression data
    renamed_counts_df = def_cancer_counts_df.rename(columns=sample2category)

    # Set genes as index and transpose genes and samples [columns: genes, index: metrics]
    transformed_counts_df = renamed_counts_df.set_index('sample').transpose()

    # Create future target column
    transformed_counts_df[eval_metric1] = transformed_counts_df.index

    # Set sample as index 
    em12_ml_counts_df = transformed_counts_df.reset_index(drop=True).set_index(def_cancer_counts_df.columns[1:])

    # save to csv
    em12_ml_gs_counts_df.to_csv("./results_davide_meeting/causistica2/all_tumor_not_gender_for_BAIHA.csv", sep=",", index=True, index_label="ID")

    #print(em12_ml_counts_df)

    # # EXPLORATORY DATA ANALYSIS (EDA) 
    # #-------------------------------------------------

    # # Step5: Descriptive analysis

    # # Print Samples by metrics distributions
    # eda.histogram(em12_ml_counts_df, eval_metric1)

    # #Print 10 fist genes (features) to check 0s distribution
    # subset_em12_ml_counts_df = em12_ml_counts_df.iloc[:, 1:11]
    # eda.multiple_histograms(subset_em12_ml_counts_df)

    # ### Comment: 0s frecuency does not looks like 

    # # Identification of atypical data
    # em12_ml_counts_df["maleMarker"] = em12_ml_counts_df["RPS4Y1"] +em12_ml_counts_df["EIF1AY"] +em12_ml_counts_df["DDX3Y"] +em12_ml_counts_df["KDM5D"]
    
    # # Distribution for eval_metric2 biomarker
    # eda.boxplot(em12_ml_counts_df,  eval_metric1, "XIST")

    # # Distribution for eval_metric2 biomarkers
    # eda.boxplot(em12_ml_counts_df,  eval_metric1, "maleMarker")
    
    # # Distribution of eval_metric2
    # eda.scatterplot(em12_ml_counts_df,  eval_metric1, "maleMarker", "XIST")

    # # PCA
    # features = em12_ml_counts_df.drop(columns=[eval_metric1])
    # target = em12_ml_counts_df[eval_metric1]
    # eda.pca(features,target,eval_metric1)
            
    # # Correlation of variables (?)

    
    # FEATURE SELECTION 
    #-------------------------------------------------

    ## Step6: Remove weird samples

    ## COMMENT THIS PROCESS HAS BEEN CHECKED MANUALLY FOR GS TOO

    # Identify patient gender
    df_combined = em12_ml_counts_df.merge(def_cancer_info_df, left_index=True, right_on='sample')
    df_combined.drop(columns=['tumor_status_y'], inplace=True)  
    df_combined.rename(columns={'tumor_status_x': 'tumor_status'}, inplace=True)
    df_combined.set_index('sample', inplace=True)

    # Get weird sexual transcript genes from genes for females
    female_index = df_combined[df_combined['gender'] == "FEMALE"].index.tolist()
    weird_females = em12_ml_counts_df.loc[em12_ml_counts_df.index.isin(female_index) & 
        (em12_ml_counts_df['XIST'] < em12_ml_counts_df['RPS4Y1']) & 
        (em12_ml_counts_df['XIST'] < em12_ml_counts_df['EIF1AY']) & 
        (em12_ml_counts_df['XIST'] < em12_ml_counts_df['DDX3Y']) & 
        (em12_ml_counts_df['XIST'] < em12_ml_counts_df['KDM5D'])
    ]

    # Get weird sexual transcript genes from genes for males
    male_index = df_combined[df_combined['gender'] == "MALE"].index.tolist()
    weird_males = em12_ml_counts_df.loc[em12_ml_counts_df.index.isin(male_index) & 
        (
            (em12_ml_counts_df['XIST'] > em12_ml_counts_df['RPS4Y1']) & 
            (em12_ml_counts_df['XIST'] > em12_ml_counts_df['EIF1AY']) & 
            (em12_ml_counts_df['XIST'] > em12_ml_counts_df['DDX3Y']) & 
            (em12_ml_counts_df['XIST'] > em12_ml_counts_df['KDM5D']) 
        )
    ]

    # Remove wrong entries
    print(f"fweirdfemales:{list(weird_females.index)}")
    print(f"fweirdmales:{list(weird_males.index)}")
    em12_ml_counts_noweird_df = em12_ml_counts_df.drop(weird_females.index).drop(weird_males.index)
    #print([ x for x in list(em12_ml_counts_noweird_df.index) if x =="TCGA-B0-5697-01-11"] )
    # # print([sample for sample in list(em12_ml_counts_df.index) if sample not in list(em12_ml_counts_noweird_df.index)])
    # # print([sample for sample in list(pair_samples.index) if sample not in list(em12_ml_counts_noweird_df.index)])
    # # print([sample for sample in list(pair_samples.index) if sample not in list(em12_ml_counts_df.index)])


    # Check inside pair_samples to identify double samples with possible transciption inconsitencies. 
    weird_females_list = list(weird_females.index)
    weird_males_list = list(weird_males.index)

    # Remove entries from the list [TO-DO]
    weird_samples = list(weird_females.index) + list(weird_males.index)
    rejected_pair_samples = [sample for sample in list(pair_samples.index) if sample in weird_samples]
    updated_pair_samples = pair_samples.drop(rejected_pair_samples)


    # XGBOOST
    #-------------------------------------------------

    print("Init XGBoost model:")

    # Convert all float64 columns to numeric (Training)
    numeric_cols = em12_ml_counts_noweird_df.select_dtypes(include=['float64']).columns.tolist()
    em12_ml_counts_noweird_df[numeric_cols] = em12_ml_counts_noweird_df[numeric_cols].apply(pd.to_numeric, errors='coerce')

    # Convert all Object columns to categorical (Training)
    categorical_cols = em12_ml_counts_noweird_df.select_dtypes(include=['object']).columns.tolist()
    em12_ml_counts_noweird_df[categorical_cols] = em12_ml_counts_noweird_df[categorical_cols].astype('category')

    # Convert all float64 columns to numeric (GS):",
    numeric_cols = em12_ml_gs_counts_df.select_dtypes(include=['float64']).columns.tolist()
    em12_ml_gs_counts_df[numeric_cols] = em12_ml_gs_counts_df[numeric_cols].apply(pd.to_numeric, errors='coerce')

    # Convert all Object columns to categorical (GS)
    categorical_cols = em12_ml_gs_counts_df.select_dtypes(include=['object']).columns.tolist()
    em12_ml_gs_counts_df[categorical_cols] = em12_ml_gs_counts_df[categorical_cols].astype('category')

    print("Convert types to numeric and category")

    # Separation of features and target
    X = em12_ml_counts_noweird_df.drop(columns=[eval_metric1])  
    y = em12_ml_counts_noweird_df[eval_metric1]


    # Add bayesian noise feature 
    noise_column = np.random.normal(0, 1, size=len(X)) 
    noise_df = pd.DataFrame({'bayesian_noise': noise_column}, index=X.index)
    X = pd.concat([X, noise_df], axis=1)

    print("Add bayesian noise feature.")

    # print(em12_ml_counts_noweird_df.loc[em12_ml_counts_noweird_df["_PATIENT"]=="TCGA-B0-5697"])
    
    # Separar los 44 individuos en el conjunto de entrenamiento
    X_reserved = X.loc[updated_pair_samples["sample"]]  # Los 44 individuos seleccionados
    y_reserved = y.loc[updated_pair_samples["sample"]]

    # Resto de los datos
    X_rest = X.drop(updated_pair_samples["sample"])
    y_rest = y.drop(updated_pair_samples["sample"])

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


    # Filtrar las muestras de final_subset_df con un género específico (por ejemplo, 'male')
    males_samples_to_keep = final_subset_df.loc[final_subset_df["gender"] == "MALE", "sample"]
    females_samples_to_keep = final_subset_df.loc[final_subset_df["gender"] == "FEMALE", "sample"]

    # Filtrar X_train y y_train manteniendo solo las filas con índices en samples_to_keep
    X_train_males = X_train.loc[X_train.index.isin(males_samples_to_keep)]
    y_train_males = y_train.loc[y_train.index.isin(males_samples_to_keep)]

    X_train_females = X_train.loc[X_train.index.isin(females_samples_to_keep)]
    y_train_females = y_train.loc[y_train.index.isin(females_samples_to_keep)]

    # print("Data split into training, testing and validation sets.")

    # """
    # TRAINING (311)
    # ------------------------------
    # TUMOR FREE MALE      124
    # TUMOR FREE FEMALE     64
    # WITH TUMOR MALE       58
    # WITH TUMOR FEMALE     19

    # MALES   182
    # FEMALES 83 


    # VALIDATION (100)
    # ------------------------------
    # TUMOR FREE MALE      41
    # TUMOR FREE FEMALE    30
    # WITH TUMOR MALE      22
    # WITH TUMOR FEMALE     7

    # MALES   63
    # FEMALES 37 

    
    # TEST (94)
    # ------------------------------
    # TUMOR FREE MALE      47
    # TUMOR FREE FEMALE    25
    # WITH TUMOR MALE      19
    # WITH TUMOR FEMALE    10


    # MALES   66
    # FEMALES 35 
    # """

    # s = y_train.to_frame().merge(def_cancer_info_df, left_index=True, right_on='sample')
    # s.drop(columns=['tumor_status_y'], inplace=True)  
    # s.rename(columns={'tumor_status_x': 'tumor_status'}, inplace=True)    

    # print(s)
    # print(eda.get_counts(s,metrics).value_counts())

    # save to csv
    y_train_males.to_frame().to_csv("./results_davide_meeting/causistica2/train_tumor_not_gender_for_BAIHA_males.csv", sep=",", index=True, index_label="ID")
    y_train_females.to_frame().to_csv("./results_davide_meeting/causistica2/train_tumor_not_gender_for_BAIHA_females.csv", sep=",", index=True, index_label="ID")

    y_val.to_frame().to_csv("./results_davide_meeting/causistica2/validation_tumor_not_gender_for_BAIHA.csv", sep=",", index=True, index_label="ID")
    y_test.to_frame().to_csv("./results_davide_meeting/causistica2/test_tumor_not_gender_for_BAIHA.csv", sep=",", index=True, index_label="ID")

    # Unify subsets by index ID
    joined_train_males_df = X_train_males.join(y_train_males)
    joined_train_females_df = X_train_females.join(y_train_females)
    joined_test_df = X_test.join(y_test)
    joined_val_df = X_val.join(y_val)


    joined_train_males_df = joined_train_males_df.merge(final_subset_df[["sample", eval_metric2]], left_index=True, right_on='sample')
    joined_train_males_df.index = joined_train_males_df["sample"]
    joined_train_males_df = joined_train_males_df.drop(columns="sample")
    joined_train_males_df.to_csv("./results_davide_meeting/causistica2/train_tumor_not_gender_subset_males.csv", sep=",", index=True, index_label="ID")

    joined_train_females_df = joined_train_females_df.merge(final_subset_df[["sample", eval_metric2]], left_index=True, right_on='sample')
    joined_train_females_df.index = joined_train_females_df["sample"]
    joined_train_females_df = joined_train_females_df.drop(columns="sample")
    joined_train_females_df.to_csv("./results_davide_meeting/causistica2/train_tumor_not_gender_subset_females.csv", sep=",", index=True, index_label="ID")


    # Save subset to be evaluated by BAIHA
    
    joined_test_df.to_csv("./results_davide_meeting/causistica2/test_tumor_not_gender_subset.csv", sep=",", index=True, index_label="ID")
    joined_val_df.to_csv("./results_davide_meeting/causistica2/validation_tumor_not_gender_subset.csv", sep=",", index=True, index_label="ID")


    # Recode 
    label_encoder = LabelEncoder()
    y_train_males_encoded = label_encoder.fit_transform(y_train_males.reset_index(drop=True).astype('category'))
    y_train_females_encoded = label_encoder.fit_transform(y_train_females.reset_index(drop=True).astype('category'))
    y_val_encoded = label_encoder.fit_transform(y_val.reset_index(drop=True).astype('category'))
    y_test_encoded = label_encoder.fit_transform(y_test.reset_index(drop=True).astype('category'))

    print("LabelEncoder: Recoding the target encoder to 0 and 1.")

    scaler = StandardScaler()
    X_train_males_scaled = pd.DataFrame(scaler.fit_transform(X_train_males.reset_index(drop=True)), columns=X.columns)
    X_train_females_scaled = pd.DataFrame(scaler.fit_transform(X_train_females.reset_index(drop=True)), columns=X.columns)
    X_val_scaled = pd.DataFrame(scaler.fit_transform(X_val.reset_index(drop=True)), columns=X.columns)
    X_test_scaled = pd.DataFrame(scaler.fit_transform(X_test.reset_index(drop=True)), columns=X.columns)


    print("StandardScaler: Standarize features.")


    # Apply SMOTE in training (optional)
    smote = SMOTE(random_state=42)

    # Aplicar SMOTE por género
    X_train_males_smote, y_train_males_smote = smote.fit_resample(X_train_males_scaled, y_train_males_encoded)
    X_train_females_smote, y_train_females_smote = smote.fit_resample(X_train_females_scaled, y_train_females_encoded)

    # Crear DataFrames para hombres y mujeres
    males_df = pd.DataFrame(X_train_males_smote, columns=X_train_males_scaled.columns).assign(gender="Male")

    original_index_males = joined_train_males_df.index.tolist()
    num_new_samples_males = len(X_train_males_smote) - len(original_index_males)
    new_index_males = [f"synthetic_{i}" for i in range(num_new_samples_males)]
    combined_index_males = original_index_males + new_index_males
    males_df.index = combined_index_males
    

    females_df = pd.DataFrame(X_train_females_smote, columns=X_train_females_scaled.columns).assign(gender="Female")
    
    original_index_females = joined_train_females_df.index.tolist()
    num_new_samples_females = len(X_train_females_smote) - len(original_index_females)
    new_index_females = [f"synthetic_{i}" for i in range(num_new_samples_females)]
    combined_index_females = original_index_females + new_index_females
    females_df.index = combined_index_females

    # Concatenar DataFrames
    X_train_combined = pd.concat([males_df, females_df], axis=0)
    
    y_train_combined = pd.concat([
        pd.Series(y_train_males_smote, name="target"),
        pd.Series(y_train_females_smote, name="target")
    ])

    print(X_train_males_scaled)
    print(X_train_females_scaled)
    # # Crear índices combinados
    # original_index = joined_train_males_df.index.tolist() + joined_train_females_df.index.tolist()
    # num_new_samples = len(X_train_combined) - len(original_index)
    # new_index = [f"synthetic_{i}" for i in range(num_new_samples)]
    # combined_index = original_index + new_index

    # # Asignar índices combinados
    # X_train_combined.index = combined_index
    # y_train_combined.index = combined_index

    # Crear un único DataFrame para características y target
    joined_train_smote_df = pd.concat([X_train_combined, y_train_combined], axis=1)

    # Añadir la columna con los targets originales sin codificar
    joined_train_smote_df['unencoded_target'] = label_encoder.inverse_transform(joined_train_smote_df['target'])

    # Guardar el resultado final
    joined_train_smote_df.to_csv(
        "./results_davide_meeting/causistica2/train_tumor_not_gender_subset_smote.csv",
        sep=",",
        index=True,
        index_label="ID"
    )

    X_train_combined.drop(columns=[eval_metric1, eval_metric2])
    X_train_combined.reset_index(inplace=True)
    print(X_train_combined)
    print("SMOTE aplicado y datos combinados guardados correctamente.")


    # # Calcula los vecinos más cercanos para las instancias de la clase minoritaria
    # nn = NearestNeighbors(n_neighbors=5)
    # nn.fit(X_train_smote)
    # distances, indices = nn.kneighbors(X_train_smote)

    #print(f"Distancia promedio entre los puntos originales y los puntos sintéticos: {distances.mean()}")


    if X_train_combined.select_dtypes(include=['category', 'object']).shape[1] > 0:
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
        'clf__learning_rate': Real(0.001,1.0, prior='log-uniform'),
        'clf__subsample': Real(0.5, 1.0),
        'clf__colsample_bytree': Real(0.5, 1.0),
        'clf__colsample_bynode': Real(0.5, 1.0),
        'clf__reg_alpha':  Real(0.0, 1.0),
        'clf__reg_lambda':  Real(0.0, 10.0),
        'clf__gamma':  Real(0.0, 10.0)
    }


    # # # Define metrics functions
    # # scorer = {
    # #     'Recall': make_scorer(recall_score),
    # #     'Specificity': make_scorer(recall_score, pos_label=0),  # Assuming 0 is the negative class
    # #     'Precision': make_scorer(precision_score),
    # #     'F1-score': make_scorer(f1_score),
    # #     'Accuracy': make_scorer(accuracy_score, response_method='predict_proba'),
    # #     'AUC': make_scorer(roc_auc_score)
    # # }

    # # opt = BayesSearchCV(
    # #     pipe, 
    # #     search_space, 
    # #     cv=3, 
    # #     n_iter=2, 
    # #     scoring=scorer, 
    # #     refit='AUC',  # Elige la métrica que deseas usar para refit
    # #     random_state=8, 
    # #     verbose=3
    # # )

    #
    scorer = make_scorer(roc_auc_score, response_method='predict_proba')
    opt = BayesSearchCV(pipe, search_space, cv=4, n_iter=6, scoring=scorer, random_state=8,  verbose=3)

    print("SMOTE: produce sytentic elements.")

    # Train the model
    opt.fit(X_train_combined, y_train_combined)
    
    best_model = opt.best_estimator_
    print("Best Hyperparameters:", opt.best_params_)
    print("Best scores of CV (ROC AUC):", opt.best_score_)

    # Visualization of important caracteristics 
    xgb_model = best_model.named_steps['clf']
    plot_importance(xgb_model, max_num_features=50, importance_type='weight')
    plt.title('Importancia de Características en XGBoost')
    plt.savefig('./results_davide_meeting/causistica2/tumor_not_gender_feature_importance_xgboost_50.png', bbox_inches='tight')
    # plt.show()


    xgb_model = best_model.named_steps['clf']
    plot_importance(xgb_model, max_num_features=1000, importance_type='weight')
    plt.title('Importancia de Características en XGBoost')
    plt.savefig('./results_davide_meeting/causistica2/tumor_not_gender_feature_importance_xgboost_1000.png', bbox_inches='tight')
    # plt.show()


    # Obtener la importancia de las características
    importance = xgb_model.get_booster().get_score(importance_type='weight')

    # Convertir a DataFrame para mejor visualización
    importance_df = pd.DataFrame(list(importance.items()), columns=['Feature', 'Importance'])

    # Ordenar por importancia (de mayor a menor)
    importance_df = importance_df.sort_values(by='Importance', ascending=False)

    # Verifica si hay características con importancia 0
    print(importance_df)

    # Mostrar todas las características, incluso si tienen importancia 0
    # Esto debería mostrar todas las características, incluso aquellas que no fueron seleccionadas por el modelo
    importance_df = importance_df.reset_index(drop=True)

    # Guardar el ranking completo a un archivo CSV
    importance_df.to_csv('./results_davide_meeting/causistica2/tumor_not_gender_feature_importance_xgboost_ranking.csv', index=False)


    # Test evaluation
    y_pred_test = best_model.predict(X_test_scaled)
    y_proba_test = best_model.predict_proba(X_test_scaled)
    roc_auc_test = roc_auc_score(y_test_encoded, y_proba_test[:, 1])
    accuracy_test = accuracy_score(y_test_encoded, y_pred_test)

    print(f'XGBoost Best Hyperparameters Test: {opt.best_params_}')
    print(f'XGBoost ROC AUC Score Test: {roc_auc_test}')
    print(f'XGBoost Accuracy Test: {accuracy_test}')
    print(f'Test set evaluation:\n{classification_report(y_test_encoded, y_pred_test)}')


    test_results = pd.DataFrame({
        'True Labels (Test)': y_test_encoded,
        'Predicted Labels (Test)': y_pred_test,
        'Predicted Probabilities (Test)': y_proba_test[:, 1]  # Probabilidad de la clase positiva
    })

    # Guardar los resultados del conjunto de test en un archivo CSV
    test_results.to_csv('./results_davide_meeting/causistica2/test_predictions.csv', index=False)


    # y_pred_test = best_model.predict(X_test_smote)
    # y_proba_test = best_model.predict_proba(X_test_smote)
    # roc_auc_test = roc_auc_score(y_test_smote, y_proba_test[:, 1])
    # accuracy_test = accuracy_score(y_test_smote, y_pred_test)

    # print(f'XGBoost Best Hyperparameters Test: {opt.best_params_}')
    # print(f'XGBoost ROC AUC Score Test: {roc_auc_test}')
    # print(f'XGBoost Accuracy Test: {accuracy_test}')
    # print(f'Test set evaluation:\n{classification_report(y_test_smote, y_pred_test)}')


    # Validation evaluation
    y_pred_val = best_model.predict(X_val_scaled)
    y_proba_val = best_model.predict_proba(X_val_scaled)
    roc_auc_val = roc_auc_score(y_val_encoded, y_proba_val[:, 1])
    accuracy_val = accuracy_score(y_val_encoded, y_pred_val)

    print(f'XGBoost Best Hyperparameters Test: {opt.best_params_}')
    print(f'XGBoost ROC AUC Score Test: {roc_auc_val}')
    print(f'XGBoost Accuracy Test: {accuracy_val}')
    print(f'Test set evaluation:\n{classification_report(y_val_encoded, y_pred_val)}')

    val_results = pd.DataFrame({
        'True Labels (Validation)': y_val_encoded,
        'Predicted Labels (Validation)': y_pred_val,
        'Predicted Probabilities (Validation)': y_proba_val[:, 1]  # Probabilidad de la clase positiva
    })

    # Guardar los resultados del conjunto de validación en un archivo CSV
    val_results.to_csv('./results_davide_meeting/causistica2/validation_predictions.csv', index=False)
   
    # y_pred_val = best_model.predict(X_val_smote)
    # y_proba_val = best_model.predict_proba(X_val_smote)
    # roc_auc_val = roc_auc_score(y_val_smote, y_proba_val[:, 1])
    # accuracy_val = accuracy_score(y_val_smote, y_pred_val)

    # print(f'XGBoost Best Hyperparameters Test: {opt.best_params_}')
    # print(f'XGBoost ROC AUC Score Test: {roc_auc_val}')
    # print(f'XGBoost Accuracy Test: {accuracy_val}')
    # print(f'Test set evaluation:\n{classification_report(y_val_smote, y_pred_val)}')


    # Definir el archivo de salida
    test_results_file = './results_davide_meeting/causistica2/tumor_not_gender_test_results.txt'

    # Abre el archivo de test para escritura
    with open(test_results_file, 'w') as f:
        # Escribir los resultados del modelo en el archivo
        f.write(f'XGBoost Best Hyperparameters Test: {opt.best_params_}\n')
        f.write(f'XGBoost ROC AUC Score Test: {roc_auc_test}\n')
        f.write(f'XGBoost Accuracy Test: {accuracy_test}\n')
        #f.write(f'Test set evaluation:\n{classification_report(y_test_smote, y_pred_test)}\n')
        f.write(f'Test set evaluation:\n{classification_report(y_test_encoded, y_pred_test)}\n')


    val_results_file = './results_davide_meeting/causistica2/tumor_not_gender_validation_results.txt'
    # Si también deseas guardar los resultados de validación (con y_pred_val y roc_auc_val como ejemplo)
    with open(val_results_file, 'w') as f:
        # Escribir los resultados del modelo para el conjunto de validación
        f.write(f'XGBoost Best Hyperparameters Validation: {opt.best_params_}\n')
        f.write(f'XGBoost ROC AUC Score Validation: {roc_auc_val}\n')
        f.write(f'XGBoost Accuracy Validation: {accuracy_val}\n')
        #f.write(f'Validation set evaluation:\n{classification_report(y_val_smote, y_pred_val)}\n')
        f.write(f'Validation set evaluation:\n{classification_report(y_val_encoded, y_pred_val)}\n')

    print(f'Results saved in {test_results_file} and {val_results_file}')


    # Prepare your features and true labels from the gold standard DataFrame
    X_gs = em12_ml_gs_counts_df.drop(columns=[eval_metric1])  
    y_gs = em12_ml_gs_counts_df[[eval_metric1]]

    #
    if 'bayesian_noise' not in X_gs.columns:
        # Asegúrate de que el tamaño de la columna de ruido coincida con X_gs
        noise_column = np.random.normal(0, 1, size=X_gs.shape[0])  
        # Crear el DataFrame de ruido
        noise_df = pd.DataFrame({'bayesian_noise': noise_column}, index=X_gs.index)  
        # Concatenar el DataFrame de ruido a X_gs
        X_gs = pd.concat([X_gs, noise_df], axis=1)


    # Make predictions using the trained model
    y_pred_gs = best_model.predict(X_gs)
    y_proba_gs = best_model.predict_proba(X_gs)  # Optional, if you want to include probabilities

    # Combine true labels and predictions into a DataFrame
    results_df = pd.DataFrame({
        'True Values': y_gs[eval_metric1].to_numpy().flatten(),  # Ensure correct shape
        'Predictions': label_encoder.inverse_transform(y_pred_gs),
        'Probabilities': y_proba_gs.max(axis=1),  # Probability of the predicted class
    })

    # Optionally, you can include the index or sample IDs if available in your original DataFrame
    results_df['sample'] = em12_ml_gs_counts_df.index  # Assuming the index is the sample ID

    results_df = results_df.merge(final_subset_df[["sample", eval_metric2]], left_on='sample', right_on='sample')
    results_df.index = results_df["sample"]


    # Save the DataFrame to a CSV file
    results_df.to_csv('./results_davide_meeting/causistica2/gold_standard_tumor_not_gender_predictions.csv', index=False)
    print("Predictions saved to './results_davide_meeting/causistica2/gold_standard_tumor_not_gender_predictions.csv'.")

    print("done")

    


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
