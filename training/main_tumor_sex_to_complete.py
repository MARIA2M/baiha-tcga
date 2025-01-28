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


# Function to perform grid search and return the best model
def perform_grid_search(X_train, y_train_encoded, model, params, preprocessor_X):
    """ """
    #
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor_X),
        ('classifier', model)
    ])

    #
    scorer = make_scorer(roc_auc_score, multi_class='ovr', response_method='predict_proba')
    # bayes_search = BayesSearchCV(pipeline, params, cv=2, n_iter=2,  scoring=scorer, random_state=8,  verbose=3)
    # bayes_search.fit(X_train, y_train_transformed)
    # return bayes_search
    grid_search = GridSearchCV(pipeline, params, cv=4, scoring=scorer, n_jobs=4, verbose=3)
    grid_search.fit(X_train, y_train_encoded)
    return grid_search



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
    gs_info_df.to_csv("info_gs.csv", sep="\t", index=False)
    gs_cancer_counts_df.to_csv("counts_gs.csv", sep="\t", index=False)


    # COMBINE DATASETS
    #-------------------------------------------------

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

    # print(em12_ml_counts_df)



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


    ## Step 7: select most important genes for KIRC (?)


    ## Step 8: Include here manual step based on XGBoost results 



    # XGBOOST
    #-------------------------------------------------

    # Separation of features and target
    X = em12_ml_counts_df.drop(columns=['_'.join(metrics)])  
    y = em12_ml_counts_df[['_'.join(metrics)]]
    

    # Add bayesian noise feature 
    alpha, beta_param = 2, 5 
    n_samples = X.shape[0]
    noise_column = beta.rvs(alpha, beta_param, size=n_samples)
    X['bayesian_noise'] = noise_column

    print("Add bayesian noise feature.")


    # Convert all float64 columns to numeric
    numeric_cols = em12_ml_counts_df.select_dtypes(include=['float64']).columns.tolist()
    em12_ml_counts_df[numeric_cols] = em12_ml_counts_df[numeric_cols].apply(pd.to_numeric, errors='coerce')

    # Convertir todas las columnas de tipo object a categoría
    categorical_cols = em12_ml_counts_df.select_dtypes(include=['object']).columns.tolist()
    em12_ml_counts_df[categorical_cols] = em12_ml_counts_df[categorical_cols].astype('category')

    print("Convert types to numeric and category")


    # Subset training, test and validation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.25, random_state=42
    )
    print("Data split into training, testing and validation sets.")


    # Unify subsets by index IDData split into training, testing and validation sets
    joined_train_df = X_train.join(y_train)
    joined_test_df = X_test.join(y_test)
    joined_val_df = X_val.join(y_val)

    # Save subset to be evaluated by BAIHA
    joined_train_df.to_csv("train_subset.csv", sep="\t", index=True, index_label="ID")
    joined_test_df.to_csv("test_subset.csv", sep="\t", index=True, index_label="ID")
    joined_val_df.to_csv("validation_subset.csv", sep="\t", index=True, index_label="ID")

    print("Save CSVs from training,testing and validation sets.")


    # Preprocessing
    numeric_features =  list(em12_ml_counts_df.drop(columns=['_'.join(metrics)]).columns)
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])
    
    preprocessor_X = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            #('cat', categorical_transformer, categorical_features)
        ])
    
    # Don't required in this format (
    categorical_features = list(em12_ml_counts_df[['_'.join(metrics)]].columns)
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('encoder', OrdinalEncoder())
        #('encoder', LabelEncoder())
        #('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    # Y encoding
    y_train_encoded = categorical_transformer.fit_transform(y_train)
    y_test_encoded = categorical_transformer.fit_transform(y_test)
    y_val_encoded = categorical_transformer.fit_transform(y_val)

    print("Preprocessing setup completed.")    


    # # Define models and their hyperparameters
    # models = {
    #     'XGBoost': {
    #         'model': XGBClassifier(random_state=42),
    #         'params': {
    #             'classifier__n_estimators': Integer(100, 200),
    #             'classifier__max_depth': Integer(2,8),
    #             'classifier__learning_rate': Real(0.001,1.0, prior='log-uniform'),
    #             'classifier__subsample': Real(0.5, 1.0),
    #             'classifier__colsample_bytree': Real(0.5, 1.0),
    #             'classifier__colsample_bynode': Real(0.5, 1.0),
    #             'classifier__reg_alpha':  Real(0.0, 1.0),
    #             'classifier__reg_lambda':  Real(0.0, 10.0),
    #             'classifier__gamma':  Real(0.0, 10.0)
    #         }
    #     }
    # }

    # # Define models and their hyperparameters
    # models = {
    #     'XGBoost': {
    #         'model': XGBClassifier(random_state=42),
    #         'params': {
    #             'classifier__n_estimators': [100, 150, 200],  
    #             'classifier__max_depth': [2, 3, 4, 5, 6, 7, 8],
    #             'classifier__learning_rate': [0.001, 0.01, 0.1, 0.5, 1.0],  
    #             'classifier__subsample': [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    #             'classifier__colsample_bytree': [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    #             'classifier__colsample_bynode': [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    #             'classifier__reg_alpha': [0.0, 0.1, 0.5, 1.0],
    #             'classifier__reg_lambda': [0.0, 1.0, 5.0, 10.0],
    #             'classifier__gamma': [0.0, 0.1, 1.0, 5.0, 10.0]
    #         }
    #     }
    # }

    # Define models and their hyperparameters
    models = {
        'XGBoost': {
            'model': XGBClassifier(random_state=42),
            'params': {
                'classifier__n_estimators': [100, 200],  
                'classifier__max_depth': [2,8]
                #'classifier__learning_rate': [0.001,1.0],  
                # 'classifier__subsample': [0.5,1.0],
                # 'classifier__colsample_bytree': [0.5,1.0],
                # 'classifier__colsample_bynode': [0.5,1.0],
                # 'classifier__reg_alpha': [0.0,1.0],
                # 'classifier__reg_lambda': [0.0,10.0],
                # 'classifier__gamma': [0.0,10.0]
            }
        }
    }

    best_models = {}
    for model_name, model_info in models.items():
        print(f"Training {model_name}...")
        best_models[model_name] = perform_grid_search(X_train, y_train_encoded, model_info['model'], model_info['params'], preprocessor_X)
        print(f"{model_name} training completed.")


    results = []
    # Evaluate models
    for model_name, model in best_models.items():
        best_model = model.best_estimator_
        print("Best Hyperparameters:", model.best_params_)
        print("Best scores of CV (ROC AUC):", model.best_score_)

        # Visualization of important caracteristics 
        xgb_model = best_model.named_steps['classifier']
        plot_importance(xgb_model, max_num_features=50, importance_type='weight', feature_names=X.columns)
        plt.title('Importancia de Características en XGBoost')
        plt.show()

        # Test evaluation
        y_pred_test = best_model.predict(y_test_encoded)
        y_proba_test = best_model.predict_proba(y_test_encoded)
        roc_auc_test = roc_auc_score(y_test_encoded, y_proba_test, multi_class='ovr')
        accuracy_test = accuracy_score(y_test_encoded, y_pred_test)

        print(f'{model_name} Best Hyperparameters Test: {model.best_params_}')
        print(f'{model_name} ROC AUC Score Test: {roc_auc_test}')
        print(f'{model_name} Accuracy Test: {accuracy_test}')
        print(f'Test set evaluation:\n{classification_report(y_test_encoded, y_pred_test)}')

        # # Test evaluation
        # y_pred_test = best_model.predict(X_test) 
        # accuracy_test = accuracy_score(y_test, y_pred_test)
        # print(f'{model_name} Best Hyperparameters Test: {model.best_params_}')
        # print(f'{model_name} Accuracy Test: {accuracy_test}')
        # print(f'Test set evaluation:{classification_report(y_test, y_pred_test)}')

        # # Append test results to the results list
        results.append({
            'Model': model_name,
            'Set': 'Test',
            'True Labels': y_test,
            'Predictions': y_pred_test,
            'Accuracy': accuracy_test
        })

        # Validation evaluation
        y_pred_val = best_model.predict(X_val_encoded)
        y_proba_val = best_model.predict_proba(X_val_encoded)
        roc_auc_val = roc_auc_score(X_val_encoded, X_proba_val, multi_class='ovr')
        accuracy_val = accuracy_score(y_val_encoded, y_pred_val)

        print(f'{model_name} Best Hyperparameters Test: {model.best_params_}')
        print(f'{model_name} ROC AUC Score Test: {roc_auc_val}')
        print(f'{model_name} Accuracy Test: {accuracy_val}')
        print(f'Test set evaluation:\n{classification_report(y_val_encoded, y_pred_val)}')


        # # Validation evaluation
        # y_pred_val = best_model.predict(X_val)
        # accuracy_val = accuracy_score(y_val, y_pred_val)
        # print(f'{model_name} Best Hyperparameters Test: {model.best_params_}')
        # print(f'{model_name} Accuracy Test: {accuracy_val}')
        # print(f'Validation set evaluation:{classification_report(y_val, y_pred_val)}')

        # Append test results to the results list
        results.append({
            'Model': model_name,
            'Set': 'Validation',
            'True Labels': y_val,
            'Predictions': y_pred_val,
            'Accuracy': accuracy_val
        })

        # Create a DataFrame from the results list
        results_df = pd.DataFrame(results)

        # Save the results to a CSV file
        results_df.to_csv('model_evaluation_results.csv', index=False)

        print("Results saved to model_evaluation_results.csv")

    # # Select the best model based on accuracy
    # best_model_name = max(best_models, key=lambda name: accuracy_score(y_test, best_models[name].best_estimator_.predict(X_test)))
    # print(f'Best model: {best_model_name} with accuracy {accuracy_score(y_test, best_models[best_model_name].best_estimator_.predict(X_test))}')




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
