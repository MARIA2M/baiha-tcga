#!/usr/bin/env python
# coding: utf-8

# In[1]:
# python scripts/5.ml_fatemeh

import numpy as np
import pandas as pd
from collections import Counter
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import MaxAbsScaler
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import accuracy_score ,classification_report,confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
import optuna
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV, calibration_curve


# In[2]:


metadata = pd.read_csv(r"../data/Survival_SupplementalTable_S1_20171025_xena_sp", sep='\t')
data = pd.read_csv(r'../data/EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz',sep='\t', compression="gzip")


# In[3]:


metadata['tumor_status_gender'] = metadata['tumor_status'] + metadata['gender']
tumor_gender_count = Counter(metadata[metadata['cancer type abbreviation'] == 'KIRC']['tumor_status_gender'])
print(tumor_gender_count)


# In[4]:


filtered_samples = metadata[(metadata['cancer type abbreviation'] == 'KIRC') &
                            (metadata['tumor_status'].isin(['TUMOR FREE', 'WITH TUMOR']))]
print("Total filtered samples: ", len(filtered_samples))


samples_with_labels = filtered_samples[['sample', 'tumor_status']].drop_duplicates()
print("Samples with labels: ", len(samples_with_labels))
#print(samples_with_labels)

samples = samples_with_labels['sample']
print("Sample IDs to be used: ", len(samples))

missing_expression_samples = samples[~samples.isin(data.columns)]
print("Samples without expression data: ", len(missing_expression_samples))
if len(missing_expression_samples) > 0:
    print("Missing expression data for samples: ", missing_expression_samples.tolist())


expression = data.loc[:, data.columns.isin(samples)]
if 'sample' in data.columns:
    expression.index = data['sample']
else:
    raise ValueError("The 'sample' column is missing in the data DataFrame.")
expression = expression.transpose()
#print(expression)


# In[5]:


samples_with_labels['sample'] = samples_with_labels['sample'].str.strip().str.upper()
expression.index = expression.index.str.strip().str.upper()
metadata['sample'] = metadata['sample'].str.strip().str.upper()
metadata['_PATIENT'] = metadata['_PATIENT'].str.strip().str.upper()
metadata['gender'] = metadata['gender'].str.strip().str.upper()


common_samples_with_labels = samples_with_labels[samples_with_labels['sample'].isin(expression.index)]
common_sample_ids = common_samples_with_labels['sample'].unique()
metadata_filtered = metadata[metadata['sample'].isin(common_sample_ids)]


gender_counts_per_class = metadata_filtered.groupby(['tumor_status', 'gender'])['sample'].count()
print("Number of male and female samples per tumor status class:")
print(gender_counts_per_class)


unique_gender_patients_per_class = metadata_filtered.groupby(['tumor_status', 'gender'])['_PATIENT'].nunique()
print("\nNumber of unique male and female patients per tumor status class:")
print(unique_gender_patients_per_class)



patients_with_multiple_samples = metadata_filtered['_PATIENT'].value_counts()
patients_with_multiple_samples = patients_with_multiple_samples[patients_with_multiple_samples > 1].index
multi_sample_patients = metadata_filtered[metadata_filtered['_PATIENT'].isin(patients_with_multiple_samples)]
patients_class_variation = multi_sample_patients.groupby('_PATIENT')['tumor_status'].nunique()
patients_in_different_classes = patients_class_variation[patients_class_variation > 1]
print(multi_sample_patients)

if len(patients_in_different_classes) > 0:
    print("\nPatients with samples in different tumor status classes:")
    print(patients_in_different_classes)
else:
    print("\nAll samples from the same patients belong to the same tumor status class.")


# In[6]:


pd.set_option('display.max_rows', None)
def create_golden_standard_from_patients(multi_sample_patients, samples_per_group=18, seed=1000):
    golden_standard = []

    np.random.seed(seed)

    for (status, gender), group in multi_sample_patients.groupby(['tumor_status', 'gender']):
        patients = group['_PATIENT'].unique()
        

        selected_samples = pd.DataFrame(columns=['sample', '_PATIENT', 'tumor_status', 'gender'])
        
        for patient in patients:
            patient_samples = group[group['_PATIENT'] == patient]
            if len(patient_samples) > 1:  
                if len(selected_samples) < samples_per_group:
                    n_samples = min(samples_per_group - len(selected_samples), len(patient_samples))
                    sampled = patient_samples.sample(n=n_samples, random_state=seed)
                    selected_samples = pd.concat([selected_samples, sampled], ignore_index=True)
                else:
                    break

        if not selected_samples.empty:
            golden_standard.append(selected_samples)

    
    if golden_standard:  
        golden_standard_df = pd.concat(golden_standard).reset_index(drop=True)
        return golden_standard_df[['sample', '_PATIENT', 'tumor_status', 'gender']]
    else:
        print("No samples available for the golden standard dataset.")
        return pd.DataFrame(columns=['sample', '_PATIENT', 'tumor_status', 'gender'])



golden_standard_df = create_golden_standard_from_patients(multi_sample_patients, samples_per_group=18, seed=1000)
print("\nGolden Standard Dataset:")
print(golden_standard_df)


golden_standard_counts = golden_standard_df.groupby(['tumor_status', 'gender']).size()
print("\nCount of samples in each tumor status and gender in the golden standard dataset:")
print(golden_standard_counts)

merged_df = golden_standard_df.merge(expression, left_on='sample', right_index=True, how='inner')
saved_gs = merged_df
X_gs = merged_df.drop(columns=['sample', '_PATIENT', 'tumor_status', 'gender'])
y_gs = merged_df['tumor_status']
label_encoder = LabelEncoder()
y_gs_encoded = label_encoder.fit_transform(y_gs)


# In[7]:


training_data = metadata_filtered[~metadata_filtered['sample'].isin(golden_standard_df['sample'])]
print("Training data shape: ", training_data.shape)

training_sample_ids = training_data['sample'].values
expression_training = expression.loc[training_sample_ids]
training_features = expression_training.reset_index()
training_features = training_features.rename(columns={'index': 'sample'})
training_data_with_features = pd.merge(training_data[['sample']], training_features, on='sample')
print("Training data shape with expression features:", training_data_with_features.shape)

training_data_with_labels = pd.merge(training_data[['sample', 'tumor_status']], training_data_with_features, on='sample')
print("Training data shape with labels:", training_data_with_labels.shape)
print(training_data_with_labels.head(10))

X = training_data_with_labels.drop(columns=['sample', 'tumor_status'])  
y = training_data_with_labels['tumor_status'] 
print( X.shape, y.shape)


# In[8]:


test_set = training_data_with_labels[training_data_with_labels['sample'].isin(multi_sample_patients['sample'])]


n_per_class = 50
X_test_list = []
y_test_list = []

for class_label in training_data_with_labels['tumor_status'].unique():
    class_samples = test_set[test_set['tumor_status'] == class_label]
    if len(class_samples) >= n_per_class:
        sampled_class = class_samples.sample(n=n_per_class, random_state=123)  
    else:
        print(f"Warning: Not enough samples for class '{class_label}' in test set. Taking all available samples.")
        sampled_class = class_samples

    X_test_list.append(sampled_class.drop(columns=['tumor_status']))  
    y_test_list.append(sampled_class['tumor_status'])

X_test = pd.concat(X_test_list, axis=0).reset_index(drop=True)  
y_test = pd.concat(y_test_list, axis=0).reset_index(drop=True)

class_counts = y_test.value_counts()
for class_label in training_data_with_labels['tumor_status'].unique():
    if class_counts.get(class_label, 0) < n_per_class:
        additional_needed = n_per_class - class_counts.get(class_label, 0)
        
        additional_samples = training_data_with_labels[
            (training_data_with_labels['tumor_status'] == class_label) & 
            (~training_data_with_labels['sample'].isin(X_test['sample']))
        ]
        
        if len(additional_samples) > 0:
            sampled_additional = additional_samples.sample(n=additional_needed, random_state=123)
            X_test = pd.concat([X_test, sampled_additional.drop(columns=['tumor_status'])], axis=0)
            y_test = pd.concat([y_test, sampled_additional['tumor_status']], axis=0)

train_set_candidates = training_data_with_labels[~training_data_with_labels['sample'].isin(X_test['sample'])]

# Correct way to access the columns
train_set_samples = train_set_candidates[['sample', 'tumor_status']]
metadata_samples = metadata[['sample', 'gender']]

# Merge the DataFrames on the 'sample' column
merged_training_df = pd.merge(train_set_samples, metadata_samples, on='sample', how='inner')
merged_training_df.to_csv("../results/5.ml_fatemeh/train_fatemeh.csv", sep=",", index=True, index_label="ID")

X_train = train_set_candidates.drop(columns=['sample', 'tumor_status'])
y_train = train_set_candidates['tumor_status']

X_test = X_test.drop(columns=['sample'], errors='ignore')
print("Training data shape:", X_train.shape, y_train.shape)
print("Test data shape:", X_test.shape, y_test.shape)

print("Training class distribution:\n", y_train.value_counts())
print("Test class distribution:\n", y_test.value_counts())


# In[45]:


label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
print(y_train_encoded.shape)
y_test_encoded = label_encoder.transform(y_test)
print(y_test_encoded.shape)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
pca = PCA(n_components=75)  
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

print("Training set shape after PCA: ", X_train_pca.shape)
print("Test set shape after PCA: " , X_test_pca.shape)


def objective(trial):
    param = {
        'verbosity': 0,
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'booster': 'gbtree',
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.3),
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'gamma': trial.suggest_float('gamma', 1e-3, 1),
        'subsample': trial.suggest_float('subsample', 0.5, 1),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1),
        'lambda': trial.suggest_float('lambda', 1e-3, 10),
        'alpha': trial.suggest_float('alpha', 1e-3, 10),
        'scale_pos_weight': trial.suggest_float('scale_pos_weight', 0, 1.0)
    }

    model = xgb.XGBClassifier(**param, use_label_encoder=False)
    model.fit(X_train_pca, y_train_encoded)
    y_pred = model.predict(X_test_pca)
    accuracy = accuracy_score(y_test_encoded, y_pred)
    
    return accuracy  

class TQDMProgressBarCallback:
    def __init__(self, n_trials):
        self.pbar = tqdm(total=n_trials)

    def __call__(self, study, trial):
        self.pbar.update(1)


n_trials = 100
study = optuna.create_study(direction="maximize")
progress_bar = TQDMProgressBarCallback(n_trials)
study.optimize(objective, n_trials=n_trials, callbacks=[progress_bar])
progress_bar.pbar.close()


best_params = study.best_params
print("Best hyperparameters: ", best_params)


final_model = xgb.XGBClassifier(**best_params, use_label_encoder=False)
final_model.fit(X_train_pca, y_train_encoded)
y_pred_final = final_model.predict(X_test_pca)
final_accuracy = accuracy_score(y_test_encoded, y_pred_final)
print(f"Final accuracy on the test set: {final_accuracy:.4f}")

precision = precision_score(y_test_encoded, y_pred_final)
recall = recall_score(y_test_encoded, y_pred_final)
f1 = f1_score(y_test_encoded, y_pred_final)
roc_auc = roc_auc_score(y_test_encoded, final_model.predict_proba(X_test_pca)[:, 1])

print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")


# 4. Evaluating on the GS dataset
X_gs_pca = pca.transform(X_gs)
y_gs_pred = final_model.predict(X_gs_pca)

X_gs_pca = pca.transform(X_gs)  # Transformar X_gs usando el objeto PCA ya ajustado

# Hacer predicciones sobre los datos transformados
y_gs_pred = final_model.predict(X_gs_pca)

# Crear un DataFrame con los resultados
results_df = pd.DataFrame({
    'sample': saved_gs['sample'],  # Columna 'sample' del DataFrame original
    'tumor_status': saved_gs['tumor_status'],  # Columna 'tumor_status' original
    'prediction': label_encoder.inverse_transform(y_gs_pred),  # Predicciones del modelo
    'gender': saved_gs['gender']  # Columna 'gender' del DataFrame original
})

# Guardar el DataFrame en un archivo CSV (opcional)
results_df.to_csv('../results/5.ml_fatemeh/gold_standard_predictions.csv', index=False, sep=",")
print("Predictions saved to '../results/5.ml_fatemeh/gold_standard_predictions.csv'.")

# Mostrar el DataFrame (opcional)

gs_accuracy = accuracy_score(y_gs_encoded, y_gs_pred)
print(f"Accuracy on the golden standard dataset: {gs_accuracy:.4f}")

print("\nClassification Report on the golden standard dataset:")
print(classification_report(y_gs_encoded, y_gs_pred, target_names=label_encoder.classes_))




# In[12]:


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
pca = PCA()
pca.fit(X_scaled)

explained_variance_ratio = pca.explained_variance_ratio_
cumulative_variance = pca.explained_variance_ratio_.cumsum()
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.bar(range(1, len(explained_variance_ratio) + 1), explained_variance_ratio, alpha=0.5, align='center', label='individual explained variance')
plt.ylabel('Explained variance ratio')
plt.xlabel('Principal components')
plt.title('Explained Variance Ratio by Components')

plt.subplot(1, 2, 2)
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o', linestyle='--', label='cumulative explained variance')
plt.ylabel('Cumulative explained variance')
plt.xlabel('Principal components')
plt.axhline(y=0.80, color='r', linestyle='--')  
plt.axvline(x=(cumulative_variance >= 0.80).argmax() + 1, color='r', linestyle='--')  
plt.title('Cumulative Explained Variance')

plt.tight_layout()
plt.show()



eigenvalues = pca.explained_variance_
optimal_components = np.sum(eigenvalues > 1)
print(f'Number of components to retain (Kaiser Rule): {optimal_components}')
plt.figure(figsize=(8, 6))
plt.plot(np.arange(1, len(eigenvalues) + 1), eigenvalues, marker='o', linestyle='--')
plt.axhline(y=1, color='r', linestyle='-')  # Kaiser rule threshold
plt.title('Eigenvalues (Explained Variance) for each PCA component')
plt.xlabel('PCA component number')
plt.ylabel('Eigenvalue (Explained Variance)')
plt.show()


# Plot the scree plot
plt.figure(figsize=(8, 6))
plt.plot(np.arange(1, len(eigenvalues) + 1), eigenvalues, marker='o', linestyle='--')
plt.title('Scree Plot')
plt.xlabel('Principal Component Number')
plt.ylabel('Eigenvalue (Explained Variance)')
plt.grid(True)
plt.show()



# In[18]:


pc1 = X_train_pca[:, 0]  
pc2 = X_train_pca[:, 1]  

# Create a scatter plot
plt.figure(figsize=(8, 6))
plt.scatter(pc1, pc2, c= y_train_encoded, cmap='viridis', edgecolor='k', s=50)
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('PCA: First two principal components')
plt.grid(True)
plt.show()


# In[24]:


from sklearn.manifold import TSNE

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
pca = PCA(n_components=5)  
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)



tsne = TSNE(n_components=2, random_state=1000)
X_tsne = tsne.fit_transform(X_train_pca)


plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_train_encoded, cmap='viridis', edgecolor='k', s=50)
plt.xlabel('t-SNE Component 1')
plt.ylabel('t-SNE Component 2')
plt.title('t-SNE Visualization of PCA Components')


plt.colorbar(scatter, label=y_train_encoded)

plt.grid(True)
plt.show()


# In[38]:


from scipy.stats import ttest_ind
from scipy.stats import f_oneway

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

gene_variances = X.var(axis=0)
filtered_genes_indices = np.where(gene_variances > threshold)[0]  
filtered_genes = X.columns[filtered_genes_indices] 
print(len(filtered_genes))


p_values = []
for gene_index in filtered_genes_indices:
    group_data = [X_scaled[y == label][:, gene_index] for label in np.unique(y)]
    
    stat, p_value = f_oneway(*group_data)
    p_values.append(p_value)


anova_results = pd.DataFrame({
    'gene': filtered_genes,
    'p_value': p_values
})


significant_genes = anova_results[anova_results['p_value'] < 0.05]


print(f"Number of significant genes after ANOVA: {len(significant_genes)}")
