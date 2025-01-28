# Importar librerías necesarias
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
# from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve

# 1. Carga y Verificación de Datos
print("=== Paso 1: Carga y Verificación de Datos ===")
metadata = pd.read_csv("metadata.csv", sep="\t")  # columnas: codigo_muestra, sexo, enfermedad
counts = pd.read_csv("counts.csv", index_col=0, sep="\t")  # genes en filas, muestras en columnas

print("\n=== Metadatos (primeras 5 filas) ===")
print(metadata.head())
print("\n=== Counts (primeras 5 filas) ===")
print(counts.head())

# Verificar correspondencia de muestras
common_samples = metadata['codigo_muestra'].isin(counts.columns)
metadata_filtered = metadata[common_samples].reset_index(drop=True)
counts_filtered = counts[metadata_filtered['codigo_muestra']]

print(f"\nNúmero de muestras en metadatos originales: {metadata.shape[0]}")
print(f"Número de muestras en counts originales: {counts.shape[1]}")
print(f"Número de muestras comunes: {common_samples.sum()}")

print("\n=== Metadatos Filtrados (primeras 5 filas) ===")
print(metadata_filtered.head())
print("\n=== Counts Filtrados (primeras 5 filas) ===")
print(counts_filtered.head())

# 2. Preprocesamiento de Datos
print("\n=== Paso 2: Preprocesamiento de Datos ===")
min_expression = 1
min_samples = 0.2 * counts_filtered.shape[1]
filtered_genes = counts_filtered.gt(min_expression).sum(axis=1) >= min_samples
filtered_counts = counts_filtered[filtered_genes]

print(f"\nNúmero de genes antes del filtrado: {counts_filtered.shape[0]}")
print(f"Número de genes después del filtrado: {filtered_counts.shape[0]}")

print("\n=== Genes Filtrados (primeras 5 filas) ===")
print(filtered_counts.head())

# 3. Análisis Exploratorio de Datos (EDA)
print("\n=== Paso 3: Análisis Exploratorio de Datos (EDA) ===")
print(filtered_counts.T)
data_transposed = filtered_counts.T
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data_transposed)

print("\n=== Datos Transpuestos (primeras 5 filas) ===")
print(data_transposed.head())

# PCA
pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled_data)

# Añadir resultados de PCA al metadata
metadata_filtered['PC1'] = pca_result[:, 0]
metadata_filtered['PC2'] = pca_result[:, 1]

print("\n=== Componentes Principales (primeras 5 filas) ===")
print(metadata_filtered[['PC1', 'PC2']].head())

# Visualización PCA
plt.figure(figsize=(8,6))
sns.scatterplot(x='PC1', y='PC2', hue='enfermedad', data=metadata_filtered, palette='Set1')
plt.title('PCA de Expresión Génica')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.legend(title='Enfermedad')
plt.show()

# Mapa de calor
plt.figure(figsize=(10, 8))
sns.heatmap(filtered_counts, cmap='viridis', xticklabels=False, yticklabels=False)
plt.title('Mapa de Calor de Expresión Génica')
plt.xlabel('Muestras')
plt.ylabel('Genes')
plt.show()

# 4. Manejo del Desbalance de Datos
print("\n=== Paso 4: Manejo del Desbalance de Datos ===")
X = filtered_counts.T
y = metadata_filtered['enfermedad']

X_df = pd.DataFrame(X, index=metadata_filtered['codigo_muestra'], columns=filtered_counts.index)
X_df['sexo'] = metadata_filtered['sexo']
X_df['enfermedad'] = metadata_filtered['enfermedad']

print("\n=== Datos Antes de Balancear (Distribución de 'enfermedad') ===")
print(y.value_counts())

# Codificación de variables categóricas
X_encoded = pd.get_dummies(X_df, columns=['sexo'], drop_first=True)

print("\n=== Datos Codificados (primeras 5 filas) ===")
print(X_encoded.head())

# Separar características y etiqueta
X_features = X_encoded.drop('enfermedad', axis=1)
y_labels = X_encoded['enfermedad']

# Manejo de desbalance con SMOTE
smote = SMOTE(random_state=123)
X_balanced, y_balanced = smote.fit_resample(X_features, y_labels)

# Convertir de nuevo a DataFrame
data_balanced = pd.concat([pd.DataFrame(X_balanced, columns=X_features.columns),
                           pd.Series(y_balanced, name='enfermedad')], axis=1)

print("\n=== Datos Después de Balancear (Distribución de 'enfermedad') ===")
print(data_balanced['enfermedad'].value_counts())

# 5. Selección de Características (Genes)
print("\n=== Paso 5: Selección de Características (Genes) ===")
rf_initial = RandomForestClassifier(n_estimators=100, random_state=123)
rf_initial.fit(X_balanced, y_balanced)

importances = rf_initial.feature_importances_
feature_importances = pd.Series(importances, index=X_features.columns)

print("\n=== Top 10 Importancias de Características ===")
print(feature_importances.nlargest(10))

top_n = 500
selected_genes = feature_importances.nlargest(top_n).index.tolist()

print(f"\nNúmero de genes seleccionados: {len(selected_genes)}")

data_balanced_selected = data_balanced[selected_genes + ['enfermedad']]

print("\n=== Datos Balanceados con Genes Seleccionados (primeras 5 filas) ===")
print(data_balanced_selected.head())

# 6. Construcción del Modelo de Machine Learning
print("\n=== Paso 6: Construcción del Modelo de Machine Learning ===")
X = data_balanced_selected.drop('enfermedad', axis=1)
y = data_balanced_selected['enfermedad']

print("\n=== Distribución de Clases Antes de la División ===")
print(y.value_counts())

# División en entrenamiento y prueba (80% - 20%) con estratificación
X_train, X_test, y_train, y_test = train_test_split(X, y, 
                                                    test_size=0.2, 
                                                    random_state=123, 
                                                    stratify=y)

print(f"\n=== Conjunto de Entrenamiento: {X_train.shape[0]} muestras ===")
print(f"=== Conjunto de Prueba: {X_test.shape[0]} muestras ===")
print("\n=== Distribución de Clases en Entrenamiento ===")
print(y_train.value_counts())
print("\n=== Distribución de Clases en Prueba ===")
print(y_test.value_counts())

# Entrenamiento de Random Forest
model_rf = RandomForestClassifier(n_estimators=100, random_state=123)
model_rf.fit(X_train, y_train)

print("\n=== Modelo Random Forest Entrenado ===")
print(model_rf)

# Predicciones
predictions = model_rf.predict(X_test)

print("\n=== Predicciones Realizadas (primeras 10) ===")
print(predictions[:10])

# 7. Evaluación del Modelo
print("\n=== Paso 7: Evaluación del Modelo ===")
confusion_mat = confusion_matrix(y_test, predictions)
print("\n=== Matriz de Confusión ===")
print(confusion_mat)

classification_rep = classification_report(y_test, predictions)
print("\n=== Reporte de Clasificación ===")
print(classification_rep)

# Cálculo de ROC AUC
y_prob = model_rf.predict_proba(X_test)[:, 1]  # Probabilidades para la clase 'without_tumor'
# Asegurarse de que 'without_tumor' es la clase positiva
if model_rf.classes_[1] == 'without_tumor':
    y_prob = model_rf.predict_proba(X_test)[:, 1]
else:
    y_prob = model_rf.predict_proba(X_test)[:, 0]

roc_auc = roc_auc_score(y_test.map({'without_tumor':1, 'with_tumor':0}), y_prob)
fpr, tpr, thresholds = roc_curve(y_test.map({'without_tumor':1, 'with_tumor':0}), y_prob)

print(f"\n=== Valor de ROC AUC: {roc_auc:.2f} ===")

# Visualización de la curva ROC
plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--')  # Línea diagonal
plt.xlabel('Tasa de Falsos Positivos')
plt.ylabel('Tasa de Verdaderos Positivos')
plt.title('Curva ROC del Modelo Random Forest')
plt.legend(loc='lower right')
plt.show()

# 8. Interpretación y Validación Biológica
print("\n=== Paso 8: Interpretación y Validación Biológica ===")
importances_final = model_rf.feature_importances_
important_genes_df = pd.DataFrame({
    'Gene': X_train.columns,
    'Importance': importances_final
})

# Ordenar genes por importancia descendente
important_genes_sorted = important_genes_df.sort_values(by='Importance', ascending=False)

print("\n=== Top 20 Genes Importantes ===")
print(important_genes_sorted.head(20))

# Visualización de las importancias
top_20_genes = important_genes_sorted.head(20)
plt.figure(figsize=(10,8))
sns.barplot(x='Importance', y='Gene', data=top_20_genes, palette='viridis')
plt.title('Top 20 Genes Importantes según Random Forest')
plt.xlabel('Importancia')
plt.ylabel('Gene')
plt.show()
