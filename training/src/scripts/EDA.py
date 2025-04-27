
import os
import time
import polars as pl
import pandas as pd
import seaborn as sns
from collections import Counter
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


class ExploratioryDataAnalsys:

    @staticmethod
    def get_unique_filename(base_name, dataset_type, extension="png"):
        """Genera un nombre de archivo único basado en el tipo de dataset."""
        timestamp = int(time.time())  # Obtiene el tiempo actual en segundos
        return f"{base_name}_{dataset_type}_{timestamp}.{extension}"

    @staticmethod
    def histogram(df, colname, dataset_type, save_dir="../results/6.ml_guillermo2"):
        """Genera y guarda un histograma con un nombre único basado en el tipo de dataset."""
        plt.figure()
        df[colname].hist()
        plt.title(f"{colname} ({dataset_type})")
        plt.xlabel("Value Counts")
        plt.ylabel("Frequency")

        # Crear directorio si no existe
        os.makedirs(save_dir, exist_ok=True)

        # Guardar con nombre único
        filename = ExploratioryDataAnalsys.get_unique_filename(f"{save_dir}/histogram", dataset_type)
        plt.savefig(filename)
        plt.close()

    @staticmethod
    def multiple_histograms(df, dataset_type, save_dir="../results/1.ml_nosmote_tumor_status"):
        """Genera y guarda múltiples histogramas con un nombre único basado en el tipo de dataset."""
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        fig.tight_layout(pad=4.0)

        for i, col in enumerate(df.columns):
            ax = axes[i // 5, i % 5]
            df[col].hist(ax=ax, bins=30)
            ax.set_title(col)

        # Crear directorio si no existe
        os.makedirs(save_dir, exist_ok=True)

        # Guardar con nombre único
        filename = ExploratioryDataAnalsys.get_unique_filename(f"{save_dir}/multiple_histograms", dataset_type)
        plt.savefig(filename)
        plt.close()

    @staticmethod
    def boxplot(df, eval_metric, biomarker, dataset_type, save_dir="../results/6.ml_guillermo2"):
        """Genera y guarda un boxplot con un nombre único basado en el tipo de dataset."""
        plt.figure()
        sns.boxplot(x=eval_metric, y=biomarker, data=df)
        plt.title(f"Boxplot of {biomarker} by {eval_metric} ({dataset_type})")

        # Crear directorio si no existe
        os.makedirs(save_dir, exist_ok=True)

        # Guardar con nombre único
        filename = ExploratioryDataAnalsys.get_unique_filename(f"{save_dir}/boxplot", dataset_type)
        plt.savefig(filename)
        plt.close()

    @staticmethod
    def scatterplot(df, eval_metric, male_biomarkers, female_biomarkers, dataset_type, save_dir="../results/6.ml_guillermo2"):
        """Genera y guarda un scatterplot con un nombre único basado en el tipo de dataset."""
        plt.figure()
        sns.scatterplot(x=female_biomarkers, y=male_biomarkers, data=df, hue=eval_metric)
        plt.title(f"Scatterplot of {female_biomarkers} vs {male_biomarkers} ({dataset_type})")

        # Crear directorio si no existe
        os.makedirs(save_dir, exist_ok=True)

        # Guardar con nombre único
        filename = ExploratioryDataAnalsys.get_unique_filename(f"{save_dir}/scatterplot", dataset_type)
        plt.savefig(filename)
        plt.close()

    @staticmethod
    def pca(X, y, eval_metric, dataset_type, save_dir="../results/1.ml_nosmote_tumor_status"):
        """Genera y guarda un gráfico PCA con un nombre único basado en el tipo de dataset."""
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)

        pca_df = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'])
        pca_df[eval_metric] = y.values

        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=pca_df, x='PC1', y='PC2', hue=eval_metric, palette='viridis', s=100, alpha=0.7)
        plt.title(f'PCA de Expresión Génica (PC1 vs PC2) ({dataset_type})')
        plt.xlabel('Componente Principal 1')
        plt.ylabel('Componente Principal 2')
        plt.legend(title=f"{eval_metric}")
        plt.grid(True)

        # Crear directorio si no existe
        os.makedirs(save_dir, exist_ok=True)

        # Guardar con nombre único
        filename = ExploratioryDataAnalsys.get_unique_filename(f"{save_dir}/pca_2", dataset_type)
        plt.savefig(filename)
        plt.close()



# class ExploratioryDataAnalsys:

#     @staticmethod
#     def get_counts(df, metrics):
#         """ """
#         return df[metrics].astype(str).agg(' '.join, axis=1)
        

#     @staticmethod
#     def histogram(df, colname):
#         """ """
#         df[colname].hist()
#         plt.title(colname)
#         plt.xlabel("Value Counts")
#         plt.ylabel("Frecuency")

#         plt.savefig("../results/6.ml_guillermo2/histogram.png")
#         plt.close()

#     @staticmethod
#     def multiple_histograms(df):

#         # 10 samples
#         fig, axes = plt.subplots(2, 5, figsize=(20, 8))
#         fig.tight_layout(pad=4.0)
        
#         # 
#         for i, col in enumerate(df.columns):
#             ax = axes[i // 5, i % 5]  
#             df[col].hist(ax=ax, bins=30)  
#             ax.set_title(col)  

#         plt.savefig("../results/1.ml_nosmote_tumor_status/multiple_histograms.png")
#         plt.close()
    
#     @staticmethod
#     def boxplot(df, eval_metric, biomarker):
#         sns.boxplot(x=eval_metric, y=biomarker, data=df)
#         plt.savefig("../results/6.ml_guillermo2/boxplot.png")
#         plt.close()
    
#     @staticmethod
#     def scatterplot(df, eval_metric, male_biomarkers, female_biomarkers):
#         sns.scatterplot(x=female_biomarkers, y=male_biomarkers, data=df, hue=eval_metric)
#         plt.savefig("../results/6.ml_guillermo2/scatterplot.png")
#         plt.close()

#     @staticmethod
#     def pca(X, y, eval_metric):
#         """ """

#         # pca = PCA(n_components=75)  
#         # X_pca = pca.fit_transform(X)

#         # # Crear un nuevo DataFrame con los componentes principales y la categoría
#         # pca_df = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'])
#         # pca_df[eval_metric] = y.values

#         # # Visualizar los dos primeros componentes en un gráfico 2D
#         # plt.figure(figsize=(10, 6))
#         # sns.scatterplot(data=pca_df, x='PC1', y='PC2', hue=eval_metric, palette='viridis', s=100, alpha=0.7)
#         # plt.title('PCA de Expresión Génica (PC1 vs PC2)')
#         # plt.xlabel('Componente Principal 1')
#         # plt.ylabel('Componente Principal 2')
#         # plt.legend(title=f"{eval_metric}")
#         # plt.grid(True)
#         # plt.savefig("../results/1.ml_nosmote_tumor_status/pca_75.png")
#         # plt.show()


#         pca = PCA(n_components=2)  
#         X_pca = pca.fit_transform(X)

#         # Crear un nuevo DataFrame con los componentes principales y la categoría
#         pca_df = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'])
#         pca_df[eval_metric] = y.values

#         # Visualizar los dos primeros componentes en un gráfico 2D
#         plt.figure(figsize=(10, 6))
#         sns.scatterplot(data=pca_df, x='PC1', y='PC2', hue=eval_metric, palette='viridis', s=100, alpha=0.7)
#         plt.title('PCA de Expresión Génica (PC1 vs PC2)')
#         plt.xlabel('Componente Principal 1')
#         plt.ylabel('Componente Principal 2')
#         plt.legend(title=f"{eval_metric}")
#         plt.grid(True)
#         plt.savefig("../results/1.ml_nosmote_tumor_status/pca_2.png")
#         plt.close()
#     # def get_counts(self, df, metric1, metric2):
#     #     """ """
#     #     df = df.with_columns(
#     #         (df[metric1] + " " + df[metric2]).alias(f"{metric1}_{metric2}")
#     #     )

#     #     total_counts = (
#     #         df
#     #         .group_by(f"{metric1}_{metric2}")  # Agrupar por 'tumor_status_gender'
#     #         .agg(pl.len().alias('count'))  # Contar las ocurrencias
#     #     )

#     #     print(f"Total counts for {metric1} and {metric2} ({total_counts['count'].sum()}):\n{total_counts}")
#     #     return total_counts
