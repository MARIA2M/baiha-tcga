import magic
import numpy as np
import pandas as pd
import polars as pl

class FileProcessor: 

    extensions = {
        "plain":".txt", 
        "octet-stream":".parquet", 
        "gzip":".gz"
    }   
    
    values_to_remove = [
        '[Discrepancy]', 
        '[Unknown]', 
        None,
        np.nan 
        ] 
    
    valid_labels = {
        "tumor_status": ["WITH TUMOR","TUMOR FREE"],
        "gender": ["MALE", "FEMALE"]
    }

    @classmethod
    def covert2parquet(cls, filename):
        """ """
        input_type = magic.from_file(filename, mime=True)
        extension = input_type.split('/')[1]

        # Manejo de tipos de archivo
        if extension == "octet-stream":
            return filename  # Retorna el archivo sin cambios

        if extension == "gzip":
            input_df = pd.read_csv(filename, compression='gzip', delimiter='\t')

        elif extension == "plain":
            input_df = pd.read_csv(filename, delimiter='\t')

        else:
            raise ValueError(f"Unsupported file type: {extension}")

        # Eliminar la extensión actual si es necesaria
        base_filename = filename.removesuffix(cls.extensions.get(extension, ''))

        # Guardar el DataFrame como parquet
        output_filename = f"{base_filename}.parquet"
        input_df.to_parquet(output_filename, engine='pyarrow')

        return output_filename
    
    @classmethod
    def clean_missingness(cls, df, metrics):
        """ """
        for col in metrics:
            df = df[~df[col].isin(cls.values_to_remove)]
        return df

    
    @staticmethod
    def remove_duplicates(df, metrics):
        """ """
        for metric in metrics:
            print(df.groupby(metric).filter(lambda x: len(x) > 1).drop_duplicates())

            #print(df[metric].value_counts(ascending=True))

        
        
        # values_to_remove = ['[Discrepancy]', '[Unknown]', np.nan ]  # Cambia np.nan por None en Polars
        # return df.filter(~pl.col(metric).is_in(values_to_remove))

    



    
        # input_type = magic.from_file(filename, mime=True)
        # extension =  input_type.split('/')[1]

        # if extension == "octet-stream":
        #     return filename 
        
        # if extension == "gzip":
        #     input_df = pd.read_csv(filename, compression='gzip', delimiter='\t')

        # if extension == "plain":
        #     input_df = pd.read_csv(filename, delimiter='\t')

        # if filename.endswith(cls.file_formats[extension]):
        #     filename.removesuffix(cls.file_formats[extension])

        # input_df.to_parquet(f"{filename}.parquet", engine='pyarrow')
        # return f"{filename}.parquet"


