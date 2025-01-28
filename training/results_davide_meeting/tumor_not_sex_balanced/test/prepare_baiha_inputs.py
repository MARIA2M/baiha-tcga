import os
import sys
import pandas as pd


TRAIN_CSV = sys.argv[1]

def main():

    df = pd.read_csv(TRAIN_CSV, sep=",")

    print([ colname for colname in df.columns if 'gender' in colname ])



if __name__=="__main__":
    main()

