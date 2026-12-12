#import libraries and create global variables
import json 
import pandas as pd 
import os 
from pathlib import Path

class DataLoader:
    ROOT_PATH=Path(os.getcwd()).parent
    File_PATH="desktop/datasets/A_Z Handwritten Data.csv"
    DATASET_PATH=os.path.join(ROOT_PATH,File_PATH)
    @classmethod
    def load_data(cls):
        with open("config.json","r+") as f:
            return json.load(f)

            


if __name__=="__main__":
    loader=DataLoader.load_data()
    df=pd.read_csv(loader["Dataset_path"])
    df.info()

    X=df.drop("0",axis=1).values
    y=df["0"].values




    




        



        
       

