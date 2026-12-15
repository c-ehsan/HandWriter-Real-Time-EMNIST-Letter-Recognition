#import libraries and create global variables

import numpy as np 
from sklearn.model_selection import train_test_split
from .config import DataLoader
import matplotlib.pyplot as plt
import pandas as pd
class LoadData:
    CLASS_NAMES=(
        [chr(i) for i in range(ord("A"),ord("Z")+1)]
    )



    def __init__(self):
        data=DataLoader.load_data()
        self.df=pd.read_csv(data["Dataset_path"])
        print("\nClass distribution:")







    def split_dataset(self,images,labels):

        x_train,x_test,y_train,y_test=train_test_split(
            images,
            labels,
            test_size=0.3,
            random_state=42,
            stratify=labels)

        return (x_train,y_train) , (x_test,y_test)
    


    def preprocess(self,images,labels):
        #reshape
        images = images.reshape(-1,28,28)

        #transpose
        images=np.transpose(images,(0,2,1))

        #reshape
        images=images.reshape(-1,784)

        #normalize data
        
        images=images.astype(np.float32)/255.0

        #Keep labels as integer values
        labels=labels.astype(np.int64)

        return images , labels

    def load_data(self):
        #Load EMNIST ByClass
        x=self.df.drop("0",axis=1).values
        y=self.df["0"].values



        #preprocess
        x , y = self.preprocess(x,y)




        #split data
        (self.x_train, self.y_train), (self.x_test, self.y_test)=self.split_dataset(images=(x),labels=(y))






        

        return (self.x_train, self.y_train), (self.x_test, self.y_test)


    def display_data_sample(self):


        plt.figure(figsize=(10,6))

        for i in range(20):
            plt.subplot(5,4,i+1)
            plt.imshow(self.x_test[i].reshape(28,28),cmap="gray")
            plt.title(f"True_data: {self.CLASS_NAMES[self.y_test[i]]}")
            plt.axis("off")
            plt.tight_layout()
        plt.show()



data=LoadData()
data.load_data()
data.display_data_sample()