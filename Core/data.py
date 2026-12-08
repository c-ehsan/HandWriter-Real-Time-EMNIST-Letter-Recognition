#import libraries and create global variables
#With sklearn
# MLPClassifier(
#     hidden_layer_sizes=(3,3),
#     activation="relu",
#     solver="adam",
#     learning_rate=0.001,
#     beta_1=0.9,
#     beta_2=0.999,
#     alpha=0.0001,
#     batch_size=250,
#     max_iter=100,
#     n_iter_no_change=10,
#     early_stopping=True,
#     warm_start=True,
#     epsilon=0.000000001,
#     validation_fraction=0.1,
#     verbose=True,
# )
import numpy as np 
from keras.datasets import mnist
from keras.utils import to_categorical
class LoadData:
    def __init__(self):
        self.x_train=None
        self.x_test=None
        self.y_train=None
        self.y_test=None
 



    def load_data(self):
        (self.x_train,self.y_test) , (self.x_test,self.y_test)=mnist.load_data()

        x_train=self.x_train/255.0
        x_test=self.x_test/255.0 
        y_train=to_categorical(self.y_train)
        y_test=to_categorical(self.y_test)
        return (x_train ,y_train) , (x_test , y_test)

    




loader=LoadData()
data=loader.data_loader()
print(data)