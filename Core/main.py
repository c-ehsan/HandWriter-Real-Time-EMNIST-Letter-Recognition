#import libraries and create global variables
from sklearn.neural_network import MLPClassifier 
from data import LoadData


        


class Model:
    """this model wrapped by scikit-learn"""
    def __init__(self,):
        loader=LoadData()
        self.x_train,self.y_train,self.x_test,self.y_test=loader.load_data()




    def train(self,hidden_layer_sizes:tuple,activation:str,solver:str,learning_rate:float,**kwargs):
        self.model=MLPClassifier(
            hidden_layer_sizes,
            activation,
            solver,
            learning_rate
        )
        self.model.fit(self.x_train,self.y_train)

    def visualize(self):
        pass





    def predict(self):
        self.model.predict(self.x_test,self.y_test)







