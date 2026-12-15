#import libraries and create gloabal variabels
from Core.model_train import Model
from Core.data import LoadData
from sklearn.model_selection import learning_curve
from sklearn.metrics import accuracy_score , mean_squared_error , mean_absolute_error,log_loss,roc_curve,roc_auc_score,confusion_matrix,precision_recall_curve,auc
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import label_binarize
import numpy as np
class Evaluation:
    def __init__(self):
        model_initializer=Model()
        loader=LoadData()
        (self.x_train,self.y_train),(self.x_test,self.y_test)=loader.load_data()

        self.model=model_initializer.load_best_model("models/best_model.pkl")
        
        self.binarize_y()

    def binarize_y(self):
        self.y_train_bin=label_binarize(self.y_train,classes=np.unique(self.y_train))
        self.y_test_bin=label_binarize(self.y_test,classes=np.unique(self.y_test))

    def report_metrics_scores(self):
        #Prediction
        self.y_pred=self.model.predict(self.x_test)
        self.y_proba=self.model.predict_proba(self.x_test)
        #metrics
        acc=accuracy_score(y_true=self.y_test , y_pred=self.y_pred)
        mse=mean_squared_error(y_true=self.y_test,y_pred=self.y_pred)
        mae=mean_absolute_error(y_true=self.y_test,y_pred=self.y_pred)

        return {
            "accuracy":f"{acc*100:.2f}",
            "mean_squated_error":f"{mse:.2f}",
            "mean_absolute_error":f"{mae:.2f}"

        }



    def evaluate_model(self):
            #confiusion matrix
            cm=confusion_matrix(self.y_test,self.y_pred)
    
            plt.figure(figsize=(10,8))
    
            sns.heatmap(cm,annot=True,fmt="d",cmap="Blues")
            plt.title("Confusion Matrix")
            plt.xlabel("predicted")
            plt.xlabel("True")
            plt.show()
    
            #roc curve 
            plt.figure(figsize=(10,8))
    
            for i in range(25):
    
                fpr,tpr,threshold=roc_curve(self.y_test_bin[:,i],self.y_proba[:,i])
                roc_auc=auc(fpr,tpr)
                plt.plot(fpr,tpr,lw=2,label=f"Class {i} - auc={roc_auc}")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.plot([0,1],[0,1],"k--") # base line 
            plt.title("ROC Curve")
            plt.legend(loc="best")
            plt.show()

            #precision recall curve
            plt.figure(figsize=(10,8))
            for i in range(25):
                precision,recall,threshold=precision_recall_curve(self.y_test_bin[:,i],self.y_proba[:,i])
                plt.plot(precision,recall,lw=2,label="Precision-Recall curve")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title("Precision-Recall curve")
            plt.legend(loc="best")
            plt.show()

            #learning curve

            plt.figure(figsize=(10,8))
            train_sizes,train_scores,validation_scores=learning_curve(self.model,self.x_train,self.y_train,cv=5,n_jobs=-1,train_sizes=np.linspace(0.1,1,5))
            train_mean = np.mean(train_scores, axis=1)
            train_std = np.std(train_scores, axis=1)

            val_mean = np.mean(validation_scores, axis=1)
            val_std = np.std(validation_scores, axis=1)

            plt.plot(train_sizes, train_mean, "g--o", label="Training score")
            plt.plot(train_sizes, val_mean, "b--o", label="Validation score")

            plt.fill_between(
            train_sizes,
            train_mean - train_std,
            train_mean + train_std,
            alpha=0.15
        )

            plt.fill_between(
                train_sizes,
                val_mean - val_std,
                val_mean + val_std,
                alpha=0.15
            )

            plt.xlabel("Number of Training Samples")
            plt.ylabel("Accuracy")
            plt.title("Learning Curve")
            plt.legend()
            plt.show()

            #loss curve
            plt.figure(figsize=(10,8))
            plt.plot(self.model.loss_curve_, "r", label="Training Loss")
            plt.xlabel("Iterations")
            plt.ylabel("Loss")
            plt.title("Training Loss Curve")
            plt.legend()
            plt.show()
            



    
initializer=Evaluation()
print(initializer.report_metrics_scores())
initializer.evaluate_model()

