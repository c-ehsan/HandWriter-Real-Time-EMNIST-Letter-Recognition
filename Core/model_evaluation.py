#import libraries and create gloabal variabels
from Core.model_train import Model
from Core.data import LoadData
from sklearn.model_selection import learning_curve
from sklearn.metrics import accuracy_score , mean_squared_error , mean_absolute_error,roc_curve,roc_auc_score,confusion_matrix,precision_recall_curve,auc,f1_score,precision_score,recall_score,log_loss,classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import label_binarize
import numpy as np
import joblib
class Evaluation:
    def __init__(self):
        loader=LoadData()
        (self.x_train,self.y_train),(self.x_test,self.y_test)=loader.load_data()

        self.model=joblib.load("models/best_model.pkl")
        self.history=joblib.load("models/model_training_history.pkl")

        self.y_pred=self.model.predict(self.x_test)
        self.y_proba=self.model.predict_proba(self.x_test)
        
        self.binarize_y()

    def binarize_y(self):
        self.y_train_bin=label_binarize(self.y_train,classes=np.unique(self.y_train))
        self.y_test_bin=label_binarize(self.y_test,classes=np.unique(self.y_test))

    def report_metrics_scores(self):
        #metrics
        acc=accuracy_score(y_true=self.y_test , y_pred=self.y_pred)
        mse=mean_squared_error(y_true=self.y_test,y_pred=self.y_pred)
        mae=mean_absolute_error(y_true=self.y_test,y_pred=self.y_pred)
        f1=f1_score(y_true=self.y_test,average="macro",y_pred=self.y_pred)
        roc_score=roc_auc_score(y_true=self.y_test,average="macro",multi_class="ovr",y_score=self.y_proba)

        return {
            "accuracy":f"{acc*100:.2f}",
            "mean_squated_error":f"{mse:.2f}",
            "mean_absolute_error":f"{mae:.2f}",
            "F1_Score":f"{f1*100:.2f}",
            "ROC_Score":f"{roc_score*100:.2f}"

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
            train_loss=self.history["train_loss"]
            val_loss=self.history["val_loss"]
            best_epoch=self.history["best_epoch"]

            epochs=range(1,len(train_loss)+1)


            plt.figure(figsize=(10,8))

            plt.plot(epochs,train_loss,"g--o",label="Training Loss Curve")
            plt.plot(epochs,val_loss,"r--o",label="Val  Loss Curve")
            plt.axvline(
                    best_epoch,
                    color="green",
                    linestyle=":",
                    label=f"Best Epoch: {best_epoch}"
                )
            plt.xlabel("Epochs")
            plt.ylabel("Log Loss")
            plt.title("Training vs Validation Loss")

            plt.legend()
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.show()
    def final_evaluation(self):
        """this method for testing model we train model and evaluate it now We are ready to deploy it but before that we must test model"""
        y_pred=self.model.predict(self.x_test) #test model not evaluation
        y_proba=self.model.predict_proba(self.x_test) #test model not evaluation

        classes = self.model.classes_

        print("\n========== FINAL TEST EVALUATION ==========")

        print(f"Accuracy:{accuracy_score(self.y_test,y_pred)*100:.4f}")

        print(
        "Precision (Macro): ",
        f"{precision_score(self.y_test, y_pred, average='macro', zero_division=0):.4f}"
    )
        print(
            "Recall (Macro):",
            f"{recall_score(self.y_test, y_pred, average='macro', zero_division=0):.4f}"
        )

        print(
        "F1 Score (Macro): ",
        f"{f1_score(self.y_test, y_pred, average='macro', zero_division=0):.4f}"
    )

        print(
        "Test Log Loss: ",
        f"{log_loss(self.y_test, y_proba, labels=classes):.4f}"
    )

        
        print(
            classification_report(
                self.y_test,
                y_pred,
                zero_division=0
            )
        )

        plt.figure(figsize=(10,8))
        cm=confusion_matrix(self.y_test,y_pred)
        sns.heatmap(cm,annot=True,fmt="d",cmap="Blues")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title("Confusion Matrix Test")
        plt.show()
        





        






            



    
initializer=Evaluation()
initializer.evaluate_model()
print(initializer.report_metrics_scores())
cm=initializer.final_evaluation()
