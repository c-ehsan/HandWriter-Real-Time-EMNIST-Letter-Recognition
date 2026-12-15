#import libraries and create global variables
from sklearn.neural_network import MLPClassifier 
from Core.data import LoadData
from sklearn.metrics import accuracy_score , mean_squared_error , mean_absolute_error,log_loss,roc_curve,roc_auc_score,confusion_matrix,precision_recall_curve,auc
import matplotlib.pyplot as plt 
import numpy as np
import copy
import joblib
import os 
from pathlib import Path
from Core.data import LoadData



#Model
class Model:
    """this model wrapped by scikit-learn"""
    def __init__(self):
        loader=LoadData()
        (self.x_train,self.y_train),(self.x_val,self.y_val)=loader.load_data()
        
        






    def train(
        self,
        hidden_layer_sizes: tuple,
        activation: str,
        solver: str,
        learning_rate_init: float,
        epochs: int = 120,
        **kwargs
    ):


        self.model = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            solver=solver,
            learning_rate_init=learning_rate_init,
            max_iter=1,
            **kwargs
        )

        self.train_accuracy = []
        self.val_accuracy = []
        self.train_loss = []
        self.val_loss = []

        classes = np.unique(self.y_train)


        #this parameters just for assigning early stopping

        best_loss = float("inf")
        best_model = None
        best_epoch = 0

        patience = 20
        counter = 0

        min_delta = 0.0001


        for epoch in range(epochs):

            if epoch == 0:
                self.model.partial_fit(
                    self.x_train,
                    self.y_train,
                    classes=classes
                )
            else:
                self.model.partial_fit(self.x_train, self.y_train)

            # Predictions
            train_probs = self.model.predict_proba(self.x_train)
            val_probs = self.model.predict_proba(self.x_val)

            train_pred = self.model.classes_[np.argmax(train_probs, axis=1)]
            val_pred = self.model.classes_[np.argmax(val_probs, axis=1)]

            # Accuracy
            train_acc = accuracy_score(self.y_train, train_pred)
            val_acc = accuracy_score(self.y_val, val_pred)

            # Loss
            train_loss = log_loss(self.y_train, train_probs, labels=classes)
            val_loss = log_loss(self.y_val, val_probs, labels=classes)

            #implement early_stopping and copy best model

            if val_loss<best_loss - min_delta:
                best_loss=val_loss
                best_model=copy.deepcopy(self.model)
                best_epoch=epoch+1
                counter=0

            else:
                counter+=1

            print(
                f"Best Epoch: {best_epoch} | "
                f"Best Validation Loss: {best_loss:.5f} | "
                f"Patience: {counter}/{patience}"
            )


            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Train Acc: {train_acc:.4f} | "
                f"Val Acc: {val_acc:.4f} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f}"
            )


            if counter>=patience:
                print("Early Stopping Triggered!")
                break



            self.train_accuracy.append(train_acc)
            self.val_accuracy.append(val_acc)

            self.train_loss.append(train_loss)
            self.val_loss.append(val_loss)

        #Restore the best model
        self.best_model=best_model
        self.best_epoch=best_epoch
        self.model=self.best_model

        #History of model training 
        self.history={
                "train_loss": self.train_loss,
                "val_loss": self.val_loss,
                "train_accuracy": self.train_accuracy,
                "val_accuracy": self.val_accuracy,
                "best_epoch": self.best_epoch
        }









    def save_best_model_and_history(self,save_path:str="models"):

        os.makedirs(save_path,exist_ok=True)
        self.best_model_path=Path(save_path) / "best_model.pkl"
        self.history_path=Path(save_path)/"model_training_history.pkl"
        #for model
        joblib.dump(self.best_model, self.best_model_path)
        #for history
        joblib.dump(self.history,self.history_path)


        
        print(f"Model saved successfully: {self.best_model_path}")
        print("Model history Saved successfuly:","models/model_training_history.pkl")


    
    
    def visualize(self):

        total_epochs = len(self.train_accuracy)

        plt.ion()

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        ax1, ax2 = axes

        # Create empty lines
        train_acc_line, = ax1.plot([], [], label="Train Accuracy")
        val_acc_line, = ax1.plot([], [], label="Validation Accuracy")

        train_loss_line, = ax2.plot([], [], label="Train Loss")
        val_loss_line, = ax2.plot([], [], label="Validation Loss")

        # Accuracy settings
        ax1.set_title("Accuracy")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Accuracy")
        ax1.set_ylim(0, 1)
        ax1.set_xlim(1, max(total_epochs, 2))
        ax1.legend()
        ax1.grid(alpha=0.3)

        # Loss settings
        ax2.set_title("Loss")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Loss")
        ax2.set_xlim(1, max(total_epochs, 2))
        ax2.legend()
        ax2.grid(alpha=0.3)

        plt.tight_layout()
        plt.show(block=False)

        # Animation
        for epoch in range(total_epochs):

            x = range(1, epoch + 2)

            train_acc_line.set_data(
                x, self.train_accuracy[:epoch + 1]
            )

            val_acc_line.set_data(
                x, self.val_accuracy[:epoch + 1]
            )

            train_loss_line.set_data(
                x, self.train_loss[:epoch + 1]
            )

            val_loss_line.set_data(
                x, self.val_loss[:epoch + 1]
            )

            ax2.relim()
            ax2.autoscale_view(scalex=False, scaley=True)

            if hasattr(self, "best_epoch") and epoch + 1 >= self.best_epoch:
                for ax in axes:
                    if not hasattr(self, "_best_line"):
                        pass

                if epoch + 1 == self.best_epoch:
                    ax1.axvline(
                        self.best_epoch,
                        color="red",
                        linestyle="--",
                        label="Best Epoch"
                    )
                    ax1.legend()

                    ax2.axvline(
                        self.best_epoch,
                        color="red",
                        linestyle="--",
                        label="Best Epoch"
                    )
                    ax2.legend()

            fig.suptitle(f"Epoch {epoch + 1}/{total_epochs}")

            fig.canvas.draw_idle()
            fig.canvas.flush_events()

            plt.pause(0.7)

        plt.ioff()
        plt.show()





       


    



if __name__=="__main__":
    model = Model()

    model.train(
        hidden_layer_sizes=(64,32),
        activation="relu",
        solver="adam",
        learning_rate_init=0.0001,
        epochs=200,
        batch_size=250,
        alpha=0.01,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-8,
        verbose=True
    )





    dashline="-".join("" for _ in range(20))
    print("First layer Weights:",model.model.coefs_[0].shape)
    print(dashline)
    print("First layer biases:",model.model.intercepts_[0].shape)
    print(dashline)
    print("First layer parameters:",model.model.coefs_[0].size+model.model.intercepts_[0].size)






    model.save_best_model_and_history()
    model.visualize()