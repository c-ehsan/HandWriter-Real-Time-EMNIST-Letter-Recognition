from pathlib import Path
import os 
import cv2
from image_processing.image_processor import ImageProcessor ,  ImageAugmentation
import joblib
import matplotlib.pyplot as plt
import numpy as np
from Core.data import LoadData
import random
import string
class ImageLoader:
    ROOT_DIR=Path(__file__).parent
    def __init__(self,image_name:str,images_folder:str="external_test"):
        self.images_folder=images_folder
        self.image_name=image_name
        self.image=Path(self.ROOT_DIR,self.images_folder,self.image_name)
        self.model=joblib.load("models/best_model.pkl")
        (self.x_train,self.y_train),(self.x_test,self.y_test)=LoadData().load_data()




        
    def loader(self):
        if  not self.image.exists():
            raise FileNotFoundError(self.image)

        self.image=cv2.imread(str(self.image))
        if self.image is None:
            raise ValueError("Couldnt Read Image")

        return self.image


    def process_image(self):
        processor=ImageProcessor(self.image)
        self.image_processed=processor.process()


    def augment_image(self):
        augmentor=ImageAugmentation(self.image)
        self.image_augmented=augmentor.augment()
        print(self.image_augmented)

        


    def display(self):
        print("Image shape:",self.image_augmented.shape)
        print("Image size:",self.image_augmented.size)
        cv2.imshow(f"{self.image_name}",self.image_augmented)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


    def test_model(self):


        probabilities = self.model.predict_proba(
            self.image_processed
        )

        predicted_class = self.model.classes_[
            np.argmax(probabilities, axis=1)
        ][0]

        converted=chr(predicted_class+65)

        print("Probabilities:", probabilities)
        print("Predicted:", predicted_class)
        print("Converted:",converted)




    





loader=ImageLoader("B.png")
loader.loader()
loader.process_image()
loader.display()
loader.test_model()



    