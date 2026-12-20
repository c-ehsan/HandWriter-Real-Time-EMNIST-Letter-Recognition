#import libraries and create global variable
import joblib
import numpy as np


class PredictionService:
    def __init__(self,model_path:str):
        self.model=joblib.load(model_path)

        



    def predict(self,image:np.ndarray):
        if image.shape!=(1,784):
            raise ValueError("Invalid  image Shape, Image shape must be (1,784)")
        probailities=self.model.predict_proba(image)[0]
        predicted_index=np.argmax(probailities)
        predicted_class=self.model.classes_[predicted_index]
        confidence=probailities[predicted_index]

        return {
            "predicted_class":int(predicted_class),
            "predicted_character":chr(predicted_class+65),
            "confidence":float(confidence),
            "accepted":True
        }






