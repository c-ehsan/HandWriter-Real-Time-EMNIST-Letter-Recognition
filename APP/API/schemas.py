import joblib
import numpy as np


class PredictionService:
    def __init__(self,model_path:str):
        self.model=joblib.load(model_path)

        



    def predict(self,image):
        probailities=self.model.predict_proba(image)[0]
        predicted_index=np.argmax(probailities)
        predicted_class=self.model.classess_[predicted_index]
        confidence=probailities[predicted_index]

        return {
            "predicted_class":predicted_class,
            "confidence":confidence
        }






