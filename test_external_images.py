from pathlib import Path
import os 
import cv2

class ImageLoader:
    ROOT_DIR=Path(__file__).parent
    def __init__(self,images_folder:str,image_name:str):
        self.images_folder=images_folder
        self.image_name=image_name
        
    def loader(self):
        self.image=Path(self.ROOT_DIR,self.images_folder,self.image_name)
        if not self.image.exists():
            raise FileNotFoundError(self.image)


    @property
    def image(self):
        self.img=cv2.imread(str(self.image))
        if self.img is None:
            raise ValueError("Could not read image!")

        return self.img


    def display(self):
        print(self.img.shape)
        cv2.imshow("Image",self.img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        cv2.destroyWindow("Image")



class ImagePreprocessor:
    def __init__(self):
        loader=ImageLoader("external_test","A.png").loader()
        self.image=ImageLoader.image
        print(self.image.shape)
        
    


class ModelPrediction:
    def __init__(self):
        pass

imagepreprocess=ImagePreprocessor()
print(imagepreprocess)