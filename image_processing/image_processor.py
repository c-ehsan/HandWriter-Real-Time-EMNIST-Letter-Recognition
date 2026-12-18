#improt libraries and create global variables 
import cv2
import numpy as np 


class ImageProcessor:
    """this class prepare and proccess images for model inference."""
    def __init__(self,image):
        self.image=image.copy()

        if self.image is None:
            raise ValueError("Image is not valid")
        


    def normalize(self):

        self.image=self.image.astype(np.float32)/255.0
        return self

    def grayscale(self):
        if self.image.ndim==3:
            self.image=cv2.cvtColor(self.image,cv2.COLOR_BGR2GRAY)

            return self



    def resize(self,size=(28,28)):
        if self.image.shape[:2]!=(size[0],size[1]):
            self.image=cv2.resize(self.image,size)

        return self


    def flatten(self):
        self.image=self.image.reshape(1,784)
        return self

    def transpose(self):
        self.image=self.image.T
        return self
    #this method for change colors to black and write just like dataset
    #If the border is black, that’s fine; if it’s white, we’ll invert it.
    def invert_if_needed(self):
        border = np.concatenate([
            self.image[0, :],
            self.image[-1, :],
            self.image[:, 0],
            self.image[:, -1]
        ])

        if np.mean(border) > 127:
            self.image = 255 - self.image

        return self

    def process(self):
        return (
          self.grayscale()
        .resize()
        .transpose()
        .invert_if_needed()
        .normalize()
        .flatten()
        .image
            
        )


class ImageAugmentation:
    """applying random transformations
    to images for training and robustness testing."""

    def __init__(self,image):
        self.image=image


    def blur(self,ksize=(3,3)):
        self.image=cv2.blur(self.image,ksize=ksize)
        return self


    def rotate(self,rotation:int):
        rotations={90:cv2.ROTATE_90_CLOCKWISE , 180:cv2.ROTATE_180}
        self.image=cv2.rotate(self.image,rotateCode=rotations.get(rotation))
        return self


    def add_noise(self,mean:int=0 ,std:int=50):
        noise=np.random.normal(mean, std, self.image.shape) 
        self.image=np.clip((noise+self.image),0,255).astype(np.uint8)
        return self


    def augment(self):
        return self.blur().rotate(180).add_noise(std=100).image
    





