from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
import cv2
import imutils
import time

from image_preprocessing import image_load
from video_preprocessing import video_load




class hsv_blur_change:

    def notice():
        print("======================")
        print("gui.py에서 실행해 주세요.")
        print("======================")


    def __init__(self, main, video_display_image, hsv, blur, flag):
        self.main = main
        self.image = video_display_image
        self.current_hsv = hsv
        self.current_blur = blur

        self.update(flag)


    def change_hsv(self, image, value):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        h, s, v = cv2.split(hsv)

        lim = 255 - value

        v[v>lim] = 255
        v[v<=lim] += value

        set_hsv = cv2.merge((h, s, v))
        img = cv2.cvtColor(set_hsv, cv2.COLOR_HSV2BGR)

        return img
    

    def change_blur(self, image, value):
        kernel_size = (value+1, value+1)
        img = cv2.blur(image, kernel_size)

        return img    
    

    def update(self, flag):
        img = self.change_hsv(self.image,  self.current_hsv)
        img = self.change_blur(img, self.current_blur)

        if flag:
            video_load.setFrame(self.main, img)
        
        else:
            image_load.setPhoto(self.main, img)
    


if __name__ == "__main__":
    hsv_blur_change.notice()