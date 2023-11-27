from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
import cv2
import imutils
import time
import os



class image_load:

    def notice():
        print("======================")
        print("gui.py에서 실행해 주세요.")
        print("======================")
    

    def load_to_image(self, image):
        self.image = cv2.imread(image)
        image_load.setPhoto(self, self.image)

    
    def setPhoto(self, image):
        image = imutils.resize(image, width=self.display_width, height=self.display_height)
        frame = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        height, width, channel = frame.shape
        image = QImage(frame, width, height, width * channel, QImage.Format_RGB888)
        self.videoDisplay.setPixmap(self.pixmap.fromImage(image))


if __name__ == "__main__":
    image_load.notice()