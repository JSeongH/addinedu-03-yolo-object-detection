from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PyQt5 import QtCore, uic
from PyQt5.QtWidgets import QWidget
import numpy as np
import datetime
import imutils
import time
import sys
import cv2

from image_preprocessing import image_load
from video_preprocessing import video_load



gui_path = uic.loadUiType("../Object-Detection-for-real-driving/VideoGui/Object_Detection_Gui.ui")[0]


class video_gui(QMainWindow, gui_path):

    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.setWindowTitle("Team2 달려갔서영 - Object Detection for Real Driving")

        self.cam = False
        self.setting = False

        self.detection = "Off"
        self.text = "In"

        self.all = True
        self.person = False
        self.not_person = False
        self.road = False

        self.min = 0
        self.max = 100

        self.current_brightness_value = 0
        self.current_blur_value = 0

        self.image_extension = ["jpg", "png", "jpeg"]
        self.video_extension = ["avi", "mp4", "webm"]

        self.boxObjectDetection.hide()
        self.boxVideoProcessing.hide()
        self.videoPlay.hide()
        self.selectDetection.hide()


        self.pixmap = QPixmap(self.videoDisplay.pixmap())
        self.videoDisplay.setPixmap(self.pixmap)

        self.display_width = self.videoDisplay.width()
        self.display_height = self.videoDisplay.height()


        self.btnCam.clicked.connect(self.open_cam)


        self.btnLoad.clicked.connect(self.load_to_file)
        self.btnSave.clicked.connect(self.save_to_file)
        self.btnClear.clicked.connect(self.clear_to_display)
        

        self.btnSetting.clicked.connect(self.option_setting)
        self.btnDetection.clicked.connect(self.use_detection)
        self.btnText.clicked.connect(self.in_out_text)


        self.sliderHSV.setRange(self.min, self.max)
        self.sliderBlur.setRange(self.min, self.max)


        # self.sliderHSV.valueChanged.connect(self.change_to_hsv)
        # self.sliderBlur.valueChanged.connect(self.change_to_blur)



    def open_cam(self):
        if self.cam == False:
            self.cam = True
            self.btnCam.setText("On")
            self.btnLoad.hide()
        
        else:
            self.cam = False
            self.btnCam.setText("Cam")
            self.btnLoad.show()



    def load_to_file(self):
        filename, _ = QFileDialog.getOpenFileName(self, "My Gallery", "../Object-Detection-for-real-driving/data/", "*.*")
        extension = filename.split("/")[-1].split(".")[-1]

        if extension in self.image_extension:
            image_load.load_to_image(self, filename)

        elif extension in self.video_extension:
            self.videoPlay.show()
            video_load.load_to_video(self, filename)
        
        else:
            print("파일을 열 수 없습니다.")


    
    def save_to_file(self):
        pass


    def clear_to_display(self):
        self.videoDisplay.clear()



    def option_setting(self):
        if self.setting == False:
            self.setting = True
            self.boxObjectDetection.show()
            self.boxVideoProcessing.show()

        else:
            self.setting = False
            self.boxObjectDetection.hide()
            self.boxVideoProcessing.hide()



    def use_detection(self):
        if self.detection == "Off":
            self.detection = "On"
            self.btnDetection.setText(self.detection)
            self.selectDetection.show()

        else:
            self.detection = "Off"
            self.btnDetection.setText(self.detection)
            self.selectDetection.hide()



    def in_out_text(self):
        if self.text == "In":
            self.text = "Out"
            self.btnText.setText(self.text)

        else:
            self.text = "In"
            self.btnText.setText(self.text)




if __name__ == "__main__":
    app = QApplication(sys.argv)    
    opencv_gui = video_gui()
    opencv_gui.show()

    sys.exit(app.exec_())