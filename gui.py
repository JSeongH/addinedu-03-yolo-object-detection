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
from media import media_video
from visual_webcam import webcam_on
from HSV_and_Blur import hsv_blur_change



gui_path = uic.loadUiType("../Object-Detection-for-real-driving/VideoGui/Object_Detection_Gui.ui")[0]


class video_gui(QMainWindow, gui_path):

    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.setWindowTitle("Team2 달려갔서영 - Object Detection for Real Driving")

        self.media = media_video(self, self.videoDisplay)

        # 동영상일 경우 Play 버튼 표시와 동영상 재생 시간 표기
        self.play = "play"
        self.duration = ""

        # WebCam과 설정창 On/Off
        self.cam = False
        self.setting = False

        # 설정창 내 옵션들 
        self.detection = "Off"
        self.text = "In"

        self.all = True
        self.person = False
        self.not_person = False
        self.road = False

        # Video Processing 설정
        self.min = 0
        self.max = 100

        self.sliderHSV.setRange(self.min, self.max)
        self.sliderHSV.setValue(0)
        self.sliderBlur.setRange(self.min, self.max)
        self.sliderBlur.setValue(0)


        self.text_space = self.videoDisplay
        self.save_image = None
        self.prev_image = None
        self.default_visualText = ""
        self.default_filepath = "../Object-Detection-for-real-driving/data/"
        self.savePath.setText(self.default_filepath)
        self.image_extension = ["jpg", "png", "jpeg"]
        self.video_extension = ["avi", "mp4", "webm"]
        self.same_image_save_count = 0

        self.boxObjectDetection.hide()
        self.boxVideoProcessing.hide()
        self.videoPlay.hide()
        self.selectDetection.hide()

        self.pixmap = QPixmap(self.videoDisplay.pixmap())
        self.videoDisplay.setPixmap(self.pixmap)

        self.display_width = self.videoDisplay.width()
        self.display_height = self.videoDisplay.height()

        # self.btnCam.clicked.connect(self.open_cam)


        self.btnLoad.clicked.connect(self.load_to_file)
        self.btnSave.clicked.connect(self.save_to_file)
        self.btnClear.clicked.connect(self.clear_to_display)

        # self.btnPlay.clicked.connect(self.video_play)
        # self.tenPlus.clicked.connect(self.ten_ago)
        # self.tenMinus.clicked.connect(self.ten_later)
        # self.videoTimeSlider.sliderMoved.connect(self.change_playtime)
        # self.videoSpeed.valueChanged.connect(self.change_speed)
        # self.videoTime.valueChanged.connect(self.update_time)
        

        self.btnSetting.clicked.connect(self.option_setting)
        # self.btnDetection.clicked.connect(self.use_detection)
        self.btnText.clicked.connect(self.in_out_text)


        self.sliderHSV.valueChanged.connect(self.change_video_value)
        self.sliderBlur.valueChanged.connect(self.change_video_value)



    def open_cam(self):
        if self.cam == False:
            self.cam = True
            self.btnCam.setText("On")
            self.btnLoad.hide()

            webcam_on.webcam_start(self)
        
        else:
            self.cam = False
            self.btnCam.setText("Cam")
            self.btnLoad.show()
            
            webcam_on.webcam_stop(self)


    def load_to_file(self):
        filename, _ = QFileDialog.getOpenFileName(self, "My Gallery", self.default_filepath, "*.*")
        extension = filename.split("/")[-1].split(".")[-1]

        if extension in self.image_extension:
            image_load.load_to_image(self, filename)

        elif extension in self.video_extension:
            self.videoPlay.show()
            video_load.load_to_video(self, filename)
        
        else:
            print("파일을 열 수 없습니다.")


    def save_to_file(self):
        self.filepath = self.savePath.toPlainText()

        now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = now + '.png'

        if self.filepath == '':
            save_filepath = self.default_filepath
        else:
            save_filepath = self.filepath

        filesave = save_filepath + filename

        self.pixmap_convert_image

        try:
            if self.save_image != self.image.all():
                cv2.imwrite(filesave, self.image)
                self.save_image = self.image.all()
                self.text_space.setText("이미지가 저장되었습니다.")
                self.same_image_save_count = 0
            
            else:
                cv2.imwrite(filesave, self.image)
                self.same_image_save_count += 1
                self.text_space.setText(f"이미지가 저장되었습니다.({self.same_image_save_count})")
        
        except:
            self.text_space.setText("저장할 이미지가 없습니다.")

    
    def pixmap_convert_image(self):
        q_image = self.videoDisplay.pixmap().toImage()
        byte_array = q_image.constBits()
        byte_array.setsize(q_image.byteCount())
        image = np.array(byte_array).reshape(q_image.height(), q_image.width(), 4)

        self.image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)


    def clear_to_display(self):
        self.videoDisplay.clear()
        self.visualText.clear()


    def video_play(self):
        if self.play == "play":
            self.play = "stop"
            self.media.play_media()
            self.btnPlay.setText(self.play)

        else:
            self.play = "play"
            self.media.stop_media()
            self.btnPlay.setText(self.play)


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
            self.text_space = self.visualText
            text = self.videoDisplay.text()
            self.visualText.setText(text)
            self.videoDisplay.setText("")

        else:
            self.text = "In"
            self.btnText.setText(self.text)
            self.text_space = self.videoDisplay
            text = self.visualText.text()
            self.videoDisplay.setText(text)
            self.visualText.setText("")


    def change_video_value(self):
        try:
            if self.prev_image != self.image.all():
                self.sliderHSV.setValue(0)
                self.sliderBlur.setValue(0)
                self.prev_image = self.image.all()

                self.visualText.clear()

            current_hsv = self.sliderHSV.value()
            current_blur = self.sliderBlur.value()
            hsv_blur_change(self, self.image, current_hsv, current_blur)

        except:
            self.visualText.setText("이미지를 넣어주세요.")

if __name__ == "__main__":
    app = QApplication(sys.argv)    
    opencv_gui = video_gui()
    opencv_gui.show()

    sys.exit(app.exec_())