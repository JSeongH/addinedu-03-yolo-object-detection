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
        self.cam_num = -1


        # 설정창 내 옵션들 
        self.detection = "Off"
        self.text = "In"

        self.object_detection_option = [True, False, False, False]  # All, Person, Road, Athers


        # Video Processing 설정
        self.min = 0
        self.max = 100

        self.sliderHSV.setRange(self.min, self.max)
        self.sliderHSV.setValue(0)
        self.sliderBlur.setRange(self.min, self.max)
        self.sliderBlur.setValue(0)


        # 이미지 저장시 혹은 object detection 시 문구 출력할 위치
        self.text_space = self.videoDisplay
        self.default_visualText = ""


        # 이미지 혹은 비디오 변경 확인용
        self.save_image = None
        self.prev_image = None


        # 이미지 저장 관련 변수들
        self.default_filepath = "../Object-Detection-for-real-driving/data/"
        self.savePath.setText(self.default_filepath)


        # 허용하는 확장자
        self.image_extension = ["jpg", "png", "jpeg"]
        self.video_extension = ["avi", "mp4", "webm"]


        # 같은 이미지 중복 저장시 count하여 저장시 출력 문구에 같이 출력
        self.same_image_save_count = 0


        # 처음 UI를 실행할 때 필요치 않아 숨기는 기능들
        self.boxObjectDetection.hide()
        self.boxVideoProcessing.hide()
        self.videoPlay.hide()
        self.selectDetection.hide()


        # QLabel에 이미지 출력을 위한 설정
        self.pixmap = QPixmap(self.videoDisplay.pixmap())
        self.videoDisplay.setPixmap(self.pixmap)

        self.display_width = self.videoDisplay.width()
        self.display_height = self.videoDisplay.height()


        # 제공하는 기능들 선택시 적용
        self.btnCam.clicked.connect(self.open_cam)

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
        self.btnDetection.clicked.connect(self.use_detection)
        self.btnText.clicked.connect(self.in_out_text)

        self.sliderHSV.valueChanged.connect(self.change_video_value)
        self.sliderBlur.valueChanged.connect(self.change_video_value)



    def open_cam(self):
        """
        Cam 버튼을 누를 시 이전 상태와 반대가 되며 상태에 따라 Webcam On/Off
        video_preprocessing 모듈의 video_load 클래스의 open_cam() 함수와 연결
        인자 : video_gui, 캠을 켰는가에 대한 boolean 값 (True or False)
        """
        
        if self.cam == False:
            self.cam = True
            self.btnCam.setText("On")
            self.btnLoad.hide()

            # video_load 클래스에서 처리한 이미지를 video_gui의 videoDisplay로 출력하기 위해 
            # 인자로 video_gui를 넘김
            video_load.open_cam(self, self.cam, self.cam_num)
        
        else:
            self.cam = False
            self.btnCam.setText("Cam")
            self.btnLoad.show()
            
            video_load.open_cam(self, self.cam, self.cam_num)


    def load_to_file(self):
        """
        Load 버튼을 누를 시 self.default_filepath로 설정된 경로에 있는 폴더의  모든 확장자를 띄움
        선택한 파일의 확장자에 따라 image or video 판별해 각 모듈로
        인자 : video_gui, file 경로
        비디오의 경우 webcam을 켜는 것이 아닌 저장된 동영상을 호출하므로 False 값 전달
        """

        filename, _ = QFileDialog.getOpenFileName(self, "My Gallery", self.default_filepath, "*.*")
        extension = filename.split("/")[-1].split(".")[-1]

        if extension in self.image_extension:
            image_load.load_to_image(self, filename)

        elif extension in self.video_extension:
            # 비디오 호출시 해당 비디오 영상 조작 버튼들 보여줌
            self.videoPlay.show()
            video_load.load_to_video(self, filename, False)
        
        else:
            print("파일을 열 수 없습니다.")


    def save_to_file(self):
        """
        videoDisplay에 있는 이미지를 현재 시각을 이름으로 하는 png 확장자로 저장
        경로는 Save 버튼 옆 Text 박스에서 경로 설정이 가능하며 
        기본값은 이미지를 불러오는 경로와 같다.
        """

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
            # 저장할 이미지가 이전 이미지와 동일한가?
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
            # if 구문쪽 위치 변경 필요
            if self.prev_image != self.image.all():
                self.sliderHSV.setValue(0)
                self.sliderBlur.setValue(0)
                self.prev_image = self.image.all()

                self.visualText.clear()

            current_hsv = self.sliderHSV.value()
            current_blur = self.sliderBlur.value()

            hsv_blur_change(self, self.image, current_hsv, current_blur, self.cam)

        except:
            self.visualText.setText("이미지를 넣어주세요.")

if __name__ == "__main__":
    app = QApplication(sys.argv)    
    opencv_gui = video_gui()
    opencv_gui.show()

    sys.exit(app.exec_())