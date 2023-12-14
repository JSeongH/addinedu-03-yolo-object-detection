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
import os

from Loading_Image import pixmap_image
from Loading_Video import PlayVideo


gui_path = uic.loadUiType("GUIver_sohee.ui")[0]

# 허용하는 확장자
image_extension = ["jpg", "png", "jpeg"]
video_extension = ["avi", "mp4", "webm"]


class VideoGui(QMainWindow, gui_path):

    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.setWindowTitle("Team2 달려갔서영 - Object Detection for Real Driving")


        # videoDisplay에 이미지, 영상을 불러오기 위한 설정
        self.pixmap = QPixmap(self.videoDisplay.pixmap())
        self.videoDisplay.setPixmap(self.pixmap)

        self.display_width = self.videoDisplay.width()
        self.display_height = self.videoDisplay.height()


        self.detect_use = False

        # 처음 UI를 실행할 때 필요치 않아 숨기는 기능들
        self.videoPlay.hide()


        # 내 컴퓨터에서 이미지 혹은 영상 불러오기
        self.btnLoad.clicked.connect(self.load_to_file)


        # 비디오 제어
        self.btnPlay.clicked.connect(self.lets_play)


        # 비디오 혹은 WebCam
        self.videoOn = False
        self.camOn = False
        # Webcam 번호
        self.camNum = 0


        # WebCam On / Off
        self.btnCam.clicked.connect(self.open_cam)


        # 객체 인식 시작
        self.btnDetection.clicked.connect(self.start_detection)



    def load_to_file(self):
        """
        self.default_filepath로 설정된 경로에 있는 폴더의  모든 확장자를 띄움
        선택한 파일의 확장자에 따라 image or video 판별해 모듈 호출
        인자 : video_gui, file 경로
        """

        self.filename, _ = QFileDialog.getOpenFileName(self, "My Gallery", os.getcwd(), "*.*")
        extension = self.filename.split("/")[-1].split(".")[-1]

        if extension in image_extension:
            # 같은 이미지를 저장할 경우 카운트
            self.same_image_save_count = 0
            self.videoPlay.hide()

            pixmap_image(self, self.filename)
                
        elif extension in video_extension:
            self.videoPlay.show()

            self.playvideo = PlayVideo(self, self.filename)
            self.play = self.playvideo.play_local_video()
    
        else:
            print("파일을 열 수 없습니다.")

   
   
    # 비디오 영상 play/stop
    def lets_play(self):
        if self.videoOn == False:
            self.videoOn = True
            self.btnPlay.setText("Pause")
            self.playvideo.play()

        else:
            self.videoOn = False
            self.btnPlay.setText("▶")
            self.playvideo.stop()



    def open_cam(self):
        """
        Cam 버튼을 누를 시 Webcam On/Off
        인자 : video_gui, 캠을 켰는가에 대한 boolean 값 (True or False)
        """
        
        if self.camOn == False:
            self.camOn = True
            self.btnCam.setText("Cam ON")
            self.btnLoad.hide()
            self.videoPlay.hide()
            self.btnRecord.show()
            self.visualText_out.clear()

            pixmap_video(self, self.camNum, flag=self.camOn)

        
        else:
            self.camOn = False
            self.btnCam.setText("Cam OFF")
            self.btnLoad.show()
            self.btnRecord.hide()
            self.visualText_out.clear()

            pixmap_video(self, self.camNum, flag=self.camOn)



    def save_to_file(self):
        """
        videoDisplay에 있는 이미지를 현재 시각을 이름으로 하는 png 확장자로 저장
        경로는 Save 버튼 위 Text 박스에서 경로 설정이 가능하며 
        기본값은 self.default_filepath 불러오는 경로와 같다.
        """

        self.filepath = self.savePath.toPlainText()

        now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = now + '.png'

        if self.filepath == '':
            save_filepath = self.default_filepath
        else:
            save_filepath = self.filepath

        filesave = save_filepath + filename

        
        try:
            self.pixmap_convert_image()

            cv2.imwrite(filesave, self.image)
            self.visualText_out.setText(f"이미지가 저장되었습니다.({self.same_image_save_count})")
            self.same_image_save_count += 1
        
        except:
            self.visualText_out.setText("저장할 이미지가 없습니다.")



    def pixmap_convert_image(self):
        # 이미지로 저장하기 위해서 numpy 배열로 변환
        q_image = self.videoDisplay.pixmap().toImage()
        byte_array = q_image.constBits()
        byte_array.setsize(q_image.byteCount())
        self.image = np.array(byte_array).reshape(q_image.height(), q_image.width(), 4)



    def clear_to_display(self):
        # Text 창도 Display도 깨끗하게
        self.videoDisplay.clear()
        self.visualText_in.clear()
        self.visualText_out.clear()



    def option_setting(self):
        # setting 상태에 따라 하위 옵션들이 show / hide
        if self.setting == False:
            self.setting = True
            self.boxObjectDetection.show()
            self.selectDetection.hide()

        else:
            self.setting = False
            self.boxObjectDetection.hide()



    def start_detection(self):
        if self.camOn == True or self.videoOn == True:

            if self.detect_use == False:
                self.detect_use = True
                self.btnDetection.setText("(•ิ_•ิ\)")
                self.selectDetection.show()

                pixmap_video(self, self.filename, detect_flag=True)

            else:
                self.detect_use = False
                self.btnDetection.setText("(-ิ_-ิ)")
                self.selectDetection.hide()

                pixmap_video(self, self.filename, detect_flag=False)

        else:
            self.visualText_out.setText("이미지를 먼저 띄워주세요.")


if __name__ == "__main__":
    app = QApplication(sys.argv)    
    opencv_gui = VideoGui()
    opencv_gui.show()

    sys.exit(app.exec_())
