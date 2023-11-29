from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
import cv2
import imutils
import time



class video_load:

    def notice():
        print("======================")
        print("gui.py에서 실행해 주세요.")
        print("======================")


    def load_to_video(self, frame, flag):

        if flag == False:
            self.cap = cv2.VideoCapture(frame)

        if not self.cap.isOpened():
            print("동영상을 열 수 없습니다.")

        video_load.setFrame(self, flag)


    def setFrame(self, flag):
        self.frame_rate = 20

        while True:
            ret, frame = self.cap.read()

            if not ret:
                print("동영상을 읽을 수 없습니다.")
                break

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            re_frame = imutils.resize(frame, width=self.display_width, height=self.display_height)
            
            height, width, channel = re_frame.shape
            image = QImage(re_frame, width, height, width * channel, QImage.Format_RGB888)
            self.videoDisplay.setPixmap(self.pixmap.fromImage(image))

            QApplication.processEvents()
            time.sleep(1.0 / self.frame_rate)

            if flag == False:
                break

        
        self.cap.release()


    def open_cam(self, flag, cam_num):
        if flag:
            self.cap = cv2.VideoCapture(cam_num)

        if not self.cap.isOpened():
            print("동영상을 열 수 없습니다.")

        video_load.setFrame(self, flag)



if __name__ == "__main__":
    video_load.notice()