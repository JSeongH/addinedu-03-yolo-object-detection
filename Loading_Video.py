import cv2
import imutils
import time
from ultralytics import YOLO
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QApplication
from threading import Thread

from YOLOv8 import Yolov8Model



class VideoLoad():

    def __init__(self, select=2, width=1024, height=768, flag=False):
        # 비디오 크기 설정
        self.video_width = width
        self.video_height = height
        self.flag = flag

        # 숫자로 입력하면 webcam, 내 컴퓨터 영상이면 해당 비디오 경로
        self.capture = cv2.VideoCapture(select)

        if not self.capture.isOpened():
            print("연결 상태를 확인해주세요.")

        self.start_video()

        
    def start_video(self):
        # FPS 계산을 위한 이전 시간
        previous_time = 0

        try:
            while True:
                # FPS 계산을 위한 현재 시간
                current_time = time.time()

                ret, frame = self.capture.read()

                if not ret:
                    break

                resize_frame = imutils.resize(frame, width=self.video_width, height=self.video_height)

                # Object Detection 시작
                if self.flag == True:
                    model, classes = load_yolov8_model()
                    
                    # 매개변수 : Yolov8모델 / 분류 객체
                    yolo_model = Yolov8Model(model, classes)
                    yolo_model.detect_model(resize_frame)


                # FPS 계산
                diff_time = current_time - previous_time
                fps = round(1 / diff_time, 1)
                previous_time = current_time

                cv2.putText(resize_frame, "FPS : " + str(fps), (50, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0))
                cv2.imshow("Video", resize_frame)
                

                if cv2.waitKey(1) == ord("q"):
                    break
        except:
            pass

    
        self.capture.release()
        cv2.destroyAllWindows()



# PyQt5로 열기 flag는 Cam On/Off , detect_flag는 Object Detect On/Off
def pixmap_video(self, video, flag=True, detect_flag=False):
    self.visualText_in.clear()
    self.visualText_out.clear()

    capture = cv2.VideoCapture(video)

    frame_rate = 20
    previous_time = 0

    if not capture.isOpened():
        return self.visualText_out.setText("연결 환경을 확인해주세요.")
    
    try:
        while True:
            current_time = time.time()

            ret, frame = capture.read()
            if not ret:
                self.visualText_out.setText("영상을 종료하였습니다.")
                break

            resize_frame = imutils.resize(frame, width=self.display_width, height=self.display_height)
            resize_frame = cv2.cvtColor(resize_frame, cv2.COLOR_BGR2RGB)

            # Object Detection 시작
            if detect_flag == True:
                model, classes = load_yolov8_model()
                
                # 매개변수 : Yolov8모델 / 분류 객체
                yolo_model = Yolov8Model(model, classes)
                yolo_model.detect_model(resize_frame)

            # FPS 계산
            diff_time = current_time - previous_time
            fps = round(1 / diff_time, 1)
            previous_time = current_time


            height, width, channel = resize_frame.shape
            resize_frame = QImage(resize_frame, width, height, width * channel, QImage.Format_RGB888)
            self.videoDisplay.setPixmap(self.pixmap.fromImage(resize_frame))
            
            if flag == False:
                break

            QApplication.processEvents()
            time.sleep(1 / frame_rate)
    except:
        pass


    capture.release()
    cv2.destroyAllWindows()




def load_yolov8_model():
    # Yolov8 모델 경로
    with open("../deeplearning-repo-2/train/classes.txt", 'r') as f:
        file = f.read()

    classes = file.split('\n')

    # Yolov8 모델 경로
    model = YOLO('../deeplearning-repo-2/train/runs/detect/train6/weights/best.pt')

    return model, classes



def main():
    # 매개변수 : 비디오 경로 or 숫자 입력(webcam) / Width / Height / flag
    VideoLoad(select=0, flag=True)
    



if __name__ == "__main__":
    main()
