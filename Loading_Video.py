import cv2
import imutils
import time
from ultralytics import YOLO
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QUrl, QTimer
from PyQt5.QtMultimedia import QMediaPlayer, QMediaContent
from PyQt5.QtMultimediaWidgets import QVideoWidget

from YOLOv8 import Yolov8Model
from Prediction_HomoGraphy import HomoGraphy



class VideoLoad:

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

    
        self.capture.release()
        cv2.destroyAllWindows()






class PlayVideo:

    def __init__(self, main, video_path, flag=False):
        self.main = main
        self.video_path = video_path
        self.detect_flag = flag

        self.main.visualText_in.clear()
        self.main.visualText_out.clear()
        self.main.videoDisplay.clear()


        self.video_widget = QVideoWidget()
        self.main.layout.addWidget(self.video_widget)

        self.player = QMediaPlayer()
        self.player.setVideoOutput(self.video_widget)


        if self.main.layout.count() > 2:
            item = self.main.layout.itemAt(1)
            item.widget().deleteLater()
            self.main.videoOn = False
            self.main.btnPlay.setText("▶")


        if not self.video_path.isdigit():
            self.play_local_video
        
        else:
            self.webcam_video


    # 내 컴퓨터 비디오 영상 호출
    def play_local_video(self):
        video_url = QUrl.fromLocalFile(self.video_path)

        # QMediaContent 생성
        media_content = QMediaContent(video_url)
        self.player.setMedia(media_content)

        return self.player


    def play(self):
        self.player.play()

    def stop(self):
        self.player.pause()



    # PyQt5로 열기 flag는 Cam On/Off , detect_flag는 Object Detect On/Off
    def webcam_video(self, video, flag=True, detect_flag=False):
        self.capture = cv2.VideoCapture(self.video_path)

        previous_time = 0
        
        # 타이머로 프레임 업데이트 설정
        timer = QTimer()
        timer.timeout.connect(self.update_frame)
        self.timer.start(30)  # 30ms마다 프레임 업데이트
            
        
        
        current_time = time.time()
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
        
    
        QApplication.processEvents()
        time.sleep(1 / frame_rate)

        capture.release()
        cv2.destroyAllWindows()


    def update_frame(self):
        ret, frame = self.capture.read()

        if ret:
            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            p = convert_to_Qt_format.scaled(640, 480, Qt.KeepAspectRatio)
            self.video_widget.setPixmap(QPixmap.fromImage(p))
        
        else:
            return self.main.visualText_out.setText("연결 환경을 확인해주세요.")





def load_yolov8_model():
    # Yolov8 모델 경로
    with open("classes.txt", 'r') as f:
        file = f.read()

    classes = file.split('\n')

    # Yolov8 모델 경로
    model = YOLO('best.pt')

    return model, classes



def main():
    # 매개변수 : 비디오 경로 or 숫자 입력(webcam) / Width / Height / flag
    VideoLoad(select=2, flag=True)
    



if __name__ == "__main__":
    main()
