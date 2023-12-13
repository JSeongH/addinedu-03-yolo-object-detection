import cv2
import imutils
import time
from ultralytics import YOLO
import matplotlib.pyplot as plt
import seaborn as sns

from YOLOv8 import Yolov8Model
from Prediction_HomoGraphy import HomoGraphy



class VideoLoad:

    def __init__(self, select=2, width=1024, height=768, flag=False):
        # 비디오 크기 설정
        self.video_width = width
        self.video_height = height
        self.flag = flag

        self.CONFIDENCE_THRESHOLD = 0.7
        self.bgr_palette = []
        self.convert_color_palette_to_bgr()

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
                model, self.classes = load_yolov8_model()
                
                # 매개변수 : Yolov8모델 / 분류 객체
                # yolo_model = Yolov8Model(model, classes)
                # yolo_model.detect_model(resize_frame)
                result = model.predict(frame)[0]
            
            
                # data : [xmin, ymin, xmax, ymax, confidence_score(정확도), class_id]
                for data in result.boxes.data.tolist():
                    confidence = float(data[4])
                    
                    # 대상이 최소 정확도보다 낮으면 무시
                    if confidence < self.CONFIDENCE_THRESHOLD:
                        continue  
                
                # 경계박스의 너비, 높이 좌표
                xmin, ymin, xmax, ymax = int(data[0]), int(data[1]), int(data[2]), int(data[3])
                print("좌표는 : ? ", int(data[5]), xmin, ymin, xmax, ymax)


                label = int(data[5])  # 인식한 객체의 라벨(이름)
                color = self.bgr_palette[label]


                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
                # cv2.putText(frame, self.classes[label]+' '+str(round(confidence, 2)) + '%', (xmin, ymin), cv2.FONT_ITALIC, 1, (0, 0, 0), 2)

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


    def convert_color_palette_to_bgr(self):
        palette = sns.color_palette('husl', 100)

        for color in palette:
            bgr_color = tuple(reversed([int(component * 255) for component in color]))
            self.bgr_palette.append(bgr_color)



def load_yolov8_model():
    # Yolov8 모델 경로
    with open("../deeplearning-repo-2/train/classes.txt", 'r') as f:
        file = f.read()

    classes = file.split('\n')

    # Yolov8 모델 경로
    # model = YOLO('../deeplearning-repo-2/train/runs/detect/train6/weights/best.pt')
    model = YOLO("yolov8s.pt")


    return model, classes



def main():
    path = "test_data/new_york.mp4"
    # 매개변수 : 비디오 경로 or 숫자 입력(webcam) / Width / Height / flag
    VideoLoad(select=path, flag=True)
    



if __name__ == "__main__":
    main()
