import datetime
import cv2
from ultralytics import YOLO
import seaborn as sns
import math


def convert_color_palette_to_bgr(palette):
    bgr_palette = []
    for color in palette:
        bgr_color = tuple(reversed([int(component * 255) for component in color]))
        bgr_palette.append(bgr_color)
    return bgr_palette


# 객체 이름을 확인하기 위한 
with open("train/classes.txt", 'r') as f:
    file = f.read()

classes = file.split('\n')

# model = YOLO('train/runs/detect/train6/weights/best.pt')  # 학습 모델 불러오기
model = YOLO('../Downloads/daejeon2_model.pt')

CONFIDENCE_THRESHOLD = 0.6  # 최소 정확도

num_color = len(classes)
palette = sns.color_palette("husl", num_color)
bgr_palette = convert_color_palette_to_bgr(palette)


width = 1024
height = 768

my_coordinate = (width // 2, height)


white = (255, 255, 255)

# 웹캠 설정
# cap = cv2.VideoCapture("new_york.mp4")
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)


while True:
    start = datetime.datetime.now()  # FPS를 표시하기 위해 현재 시간 가져옴.

    ret, frame = cap.read()

    if not ret:
        print('Cam Error')
        break

    detection = model(frame)[0]  # 학습 모델에 웹캠 영상을 넣어서 detection 결과를 변수에 대입

    # data : [xmin, ymin, xmax, ymax, confidence_score(정확도), class_id]
    for data in detection.boxes.data.tolist():
        confidence = float(data[4])
        
        # 대상이 최소 정확도보다 낮으면 무시
        if confidence < CONFIDENCE_THRESHOLD:
            continue  

        xmin, ymin, xmax, ymax = int(data[0]), int(data[1]), int(data[2]), int(data[3])  # 경계박스의 너비, 높이 좌표

        class_center_x = (xmin + xmax) // 2
        class_center_y = (ymin + ymax) // 2
        
        
        label = int(data[5])  # 인식한 객체의 라벨(이름)
        color = bgr_palette[label]
        
        distance = round(math.sqrt((my_coordinate[0] - class_center_x) ** 2 + (my_coordinate[1] - class_center_y) ** 2), 0) / 100

        print("나와의 거리는 : ", distance)

        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
        # cv2.circle(frame, (class_center_x, class_center_y), 1, (255, 0, 0), cv2.LINE_AA)
        # cv2.circle(frame, my_coordinate, 1, (0, 255, 0), cv2.LINE_AA)
        cv2.putText(frame, classes[label]+' '+str(round(confidence, 2)) + '%', (xmin, ymin), cv2.FONT_ITALIC, 1, (0, 0, 0), 2)
        cv2.putText(frame, str(distance) + 'm', (class_center_x, class_center_y), cv2.FONT_ITALIC, 1, (0, 0, 0), 2)

    end = datetime.datetime.now()  # FPS 종료

    # 상단에 FPS 표시하는 코드
    total = (end - start).total_seconds()

    fps = f'FPS: {1 / total:.2f}'
    cv2.putText(frame, fps, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    cv2.imshow('frame', frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()