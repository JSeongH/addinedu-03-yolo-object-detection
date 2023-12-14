import seaborn as sns
import cv2




class Yolov8Model():
    # 해당 모듈을 사용하기 위해서는 OpenCV의 frame과 yolov8 model, classes를 받아야 한다.
    def __init__(self, model, classes):
        self.model = model
        self.classes = classes
        self.CONFIDENCE_THRESHOLD = 0.8
        self.white = (255, 255, 255)
        self.bgr_palette = []
        self.convert_color_palette_to_bgr()

    
    def convert_color_palette_to_bgr(self):
        palette = sns.color_palette('husl', len(self.classes))

        for color in palette:
            bgr_color = tuple(reversed([int(component * 255) for component in color]))
            self.bgr_palette.append(bgr_color)

    # OpenCV에서 받은 영상은 여기로
    def detect_model(self, frame):

        self.detection = self.model(frame)[0]

        try:
            # data : [xmin, ymin, xmax, ymax, confidence_score(정확도), class_id]
            for data in self.detection.boxes.data.tolist():
                confidence = float(data[4])
                
                # 대상이 최소 정확도보다 낮으면 무시
                if confidence < self.CONFIDENCE_THRESHOLD:
                    continue  
            
            # 경계박스의 너비, 높이 좌표
            xmin, ymin, xmax, ymax = int(data[0]), int(data[1]), int(data[2]), int(data[3])


            label = int(data[5])  # 인식한 객체의 라벨(이름)
            color = self.bgr_palette[label]


            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
            cv2.putText(frame, self.classes[label]+' '+str(round(confidence, 2)) + '%', (xmin, ymin), cv2.FONT_ITALIC, 1, (0, 0, 0), 2)

            return xmin, ymin, xmax, ymax
            
        except:
            pass




def main():
    pass



if __name__ == '__main__':
    main()
