import json
import math
import os
import imutils
import cv2
import matplotlib.pyplot as plt
import numpy as np
import time

from ultralytics import YOLO
from YOLOv8 import Yolov8Model

"""
Predict distances(depth) of bounding boxes of ping-pong balls with xycar camera.
Using homography(perspective transform)!

Notes:
    1. 실측을 통한 obj point, img point 설정
    2. intrinsic, distort coefficients 정보 불러오기
    3. undistort
    4. obj point -> homogeneous 좌표계로 변환
    5. solvePnP, drawFrameAxes로 좌표축 확인, 0,0,0 좌표로 그려져야 맞는것
    6. findHomography 로 perspective matrix 추출
    7. image point -> homogeneous 좌표계로 변환
    8. homography와 image point를 내적하면 x,y,z 가 추출됨.
"""


class HomoGraphy:

    def __init__(self, path, PLT=False, visual=False, flag=False):
        self.PLT_VIEW = PLT
        self.visualize = visual
        self.flag = flag
        self.width = 1024
        self.height = 768


        # 여기서는 cm
        self.camera_height = -10.0

        
    
        self.obj_points = np.array([
                            [self.camera_height, 00.0, 00.0], # bottom left
                            [self.camera_height, 25.0, 00.0], # bottom right
                            # [self.camera_height, 00.0, 10.0], # second left
                            # [self.camera_height, 25.0, 10.0], # second right
                            # [self.camera_height, 00.0, 20.0], # third left
                            # [self.camera_height, 25.0, 20.0], # third right
                            [self.camera_height, 00.0, 30.0], # top left
                            [self.camera_height, 25.0, 30.0], # top right
                            ], dtype=np.float32)


        self.capture = cv2.VideoCapture(path)

        if not self.capture.isOpened():
            print("비디오 연결이 안됐습니다.")

        self.start_video()


    def start_video(self):
        global xmin, ymin, xmax, ymax

        previous_time = 0


        while True:
            current_time = time.time()

            ret, frame = self.capture.read()
            
            if not ret:
                print("비디오를 읽어들일 수 없습니다.")
                break
            
            self.resize_frame = imutils.resize(frame, width=self.width, height=self.height)
            
            try:
                if self.flag == True:
                    model, classes = load_yolov8_model()
                    
                    # 매개변수 : Yolov8모델 / 분류 객체
                    yolo_model = Yolov8Model(model, classes)
                    xmin, ymin, xmax, ymax = yolo_model.detect_model(self.resize_frame)

                    self.img_points = np.array([[xmin, ymin],  # Top Left
                                                [xmax, ymin],  # Top Right
                                                [xmin, ymax],  # Bottom Left
                                                [xmax, ymax],  # Bottom Right
                                                ])
                    

                    
                    yolo_width = (xmax - xmin)
                    yolo_height = (ymax - ymin)

                    self.bbox_point = np.array([yolo_width, yolo_height, self.camera_height], dtype=np.float32)


                # 거리측정
                self.predict_homo()

            except:
                pass

            
            # FPS 계산
            diff_time = current_time - previous_time
            fps = round(1 / diff_time, 1)
            previous_time = current_time

            cv2.putText(self.resize_frame, "FPS : " + str(fps), (50, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0))
            cv2.imshow("Video", self.resize_frame)

            if cv2.waitKey(1) == ord("q"):
                break


        self.capture.release()
        cv2.destroyAllWindows()



    def predict_homo(self):
        homography = self.get_perspecitve_transform("./calibration.json", self.resize_frame, self.img_points, self.obj_points)

        # distance inference
        estimation = np.dot(homography, self.bbox_point)

        x, y, z = estimation[0], estimation[1], estimation[2]
        distance = math.sqrt(x**2 + y**2 + z**2)

        # visualize
        center_point = ((xmax + xmin) // 2, (ymax + ymin) // 2)
        print(center_point)
        cv2.rectangle(self.resize_frame, (xmin, ymin), (xmax, ymax), (255,255,0), 2)
        cv2.putText(self.resize_frame, "distance : "+str(round(distance / 100, 2)) + "m", (center_point[0], center_point[1]), 2, 0.5, (10,250,10),1)
        cv2.imshow("Video", self.resize_frame)
 

        


    def get_perspecitve_transform(self, calib_path, img, img_points, obj_points, PLT_VIEW=False, visualize=False):
        """
        Args
        ===
        * calib_path (str) : calibration result json file path
        * img (np.ndarray) : sample image
        * img_points (np.ndarray) : sample image points to use homography function
        * obj_points (np.ndarray) : sample object points to use homography function
        * PLT_VIEW (bool) : whether show the undistort image
        * visualize (bool) : check pairs of points

        Returns
        ===
        homography (np.ndarray) : perspective transform matrix
        """

        # step 2. intrinsic, distort coefficients information
        calibration_jsonfile_path = os.path.join(calib_path)

        with open(calibration_jsonfile_path, 'r') as calibration_file:
            calibration_info = json.load(calibration_file)

            intrinsic = calibration_info['intrinsic']
            fx, fy = round(intrinsic['fx'], 5), round(intrinsic['fy'], 5)
            cx, cy = round(intrinsic['cx'], 5), round(intrinsic['cy'], 5)

            camera_matrix = np.array([
                                    [fx,      0.00000,      cx],
                                    [0.00000,      fy,      cy],
                                    [0.00000, 0.00000, 1.00000],
                                    ], dtype=np.float64)
            
            dist_coeff = np.array([calibration_info['extrinsic']['distortion_coff']],
                                    dtype=np.float64)

        # step 3. undistort
        mapx, mapy = cv2.initUndistortRectifyMap(camera_matrix, dist_coeff, None, None, (img.shape[1], img.shape[0]), 5)
        undistort_img = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR)

        # show undistort image
        if PLT_VIEW:
            # both_img = cv2.hconcat([undistort_img, img])
            plt_img = cv2.cvtColor(undistort_img, cv2.COLOR_BGR2RGB)
            plt.imshow(plt_img)
            plt.show()

        obj_points = obj_points / obj_points[0,0]
        homo_obj_points = cv2.hconcat([obj_points[:,1], obj_points[:,2], obj_points[:,0]])
        homo_obj_points[:,1] = 0 - homo_obj_points[:,1]

        if visualize:
            # get rotation , translation vector using obj points and img points
            _, rvec, tvec = cv2.solvePnP(obj_points, img_points, camera_matrix, distCoeffs=None, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_EPNP)
            undistort_img = cv2.drawFrameAxes(undistort_img, camera_matrix, distCoeffs=dist_coeff, rvec=rvec, tvec=tvec, length=2, thickness=5)

            # image points, object points 의 pair 쌍이 맞는지 재투영을 통해 확인
            proj_image_points, _ = cv2.projectPoints(obj_points, rvec, tvec, camera_matrix, None)
            for proj_image_point, img_point in zip(proj_image_points, img_points):
                print(img_point, proj_image_point)

            # 카메라 축 확인
            img = cv2.cvtColor(undistort_img, cv2.COLOR_BGR2RGB)
            plt.imshow(img)
            plt.show()

        # Finds a perspective transformation between two planes.
        homography, _ = cv2.findHomography(img_points, homo_obj_points)

        return homography



def load_yolov8_model():
    # Yolov8 모델 경로
    with open("../deeplearning-repo-2/train/classes.txt", 'r') as f:
        file = f.read()

    classes = file.split('\n')

    # Yolov8 모델 경로
    model = YOLO('../deeplearning-repo-2/train/runs/detect/train6/weights/best.pt')

    return model, classes





def predict_distance(image, xmin, ymin, xmax, ymax):
    camera_height = -10.0

    img_points = np.array([[xmin, ymin],  # Top Left
                          [xmax, ymin],  # Top Right
                          [xmin, ymax],  # Bottom Left
                          [xmax, ymax],  # Bottom Right
                          ])

    obj_points = np.array([
                            [camera_height, 00.0, 00.0], # bottom left
                            [camera_height, 25.0, 00.0], # bottom right
                            [camera_height, 00.0, 30.0], # top left
                            [camera_height, 25.0, 30.0], # top right
                            ], dtype=np.float32)


    yolo_width = (xmax - xmin)
    yolo_height = (ymax - ymin)

    bbox_point = np.array([yolo_width, yolo_height, camera_height], dtype=np.float32)

    homography = get_perspecitve_transform("./calibration.json", image, img_points, obj_points)






def main():
    video_path = 2

    # 매개변수 : 비디오 경로, PLT, visual, yolov8_flag
    HomoGraphy(video_path, flag=True)


if __name__ =="__main__":
    main()