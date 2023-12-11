import os
import numpy as np
import cv2
from cv2 import undistort

from Calibration import CameraCalibration



class ConvertImage:

    def __init__(self, input_image_path, output_image_path, camera_matrix, dist_coeffs):
        self.input_image_path = input_image_path
        self.output_image_path = output_image_path
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs

        if not os.path.isdir(self.output_image_path):
            os.makedirs(self.output_image_path)

        self.undistort_image()
        self.show_image()

    def undistort_image(self):
        for image_path in self.input_image_path:
            image_name = image_path.split('/')[-1]

            image = cv2.imread(image_path)

            # 원본 이미지에 카메라 캘리브레이션 값을 넣어 왜곡 보정
            image_undist = cv2.undistort(image, self.camera_matrix, self.dist_coeffs, None)

            self.file_name = self.output_image_path + '/' + image_name
            
            cv2.imwrite(self.file_name, image_undist, params=[cv2.IMWRITE_PNG_COMPRESSION, 0])

        
    def show_image(self):
        image = cv2.imread(self.file_name)
        display_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.convert_coordinate(image)
        cv2.imshow("image", image)
        cv2.waitKey(0)


    def convert_coordinate(self, image):
        width, height = image.shape[:2]

        # 이미지 내 꼭지점 좌표 (총 9개)
        image_points = np.array([[0, 0], [width // 2, 0], [width, 0],
                                 [0, height // 2], [width // 2, height // 2], [width, height // 2],
                                 [0, height], [width // 2, height], [width, height]])
        

        undistorted_points = cv2.undistortPoints(image_points.reshape(-1, 1, 2).astype(np.float32), 
                                                 self.camera_matrix, self.dist_coeffs)

        print("Undistorted Points:")
        for i, point in enumerate(undistorted_points):
            print(f"Point {i+1}: {point.flatten()}")
        




if __name__ == "__main__":
    # Checkboard Images Path
    checkboard_path = "../dev_ws/oneday_study/CameraCalibration/data/"

    # Calibration Image Restore Path
    restore_path = "../dev_ws/oneday_study/CameraCalibration/result_data/"
    
    # Checkboard Images Names
    checkboard_images = os.listdir(checkboard_path)

    # Checkboard Images Path + Names
    checkboard_info = []
    for idx, image in enumerate(checkboard_images):
        checkboard_info.append(os.path.join(checkboard_path, image))

    # Calibration 결과 가져오기
    camera_calibration = CameraCalibration(checkboard_info)
    intrinsic_info, distcoffs = camera_calibration.calibration()

    # 카메라 내부 파라미터 정의 fx, fy = 초점거리 / cx, cy = 이미지의 중심점
    newrun_intrin = np.array([[intrinsic_info['fx'], 0.0, intrinsic_info['cx']], 
                              [0.0, intrinsic_info['fy'], intrinsic_info['cy']], 
                              [0.0, 0.0, 1.0]])
    
    # 카메라 왜곡 계수, 2차원 배열에서 값들을 추출하여 1 by 5의 왜곡 계수 배열을 생성
    newrun_dist = np.array([[distcoffs[0][0], distcoffs[0][1], distcoffs[0][2], 
                             distcoffs[0][3], distcoffs[0][4]]])

    # 이미지 변환
    ConvertImage(checkboard_info, restore_path, newrun_intrin, newrun_dist)
