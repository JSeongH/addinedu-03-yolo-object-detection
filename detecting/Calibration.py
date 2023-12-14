import os
import cv2
import json
import numpy as np



class CameraCalibration:

    def __init__(self, checkboard):
        self.checkboard_info = checkboard
        # 9 * 7 체크박스
        # (가로 박스 수) - 1
        self.CHESSBOARD_WIDTH = 8
        # (세로 박스 수) - 1
        self.CHESSBOARD_HEIGHT = 6

        # meter
        self.SQUARE_SIZE = 0.029

        # (3, 30, 0.001) = 3차원 30개의 최대 30회 반복을 수행하거나 정확도 기준 0.001 이내로 최적화 될때까지 실행
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        # 캘리브레이션한 이미지를 opencv로 보고 싶은 경우 True
        self.visualize = False

        # 3D 객체 포인트를 생성 (3열 2차원 배열 생성)
        self.obj_point = np.zeros((self.CHESSBOARD_HEIGHT * self.CHESSBOARD_WIDTH, 3), np.float32)
        # 체스보드 격자의 모든 좌표를 생성하고, 전치해 2개의 열을 가진 하나의 열로 변환
        # 각 좌표를 체스보드의 크기에 맞게 스케일링
        self.obj_point[:, :2] = np.mgrid[0:self.CHESSBOARD_WIDTH, 0:self.CHESSBOARD_HEIGHT].T.reshape(-1, 2) * self.SQUARE_SIZE


        self.object_points = []  # 3D points in real world space
        self.image_points = []  # 2D points in image plane

        self.calibration()


    def calibration(self):

        for num, image in enumerate(self.checkboard_info):
            img = cv2.imread(image)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            ret, corners = cv2.findChessboardCorners(gray, (self.CHESSBOARD_WIDTH, self.CHESSBOARD_HEIGHT), None)

            if ret:
                self.object_points.append(self.obj_point)
                self.image_points.append(corners)

                if self.visualize:
                    corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), self.criteria)
                    cv2.drawChessboardCorners(img, (self.CHESSBOARD_WIDTH, self.CHESSBOARD_HEIGHT), corners2, ret)
                    cv2.imshow("draw chessboard corners", img)
                    cv2.waitKey(0)


        # calibration 정보
        ret, camera_matrix, distcoffs, rvecs, tvecs = cv2.calibrateCamera(
            self.object_points, self.image_points, gray.shape[::-1], None, None
        )

        for rvec, tvec, op, ip in zip(rvecs, tvecs, self.object_points, self.image_points):
            imagePoints, jacobian = cv2.projectPoints(op, rvec, tvec, camera_matrix, distcoffs)


        calibration = {}

        intrinsic_info = {}
        intrinsic_info['fx'] = camera_matrix[0, 0]
        intrinsic_info['fy'] = camera_matrix[1, 1]
        intrinsic_info['cx'] = camera_matrix[0, 2]
        intrinsic_info['cy'] = camera_matrix[1, 2]
        calibration["intrinsic"] = intrinsic_info

        extrinsic_info = {}
        rvecs_list = [rvec.tolist() for rvec in rvecs]
        extrinsic_info['rvecs'] = rvecs_list
        tvecs_list = [tvec.tolist() for tvec in tvecs]
        extrinsic_info['tvecs'] = tvecs_list
        distcoffs = distcoffs.tolist()
        extrinsic_info['distortion_coff'] = distcoffs
        calibration["extrinsic"] = extrinsic_info

        with open("./calibration.json", "w") as config_file:
            json.dump(calibration, config_file, indent=4)


        return calibration["intrinsic"], extrinsic_info['distortion_coff']




if __name__ == "__main__":
    # Checkboard Images Path
    checkboard_path = "../dev_ws/oneday_study/CameraCalibration/data/"
    
    # Checkboard Images Names
    checkboard_images = os.listdir(checkboard_path)

    # Checkboard Images Path + Names
    checkboard_info = []
    for idx, image in enumerate(checkboard_images):
        checkboard_info.append(os.path.join(checkboard_path, image))

    CameraCalibration(checkboard_info)

