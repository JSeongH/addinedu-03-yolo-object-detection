
import numpy as np
import cv2
import glob
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.path import Path
import matplotlib.patches as patches

class Calibration:
    def __init__(self):
        # 모든 이미지로부터의 객체 점(object points) 및 이미지 점(image points)을 저장할 배열을 선언합니다.
        self.objpoints = [] # 실제 world space에서의 3D 점
        self.imgpoints = [] # 2d 이미지 평면에서의 2D 점
        self.images_with_chessboard_corners = []
    def ind_corners_and_calibrate(self):
    # 객체 점(object points)을 준비합니다. 예: (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
        objp = np.zeros((6*9,3), np.float32)
        objp[:,:2] = np.mgrid[0:9,0:6].T.reshape(-1,2)

        
        

        # 보정 이미지들의 리스트를 만듭니다.
        images = glob.glob('calibration/calibration*.jpg')
        

        # 이미지들을 반복하면서 체스보드 코너를 찾습니다.
        for fname in images:
            img = cv2.imread(fname)
            gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

            # 체스보드 코너를 찾습니다.
            ret, corners = cv2.findChessboardCorners(gray, (9,6),None)

            # 찾았을 경우, 객체 점(object points) 및 이미지 점(image points)을 추가합니다.
            if ret == True:
                self.objpoints.append(objp)
                self.imgpoints.append(corners)

                # 코너를 그려서 이미지에 표시합니다.
                self.img = cv2.drawChessboardCorners(img, (9,6), corners, ret)
                
                self.images_with_chessboard_corners.append(img)
                
        return self.objpoints, self.imgpoints

    def cal_undistort(self, img, objpoints, imgpoints):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)
        undist = cv2.undistort(img, mtx, dist, None, mtx)
        return undist



# 예시 사용법
# calibration = Calibration()
# calibration.find_corners_and_calibrate()


# plt.figure(figsize=(50,30))
# columns = 4
# for i, image in enumerate(images_with_chessboard_corners):
#     plt.subplot(int(len(images_with_chessboard_corners) / columns) + 1, columns, i + 1)
#     plt.imshow(image)
# plt.figure()
        
# for i, image in enumerate(images_with_chessboard_corners):
#     cv2.imshow(f"Image {i+1}", image)

# cv2.waitKey(0)
# cv2.destroyAllWindows()


