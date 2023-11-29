import numpy as np
import cv2
import time


threshold = 150


cap = cv2.VideoCapture(2)

while cap.isOpened():
    ret, frame = cap.read()

    if not ret:
        print("웹캠을 열수 없습니다.")
        break

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    canny_frame = cv2.Canny(gray_frame, 5000, 1500, apertureSize=5, L2gradient=True)
    lines = cv2.HoughLines(canny_frame, 1, np.pi / 180, 150)

    # 멀티 스케일 허프 변환
    if lines is not None:
        for i in lines:
            rho, theta = i[0]
            a, b = np.cos(theta), np.sin(theta)
            x0, y0 = a * rho, b * rho
            scale = frame.shape[0] + frame.shape[1]

            x1 = int(x0 + scale * (-b))
            y1 = int(y0 + scale * a)
            x2 = int(x0 - scale * (-b))
            y2 = int(y0 - scale * a)

            cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.circle(frame, (int(x0), int(y0)), 3, (255, 0, 0), 5, cv2.FILLED)


    # 이진화
    frame = cv2.adaptiveThreshold(gray_frame, threshold, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 467, 37)
    cv2.putText(frame, f"Threshold : {threshold}", (20, 20), cv2.FONT_HERSHEY_COMPLEX, 1, (20, 120, 200), 2)


    # 가장자리 검출 (soble, laplacian, canny)
    sobel = cv2.Sobel(gray_frame, cv2.CV_8U, 1, 0, 3)
    laplacian = cv2.Laplacian(gray_frame, cv2.CV_8U, ksize=3)

    # 코너 검출
    corners = cv2.goodFeaturesToTrack(gray_frame, 100, 0.01, 5, blockSize=3, useHarrisDetector=True, k=0.03)
    
    for i in corners:
        x, y = i[0]
        cv2.circle(frame, (int(x), int(y)), 3, (0, 0, 255), 2)


    cv2.imshow("frame", sobel)

    key = cv2.waitKey(1)

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
