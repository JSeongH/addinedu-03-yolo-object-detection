
import cv2
import imutils
import matplotlib.pyplot as plt
from PyQt5.QtGui import *


class ImageLoad:

    def __init__(self, open_to_opencv=False, width=1024, height=768):
        # 이미지 경로 및 크기 설정
        self.image_path = "../Object-Detection-for-real-driving/data/개/dog0.jpg"
        self.image_width = width
        self.image_height = height
        
        # True면 OpenCV로 열고
        if open_to_opencv == True:
            opencv_image = cv2.imread(self.image_path)
            opencv_image = imutils.resize(opencv_image, width=self.image_width, height=self.image_height)

            cv2.imshow("image", opencv_image)

            cv2.waitKey(0)

        # False면 Matplotlib으로 연다.
        else:
            plt_image = cv2.imread(self.image_path)
            plt_image = imutils.resize(plt_image, width=self.image_width, height=self.image_height)
            plt_image = cv2.cvtColor(plt_image, cv2.COLOR_BGR2RGB)

            plt.imshow(plt_image)
            plt.show()


# PyQt5로 열기
def pixmap_image(self, image):
    self.visualText_in.clear()
    self.visualText_out.clear()

    
    image = cv2.imread(image)

    image = imutils.resize(image, width=self.display_width, height=self.display_height)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    height, width, channel = image.shape
    image = QImage(image, width, height, width * channel, QImage.Format_RGB888)
    self.videoDisplay.setPixmap(self.pixmap.fromImage(image))

    return image

    
def main():
    # 매개변수 : True면 opencv False면 matplotlib / Width / Height
    ImageLoad()


if __name__ == "__main__":
    main()
