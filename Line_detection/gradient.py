# sobel 연산을 통한 이진환 과정

import numpy as np
import cv2
import glob
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.path import Path
import matplotlib.patches as patches

class make_gradient:

    def abs_sobel_thresh(self, img, orient='x', sobel_kernel=3, thresh_min=0, thresh_max=255):
        
        """
        이미지에서 Sobel 연산을 사용하여 경사(Gradient)를 계산하고, 지정된 임계값에 따라 픽셀을 이진화합니다.

        Parameters:
            img (numpy.ndarray): 입력 이미지.
            orient (str): 연산 방향 ('x' 또는 'y').
            sobel_kernel (int): Sobel 커널 크기.
            thresh_min (int): 이진화 최소 임계값.
            thresh_max (int): 이진화 최대 임계값.

        Returns:
            numpy.ndarray: 이진화된 이미지.
        """
        # 1) Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 2) x 또는 y 방향에 따라 도함수를 적용 x', y'
        if (orient == 'x'):
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=sobel_kernel)
            abs_sobel = np.absolute(sobelx)
        
        if (orient == 'y'):
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=sobel_kernel)
            abs_sobel = np.absolute(sobely)

        

        # 4) Scale to 8-bit (0 - 255) then convert to type = np.uint8
        scaled_sobel = np.uint8(255*abs_sobel/np.max(abs_sobel))

        
        # 5) 임계값에 따라 1 또는 0으로 이진화된 마스크 생성
                # is > thresh_min and < thresh_max
                
        binary_output = np.zeros_like(scaled_sobel)
        binary_output[(scaled_sobel >= thresh_min) & (scaled_sobel <= thresh_max)] = 1

        # 6) 이진화된 이미지 반환 
        return binary_output

    # gradient plot
    def plot_threshold_gradient(self, img1, img2, label="Abs Sobel Threshold"):
        # Plot the result
        f, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 9))
        f.tight_layout()
        ax1.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
        ax1.set_title('Original Image', fontsize=50)
        ax2.imshow(img2, cmap='gray')
        ax2.set_title(label, fontsize=50)
        plt.subplots_adjust(left=0., right=1, top=0.9, bottom=0.)

    def mag_thresh(self, img, sobel_kernel=3, mag_thresh=(0, 255)):
        
        # Apply the following steps to img
        # 1) Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        # 2) Take the gradient in x and y separately
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=sobel_kernel)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=sobel_kernel)
        
        # 3) Calculate the magnitude 
        
        abs_sobelx = np.absolute(sobelx)
        abs_sobely = np.absolute(sobely)
        gradmag = np.sqrt(sobelx**2 + sobely**2)
        
        
        scale_factor = np.max(gradmag)/255 
        gradmag = (gradmag/scale_factor).astype(np.uint8) 
        # Create a binary image of ones where threshold is met, zeros otherwise
        binary_output = np.zeros_like(gradmag)
        binary_output[(gradmag >= mag_thresh[0]) & (gradmag <= mag_thresh[1])] = 1
        return binary_output

    def dir_threshold(self, img, sobel_kernel=3, thresh=(0, np.pi/2)):
        
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        # Calculate the x and y gradients
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=sobel_kernel)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=sobel_kernel)
        # Take the absolute value of the gradient direction, 
        # apply a threshold, and create a binary image result
        absgraddir = np.arctan2(np.absolute(sobely), np.absolute(sobelx))
        binary_output =  np.zeros_like(absgraddir)
        binary_output[(absgraddir >= thresh[0]) & (absgraddir <= thresh[1])] = 1
        return binary_output

    def hls_threshold(self, image, thresh_l=(160,255), thres_s=(180,255)):
        hls = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)
        H = hls[:,:,0]
        L = hls[:,:,1]
        S = hls[:,:,2]

        s_binary = np.zeros_like(S)
        s_binary[(S > thres_s[0]) & (S <= thres_s[1])] = 1

        l_binary = np.zeros_like(L)
        l_binary[(L > thresh_l[0]) & (L <= thresh_l[1])] = 1

        return l_binary, s_binary

    def luv_threshold(self, image, thresh_l=(215,255)):
        luv = cv2.cvtColor(image, cv2.COLOR_BGR2LUV)
        L = luv[:,:,0]
        U = luv[:,:,1]
        V = luv[:,:,2]

        l_binary = np.zeros_like(L)
        l_binary[(L > thresh_l[0]) & (L <= thresh_l[1])] = 1

        return l_binary

    def combined_gradient(self, image):
        ksize = 3 # Choose a larger odd number to smooth gradient measurements

        # Apply each of the thresholding functions
        gradx = self.abs_sobel_thresh(image, orient='x', sobel_kernel=ksize, thresh_min=20, thresh_max=110)
        grady = self.abs_sobel_thresh(image, orient='y', sobel_kernel=ksize, thresh_min=20, thresh_max=110)
        mag_binary = self.mag_thresh(image, sobel_kernel=ksize, mag_thresh=(90, 200))
        dir_binary = self.dir_threshold(image, sobel_kernel=15, thresh=(0.2, 0.4))
        l_binary, s_binary = self.hls_threshold(image)
        luv_binary = self.luv_threshold(image)

        combined = np.zeros_like(dir_binary)
        #combined[((gradx == 1) & (grady == 1)) | ((mag_binary == 1) & (dir_binary != 1)) & ((s_binary == 1) & (luv_binary == 1) & (l_binary != 1))] = 1
        combined[ ((gradx == 1) | ((mag_binary == 1) & (dir_binary == 1)) | ((s_binary == 1) | (luv_binary == 1))) ] = 1
        return combined