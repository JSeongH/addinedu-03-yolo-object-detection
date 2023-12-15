import numpy as np
import cv2
import glob
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.path import Path
import matplotlib.patches as patches

class birdeye:
    def __init__(self):



        self.src = np.float32([[230, 790], 
                      [630, 510], 
                      [730, 510], 
                      [1145, 790]])
    
        self.dst = np.float32([[230, 934], 
                  [230, 0], 
                  [1145, 0], 
                  [1145, 934]])

    # Define perspective transform funtion
    def perspective_transform(self, img):
        img_size = (img.shape[1], img.shape[0])
        
        M = cv2.getPerspectiveTransform(self.src, self.dst)
        
        Minv = cv2.getPerspectiveTransform(self.dst, self.src)
        
        warped = cv2.warpPerspective(img, M, img_size, flags=cv2.INTER_LINEAR)
        
        return warped, self.dst, self.src