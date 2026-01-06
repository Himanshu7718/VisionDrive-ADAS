import cv2
import numpy as np

# Read an image

img = cv2.imread("./airplane.png")

#img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#print(img_gray.shape)
imgBlue =img[:,:,0]
imgGreen = img[:,:,1]
imgRed =img[:,:,2]


new_img= np.hstack((imgRed,imgGreen,imgBlue))
cv2.imshow("Window", new_img)
cv2.waitKey(0)
