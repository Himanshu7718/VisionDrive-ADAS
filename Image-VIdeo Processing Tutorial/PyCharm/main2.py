import cv2
import numpy as np

image = cv2.imread('./fruits.png')

img_resize = cv2.resize(image,(100,100))
cv2.imshow('Window',img_resize)
cv2.waitKey(0)
