import cv2
import numpy as np

img = np.zeros((512,512,3))

cv2.rectangle(img, pt1=(100,100),pt2=(300,300), color=(255,0,0), thickness=-1)

cv2.putText(img, org=(400,400), fonstScale=4, color=(0,255,255), thickness=2, lineType=cv2.LINE_AA, text="HIMANSHU", fontFace=cv2.FONT_ITALIC)

cv2.imshow('Window',img)
cv2.waitKey(0)