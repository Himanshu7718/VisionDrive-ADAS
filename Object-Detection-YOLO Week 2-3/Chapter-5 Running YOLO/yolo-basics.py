from ultralytics import YOLO
import cv2

model = YOLO('../../ADAS/Yolo-Weights/yolov8l.pt')
results = model("Images/2.jpg", show=True)

while True:

    key = cv2.waitKey(1) & 0xFF
    if key == ord('x'):
        break

cv2.destroyAllWindows()


