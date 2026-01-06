from ultralytics import YOLO
import cv2
import cvzone
import math
import torch
import numpy as np

print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())

device = "cuda" if torch.cuda.is_available() else "cpu"

cap = cv2.VideoCapture("../Videos/cars.mp4")

model = YOLO("../../ADAS/Yolo-Weights/yolov8n.pt").to(device)

classNames = [
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "sofa", "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush"
]

#mask = cv2.imread("mask.jpg")


while True:
    success, img = cap.read()
    #imgRegion = cv2.bitwise_and(img, mask)
    if not success:
        break

    results = model(img, stream=True, device=device)

    for r in results:
        boxes = r.boxes
        for box in boxes:

            x1, y1, x2, y2 = box.xyxy[0]
            w, h = x2 - x1, y2 - y1
            x1, y1, w, h = int(x1), int(y1), int(w), int(h)

            cvzone.cornerRect(img, (x1, y1, w, h))

            conf = float(box.conf[0])

            # Class name
            cls = int(box.cls[0])
            currentClass = classNames[cls]

            if currentClass == "car" or currentClass == "truck" or currentClass == "bus" and conf > 0.7:

              cvzone.putTextRect(
                img,
                f"{currentClass} {conf:.2f}",(max(0, x1), max(35, y1)), scale=1,thickness=2
              )

    cv2.imshow("Image", img)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    #cv2.imshow("ImageRegion", imgRegion)

cap.release()
cv2.destroyAllWindows()



