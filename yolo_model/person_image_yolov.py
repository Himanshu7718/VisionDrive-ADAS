import cv2
import numpy as np

# Load YOLOv3 network (paths match your folder)
net = cv2.dnn.readNet("yolov3.weights", "yolov3.cfg")

# Get names of output layers
layer_names = net.getUnconnectedOutLayersNames()

# Load an image to detect people in
image = cv2.imread(
    r"C:\Users\sg77s\OneDrive\Pictures\Saved Pictures\IMG-20251103-WA0018.jpg"
)
height, width = image.shape[:2]

# Create input blob for the network
blob = cv2.dnn.blobFromImage(
    image, 1 / 255.0, (416, 416), swapRB=True, crop=False
)
net.setInput(blob)
outs = net.forward(layer_names)

# Draw bounding boxes for detected persons
for out in outs:
    for detection in out:
        scores = detection[5:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]

        # Class 0 = "person" in COCO, confidence threshold 0.5
        if confidence > 0.5 and class_id == 0:
            box = detection[:4] * np.array([width, height, width, height])
            x, y, w, h = box.astype(int)
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

# Show result
cv2.imshow("Person Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

