import cv2
import numpy as np
from ultralytics import YOLO
import lane_detection  # Your updated Phase 1 module
from my_tracker import Tracker  # Your updated Phase 4 module

# --- CONFIGURATION ---
VIDEO_PATH = r"C:\VisionDrive Project\ADAS\videos\DataSet\drivingDataset\normalDay\nD_7.mp4"
# VIDEO_PATH = r"C:\VisionDrive Project\ADAS\videos\DataSet\drivingDataset\rainyDay\rD_1.mp4" # Uncomment for rain test

MODEL_PATH = r"C:\VisionDrive Project\ADAS\Yolo-Weights\yolov8n.pt"
OUTPUT_FILENAME = "VisionDrive_Demo.mp4"

# ROI Settings (Trapezoid for Road Area)
ROI_POINTS = [(400, 720), (550, 450), (750, 450), (980, 720)]
RESIZE_W, RESIZE_H = 1280, 720

# Warning Thresholds
AREA_THRES_HIGH = 15000  # Size -> Collision Warning (Red)
AREA_THRES_MED = 8000  # Size -> Tailgating/Caution (Orange)
LANE_DEVIATION_LIMIT = 50  # Pixels from center allowed before warning


def main():
    # 1. Initialize Video, Model, and Tracker
    cap = cv2.VideoCapture(VIDEO_PATH)
    model = YOLO(MODEL_PATH)
    tracker = Tracker()

    # --- VIDEO WRITER SETUP ---
    # We use the resized dimensions (1280x720) for the output video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    # Get FPS dynamically, fallback to 25 if unknown
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or np.isnan(fps):
        fps = 25.0

    out = cv2.VideoWriter(OUTPUT_FILENAME, fourcc, fps, (RESIZE_W, RESIZE_H))
    print(f"Recording video to: {OUTPUT_FILENAME}")
    print("Press 'q' or 'ESC' to stop and save.")
    # --------------------------

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Resize for consistent processing
        frame = cv2.resize(frame, (RESIZE_W, RESIZE_H))
        annotated = frame.copy()  # Canvas for drawing overlays

        # --- A. LANE DETECTION ---
        # Returns: (processed_image, left_line_coords, right_line_coords, center_offset)
        _, left_line, right_line, offset = lane_detection.detect_lanes(frame)

        # Draw Lanes (Blue)
        if left_line is not None:
            cv2.line(annotated, tuple(left_line[0]), tuple(left_line[1]), (255, 0, 0), 3)
        if right_line is not None:
            cv2.line(annotated, tuple(right_line[0]), tuple(right_line[1]), (255, 0, 0), 3)

        # --- B. OBJECT DETECTION (YOLO) ---
        results = model(frame, stream=True, verbose=False, device='0')  # device='0' for GPU

        detections = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                conf = box.conf[0]
                cls = int(box.cls[0])

                # Filter: Cars (2), Motorcycles (3), Buses (5), Trucks (7) with >50% confidence
                if conf > 0.5 and cls in [2, 3, 5, 7]:
                    detections.append([int(x1), int(y1), int(x2), int(y2)])

        # --- C. OBJECT TRACKING ---
        tracked_objects = tracker.update(detections)

        # --- D. LOGIC & HUD ---

        # 1. ROI Overlay (Green Transparent Zone)
        mask = np.zeros_like(frame, dtype=np.uint8)
        roi_cnt = np.array([ROI_POINTS], dtype=np.int32)
        cv2.fillPoly(mask, roi_cnt, (0, 255, 0))
        annotated = cv2.addWeighted(annotated, 1, mask, 0.2, 0)  # 0.2 opacity
        cv2.polylines(annotated, roi_cnt, True, (0, 255, 0), 2)

        # 2. Process Vehicles (Collision Logic)
        warnings = []

        for obj in tracked_objects:
            x1, y1, x2, y2, obj_id = obj

            # Calculate center point of the vehicle
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            # Check if the bottom-center of the car is inside our Driving ROI
            inside = cv2.pointPolygonTest(roi_cnt, (cx, y2), False) >= 0

            # Default Style (Safe/Outside)
            color = (0, 255, 0)  # Green
            label = ""  # Clean look (no text for safe cars)

            if inside:
                area = (x2 - x1) * (y2 - y1)

                if area > AREA_THRES_HIGH:
                    color = (0, 0, 255)  # Red
                    label = "COLLISION WARNING!"
                    warnings.append("BRAKE!")
                elif area > AREA_THRES_MED:
                    color = (0, 165, 255)  # Orange
                    label = "Unsafe Distance"

            # Draw Bounding Box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Draw Label (only if there is a warning/label)
            if label:
                cv2.putText(annotated, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            else:
                # Optional: Show ID for debug purposes on safe cars
                cv2.putText(annotated, f"ID:{obj_id}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # 3. Lane Departure Logic
        lane_status_color = (0, 255, 0)  # Green
        lane_msg = "LANE: OK"

        if offset is not None:
            if abs(offset) > LANE_DEVIATION_LIMIT:
                lane_status_color = (0, 0, 255)  # Red
                lane_msg = "DEPARTURE WARNING >" if offset > 0 else "< DEPARTURE WARNING"
                warnings.append("STEER CENTER")

        # --- E. FINAL DASHBOARD DISPLAY ---

        # Dashboard Background (Black Top Bar)
        cv2.rectangle(annotated, (0, 0), (1280, 80), (0, 0, 0), -1)

        # Left: Lane Status
        cv2.putText(annotated, lane_msg, (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, lane_status_color, 2)

        # Center: Collision Alerts (Joined with +)
        if warnings:
            cv2.putText(annotated, " + ".join(warnings), (450, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        # Right: Vehicle Count
        cv2.putText(annotated, f"Vehicles: {len(tracked_objects)}", (1000, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # --- RECORDING & DISPLAY ---

        # 1. Write the processed frame to file
        out.write(annotated)

        # 2. Show on screen
        cv2.imshow("VisionDrive ADAS - Phase 8", annotated)

        # 3. Quit Logic
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # Press 'q' or 'ESC' to quit
            break

    # Cleanup Resources
    cap.release()
    out.release()  # Ensures video file is saved properly
    cv2.destroyAllWindows()
    print(f"Processing complete. Video saved to {OUTPUT_FILENAME}")


if __name__ == "__main__":
    main()











