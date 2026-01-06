import cv2
import numpy as np


def get_road_roi(frame):
    height, width = frame.shape[:2]
    vertices = np.array([[
        [width * 0.15, height * 0.9],
        [width * 0.45, height * 0.65],
        [width * 0.55, height * 0.65],
        [width * 0.95, height * 0.9]
    ]], dtype=np.int32)
    mask = np.zeros_like(frame)
    cv2.fillPoly(mask, vertices, (255, 255, 255))
    masked_frame = cv2.bitwise_and(frame, mask)
    return masked_frame


def preprocess(frame_roi):
    gray = cv2.cvtColor(frame_roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    return edges


def detect_lane_lines(edges):
    lines = cv2.HoughLinesP(edges, rho=2, theta=np.pi / 180, threshold=60, minLineLength=60, maxLineGap=40)
    if lines is None:
        return np.array([0, 0, 0, 0], dtype=np.int32), np.array([0, 0, 0, 0], dtype=np.int32)
    left_lines = []
    right_lines = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        slope = (y2 - y1) / (x2 - x1) if (x2 - x1) != 0 else 0
        if slope < 0 and x1 < 0.45 * edges.shape[1]:
            left_lines.append(line[0])
        elif slope > 0 and x2 > 0.55 * edges.shape[1]:
            right_lines.append(line[0])

    def average_lines(lines):
        if not lines:
            return np.array([0, 0, 0, 0], dtype=np.int32)
        avg_x1 = np.mean([line[0] for line in lines])
        avg_y1 = np.mean([line[1] for line in lines])
        avg_x2 = np.mean([line[2] for line in lines])
        avg_y2 = np.mean([line[3] for line in lines])
        return np.array([avg_x1, avg_y1, avg_x2, avg_y2], dtype=np.int32)

    left_avg = average_lines(left_lines)
    right_avg = average_lines(right_lines)
    return left_avg, right_avg


def draw_lanes(frame, left_line, right_line):
    height = frame.shape[0]

    def extend_line(line):
        x1, y1, x2, y2 = line
        slope = (y2 - y1) / (x2 - x1) if (x2 - x1) != 0 else 0
        y_bottom = height * 0.9
        x_bottom = int(x1 + (y_bottom - y1) / slope * (x2 - x1)) if slope != 0 else x1
        return (int(x_bottom), int(y_bottom))

    if np.all(left_line == 0):
        left_bottom = (frame.shape[1] // 4, height)
    else:
        left_bottom = extend_line(left_line)

    if np.all(right_line == 0):
        right_bottom = (3 * frame.shape[1] // 4, height)
    else:
        right_bottom = extend_line(right_line)

    lane_center_x = (left_bottom[0] + right_bottom[0]) // 2
    left_top = (left_bottom[0], int(height * 0.6))
    right_top = (right_bottom[0], int(height * 0.6))

    pts = np.array([left_bottom, left_top, right_top, right_bottom], np.int32)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], (0, 255, 0))
    result = cv2.addWeighted(frame, 0.8, overlay, 0.2, 0)
    cv2.line(result, (lane_center_x, height), (lane_center_x, int(height // 2)), (255, 255, 0), 4)
    return result, lane_center_x


def detect_lanes(frame):
    # 1. Run your original logic
    roi = get_road_roi(frame)
    edges = preprocess(roi)
    left_line_arr, right_line_arr = detect_lane_lines(edges)
    overlay, lane_center_x = draw_lanes(frame, left_line_arr, right_line_arr)

    # 2. ADAPTER: Convert outputs for adas_main.py compatibility

    # Calculate Offset (Car Center - Lane Center)
    frame_center = frame.shape[1] // 2
    offset = lane_center_x - frame_center

    # Helper to convert [x1,y1,x2,y2] -> [(x1,y1), (x2,y2)]
    def format_line(line):
        if np.all(line == 0): return None
        return [(int(line[0]), int(line[1])), (int(line[2]), int(line[3]))]

    # Return 4 values: Image, Left Line, Right Line, Offset
    return overlay, format_line(left_line_arr), format_line(right_line_arr), offset
