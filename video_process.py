import cv2

# Open a video file
cap = cv2.VideoCapture(r"C:\Users\sg77s\OneDrive\Pictures\Saved Pictures\WC2025 Hundred.mp4")

# Check if opened successfully
if not cap.isOpened():
    print("Error: Could not open the video.")
    exit()

while True:
    # Read one frame
    ret, frame = cap.read()
    if not ret:          # video finished
        break

    # Grayscale
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Edge detection
    edges_frame = cv2.Canny(gray_frame, 50, 150)

    # Show all three
    cv2.imshow("Original Video", frame)
    cv2.imshow("Black and White Video", gray_frame)
    cv2.imshow("Edges Video", edges_frame)

    # Press q to quit
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
