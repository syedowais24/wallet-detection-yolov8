import cv2
from ultralytics import YOLO

# Load trained model (Universe dataset)
model = YOLO("runs/detect/train/weights/best.pt")

cap = cv2.VideoCapture(0)

# Use stable webcam resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Area thresholds (tuned for wallet size)
MIN_AREA = 2000     # too small = noise / very far
MAX_AREA = 200000   # too large = background false positive

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Base detection (slightly relaxed confidence)
    results = model(
        frame,
        conf=0.35,    # allow weaker detections initially
        iou=0.4,      # stricter NMS = cleaner boxes
        imgsz=640
    )

    # ---- Post-filtering for stability ----
    filtered_boxes = []

    if results[0].boxes is not None:
        for box in results[0].boxes:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0]
            area = (x2 - x1) * (y2 - y1)

            # Keep only confident + reasonable-sized wallets
            if conf >= 0.45 and MIN_AREA < area < MAX_AREA:
                filtered_boxes.append(box)

        # Replace boxes with filtered ones
        results[0].boxes = filtered_boxes

    # Draw detections
    annotated_frame = results[0].plot()

    cv2.imshow("Wallet Detection (Tuned)", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
