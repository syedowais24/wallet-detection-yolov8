import cv2
from ultralytics import YOLO

# --- Load BOTH models ---
# COCO pretrained model (person, phone, bottle, etc.)
coco_model = YOLO("yolov8n.pt")

# Wallet-trained model
wallet_model = YOLO("runs/detect/train/weights/best.pt")

cap = cv2.VideoCapture(0)

# Stable resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # --- Run COCO detection ---
    coco_results = coco_model(
        frame,
        conf=0.5,
        imgsz=640
    )

    # --- Run WALLET detection ---
    wallet_results = wallet_model(
        frame,
        conf=0.45,
        imgsz=640
    )

    # Start with COCO detections
    annotated_frame = coco_results[0].plot()

    # Overlay WALLET detections on same frame
    for box in wallet_results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])

        # Draw wallet box manually (distinct color)
        cv2.rectangle(
            annotated_frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),  # GREEN for wallet
            2
        )

        cv2.putText(
            annotated_frame,
            f"wallet {conf:.2f}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    cv2.imshow("COCO Objects + Wallet Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
