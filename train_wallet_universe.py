from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="C:/Users/Syed Owais/OneDrive/Documents/wallet_universe_dataset/data.yaml",
    epochs=30,
    imgsz=640,
    batch=16,
    patience=7
)
