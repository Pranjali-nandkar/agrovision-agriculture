from ultralytics import YOLO
from multiprocessing import freeze_support


def main():
    # Load pretrained YOLOv8 Classification model
    model = YOLO("yolov8n-cls.pt")

    # Train
    model.train(
        data="data/images/Yolo_model_data",
        epochs=50,
        imgsz=224,
        batch=16,
        workers=4,
        device=0,          # GPU
        project="training",
        name="plant_disease"
    )


if __name__ == "__main__":
    freeze_support()      # Required on Windows
    main()