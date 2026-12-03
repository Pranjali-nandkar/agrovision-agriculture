from ultralytics import YOLO

model = YOLO("models/best.pt")

results = model.predict(
    source="uploads/C6P12H2.jpg",
    imgsz=224
)

pred = results[0]

class_id = pred.probs.top1
disease = pred.names[class_id]

print(disease)