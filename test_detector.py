from ultralytics import YOLO

# Load the pretrained YOLO model
model = YOLO("yolo11n.pt")

# Load our test image and run detection
results = model("detection/images/test.jpg")

# Check the detected objects
for result in results:
    for box in result.boxes:

        # Get the object's name
        class_id = int(box.cls[0])
        label = model.names[class_id]

        # Get detection confidence
        confidence = float(box.conf[0])

        # Only report people
        if label == "person":
            print("Person detected!")
            print("Confidence:", round(confidence * 100, 2), "%")

    # Save the image with bounding boxes
    result.save(filename="detection/images/result.jpg")
