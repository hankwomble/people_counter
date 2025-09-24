from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

results = model("image.jpg", classes=[0], conf=0.6)

r=results[0]

annotated = r.plot()

cv2.imshow("YOLO Results", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()