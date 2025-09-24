from ultralytics import YOLO
import cv2
import time

# ----Config Knobs----
CAMERA_SOURCE = 0          # 0 = built-in/USB webcam. For IP cam, put RTSP URL string here.
IMG_SIZE = 640             # YOLO input size (smaller = faster, e.g., 480)
CONF_THRESH = 0.6          # confidence threshold
PERSON_CLASS = [0]         # 0 = person in COCO
SHOW_FPS = True
# --------------------

def main():
    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(CAMERA_SOURCE)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera. Try CAMERA_SOURCE=1 or 2, or grant Camera permission.")

    last_t = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame grab failed; retrying...")
            continue

        # Run YOLO on the frame
        results = model(frame, imgsz=IMG_SIZE, classes=PERSON_CLASS, conf=CONF_THRESH, verbose=False)
        r = results[0]
        annotated = r.plot()

        # FPS overlay
        if SHOW_FPS:
            now = time.time()
            fps = 1.0 / max(1e-6, (now - last_t))
            last_t = now
            cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (50, 255, 50), 2, cv2.LINE_AA)

        # Show frame and handle ESC
        cv2.imshow("Webcam - People only (ESC to quit)", annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()