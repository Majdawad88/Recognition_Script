#git clone https://github.com/Majdawad88/Recognition_Script.git
import cv2
import numpy as np
from picamera2 import Picamera2
import time

# 1. Prepare the Recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# 2. "Learn" Majd's face from the folder
def learn_majd():
    img = cv2.imread("majd.jpg", cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Error: Could not find majd.jpg in folder!")
        return None
    # Find face in the static image to get the training data
    faces = face_cascade.detectMultiScale(img, 1.3, 5)
    for (x, y, w, h) in faces:
        face_roi = img[y:y+h, x:x+w]
        recognizer.train([face_roi], np.array([1])) # '1' is the ID for Majd
        return True
    return False

if not learn_majd():
    print("Could not detect a face in majd.jpg to learn from.")
    exit()

# 3. Start Streaming
picam2 = Picamera2()
picam2.preview_configuration.main.size = (640, 480)
picam2.preview_configuration.main.format = "RGB888"
picam2.configure("preview")
picam2.start()

try:
    while True:
        frame = picam2.capture_array()
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            # Predict who it is
            id_label, confidence = recognizer.predict(roi_gray)

            # Confidence: Lower is better for LBPH (usually < 50 is a good match)
            if confidence < 70:
                name = "Majd"
                color = (0, 255, 0) # Green
            else:
                name = "Unknown"
                color = (0, 0, 255) # Red

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, f"{name} ({int(confidence)})", (x, y-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Convert back to BGR for display
        display_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.imshow("Fast Detection", display_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    picam2.stop()
    cv2.destroyAllWindows()
