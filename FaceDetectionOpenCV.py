import cv2
import pandas as pd
from datetime import datetime
import os

print("Program started...")

# Load Haar Cascade
cascade_path = "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    print("Error loading cascade file")
    exit()

cap = cv2.VideoCapture(0)

attendance = []
marked = False

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not accessible")
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=6,
        minSize=(80, 80)
    )

    count = len(faces)

    for i, (x, y, w, h) in enumerate(faces, start=1):
        cv2.rectangle(frame, (x, y), (x+w, y+h),
                      (0, 255, 0), 2)
        cv2.putText(frame, f"Face {i}",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2)

    cv2.putText(frame, f"Total Faces: {count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 0, 0), 2)

    # Mark attendance once
    if count > 0 and not marked:
        now = datetime.now()
        attendance.append([
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M:%S"),
            count
        ])
        marked = True
        print("Attendance marked")

    cv2.imshow("Face Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("Saving attendance file...")

# ALWAYS create CSV (even if empty)
df = pd.DataFrame(
    attendance,
    columns=["Date", "Time", "Faces Detected"]
)

file_path = os.path.join(os.getcwd(), "attendance.csv")
df.to_csv(file_path, index=False)

print("Attendance saved at:", file_path)
