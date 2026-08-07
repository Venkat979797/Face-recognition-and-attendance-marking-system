import cv2
import numpy as np
import face_recognition
import pickle
from datetime import datetime
import os
import csv

# Load encodings
with open('encodings.pkl', 'rb') as f:
    encodeListKnown, encodeNames = pickle.load(f)

encodeListKnown = [np.array(e) for e in encodeListKnown]
print(f"Known faces loaded: {len(encodeListKnown)} encodings.")

# ============================
# DAILY FILE HANDLING
# ============================

today_date = datetime.now().strftime('%Y-%m-%d')
attendance_filename = f"Attendance_{today_date}.csv"

attendance_today = set()

# If today's file exists → load who is already marked today
if os.path.exists(attendance_filename):
    with open(attendance_filename, 'r') as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) >= 2:
                name, timestamp = row
                attendance_today.add(name)

print(f"Already marked today: {attendance_today}")

# ============================
# MARK ATTENDANCE
# ============================
def markAttendance(name):
    global attendance_today

    if name in attendance_today:
        return  # Already marked today

    now = datetime.now()
    timestamp = now.strftime('%Y-%m-%d %H:%M:%S')

    header_needed = not os.path.exists(attendance_filename)

    with open(attendance_filename, 'a') as f:
        if header_needed:
            f.write("Name,DateTime\n")
        f.write(f"{name},{timestamp}\n")

    attendance_today.add(name)
    print(f"Attendance marked for {name} at {timestamp}")

# ============================
# UNKNOWN FACE FOLDER
# ============================
unknown_folder = 'Unknowns'
os.makedirs(unknown_folder, exist_ok=True)
unknown_count = 0

# Face recognition strictness
DISTANCE_THRESHOLD = 0.50

# ============================
# START CAMERA
# ============================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

while True:
    success, img = cap.read()
    if not success:
        print("Failed to grab frame.")
        break

    # Resize
    small = cv2.resize(img, (0, 0), fx=0.25, fy=0.25)
    rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    # Detect faces
    face_locations = face_recognition.face_locations(rgb_small, model='hog')
    encodings_cur = face_recognition.face_encodings(rgb_small, face_locations, model='small')

    for encodeFace, faceLoc in zip(encodings_cur, face_locations):

        if encodeListKnown:
            distances = face_recognition.face_distance(encodeListKnown, encodeFace)
            best_match = np.argmin(distances)
            min_distance = distances[best_match]

            if min_distance <= DISTANCE_THRESHOLD:
                name = encodeNames[best_match]
            else:
                name = "Unknown"
        else:
            name = "Unknown"

        # Scale coordinates back
        top, right, bottom, left = [v * 4 for v in faceLoc]

        if name != "Unknown":
            color = (0, 255, 0)
            markAttendance(name)

        else:
            color = (0, 0, 255)
            unknown_count += 1

            face_crop = img[top:bottom, left:right]
            if face_crop.size != 0:
                filepath = os.path.join(
                    unknown_folder,
                    f"unknown_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{unknown_count}.jpg"
                )
                cv2.imwrite(filepath, face_crop)

        # Draw box & label
        cv2.rectangle(img, (left, top), (right, bottom), color, 2)
        cv2.rectangle(img, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
        cv2.putText(img, name, (left + 6, bottom - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow('Face Recognition Attendance System', img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
