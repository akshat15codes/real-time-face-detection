import warnings
warnings.filterwarnings("ignore")  # Hide deprecation warnings
import os
import cv2
import face_recognition
import numpy as np

# Get current script folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load images of known people
image_paths = ["akshat.jpg", "rudra.jpg"]
known_face_names = ["Akshat", "Rudra"]

known_face_encodings = []
for path in image_paths:
    full_path = os.path.join(BASE_DIR, path)
    if os.path.exists(full_path):
        image = face_recognition.load_image_file(full_path)
        encodings = face_recognition.face_encodings(image)
        if len(encodings) > 0:
            known_face_encodings.append(encodings[0])
        else:
            print(f"⚠️ No face found in {path}, skipping...")
    else:
        print(f"⚠️ File {path} not found in {BASE_DIR}")

# Start webcam
video_capture = cv2.VideoCapture(0)

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    # Resize frame for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Detect faces and get encodings
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    for face_encoding, face_location in zip(face_encodings, face_locations):
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        name = "Unknown"

        if matches:
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_face_names[best_match_index]

        # Scale face locations back up
        top, right, bottom, left = [v * 4 for v in face_location]
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow('Real-Time Face Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()

