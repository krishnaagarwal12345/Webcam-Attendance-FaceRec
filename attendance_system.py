import cv2
import face_recognition
import numpy as np
import os
from datetime import datetime

# Initialize webcam stream (0 is the default built-in laptop camera)
video_capture = cv2.VideoCapture(0)

known_face_encodings = []
known_face_names = []

def load_known_faces(faces_dir="known_faces"):
    if not os.path.exists(faces_dir):
        os.makedirs(faces_dir)
        print(f"Created '{faces_dir}' directory. Add student images (e.g., 'john_doe.jpg') and re-run.")
        return
    
    for file_name in os.listdir(faces_dir):
        if file_name.endswith(('.png', '.jpg', '.jpeg')):
            image_path = os.path.join(faces_dir, file_name)
            image = face_recognition.load_image_file(image_path)
            encodings = face_recognition.face_encodings(image)
            if len(encodings) > 0:
                # Store the 128-dimensional facial embedding vector
                known_face_encodings.append(encodings[0])
                # Convert filename 'krishna_agarwal.jpg' to 'Krishna Agarwal'
                name = os.path.splitext(file_name)[0].replace('_', ' ').title()
                known_face_names.append(name)

def mark_attendance(name):
    filename = f"Attendance_{datetime.now().strftime('%Y-%m-%d')}.csv"
    if not os.path.exists(filename):
        with open(filename, 'w') as f:
            f.write("Name,Timestamp\n")
            
    with open(filename, 'r+') as f:
        data_lines = f.readlines()
        name_list = [line.split(',')[0] for line in data_lines]
        
        if name not in name_list:
            now = datetime.now()
            time_string = now.strftime('%H:%M:%S')
            f.write(f"{name},{time_string}\n")
            print(f"Logged attendance for: {name}")

# Ingest known faces database
load_known_faces()

print("Starting live webcam stream. Press 'q' to exit safely...")
while True:
    ret, frame = video_capture.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # Performance optimization: Scale down frame to 1/4 size for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Detect all face locations and extract embeddings for the current frame
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    for face_encoding, face_location in zip(face_encodings, face_locations):
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.6)
        name = "Unknown"

        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        if len(face_distances) > 0:
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_face_names[best_match_index]
                mark_attendance(name)

        # Scale face coordinates back up to original frame dimensions for UI box mapping
        top, right, bottom, left = [coord * 4 for coord in face_location]
        
        # Render bounding boxes and text overlays
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
        cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)

    cv2.imshow('Automated Attendance Camera Stream', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
