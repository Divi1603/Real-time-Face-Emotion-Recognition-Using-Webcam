import cv2
import mediapipe as mp
from deepface import DeepFace
import numpy as np

# Initialize MediaPipe Face Mesh for landmarks
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Initialize face mesh with 468 landmarks
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Initialize webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Emotion detection variables
emotion_text = "Detecting..."
emotion_confidence = 0
frame_count = 0
emotion_update_interval = 10  # Update emotion every 10 frames for performance

print("Starting Real-Time Emotion & Landmark Detection...")
print("Press 'q' to quit")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Failed to capture frame")
        break
    
    # Flip frame horizontally for mirror effect
    frame = cv2.flip(frame, 1)
    frame_height, frame_width = frame.shape[:2]
    
    # Convert BGR to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process face mesh
    results = face_mesh.process(rgb_frame)
    
    # Draw facial landmarks
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # Draw all 468 landmarks
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
            )
            
            # Draw contours
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style()
            )
            
            # Draw irises
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_IRISES,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_iris_connections_style()
            )
    
    # Emotion detection (every N frames for performance)
    frame_count += 1
    if frame_count % emotion_update_interval == 0:
        try:
            # Analyze emotion using DeepFace
            result = DeepFace.analyze(
                frame,
                actions=['emotion'],
                enforce_detection=False,
                detector_backend='opencv'
            )
            
            # Handle both single face and multiple faces
            if isinstance(result, list):
                result = result[0]
            
            emotion_text = result['dominant_emotion']
            emotion_confidence = result['emotion'][emotion_text]
            
        except Exception as e:
            emotion_text = "No face detected"
            emotion_confidence = 0
    
    # Create info panel
    info_height = 120
    info_panel = np.zeros((info_height, frame_width, 3), dtype=np.uint8)
    info_panel[:] = (40, 40, 40)
    
    # Display emotion
    cv2.putText(
        info_panel,
        f"Emotion: {emotion_text}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 255),
        2
    )
    
    # Display confidence
    cv2.putText(
        info_panel,
        f"Confidence: {emotion_confidence:.1f}%",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )
    
    # Display landmark count
    landmark_text = "468 Landmarks Detected" if results.multi_face_landmarks else "No Face Detected"
    cv2.putText(
        info_panel,
        landmark_text,
        (frame_width - 400, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0) if results.multi_face_landmarks else (0, 0, 255),
        2
    )
    
    # Instructions
    cv2.putText(
        info_panel,
        "Press 'q' to quit",
        (frame_width - 400, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        1
    )
    
    # Combine frame and info panel
    combined_frame = np.vstack((frame, info_panel))
    
    # Display the frame
    cv2.imshow('Real-Time Emotion & Landmark Detection', combined_frame)
    
    # Exit on 'q' key
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
face_mesh.close()
print("Application closed successfully")