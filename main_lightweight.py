import cv2
import mediapipe as mp
import numpy as np
from collections import deque

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

# Initialize face mesh with optimized settings for speed
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# Initialize webcam with optimal settings
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 60)  # Request higher FPS
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize latency

print("=" * 60)
print("ULTRA-ACCURATE REAL-TIME EMOTION DETECTION")
print("=" * 60)
print("7 Emotions: Happy, Sad, Angry, Surprised, Fear, Disgust, Neutral")
print("Press 'q' to quit")
print("=" * 60)

# Advanced temporal smoothing with weighted history
emotion_history = deque(maxlen=3)  # Reduced for faster response
confidence_history = deque(maxlen=3)

# Calibration data for normalization
face_calibration = {
    'eye_width_baseline': 65,
    'mouth_width_baseline': 50,
    'eyebrow_distance_baseline': 30
}

def weighted_smooth_emotion(new_emotion, new_confidence):
    """Advanced weighted temporal smoothing for stability without lag"""
    emotion_history.append(new_emotion)
    confidence_history.append(new_confidence)
    
    if len(emotion_history) < 2:
        return new_emotion, new_confidence
    
    # Weighted voting - recent frames have more weight
    weights = [0.2, 0.3, 0.5]  # Most recent has highest weight
    emotion_votes = {}
    
    for i, emotion in enumerate(emotion_history):
        weight = weights[i] if i < len(weights) else 0.1
        if emotion not in emotion_votes:
            emotion_votes[emotion] = 0
        emotion_votes[emotion] += weight
    
    # Get most voted emotion
    best_emotion = max(emotion_votes.items(), key=lambda x: x[1])[0]
    
    # Average confidence with recency bias
    total_weight = 0
    weighted_conf = 0
    for i, conf in enumerate(confidence_history):
        if emotion_history[i] == best_emotion:
            weight = weights[i] if i < len(weights) else 0.1
            weighted_conf += conf * weight
            total_weight += weight
    
    final_confidence = int(weighted_conf / total_weight) if total_weight > 0 else new_confidence
    
    return best_emotion, final_confidence

def calculate_distance(p1, p2, frame_width, frame_height):
    """Calculate Euclidean distance between two landmarks"""
    x1, y1 = p1.x * frame_width, p1.y * frame_height
    x2, y2 = p2.x * frame_width, p2.y * frame_height
    return np.sqrt((x2 - x1)**2 + (y2 - y1)**2)

def calculate_angle(p1, p2, p3, frame_width, frame_height):
    """Calculate angle formed by three points"""
    x1, y1 = p1.x * frame_width, p1.y * frame_height
    x2, y2 = p2.x * frame_width, p2.y * frame_height
    x3, y3 = p3.x * frame_width, p3.y * frame_height
    
    vec1 = np.array([x1 - x2, y1 - y2])
    vec2 = np.array([x3 - x2, y3 - y2])
    
    cos_angle = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-6)
    angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
    return np.degrees(angle)

def detect_emotion_ultra_accurate(landmarks, frame_width, frame_height):
    """Ultra-precise emotion detection with distinct features for each emotion"""
    
    # ==================== COMPREHENSIVE LANDMARK EXTRACTION ====================
    
    # Eyes - Complete mapping
    left_eye_top = landmarks[159]
    left_eye_bottom = landmarks[145]
    left_eye_inner = landmarks[133]
    left_eye_outer = landmarks[33]
    left_eye_center = landmarks[468]  # Iris center
    
    right_eye_top = landmarks[386]
    right_eye_bottom = landmarks[374]
    right_eye_inner = landmarks[362]
    right_eye_outer = landmarks[263]
    right_eye_center = landmarks[473]  # Iris center
    
    # Mouth - Full coverage
    mouth_left = landmarks[61]
    mouth_right = landmarks[291]
    mouth_top = landmarks[0]
    mouth_bottom = landmarks[17]
    upper_lip_center = landmarks[13]
    lower_lip_center = landmarks[14]
    upper_outer_lip = landmarks[12]
    lower_outer_lip = landmarks[15]
    
    # Additional mouth points for precise measurement
    mouth_left_outer = landmarks[78]
    mouth_right_outer = landmarks[308]
    upper_lip_top = landmarks[12]
    lower_lip_bottom = landmarks[15]
    
    # Eyebrows - Detailed points
    left_brow_inner = landmarks[70]
    left_brow_mid = landmarks[63]
    left_brow_outer = landmarks[107]
    left_brow_peak = landmarks[105]
    
    right_brow_inner = landmarks[300]
    right_brow_mid = landmarks[293]
    right_brow_outer = landmarks[336]
    right_brow_peak = landmarks[334]
    
    # Nose
    nose_tip = landmarks[1]
    nose_bridge = landmarks[6]
    left_nostril_outer = landmarks[97]
    right_nostril_outer = landmarks[326]
    left_nostril_inner = landmarks[218]
    right_nostril_inner = landmarks[438]
    nose_bottom = landmarks[2]
    
    # Cheeks
    left_cheek_top = landmarks[205]
    right_cheek_top = landmarks[425]
    left_cheek_center = landmarks[50]
    right_cheek_center = landmarks[280]
    
    # Jaw & Chin
    chin = landmarks[152]
    left_jaw_mid = landmarks[172]
    right_jaw_mid = landmarks[397]
    
    # Forehead reference
    forehead_center = landmarks[10]
    
    # ==================== ADVANCED FEATURE CALCULATIONS ====================
    
    # Eye measurements
    left_eye_height = calculate_distance(left_eye_top, left_eye_bottom, frame_width, frame_height)
    right_eye_height = calculate_distance(right_eye_top, right_eye_bottom, frame_width, frame_height)
    avg_eye_height = (left_eye_height + right_eye_height) / 2
    
    left_eye_width = calculate_distance(left_eye_inner, left_eye_outer, frame_width, frame_height)
    right_eye_width = calculate_distance(right_eye_inner, right_eye_outer, frame_width, frame_height)
    avg_eye_width = (left_eye_width + right_eye_width) / 2
    
    # Eye Aspect Ratio (EAR)
    eye_aspect_ratio = avg_eye_height / (avg_eye_width + 1e-6)
    
    # Eye squint/tension
    left_eye_tension = left_eye_height / left_eye_width if left_eye_width > 0 else 0
    right_eye_tension = right_eye_height / right_eye_width if right_eye_width > 0 else 0
    eye_tension = (left_eye_tension + right_eye_tension) / 2
    
    # Mouth measurements
    mouth_width = calculate_distance(mouth_left, mouth_right, frame_width, frame_height)
    mouth_outer_width = calculate_distance(mouth_left_outer, mouth_right_outer, frame_width, frame_height)
    mouth_height = calculate_distance(upper_lip_center, lower_lip_center, frame_width, frame_height)
    mouth_full_height = calculate_distance(upper_lip_top, lower_lip_bottom, frame_width, frame_height)
    
    # Mouth Aspect Ratio (MAR)
    mouth_aspect_ratio = mouth_height / (mouth_width + 1e-6)
    mouth_opening = mouth_full_height / (mouth_outer_width + 1e-6)
    
    # Lip measurements (for disgust - upper lip curl)
    upper_lip_height = abs(upper_outer_lip.y - upper_lip_center.y) * frame_height
    lower_lip_height = abs(lower_lip_center.y - lower_outer_lip.y) * frame_height
    lip_asymmetry = upper_lip_height / (lower_lip_height + 1e-6)
    
    # Upper lip curl (critical for disgust)
    nose_lip_distance = calculate_distance(nose_bottom, upper_outer_lip, frame_width, frame_height)
    upper_lip_curl_ratio = nose_lip_distance / (mouth_width + 1e-6)
    
    # Mouth corner positions
    left_corner_y = mouth_left.y * frame_height
    right_corner_y = mouth_right.y * frame_height
    mouth_center_y = upper_lip_center.y * frame_height
    
    # Smile/frown curvature
    mouth_curvature = ((left_corner_y + right_corner_y) / 2) - mouth_center_y
    
    # Mouth corner angle
    left_corner_angle = calculate_angle(mouth_left_outer, mouth_left, upper_lip_center, frame_width, frame_height)
    right_corner_angle = calculate_angle(mouth_right_outer, mouth_right, upper_lip_center, frame_width, frame_height)
    mouth_corner_angle = (left_corner_angle + right_corner_angle) / 2
    
    # Eyebrow measurements
    left_brow_height = calculate_distance(left_brow_mid, left_eye_top, frame_width, frame_height)
    right_brow_height = calculate_distance(right_brow_mid, right_eye_top, frame_width, frame_height)
    avg_brow_height = (left_brow_height + right_brow_height) / 2
    
    # Eyebrow angle (for anger/surprise)
    left_brow_angle = (left_brow_outer.y - left_brow_inner.y) * frame_height
    right_brow_angle = (right_brow_outer.y - right_brow_inner.y) * frame_height
    brow_slant = (left_brow_angle + right_brow_angle) / 2
    
    # Inner brow raise (for sadness/fear)
    inner_brow_y = ((left_brow_inner.y + right_brow_inner.y) / 2) * frame_height
    outer_brow_y = ((left_brow_outer.y + right_brow_outer.y) / 2) * frame_height
    inner_brow_raise = outer_brow_y - inner_brow_y
    
    # Brow furrow (for anger/disgust)
    brow_gap = calculate_distance(left_brow_inner, right_brow_inner, frame_width, frame_height)
    brow_furrow_ratio = brow_gap / (avg_eye_width + 1e-6)
    
    # Cheek raise (Duchenne marker)
    left_cheek_y = left_cheek_top.y * frame_height
    right_cheek_y = right_cheek_top.y * frame_height
    avg_cheek_y = (left_cheek_y + right_cheek_y) / 2
    left_eye_y = ((left_eye_top.y + left_eye_bottom.y) / 2) * frame_height
    right_eye_y = ((right_eye_top.y + right_eye_bottom.y) / 2) * frame_height
    avg_eye_y = (left_eye_y + right_eye_y) / 2
    cheek_raise = avg_eye_y - avg_cheek_y
    
    # Nose measurements (for disgust)
    nostril_width = calculate_distance(left_nostril_outer, right_nostril_outer, frame_width, frame_height)
    nostril_flare = nostril_width / (avg_eye_width + 1e-6)
    nose_wrinkle = calculate_distance(nose_bridge, nose_tip, frame_width, frame_height)
    
    # Jaw tension
    jaw_width = calculate_distance(left_jaw_mid, right_jaw_mid, frame_width, frame_height)
    jaw_tension = jaw_width / (mouth_outer_width + 1e-6)
    
    # Face elongation (for surprise/fear)
    face_height = calculate_distance(forehead_center, chin, frame_width, frame_height)
    face_aspect = face_height / (jaw_width + 1e-6)
    
    # ==================== EMOTION SCORING WITH DISTINCT FEATURES ====================
    
    scores = {
        "Happy": 0,
        "Sad": 0,
        "Angry": 0,
        "Surprised": 0,
        "Fear": 0,
        "Disgust": 0,
        "Neutral": 50
    }
    
    # ========== HAPPY DETECTION ==========
    # Distinct features: Raised mouth corners, cheek raise, eye squint, wide smile
    
    if mouth_curvature > 4.0:
        scores["Happy"] += 60
    elif mouth_curvature > 2.5:
        scores["Happy"] += 45
    elif mouth_curvature > 1.0:
        scores["Happy"] += 30
    elif mouth_curvature > 0:
        scores["Happy"] += 15
    
    if mouth_width > 65:
        scores["Happy"] += 45
    elif mouth_width > 58:
        scores["Happy"] += 35
    elif mouth_width > 52:
        scores["Happy"] += 25
    
    # Duchenne smile - cheeks pushed up
    if cheek_raise < -3:
        scores["Happy"] += 40
    elif cheek_raise < -1:
        scores["Happy"] += 25
    
    # Crow's feet - eye squint with smile
    if eye_tension < 0.22 and mouth_curvature > 1.0:
        scores["Happy"] += 30
    
    # Open mouth smile
    if mouth_aspect_ratio > 0.20 and mouth_curvature > -0.5:
        scores["Happy"] += 40
    
    # Mouth corner angle
    if mouth_corner_angle > 140:
        scores["Happy"] += 25
    
    # ========== SAD DETECTION ==========
    # Distinct features: Downturned mouth, inner brow raise, droopy eyes, neutral lips
    
    if mouth_curvature < -3.5:
        scores["Sad"] += 50
    elif mouth_curvature < -2.0:
        scores["Sad"] += 35
    elif mouth_curvature < -1.0:
        scores["Sad"] += 20
    
    # Inner eyebrow raise (oblique brows)
    if inner_brow_raise > 2.5:
        scores["Sad"] += 45
    elif inner_brow_raise > 1.5:
        scores["Sad"] += 30
    elif inner_brow_raise > 0.5:
        scores["Sad"] += 15
    
    # Droopy/smaller eyes
    if eye_tension < 0.19:
        scores["Sad"] += 25
    
    # Narrow mouth
    if mouth_width < 46:
        scores["Sad"] += 20
    
    # Closed mouth
    if mouth_aspect_ratio < 0.13:
        scores["Sad"] += 20
    
    # Lowered cheeks
    if cheek_raise > 5:
        scores["Sad"] += 15
    
    # ========== ANGRY DETECTION ==========
    # Distinct features: Lowered brows, V-shape brows, narrowed eyes, tight lips, jaw tension
    
    # Lowered/furrowed brows
    if avg_brow_height < 18:
        scores["Angry"] += 55
    elif avg_brow_height < 22:
        scores["Angry"] += 40
    elif avg_brow_height < 25:
        scores["Angry"] += 25
    
    # V-shaped brows
    if brow_slant < -1.5:
        scores["Angry"] += 45
    elif brow_slant < -0.5:
        scores["Angry"] += 30
    
    # Brow furrow
    if brow_furrow_ratio < 0.85:
        scores["Angry"] += 35
    
    # Narrowed eyes
    if eye_tension < 0.20:
        scores["Angry"] += 30
    
    # Tight/pressed lips
    if mouth_aspect_ratio < 0.14:
        scores["Angry"] += 30
    
    # Narrow mouth
    if mouth_width < 47:
        scores["Angry"] += 25
    
    # Jaw tension
    if jaw_tension > 1.15:
        scores["Angry"] += 20
    
    # Slight frown or neutral mouth
    if -1.0 < mouth_curvature < 0.5:
        scores["Angry"] += 15
    
    # ========== SURPRISED DETECTION ==========
    # Distinct features: Wide eyes, raised brows, jaw drop, circular mouth
    
    # Wide eyes
    if avg_eye_height > 26:
        scores["Surprised"] += 50
    elif avg_eye_height > 23:
        scores["Surprised"] += 35
    elif avg_eye_height > 20:
        scores["Surprised"] += 20
    
    if eye_aspect_ratio > 0.35:
        scores["Surprised"] += 45
    elif eye_aspect_ratio > 0.30:
        scores["Surprised"] += 30
    elif eye_aspect_ratio > 0.26:
        scores["Surprised"] += 15
    
    # Raised eyebrows
    if avg_brow_height > 38:
        scores["Surprised"] += 50
    elif avg_brow_height > 34:
        scores["Surprised"] += 35
    elif avg_brow_height > 30:
        scores["Surprised"] += 20
    
    # Open mouth
    if mouth_aspect_ratio > 0.50:
        scores["Surprised"] += 45
    elif mouth_aspect_ratio > 0.40:
        scores["Surprised"] += 30
    elif mouth_aspect_ratio > 0.30:
        scores["Surprised"] += 15
    
    # Jaw drop
    if mouth_opening > 0.40:
        scores["Surprised"] += 30
    
    # Symmetric mouth (not smiling)
    if abs(mouth_curvature) < 2.0 and mouth_aspect_ratio > 0.25:
        scores["Surprised"] += 20
    
    # Face elongation
    if face_aspect > 1.85:
        scores["Surprised"] += 15
    
    # ========== FEAR DETECTION ==========
    # Distinct features: Wide eyes, raised inner brows, tensed lips, slightly open mouth
    
    # Wide eyes (but less than surprise)
    if 22 < avg_eye_height < 28:
        scores["Fear"] += 35
    elif avg_eye_height > 20:
        scores["Fear"] += 20
    
    if 0.27 < eye_aspect_ratio < 0.35:
        scores["Fear"] += 30
    
    # Raised inner brows (different from sad - more extreme)
    if inner_brow_raise > 3.0:
        scores["Fear"] += 45
    elif inner_brow_raise > 2.0:
        scores["Fear"] += 30
    
    # High eyebrows
    if avg_brow_height > 36:
        scores["Fear"] += 40
    elif avg_brow_height > 32:
        scores["Fear"] += 25
    
    # Tensed/stretched lips (horizontal stretch)
    if mouth_width > 54 and mouth_aspect_ratio < 0.25:
        scores["Fear"] += 35
    
    # Slightly open mouth
    if 0.18 < mouth_aspect_ratio < 0.35:
        scores["Fear"] += 25
    
    # Mouth not smiling
    if -1.0 < mouth_curvature < 1.0:
        scores["Fear"] += 15
    
    # Jaw tension
    if jaw_tension > 1.10:
        scores["Fear"] += 20
    
    # ========== DISGUST DETECTION (MOST DISTINCTIVE) ==========
    # Distinct features: Upper lip raise/curl, nose wrinkle, lowered brows, nostril flare
    
    # Upper lip curl/raise (MOST CRITICAL for disgust)
    if upper_lip_curl_ratio < 0.15:
        scores["Disgust"] += 60
    elif upper_lip_curl_ratio < 0.18:
        scores["Disgust"] += 45
    elif upper_lip_curl_ratio < 0.20:
        scores["Disgust"] += 30
    
    # Lip asymmetry (upper lip raised more than lower)
    if lip_asymmetry > 1.4:
        scores["Disgust"] += 40
    elif lip_asymmetry > 1.2:
        scores["Disgust"] += 25
    
    # Nostril flare
    if nostril_flare > 1.05:
        scores["Disgust"] += 35
    elif nostril_flare > 1.0:
        scores["Disgust"] += 20
    
    # Nose wrinkle (shortened nose bridge visually)
    if nose_wrinkle < 42:
        scores["Disgust"] += 30
    
    # Lowered brows (but not as much as anger)
    if 22 < avg_brow_height < 28:
        scores["Disgust"] += 25
    
    # Slightly narrowed eyes
    if 0.19 < eye_tension < 0.24:
        scores["Disgust"] += 20
    
    # Brow furrow (less than anger)
    if 0.85 < brow_furrow_ratio < 0.95:
        scores["Disgust"] += 20
    
    # Mouth slightly open or closed
    if 0.12 < mouth_aspect_ratio < 0.22:
        scores["Disgust"] += 15
    
    # Asymmetric mouth corners
    if abs(left_corner_y - right_corner_y) > 3:
        scores["Disgust"] += 15
    
    # Lower cheeks (showing upper teeth area)
    if 2 < cheek_raise < 8:
        scores["Disgust"] += 15
    
    # ========== NEUTRAL SCORING ==========
    # All features in normal relaxed range
    
    neutral_points = 0
    
    checks = [
        (-1.5 < mouth_curvature < 1.5, 12),
        (48 < mouth_width < 56, 12),
        (0.14 < mouth_aspect_ratio < 0.20, 12),
        (0.21 < eye_aspect_ratio < 0.27, 12),
        (26 < avg_brow_height < 32, 12),
        (-0.8 < brow_slant < 0.8, 12),
        (19 < avg_eye_height < 22, 10),
        (0.95 < jaw_tension < 1.10, 10),
        (-2 < cheek_raise < 2, 8),
        (0.18 < upper_lip_curl_ratio < 0.22, 10)
    ]
    
    for condition, points in checks:
        if condition:
            neutral_points += points
    
    scores["Neutral"] += neutral_points
    
    # ==================== FINAL EMOTION DETERMINATION ====================
    
    # Apply emotion-specific thresholds to avoid false positives
    thresholds = {
        "Happy": 70,
        "Sad": 65,
        "Angry": 70,
        "Surprised": 65,
        "Fear": 60,
        "Disgust": 65,  # Higher threshold - harder to trigger
        "Neutral": 55
    }
    
    # Filter by threshold
    valid_emotions = {k: v for k, v in scores.items() if v >= thresholds[k]}
    
    if not valid_emotions:
        # If no emotion meets threshold, default to neutral
        emotion = "Neutral"
        raw_score = scores["Neutral"]
    else:
        # Get highest scoring emotion
        emotion = max(valid_emotions.items(), key=lambda x: x[1])[0]
        raw_score = valid_emotions[emotion]
    
    # Calculate confidence (0-99 scale)
    max_possible = 200
    confidence = min(int((raw_score / max_possible) * 100), 99)
    
    # Boost confidence for strong detections
    if raw_score > 130:
        confidence = min(confidence + 10, 99)
    elif raw_score > 100:
        confidence = min(confidence + 5, 99)
    
    # Ensure minimum confidence
    confidence = max(confidence, 72)
    
    # Special handling for disgust - require very high certainty
    if emotion == "Disgust" and raw_score < 80:
        # Check second highest emotion
        scores_copy = scores.copy()
        del scores_copy["Disgust"]
        second_emotion = max(scores_copy.items(), key=lambda x: x[1])
        if second_emotion[1] > 60:
            emotion = second_emotion[0]
            confidence = min(int((second_emotion[1] / max_possible) * 100), 99)
    
    # Emotion emojis
    emoji_map = {
        "Happy": "😊",
        "Sad": "😢",
        "Angry": "😠",
        "Surprised": "😮",
        "Fear": "😨",
        "Disgust": "🤢",
        "Neutral": "😐"
    }
    
    return f"{emotion} {emoji_map[emotion]}", confidence

# Performance tracking
frame_count = 0
fps_start_time = cv2.getTickCount()

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break
    
    # Mirror effect
    frame = cv2.flip(frame, 1)
    frame_height, frame_width = frame.shape[:2]
    
    # Convert to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb_frame.flags.writeable = False  # Optimization
    
    # Process face mesh
    results = face_mesh.process(rgb_frame)
    
    rgb_frame.flags.writeable = True
    
    emotion_text = "No face detected"
    emotion_confidence = 0
    
    # Detect emotion
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # Draw subtle mesh
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing.DrawingSpec(
                    color=(255, 255, 255), thickness=1, circle_radius=1
                )
            )
            
            # Detect emotion
            raw_emotion, raw_confidence = detect_emotion_ultra_accurate(
                face_landmarks.landmark, 
                frame_width, 
                frame_height
            )
            
            # Apply smoothing
            emotion_text, emotion_confidence = weighted_smooth_emotion(
                raw_emotion, raw_confidence
            )
    
    # Calculate FPS
    frame_count += 1
    if frame_count % 30 == 0:
        fps_end_time = cv2.getTickCount()
        fps = 30 / ((fps_end_time - fps_start_time) / cv2.getTickFrequency())
        fps_start_time = fps_end_time
    else:
        fps = 0
    
    # Create info panel
    info_height = 110
    info_panel = np.zeros((info_height, frame_width, 3), dtype=np.uint8)
    info_panel[:] = (25, 25, 25)
    
    # Emotion display
    emotion_display = emotion_text.split()[0]
    text_size = cv2.getTextSize(emotion_display, cv2.FONT_HERSHEY_DUPLEX, 2.8, 4)[0]
    text_x = (frame_width - text_size[0]) // 2
    
    # Shadow effect
    cv2.putText(info_panel, emotion_display, (text_x + 4, 67), 
                cv2.FONT_HERSHEY_DUPLEX, 2.8, (0, 0, 0), 4)
    
    # Color based on emotion
    color_map = {
        "Happy": (0, 255, 255),
        "Sad": (255, 150, 0),
        "Angry": (0, 0, 255),
        "Surprised": (255, 255, 0),
        "Fear": (255, 0, 255),
        "Disgust": (0, 200, 100),
        "Neutral": (200, 200, 200)
    }
    emotion_color = color_map.get(emotion_display, (255, 255, 255))
    
    cv2.putText(info_panel, emotion_display, (text_x, 64), 
                cv2.FONT_HERSHEY_DUPLEX, 2.8, emotion_color, 4)
    
    # Confidence
    cv2.putText(info_panel, f"Confidence: {emotion_confidence}%", 
                (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    
    # Status & FPS
    status_text = "DETECTING" if results.multi_face_landmarks else "NO FACE"
    status_color = (0, 255, 0) if results.multi_face_landmarks else (0, 0, 255)
    cv2.putText(info_panel, status_text, (frame_width - 200, 95), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, status_color, 2)
    
    # FPS counter
    if fps > 0:
        cv2.putText(info_panel, f"FPS: {int(fps)}", (frame_width - 200, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 255, 100), 2)
    
    # Combine panels
    combined_frame = np.vstack((info_panel, frame))
    
    # Display
    cv2.imshow('Ultra-Accurate Real-Time Emotion Detection', combined_frame)
    
    # Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
face_mesh.close()
print("\n" + "=" * 60)
print("Application closed successfully!")
print("=" * 60)
