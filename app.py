import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import time
from collections import deque

# Page configuration
st.set_page_config(
    page_title="Emotion Detection Dashboard",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-size: 18px;
        padding: 10px;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize MediaPipe
@st.cache_resource
def load_face_mesh():
    return mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

face_mesh = load_face_mesh()
mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

# Initialize session state
if 'emotion_history' not in st.session_state:
    st.session_state.emotion_history = deque(maxlen=100)
if 'emotion_counts' not in st.session_state:
    st.session_state.emotion_counts = {
        'Happy': 0, 'Sad': 0, 'Angry': 0, 
        'Surprised': 0, 'Fear': 0, 'Disgust': 0, 'Neutral': 0
    }
if 'session_start' not in st.session_state:
    st.session_state.session_start = datetime.now()
if 'smoothing_buffer' not in st.session_state:
    st.session_state.smoothing_buffer = deque(maxlen=3)

def calculate_distance(p1, p2, frame_width, frame_height):
    """Calculate Euclidean distance between two landmarks"""
    x1, y1 = p1.x * frame_width, p1.y * frame_height
    x2, y2 = p2.x * frame_width, p2.y * frame_height
    return np.sqrt((x2 - x1)**2 + (y2 - y1)**2)

def detect_emotion_ultra_accurate(landmarks, frame_width, frame_height):
    """Ultra-accurate emotion detection with distinct features"""
    
    # ==================== LANDMARK EXTRACTION ====================
    
    # Eyes
    left_eye_top = landmarks[159]
    left_eye_bottom = landmarks[145]
    left_eye_inner = landmarks[133]
    left_eye_outer = landmarks[33]
    
    right_eye_top = landmarks[386]
    right_eye_bottom = landmarks[374]
    right_eye_inner = landmarks[362]
    right_eye_outer = landmarks[263]
    
    # Mouth
    mouth_left = landmarks[61]
    mouth_right = landmarks[291]
    upper_lip_center = landmarks[13]
    lower_lip_center = landmarks[14]
    upper_outer_lip = landmarks[12]
    lower_outer_lip = landmarks[15]
    mouth_left_outer = landmarks[78]
    mouth_right_outer = landmarks[308]
    
    # Eyebrows
    left_brow_inner = landmarks[70]
    left_brow_mid = landmarks[63]
    left_brow_outer = landmarks[107]
    
    right_brow_inner = landmarks[300]
    right_brow_mid = landmarks[293]
    right_brow_outer = landmarks[336]
    
    # Nose (for disgust)
    nose_tip = landmarks[1]
    nose_bridge = landmarks[6]
    nose_bottom = landmarks[2]
    left_nostril = landmarks[97]
    right_nostril = landmarks[326]
    
    # Cheeks
    left_cheek = landmarks[205]
    right_cheek = landmarks[425]
    
    # ==================== MEASUREMENTS ====================
    
    # Eye measurements
    left_eye_height = calculate_distance(left_eye_top, left_eye_bottom, frame_width, frame_height)
    right_eye_height = calculate_distance(right_eye_top, right_eye_bottom, frame_width, frame_height)
    avg_eye_height = (left_eye_height + right_eye_height) / 2
    
    left_eye_width = calculate_distance(left_eye_inner, left_eye_outer, frame_width, frame_height)
    right_eye_width = calculate_distance(right_eye_inner, right_eye_outer, frame_width, frame_height)
    avg_eye_width = (left_eye_width + right_eye_width) / 2
    
    eye_aspect_ratio = avg_eye_height / (avg_eye_width + 1e-6)
    eye_tension = (left_eye_height / left_eye_width + right_eye_height / right_eye_width) / 2
    
    # Mouth measurements
    mouth_width = calculate_distance(mouth_left, mouth_right, frame_width, frame_height)
    mouth_outer_width = calculate_distance(mouth_left_outer, mouth_right_outer, frame_width, frame_height)
    mouth_height = calculate_distance(upper_lip_center, lower_lip_center, frame_width, frame_height)
    mouth_full_height = calculate_distance(upper_outer_lip, lower_outer_lip, frame_width, frame_height)
    
    mouth_aspect_ratio = mouth_height / (mouth_width + 1e-6)
    mouth_opening = mouth_full_height / (mouth_outer_width + 1e-6)
    
    # Mouth curvature
    mouth_left_y = mouth_left.y * frame_height
    mouth_right_y = mouth_right.y * frame_height
    mouth_center_y = upper_lip_center.y * frame_height
    mouth_curvature = ((mouth_left_y + mouth_right_y) / 2) - mouth_center_y
    
    # Upper lip curl (for disgust)
    upper_lip_height = abs(upper_outer_lip.y - upper_lip_center.y) * frame_height
    lower_lip_height = abs(lower_lip_center.y - lower_outer_lip.y) * frame_height
    lip_asymmetry = upper_lip_height / (lower_lip_height + 1e-6)
    nose_lip_distance = calculate_distance(nose_bottom, upper_outer_lip, frame_width, frame_height)
    upper_lip_curl_ratio = nose_lip_distance / (mouth_width + 1e-6)
    
    # Eyebrow measurements
    left_brow_height = calculate_distance(left_brow_mid, left_eye_top, frame_width, frame_height)
    right_brow_height = calculate_distance(right_brow_mid, right_eye_top, frame_width, frame_height)
    avg_brow_height = (left_brow_height + right_brow_height) / 2
    
    # Eyebrow angle
    left_brow_angle = (left_brow_outer.y - left_brow_inner.y) * frame_height
    right_brow_angle = (right_brow_outer.y - right_brow_inner.y) * frame_height
    brow_slant = (left_brow_angle + right_brow_angle) / 2
    
    # Inner brow raise
    inner_brow_y = ((left_brow_inner.y + right_brow_inner.y) / 2) * frame_height
    outer_brow_y = ((left_brow_outer.y + right_brow_outer.y) / 2) * frame_height
    inner_brow_raise = outer_brow_y - inner_brow_y
    
    # Brow furrow
    brow_gap = calculate_distance(left_brow_inner, right_brow_inner, frame_width, frame_height)
    brow_furrow_ratio = brow_gap / (avg_eye_width + 1e-6)
    
    # Cheek raise
    left_cheek_y = left_cheek.y * frame_height
    right_cheek_y = right_cheek.y * frame_height
    avg_cheek_y = (left_cheek_y + right_cheek_y) / 2
    left_eye_y = ((left_eye_top.y + left_eye_bottom.y) / 2) * frame_height
    right_eye_y = ((right_eye_top.y + right_eye_bottom.y) / 2) * frame_height
    avg_eye_y = (left_eye_y + right_eye_y) / 2
    cheek_raise = avg_eye_y - avg_cheek_y
    
    # Nostril measurements (for disgust)
    nostril_width = calculate_distance(left_nostril, right_nostril, frame_width, frame_height)
    nostril_flare = nostril_width / (avg_eye_width + 1e-6)
    
    # ==================== EMOTION SCORING ====================
    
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
    
    if cheek_raise < -3:
        scores["Happy"] += 40
    elif cheek_raise < -1:
        scores["Happy"] += 25
    
    if eye_tension < 0.22 and mouth_curvature > 1.0:
        scores["Happy"] += 30
    
    if mouth_aspect_ratio > 0.20 and mouth_curvature > -0.5:
        scores["Happy"] += 40
    
    # ========== SAD DETECTION ==========
    if mouth_curvature < -3.5:
        scores["Sad"] += 50
    elif mouth_curvature < -2.0:
        scores["Sad"] += 35
    elif mouth_curvature < -1.0:
        scores["Sad"] += 20
    
    if inner_brow_raise > 2.5:
        scores["Sad"] += 45
    elif inner_brow_raise > 1.5:
        scores["Sad"] += 30
    elif inner_brow_raise > 0.5:
        scores["Sad"] += 15
    
    if eye_tension < 0.19:
        scores["Sad"] += 25
    
    if mouth_width < 46:
        scores["Sad"] += 20
    
    if mouth_aspect_ratio < 0.13:
        scores["Sad"] += 20
    
    # ========== ANGRY DETECTION ==========
    if avg_brow_height < 18:
        scores["Angry"] += 55
    elif avg_brow_height < 22:
        scores["Angry"] += 40
    elif avg_brow_height < 25:
        scores["Angry"] += 25
    
    if brow_slant < -1.5:
        scores["Angry"] += 45
    elif brow_slant < -0.5:
        scores["Angry"] += 30
    
    if brow_furrow_ratio < 0.85:
        scores["Angry"] += 35
    
    if eye_tension < 0.20:
        scores["Angry"] += 30
    
    if mouth_aspect_ratio < 0.14:
        scores["Angry"] += 30
    
    if mouth_width < 47:
        scores["Angry"] += 25
    
    # ========== SURPRISED DETECTION ==========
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
    
    if avg_brow_height > 38:
        scores["Surprised"] += 50
    elif avg_brow_height > 34:
        scores["Surprised"] += 35
    elif avg_brow_height > 30:
        scores["Surprised"] += 20
    
    if mouth_aspect_ratio > 0.50:
        scores["Surprised"] += 45
    elif mouth_aspect_ratio > 0.40:
        scores["Surprised"] += 30
    elif mouth_aspect_ratio > 0.30:
        scores["Surprised"] += 15
    
    # ========== FEAR DETECTION ==========
    if 22 < avg_eye_height < 28:
        scores["Fear"] += 35
    elif avg_eye_height > 20:
        scores["Fear"] += 20
    
    if 0.27 < eye_aspect_ratio < 0.35:
        scores["Fear"] += 30
    
    if inner_brow_raise > 3.0:
        scores["Fear"] += 45
    elif inner_brow_raise > 2.0:
        scores["Fear"] += 30
    
    if avg_brow_height > 36:
        scores["Fear"] += 40
    elif avg_brow_height > 32:
        scores["Fear"] += 25
    
    if mouth_width > 54 and mouth_aspect_ratio < 0.25:
        scores["Fear"] += 35
    
    if 0.18 < mouth_aspect_ratio < 0.35:
        scores["Fear"] += 25
    
    # ========== DISGUST DETECTION (VERY RESTRICTIVE) ==========
    if upper_lip_curl_ratio < 0.15:
        scores["Disgust"] += 60
    elif upper_lip_curl_ratio < 0.18:
        scores["Disgust"] += 45
    elif upper_lip_curl_ratio < 0.20:
        scores["Disgust"] += 30
    
    if lip_asymmetry > 1.4:
        scores["Disgust"] += 40
    elif lip_asymmetry > 1.2:
        scores["Disgust"] += 25
    
    if nostril_flare > 1.05:
        scores["Disgust"] += 35
    elif nostril_flare > 1.0:
        scores["Disgust"] += 20
    
    if 22 < avg_brow_height < 28:
        scores["Disgust"] += 25
    
    if 0.19 < eye_tension < 0.24:
        scores["Disgust"] += 20
    
    # ========== NEUTRAL SCORING ==========
    neutral_points = 0
    checks = [
        (-1.5 < mouth_curvature < 1.5, 12),
        (48 < mouth_width < 56, 12),
        (0.14 < mouth_aspect_ratio < 0.20, 12),
        (0.21 < eye_aspect_ratio < 0.27, 12),
        (26 < avg_brow_height < 32, 12),
        (-0.8 < brow_slant < 0.8, 12),
        (19 < avg_eye_height < 22, 10),
        (0.18 < upper_lip_curl_ratio < 0.22, 10)
    ]
    
    for condition, points in checks:
        if condition:
            neutral_points += points
    
    scores["Neutral"] += neutral_points
    
    # ==================== FINAL DETERMINATION ====================
    
    # Apply thresholds
    thresholds = {
        "Happy": 70,
        "Sad": 65,
        "Angry": 70,
        "Surprised": 65,
        "Fear": 60,
        "Disgust": 80,  # VERY HIGH threshold for disgust
        "Neutral": 55
    }
    
    valid_emotions = {k: v for k, v in scores.items() if v >= thresholds[k]}
    
    if not valid_emotions:
        emotion = "Neutral"
        raw_score = scores["Neutral"]
    else:
        emotion = max(valid_emotions.items(), key=lambda x: x[1])[0]
        raw_score = valid_emotions[emotion]
    
    # Special disgust verification
    if emotion == "Disgust":
        scores_copy = scores.copy()
        del scores_copy["Disgust"]
        second_emotion = max(scores_copy.items(), key=lambda x: x[1])
        
        # If second emotion is strong, choose it instead
        if second_emotion[1] > 65:
            emotion = second_emotion[0]
            raw_score = second_emotion[1]
    
    # Calculate confidence
    max_possible = 200
    confidence = min(int((raw_score / max_possible) * 100), 99)
    
    if raw_score > 130:
        confidence = min(confidence + 10, 99)
    elif raw_score > 100:
        confidence = min(confidence + 5, 99)
    
    confidence = max(confidence, 72)
    
    return emotion, confidence

def smooth_emotion(new_emotion, new_confidence):
    """Apply temporal smoothing"""
    st.session_state.smoothing_buffer.append((new_emotion, new_confidence))
    
    if len(st.session_state.smoothing_buffer) < 2:
        return new_emotion, new_confidence
    
    weights = [0.2, 0.3, 0.5]
    emotion_votes = {}
    
    for i, (emotion, conf) in enumerate(st.session_state.smoothing_buffer):
        weight = weights[i] if i < len(weights) else 0.1
        if emotion not in emotion_votes:
            emotion_votes[emotion] = 0
        emotion_votes[emotion] += weight
    
    best_emotion = max(emotion_votes.items(), key=lambda x: x[1])[0]
    
    total_weight = 0
    weighted_conf = 0
    for i, (emotion, conf) in enumerate(st.session_state.smoothing_buffer):
        if emotion == best_emotion:
            weight = weights[i] if i < len(weights) else 0.1
            weighted_conf += conf * weight
            total_weight += weight
    
    final_confidence = int(weighted_conf / total_weight) if total_weight > 0 else new_confidence
    
    return best_emotion, final_confidence

# Title
st.markdown('<div class="main-header">😊 Real-Time Emotion Detection Dashboard</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    show_landmarks = st.checkbox("Show Facial Landmarks", value=True)
    show_stats = st.checkbox("Show Live Statistics", value=True)
    
    st.markdown("---")
    st.header("📊 Session Info")
    duration = datetime.now() - st.session_state.session_start
    st.info(f"⏱️ Duration: {str(duration).split('.')[0]}")
    st.info(f"📈 Frames Analyzed: {len(st.session_state.emotion_history)}")
    
    st.markdown("---")
    if st.button("🔄 Reset Statistics"):
        st.session_state.emotion_history.clear()
        st.session_state.emotion_counts = {k: 0 for k in st.session_state.emotion_counts}
        st.session_state.session_start = datetime.now()
        st.session_state.smoothing_buffer.clear()
        st.success("Statistics reset!")
    
    if st.button("📥 Download Report"):
        if st.session_state.emotion_history:
            df = pd.DataFrame(list(st.session_state.emotion_history))
            csv = df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=f"emotion_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )

# Main layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📹 Live Camera Feed")
    video_placeholder = st.empty()

with col2:
    st.subheader("📊 Current Emotion")
    current_emotion_placeholder = st.empty()
    confidence_placeholder = st.empty()
    
    if show_stats:
        st.subheader("📈 Emotion Distribution")
        chart_placeholder = st.empty()

# Bottom charts
st.markdown("---")
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("📉 Emotion Timeline")
    timeline_placeholder = st.empty()

with chart_col2:
    st.subheader("🎯 Emotion Percentages")
    pie_placeholder = st.empty()

# Start/Stop button
start_button = st.button("🎥 Start Detection" if 'running' not in st.session_state or not st.session_state.running else "⏹️ Stop Detection")

if start_button:
    st.session_state.running = not st.session_state.get('running', False)

# Camera loop
if st.session_state.get('running', False):
    cap = cv2.VideoCapture(0)
    
    while st.session_state.running:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to access camera!")
            break
        
        frame = cv2.flip(frame, 1)
        frame_height, frame_width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        
        results = face_mesh.process(rgb_frame)
        
        rgb_frame.flags.writeable = True
        
        emotion_text = "No Face"
        confidence = 0
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                if show_landmarks:
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=mp_face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=1)
                    )
                
                # Use ultra-accurate detection
                raw_emotion, raw_confidence = detect_emotion_ultra_accurate(
                    face_landmarks.landmark, frame_width, frame_height
                )
                
                # Apply smoothing
                emotion_text, confidence = smooth_emotion(raw_emotion, raw_confidence)
                
                # Log emotion
                st.session_state.emotion_history.append({
                    'timestamp': datetime.now(),
                    'emotion': emotion_text,
                    'confidence': confidence
                })
                st.session_state.emotion_counts[emotion_text] += 1
        
        # Display video
        video_placeholder.image(frame, channels="BGR", use_container_width=True)
        
        # Display current emotion
        emoji_map = {
            'Happy': '😊', 'Sad': '😢', 'Angry': '😠',
            'Surprised': '😮', 'Fear': '😨', 'Disgust': '🤢', 'Neutral': '😐'
        }
        
        with current_emotion_placeholder.container():
            st.markdown(f"<h1 style='text-align: center; font-size: 4rem;'>{emoji_map.get(emotion_text, '😐')}</h1>", unsafe_allow_html=True)
            st.markdown(f"<h2 style='text-align: center;'>{emotion_text}</h2>", unsafe_allow_html=True)
        
        confidence_placeholder.progress(confidence / 100)
        
        # Update charts
        if show_stats and len(st.session_state.emotion_history) > 0:
            # Bar chart
            counts_df = pd.DataFrame(list(st.session_state.emotion_counts.items()), columns=['Emotion', 'Count'])
            counts_df = counts_df[counts_df['Count'] > 0]  # Only show emotions that have been detected
            if not counts_df.empty:
                fig = px.bar(counts_df, x='Emotion', y='Count', color='Emotion',
                           color_discrete_map={
                               'Happy': '#FFD700', 'Sad': '#4169E1', 'Angry': '#DC143C',
                               'Surprised': '#FF69B4', 'Fear': '#9370DB', 'Disgust': '#32CD32', 'Neutral': '#A9A9A9'
                           })
                chart_placeholder.plotly_chart(fig, use_container_width=True)
            
            # Timeline
            if len(st.session_state.emotion_history) > 10:
                timeline_df = pd.DataFrame(list(st.session_state.emotion_history)[-50:])
                fig_timeline = px.line(timeline_df, y='confidence', title='Confidence Over Time')
                timeline_placeholder.plotly_chart(fig_timeline, use_container_width=True)
            
            # Pie chart
            if not counts_df.empty:
                fig_pie = px.pie(counts_df, values='Count', names='Emotion', title='Emotion Distribution',
                               color='Emotion',
                               color_discrete_map={
                                   'Happy': '#FFD700', 'Sad': '#4169E1', 'Angry': '#DC143C',
                                   'Surprised': '#FF69B4', 'Fear': '#9370DB', 'Disgust': '#32CD32', 'Neutral': '#A9A9A9'
                               })
                pie_placeholder.plotly_chart(fig_pie, use_container_width=True)
        
        time.sleep(0.03)
    
    cap.release()
else:
    st.info("👆 Click 'Start Detection' to begin analyzing emotions!")