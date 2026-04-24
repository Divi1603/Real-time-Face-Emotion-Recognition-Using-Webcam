# Real-Time Face Emotion Recognition with Landmarks

A Python application that detects facial emotions and 468 facial landmarks in real-time using your webcam.

## Features

- ✅ **Real-time emotion detection** (7 emotions: angry, disgust, fear, happy, sad, surprise, neutral)
- ✅ **468 facial landmarks** detection using MediaPipe
- ✅ **High accuracy** using DeepFace with deep learning models
- ✅ **Live webcam feed** with visual overlays
- ✅ **Performance optimized** for smooth real-time processing

## Technologies Used

- **OpenCV**: Video capture and image processing
- **MediaPipe**: 468-point facial landmark detection
- **DeepFace**: Emotion recognition using deep learning
- **TensorFlow**: Backend for deep learning models

## Installation

1. **Clone or create the project folder**
   ```bash
   mkdir emotion-recognition
   cd emotion-recognition
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   python main.py
   ```

## Usage

1. Run `python main.py`
2. Allow camera access when prompted
3. Position your face in front of the webcam
4. The application will display:
   - 468 facial landmarks (mesh overlay)
   - Current emotion
   - Confidence percentage
5. Press **'q'** to quit

## Emotions Detected

- 😠 Angry
- 🤢 Disgust
- 😨 Fear
- 😊 Happy
- 😢 Sad
- 😮 Surprise
- 😐 Neutral

## Project Structure

```
emotion-recognition/
│
├── models/               # Auto-created for model cache
├── main.py              # Main application
├── requirements.txt     # Dependencies
└── README.md           # Documentation
```

## Troubleshooting

### Camera not working
- Check if another application is using the webcam
- Try changing `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`

### Slow performance
- Increase `emotion_update_interval` in main.py (line 23)
- Lower webcam resolution in main.py (lines 20-21)

### Import errors
- Ensure all packages are installed: `pip install -r requirements.txt`
- Try reinstalling packages: `pip uninstall opencv-python` then `pip install opencv-python`

## Requirements

- Python 3.8+
- Webcam
- Windows/Mac/Linux

## Notes

- First run will download emotion detection models (~100MB)
- Good lighting improves detection accuracy
- Face should be clearly visible and well-lit

## License

Free to use for educational and personal projects.