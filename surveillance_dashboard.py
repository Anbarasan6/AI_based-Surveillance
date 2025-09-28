import os
import time
import cv2
import numpy as np
import face_recognition
import mediapipe as mp
from ultralytics import YOLO
import streamlit as st
from datetime import datetime
import threading
import queue
from collections import deque
import tempfile

# Set page config
st.set_page_config(
    page_title="CCTV Surveillance Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

class VideoRecorder:
    def __init__(self, output_dir="alerts", fps=20, duration=10):
        self.output_dir = output_dir
        self.fps = fps
        self.duration = duration
        self.recording = False
        self.video_writer = None
        self.frame_buffer = deque(maxlen=fps * duration)  # Buffer for pre-recording
        self.recording_frames = 0
        self.max_recording_frames = fps * duration
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
    
    def add_frame(self, frame):
        """Add frame to buffer (always recording to buffer)"""
        self.frame_buffer.append(frame.copy())
    
    def start_recording(self, alert_type):
        """Start recording alert video"""
        if self.recording:
            return None
            
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.output_dir}/alert_{alert_type}_{timestamp}.mp4"
        
        height, width = self.frame_buffer[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.video_writer = cv2.VideoWriter(filename, fourcc, self.fps, (width, height))
        
        # Write buffered frames
        for frame in self.frame_buffer:
            self.video_writer.write(frame)
        
        self.recording = True
        self.recording_frames = len(self.frame_buffer)
        return filename
    
    def add_recording_frame(self, frame):
        """Add frame during active recording"""
        if self.recording and self.video_writer:
            self.video_writer.write(frame)
            self.recording_frames += 1
            
            if self.recording_frames >= self.max_recording_frames:
                self.stop_recording()
    
    def stop_recording(self):
        """Stop recording"""
        if self.recording and self.video_writer:
            self.video_writer.release()
            self.video_writer = None
            self.recording = False
            self.recording_frames = 0
            return True
        return False

class SurveillanceSystem:
    def __init__(self):
        self.initialize_models()
        self.video_recorder = VideoRecorder()
        self.alert_history = []
        self.current_alert = "Safe"
        self.fps = 0
        
    @st.cache_resource
    def initialize_models(_self):
        """Initialize YOLO, Face Recognition, and MediaPipe models"""
        # YOLO Setup
        try:
            model = YOLO("yolov8n.pt")
            class_names = model.names
            weapon_classes = ['knife', 'gun']
        except Exception as e:
            st.error(f"Error loading YOLO model: {e}")
            model, class_names, weapon_classes = None, {}, []
        
        # Face Recognition Setup
        known_face_encodings = []
        known_face_names = []
        
        # MediaPipe Pose Setup
        mp_pose = mp.solutions.pose
        pose = mp_pose.Pose(
            static_image_mode=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        return {
            'model': model,
            'class_names': class_names,
            'weapon_classes': weapon_classes,
            'known_face_encodings': known_face_encodings,
            'known_face_names': known_face_names,
            'mp_pose': mp_pose,
            'pose': pose
        }
    
    def load_known_faces(self, known_faces_dir):
        """Load known faces for recognition"""
        models = self.initialize_models()
        known_face_encodings = []
        known_face_names = []
        
        if os.path.exists(known_faces_dir):
            for filename in os.listdir(known_faces_dir):
                if filename.lower().endswith((".jpg", ".png", ".jpeg")):
                    try:
                        path = os.path.join(known_faces_dir, filename)
                        image = face_recognition.load_image_file(path)
                        encodings = face_recognition.face_encodings(image)
                        if encodings:
                            known_face_encodings.append(encodings[0])
                            known_face_names.append(os.path.splitext(filename)[0])
                    except Exception as e:
                        st.warning(f"Error loading {filename}: {e}")
        
        models['known_face_encodings'] = known_face_encodings
        models['known_face_names'] = known_face_names
        return len(known_face_encodings)
    
    def classify_action(self, frame, box, models):
        """Classify person's action using MediaPipe pose detection"""
        x1, y1, x2, y2 = box
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(frame.shape[1], int(x2)), min(frame.shape[0], int(y2))
        person_roi = frame[y1:y2, x1:x2]

        if person_roi.size == 0:
            return "normal"

        img_rgb = cv2.cvtColor(person_roi, cv2.COLOR_BGR2RGB)
        results = models['pose'].process(img_rgb)

        if not results.pose_landmarks:
            return "normal"

        landmarks = results.pose_landmarks.landmark
        mp_pose = models['mp_pose']
        nose = landmarks[mp_pose.PoseLandmark.NOSE]
        left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST]
        right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]

        # Check for raised hands (potential threat gesture)
        if ((left_wrist.visibility > 0.5 and left_wrist.y < nose.y) or
            (right_wrist.visibility > 0.5 and right_wrist.y < nose.y)):
            return "abnormal"
        return "normal"

    def check_threat(self, detected_classes, actions, criminal_detected, models):
        """Determine threat level based on detections"""
        if criminal_detected:
            return "Critical Alert"
        
        for cls_name in detected_classes:
            if cls_name.lower() in models['weapon_classes']:
                return "Critical Alert"
        
        for cls_name, action in zip(detected_classes, actions):
            if cls_name.lower() == 'person' and action == "abnormal":
                return "Warning"
        
        if 'person' in detected_classes:
            return "Normal"
        return "Safe"

    def process_frame(self, frame, models):
        """Process a single frame for detection and recognition"""
        detected_classes = []
        actions = []
        criminal_detected = False

        # YOLO Object Detection
        if models['model']:
            results = models['model'](frame, stream=True)
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    cls_id = int(box.cls[0])
                    cls_name = models['class_names'][cls_id]
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    
                    label = f"{cls_name} {conf:.2f}"
                    color = (0, 255, 0)

                    if cls_name.lower() in models['weapon_classes']:
                        color = (0, 0, 255)
                    elif cls_name.lower() == 'person':
                        action = self.classify_action(frame, (x1, y1, x2, y2), models)
                        label += f" {action}"
                        color = (0, 255, 255) if action == "abnormal" else (0, 255, 0)
                        actions.append(action)
                    else:
                        actions.append("")

                    detected_classes.append(cls_name)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    cv2.putText(frame, label, (int(x1), int(y1)-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Face Recognition
        if models['known_face_encodings']:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_frame)
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                matches = face_recognition.compare_faces(
                    models['known_face_encodings'], face_encoding, tolerance=0.5
                )
                name = "Unknown"
                color = (0, 255, 0)
                
                if True in matches:
                    face_distances = face_recognition.face_distance(
                        models['known_face_encodings'], face_encoding
                    )
                    best_match_index = np.argmin(face_distances)
                    name = models['known_face_names'][best_match_index]
                    criminal_detected = True
                    color = (0, 0, 255)
                
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                cv2.putText(frame, name, (left, top - 10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Determine alert level
        alert = self.check_threat(detected_classes, actions, criminal_detected, models)
        
        # Handle video recording based on alert level
        if alert in ["Warning", "Critical Alert"] and not self.video_recorder.recording:
            filename = self.video_recorder.start_recording(alert.replace(" ", "_"))
            if filename:
                self.alert_history.append({
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'alert_type': alert,
                    'filename': filename
                })
        
        # Add frame to recording if active
        if self.video_recorder.recording:
            self.video_recorder.add_recording_frame(frame)
        
        # Always add frame to buffer
        self.video_recorder.add_frame(frame)
        
        self.current_alert = alert
        
        # Add alert overlay
        alert_color = (0,255,0) if alert == "Safe" else (0,255,0) if alert == "Normal" else (0,255,255) if alert == "Warning" else (0,0,255)
        cv2.putText(frame, f"Alert: {alert}", (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, alert_color, 3)
        
        # Add recording indicator
        if self.video_recorder.recording:
            cv2.circle(frame, (frame.shape[1] - 50, 50), 20, (0, 0, 255), -1)
            cv2.putText(frame, "REC", (frame.shape[1] - 80, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame

def main():
    st.title("🛡️ CCTV Surveillance Dashboard")
    st.markdown("---")
    
    # Initialize surveillance system
    if 'surveillance' not in st.session_state:
        st.session_state.surveillance = SurveillanceSystem()
    
    surveillance = st.session_state.surveillance
    models = surveillance.initialize_models()
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Camera selection
    camera_source = st.sidebar.selectbox(
        "Camera Source",
        options=[0, 1, 2, "Upload Video"],
        format_func=lambda x: f"Camera {x}" if isinstance(x, int) else x
    )
    
    # Known faces directory
    known_faces_dir = st.sidebar.text_input(
        "Known Faces Directory", 
        value="criminals",
        help="Directory containing criminal face images"
    )
    
    # Load faces button
    if st.sidebar.button("Load Known Faces"):
        count = surveillance.load_known_faces(known_faces_dir)
        st.sidebar.success(f"Loaded {count} known faces")
    
    # Recording settings
    st.sidebar.subheader("📹 Recording Settings")
    record_duration = st.sidebar.slider("Alert Recording Duration (seconds)", 5, 30, 10)
    surveillance.video_recorder.duration = record_duration
    surveillance.video_recorder.max_recording_frames = 20 * record_duration  # Assuming 20 FPS
    
    # Main layout
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📺 Live Feed")
        video_placeholder = st.empty()
        
    with col2:
        st.subheader("🚨 Alert Status")
        alert_placeholder = st.empty()
        
        st.subheader("📊 Statistics")
        stats_placeholder = st.empty()
        
        st.subheader("🎥 Recent Alerts")
        alerts_placeholder = st.empty()
    
    # Start/Stop buttons
    col_start, col_stop = st.columns(2)
    
    with col_start:
        start_button = st.button("▶️ Start Surveillance", type="primary")
    
    with col_stop:
        stop_button = st.button("⏹️ Stop Surveillance")
    
    # Video upload option
    uploaded_file = None
    if camera_source == "Upload Video":
        uploaded_file = st.file_uploader("Choose a video file", type=['mp4', 'avi', 'mov'])
    
    # Main surveillance loop
    if start_button:
        st.session_state.running = True
    
    if stop_button:
        st.session_state.running = False
        if surveillance.video_recorder.recording:
            surveillance.video_recorder.stop_recording()
    
    if st.session_state.get('running', False):
        # Setup video capture
        cap = None
        temp_file_path = None
        
        try:
            if camera_source == "Upload Video" and uploaded_file:
                # Save uploaded file temporarily
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
                temp_file.write(uploaded_file.read())
                temp_file_path = temp_file.name
                temp_file.close()
                cap = cv2.VideoCapture(temp_file_path)
            elif isinstance(camera_source, int):
                cap = cv2.VideoCapture(camera_source)
            
            if cap and cap.isOpened():
                prev_time = time.time()
                
                while st.session_state.get('running', False):
                    ret, frame = cap.read()
                    if not ret:
                        if camera_source == "Upload Video":
                            # Loop video for uploaded files
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        else:
                            st.error("Failed to read from camera")
                            break
                    
                    # Process frame
                    processed_frame = surveillance.process_frame(frame, models)
                    
                    # Calculate FPS
                    current_time = time.time()
                    surveillance.fps = 1 / (current_time - prev_time)
                    prev_time = current_time
                    
                    # Add FPS to frame
                    cv2.putText(processed_frame, f"FPS: {surveillance.fps:.1f}", 
                              (10, processed_frame.shape[0] - 20), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 2)
                    
                    # Display frame
                    frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                    video_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)
                    
                    # Update alert status
                    alert_color = {
                        "Safe": "🟢",
                        "Normal": "🟡", 
                        "Warning": "🟠",
                        "Critical Alert": "🔴"
                    }.get(surveillance.current_alert, "⚪")
                    
                    alert_placeholder.markdown(f"""
                    ### {alert_color} {surveillance.current_alert}
                    **Recording**: {'🔴 Active' if surveillance.video_recorder.recording else '⚫ Standby'}
                    """)
                    
                    # Update statistics
                    stats_placeholder.markdown(f"""
                    **FPS**: {surveillance.fps:.1f}  
                    **Total Alerts**: {len(surveillance.alert_history)}  
                    **Known Faces**: {len(models['known_face_names'])}
                    """)
                    
                    # Update recent alerts
                    if surveillance.alert_history:
                        recent_alerts = surveillance.alert_history[-5:]  # Show last 5
                        alert_text = "**Recent Alert Videos:**\n\n"
                        for alert in reversed(recent_alerts):
                            alert_text += f"• {alert['timestamp']} - {alert['alert_type']}\n"
                        alerts_placeholder.markdown(alert_text)
                    
                    time.sleep(0.01)  # Small delay to prevent overwhelming
        
        except Exception as e:
            st.error(f"Error during surveillance: {e}")
        
        finally:
            if cap:
                cap.release()
            if temp_file_path and os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
            st.session_state.running = False
    
    # Alert history section
    if surveillance.alert_history:
        st.markdown("---")
        st.subheader("📁 Alert Video Archive")
        
        for i, alert in enumerate(reversed(surveillance.alert_history[-10:])):  # Show last 10
            with st.expander(f"{alert['timestamp']} - {alert['alert_type']}"):
                col1, col2 = st.columns([1, 1])
                with col1:
                    if os.path.exists(alert['filename']):
                        st.success(f"✅ Video saved: {os.path.basename(alert['filename'])}")
                        # You can add video download functionality here
                        with open(alert['filename'], 'rb') as f:
                            st.download_button(
                                label="📥 Download Video",
                                data=f.read(),
                                file_name=os.path.basename(alert['filename']),
                                mime='video/mp4'
                            )
                    else:
                        st.error("❌ Video file not found")
                with col2:
                    st.info(f"Alert Type: **{alert['alert_type']}**")

if __name__ == "__main__":
    main()