import cv2
import face_recognition
import numpy as np
import os
import logging
import threading
import time
from datetime import datetime, timedelta
from plyer import notification
from sqlalchemy import create_engine, Column, Integer, String, DateTime
from sqlalchemy.orm import sessionmaker, declarative_base

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database setup using SQLAlchemy
Base = declarative_base()

class Detection(Base):
    __tablename__ = 'detections'
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False)
    timestamp = Column(DateTime, nullable=False)
    image_path = Column(String, nullable=False)

# Initialize SQLite database
engine = create_engine('sqlite:///face_recognition.db', echo=False)
Base.metadata.create_all(engine)
Session = sessionmaker(bind=engine)
session = Session()

# Dictionary to track the last saved timestamp for each person
last_saved_time = {}

# Global lock for sound playing
sound_lock = threading.Lock()
last_sound_time = 0

# Load known faces
def load_known_faces(folder_path):
    known_face_encodings = []
    known_face_names = []

    if not os.path.exists(folder_path):
        logger.warning(f"Folder {folder_path} does not exist")
        return known_face_encodings, known_face_names

    for filename in os.listdir(folder_path):
        if filename.endswith(".jpg") or filename.endswith(".png"):
            image_path = os.path.join(folder_path, filename)
            try:
                image = face_recognition.load_image_file(image_path)
                face_encodings = face_recognition.face_encodings(image)

                if len(face_encodings) == 0:
                    logger.warning(f"No face detected in {filename}. Skipping...")
                    continue

                face_encoding = face_encodings[0]
                known_face_encodings.append(face_encoding)
                known_face_names.append(os.path.splitext(filename)[0])
                logger.info(f"Loaded face encoding for {filename}")
            except Exception as e:
                logger.error(f"Error processing {filename}: {e}")

    return known_face_encodings, known_face_names

# Improved sound alert function
def play_sound_alert():
    global last_sound_time
    try:
        # Check if enough time has passed since last sound (debounce)
        current_time = time.time()
        if current_time - last_sound_time < 2:  # Minimum 2 seconds between sounds
            return
            
        if not os.path.exists("alerts.wav"):
            logger.warning("alerts.wav file not found")
            return

        # Try different sound playing methods
        try:
            # Method 1: Simple playsound with error handling
            from playsound import playsound
            playsound("alerts.wav")
            last_sound_time = time.time()
            return
        except Exception as e1:
            logger.warning(f"Primary sound method failed: {e1}")
            
        # Method 2: Fallback using system commands
        try:
            import platform
            if platform.system() == "Windows":
                import winsound
                winsound.PlaySound("alerts.wav", winsound.SND_FILENAME | winsound.SND_ASYNC)
                last_sound_time = time.time()
                return
        except Exception as e2:
            logger.warning(f"Fallback sound method failed: {e2}")
            
    except Exception as e:
        logger.warning(f"All sound methods failed: {e}")

# Log detected faces into the database
def log_detection(name, image):
    global last_saved_time

    try:
        now = datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")

        if name in last_saved_time and (now - last_saved_time[name]) < timedelta(seconds=15):
            return

        detected_folder = "detected_faces"
        if not os.path.exists(detected_folder):
            os.makedirs(detected_folder)

        image_name = f"{name}_{timestamp.replace(':', '-')}.jpg"
        # Use forward slashes for consistent paths
        image_path = os.path.join(detected_folder, image_name).replace('\\', '/')
        cv2.imwrite(image_path, image)

        new_detection = Detection(name=name, timestamp=now, image_path=image_path)
        session.add(new_detection)
        session.commit()

        last_saved_time[name] = now

        # Show a desktop notification
        try:
            notification.notify(
                title="Face Detected",
                message=f"Match found for {name} at {timestamp}",
                timeout=5
            )
        except Exception as e:
            logger.warning(f"Notification failed: {e}")

        # Play sound alert in a separate thread to avoid blocking
        try:
            sound_thread = threading.Thread(target=play_sound_alert, daemon=True)
            sound_thread.start()
        except Exception as e:
            logger.warning(f"Sound thread creation failed: {e}")
            
    except Exception as e:
        logger.error(f"Error in log_detection: {e}")
        session.rollback()

# Create error frame for fallback
def create_error_frame(message):
    """Create a frame with error message"""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(frame, message, (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    ret, buffer = cv2.imencode('.jpg', frame)
    if ret:
        return buffer.tobytes()
    return None

# Generator for video frames with face recognition
def generate_frames():
    video_capture = None
    try:
        # Load known faces
        known_face_encodings, known_face_names = load_known_faces("people")
        logger.info(f"Loaded {len(known_face_encodings)} known faces")

        # Try to open camera (try multiple indices)
        camera_opened = False
        for camera_index in [0, 1, 2]:
            video_capture = cv2.VideoCapture(camera_index)
            if video_capture.isOpened():
                logger.info(f"Successfully opened camera {camera_index}")
                camera_opened = True
                break
        
        if not camera_opened:
            logger.error("Could not open any camera")
            # Send error frame
            error_frame = create_error_frame("No camera available")
            if error_frame:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + error_frame + b'\r\n')
            return

        # Set camera properties for better performance
        video_capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        video_capture.set(cv2.CAP_PROP_FPS, 30)
        
        # Add a small delay to let camera initialize
        time.sleep(1)

        logger.info("Starting video capture...")

        frame_count = 0
        while True:
            try:
                # Capture frame-by-frame with timeout
                ret, frame = video_capture.read()
                if not ret:
                    logger.warning("Failed to read frame from camera")
                    # Send error frame and continue
                    error_frame = create_error_frame("Camera read error")
                    if error_frame:
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n\r\n' + error_frame + b'\r\n')
                    time.sleep(0.1)  # Prevent tight loop
                    continue

                frame_count += 1
                
                # Process every 3rd frame to reduce CPU usage
                if frame_count % 3 == 0:
                    try:
                        # Resize frame for faster processing
                        small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
                        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

                        # Find all face locations and encodings in the current frame
                        face_locations = face_recognition.face_locations(rgb_small_frame)
                        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

                        # Process each detected face
                        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                            # Scale back up face locations
                            top *= 2
                            right *= 2
                            bottom *= 2
                            left *= 2

                            # Compare face with known faces
                            name = "Unknown"
                            try:
                                if known_face_encodings:  # Only compare if we have known faces
                                    matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.45)
                                    face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                                    
                                    if len(face_distances) > 0:
                                        best_match_index = np.argmin(face_distances)
                                        if matches[best_match_index]:
                                            name = known_face_names[best_match_index]
                                            # Log detection and save image
                                            log_detection(name, frame[top:bottom, left:right])
                            except Exception as e:
                                logger.error(f"Error in face comparison: {e}")

                            # Draw a rectangle around the face
                            cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
                            cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                    except Exception as e:
                        logger.error(f"Error processing frame: {e}")
                        # Continue with original frame if processing fails

                # Encode the frame with quality settings
                ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if not ret:
                    logger.warning("Failed to encode frame")
                    continue

                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                # Send error frame to keep connection alive
                error_frame = create_error_frame("Processing error")
                if error_frame:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + error_frame + b'\r\n')
                time.sleep(0.1)  # Prevent tight loop
                continue

    except Exception as e:
        logger.error(f"Critical error in generate_frames: {e}")
        # Send final error frame
        error_frame = create_error_frame("Critical error")
        if error_frame:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + error_frame + b'\r\n')
    finally:
        if video_capture:
            video_capture.release()
        logger.info("Video capture released")