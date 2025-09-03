from sqlalchemy.orm import sessionmaker
from sqlalchemy import create_engine
from main import Detection

# Connect to the database
engine = create_engine('sqlite:///face_recognition.db')
Session = sessionmaker(bind=engine)
session = Session()

# Query all detections
detections = session.query(Detection).all()
for detection in detections:
    print(f"ID: {detection.id}, Name: {detection.name}, Timestamp: {detection.timestamp}, Image Path: {detection.image_path}")