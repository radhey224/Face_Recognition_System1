from flask import Flask, render_template, Response, request, redirect, url_for, flash, send_file
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
import uuid
import os
import cv2
import pandas as pd
import logging
from main import Detection, generate_frames

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create Flask app
app = Flask(__name__)
app.secret_key = 'supersecretkey'

# Database setup
engine = create_engine('sqlite:///face_recognition.db')
Session = sessionmaker(bind=engine)
session = Session()

@app.route('/')
def index():
    try:
        page = request.args.get('page', 1, type=int)
        per_page = 10
        total_logs = session.query(Detection).count()
        detections = session.query(Detection).order_by(Detection.timestamp.desc()).offset((page - 1) * per_page).limit(per_page).all()
        return render_template('index.html', detections=detections, page=page, per_page=per_page, total_logs=total_logs)
    except Exception as e:
        logger.error(f"Error in index route: {e}")
        flash('Error loading detections', 'danger')
        return render_template('index.html', detections=[], page=1, per_page=10, total_logs=0)

@app.route('/video_feed')
def video_feed():
    try:
        return Response(
            generate_frames(),
            mimetype='multipart/x-mixed-replace; boundary=frame'
        )
    except Exception as e:
        logger.error(f"Error in video_feed: {e}")
        return Response("Error streaming video", status=500)

@app.route('/add_person', methods=['GET', 'POST'])
def add_person():
    if request.method == 'POST':
        try:
            name = request.form['name']
            image_file = request.files['image']

            if name and image_file:
                save_dir = os.path.join('people')
                os.makedirs(save_dir, exist_ok=True)

                from PIL import Image
                img = Image.open(image_file).convert("RGB")
                target_ratio = 16 / 9
                width, height = img.size
                current_ratio = width / height

                if current_ratio > target_ratio:
                    new_width = int(height * target_ratio)
                    left = (width - new_width) // 2
                    img = img.crop((left, 0, left + new_width, height))
                elif current_ratio < target_ratio:
                    new_height = int(width / target_ratio)
                    top = (height - new_height) // 2
                    img = img.crop((0, top, width, top + new_height))

                final_img = img.resize((1280, 720))
                filename = f"{name}_{uuid.uuid4().hex[:8]}.jpg"
                save_path = os.path.join(save_dir, filename)
                final_img.save(save_path)

                flash('Image uploaded successfully!', 'success')
                return redirect(url_for('index'))

            flash('Name and image are required!', 'danger')
        except Exception as e:
            logger.error(f"Error in add_person: {e}")
            flash('Error uploading image', 'danger')
    return render_template('add_person.html')

@app.route('/delete/<int:id>')
def delete_detection(id):
    try:
        detection = session.query(Detection).filter_by(id=id).first()
        if detection:
            session.delete(detection)
            session.commit()
            flash('Detection deleted successfully!', 'success')
        else:
            flash('Detection not found!', 'danger')
    except Exception as e:
        logger.error(f"Error deleting detection: {e}")
        session.rollback()
        flash('Error deleting detection', 'danger')
    return redirect(url_for('index'))

@app.route('/export_logs')
def export_logs():
    try:
        detections = session.query(Detection).all()
        data = {
            "ID": [d.id for d in detections],
            "Name": [d.name for d in detections],
            "Timestamp": [d.timestamp for d in detections],
            "Image Path": [d.image_path for d in detections]
        }
        df = pd.DataFrame(data)
        csv_path = "logs.csv"
        df.to_csv(csv_path, index=False)
        return send_file(csv_path, as_attachment=True)
    except Exception as e:
        logger.error(f"Error exporting logs: {e}")
        flash('Error exporting logs', 'danger')
        return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True, threaded=True)