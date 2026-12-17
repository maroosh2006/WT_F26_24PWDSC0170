import json
import os
import uuid
import csv
import io
from datetime import datetime
from pathlib import Path

from flask import Flask, abort, flash, redirect, render_template, request, send_from_directory, url_for, Response
from flask_login import (LoginManager, UserMixin, current_user, login_required,
                         login_user, logout_user)
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from traffic_analysis import analyse_video


BASE_DIR = Path(__file__).resolve().parent
INSTANCE_DIR = BASE_DIR / "instance"
UPLOAD_DIR = INSTANCE_DIR / "uploads"
EVIDENCE_DIR = INSTANCE_DIR / "evidence"
ALLOWED_VIDEO_EXTENSIONS = {"mp4", "mov", "avi", "mkv", "webm"}

os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR))
os.environ.setdefault("EASYOCR_MODULE_PATH", str(INSTANCE_DIR / "easyocr"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["SECRET_KEY"] = "change-this-secret-key"
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///database.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"


# ---------- DATABASE MODELS ----------
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    role = db.Column(db.String(20), default="admin")


class Vehicle(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    plate_number = db.Column(db.String(20), default="Unknown")
    vehicle_type = db.Column(db.String(20))
    owner_name = db.Column(db.String(100))
    color = db.Column(db.String(20))


class Video(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(200), nullable=False)
    upload_date = db.Column(db.DateTime, default=datetime.now)
    status = db.Column(db.String(20), default="pending")


class VideoAnalysis(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    video_id = db.Column(db.Integer, db.ForeignKey("video.id"), unique=True, nullable=False)
    total_vehicles = db.Column(db.Integer, default=0, nullable=False)
    report_json = db.Column(db.Text, nullable=False, default="{}")
    processed_at = db.Column(db.DateTime, default=datetime.now)
    video = db.relationship("Video", backref=db.backref("analysis", uselist=False))


class Violation(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    vehicle_id = db.Column(db.Integer, db.ForeignKey("vehicle.id"))
    video_id = db.Column(db.Integer, db.ForeignKey("video.id"), nullable=True)
    violation_type = db.Column(db.String(50), default="Overspeeding")
    speed = db.Column(db.Float)
    speed_limit = db.Column(db.Float)
    timestamp = db.Column(db.DateTime, default=datetime.now)
    evidence_image = db.Column(db.String(200))
    status = db.Column(db.String(20), default="Pending")
    vehicle = db.relationship("Vehicle", backref="violations")


def ensure_demo_admin():
    """Create the demo account and keep its password available for local demos."""
    user = User.query.filter_by(username="admin").first()
    if user is None:
        user = User(username="admin", password_hash=generate_password_hash("admin123"))
        db.session.add(user)
    else:
        user.password_hash = generate_password_hash("admin123")
    db.session.commit()


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


def _video_allowed(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS


def _parse_analysis_options(form):
    try:
        # This field is intentionally optional.  Browsers submit an empty
        # number input as an empty string, which must mean "skip speed".
        distance_value = form.get("road_distance_m", "").strip()
        road_distance = float(distance_value) if distance_value else None
        if road_distance is None:
            pass
        elif road_distance <= 0:
            road_distance = None
        elif road_distance > 1000:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError("Speed-line distance must be a number from 0 to 1000 metres.")

    try:
        speed_limit = float(form.get("speed_limit_kmh", "60"))
        if not 20 <= speed_limit <= 200:
            raise ValueError
    except ValueError:
        raise ValueError("Speed limit must be between 20 and 200 km/h.")

    # Movement direction is intentionally fixed; the upload form no longer
    # exposes the confusing left/right and top/bottom selector.
    movement_axis = "horizontal"
    if movement_axis not in {"vertical", "horizontal"}:
        raise ValueError("Choose a valid direction for vehicles crossing the speed lines.")
    return road_distance, speed_limit, movement_axis


def _store_video_analysis(video, road_distance, speed_limit, movement_axis):
    source_path = UPLOAD_DIR / video.filename
    try:
        report = analyse_video(
            source_path,
            video_key=f"video-{video.id}",
            road_distance_m=road_distance,
            speed_limit_kmh=speed_limit,
            movement_axis=movement_axis,
            evidence_directory=EVIDENCE_DIR,
        )
        report["original_filename"] = video.filename.split("_", 1)[-1]
        analysis = VideoAnalysis(
            video_id=video.id,
            total_vehicles=report["total_vehicles"],
            report_json=json.dumps(report),
        )
        db.session.add(analysis)

        # Save each speeding event for the existing violations dashboard/table.
        for item in report["violations"]:
            db.session.add(Violation(
                video_id=video.id,
                violation_type=item["type"],
                speed=item.get("speed"),
                speed_limit=item.get("speed_limit"),
                evidence_image=item.get("evidence_image"),
                timestamp=datetime.now(),
            ))
        video.status = "completed"
        db.session.commit()
        return report
    except Exception as error:
        db.session.rollback()
        video.status = "failed"
        error_report = {
            "error": str(error),
            "total_vehicles": 0,
            "counts_by_type": {},
            "plates": [],
            "detections": [],
            "violations": [],
            "notes": [],
        }
        db.session.add(VideoAnalysis(video_id=video.id, total_vehicles=0,
                                     report_json=json.dumps(error_report)))
        db.session.commit()
        return error_report


# Create the new analysis table without modifying the existing database tables.
with app.app_context():
    db.create_all()


# ---------- ROUTES ----------
@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        user = User.query.filter_by(username=request.form["username"]).first()
        if user and check_password_hash(user.password_hash, request.form["password"]):
            login_user(user)
            return redirect(url_for("dashboard"))
        flash("Incorrect username or password.", "danger")
    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))


@app.route("/")
@login_required
def dashboard():
    analyses = VideoAnalysis.query.all()
    total_vehicles = sum(item.total_vehicles for item in analyses)
    return render_template("dashboard.html",
                           total_vehicles=total_vehicles,
                           total_violations=Violation.query.count(),
                           videos_analyzed=sum(1 for item in analyses if item.video.status == "completed"))


@app.route("/vehicles", methods=["GET", "POST"])
@login_required
def vehicles():
    if request.method == "POST":
        plate = request.form.get("plate_number", "").strip().upper()
        if not plate:
            flash("Number plate is required.", "danger")
        elif Vehicle.query.filter_by(plate_number=plate).first():
            flash("That plate is already registered.", "warning")
        else:
            db.session.add(Vehicle(plate_number=plate,
                                   vehicle_type=request.form.get("vehicle_type", "Car").strip(),
                                   owner_name=request.form.get("owner_name", "").strip(),
                                   color=request.form.get("color", "").strip()))
            db.session.commit()
            flash("Vehicle record added.", "success")
        return redirect(url_for("vehicles"))
    return render_template("vehicles.html", vehicles=Vehicle.query.order_by(Vehicle.id.desc()).all())


@app.post("/vehicles/<int:vehicle_id>/delete")
@login_required
def delete_vehicle(vehicle_id):
    vehicle = db.get_or_404(Vehicle, vehicle_id)
    if vehicle.violations:
        flash("This vehicle has violation history and cannot be deleted.", "warning")
    else:
        db.session.delete(vehicle)
        db.session.commit()
        flash("Vehicle record deleted.", "success")
    return redirect(url_for("vehicles"))


@app.route("/violations", methods=["GET", "POST"])
@login_required
def violations():
    if request.method == "POST":
        try:
            speed = float(request.form["speed"])
            limit = float(request.form["speed_limit"])
            vehicle_id = int(request.form["vehicle_id"]) if request.form.get("vehicle_id") else None
            if speed <= limit or speed > 400 or limit <= 0:
                raise ValueError
        except (ValueError, KeyError):
            flash("Enter a valid vehicle and speed above the speed limit.", "danger")
        else:
            db.session.add(Violation(vehicle_id=vehicle_id,
                                     violation_type=request.form.get("violation_type", "Overspeeding"),
                                     speed=speed, speed_limit=limit))
            db.session.commit()
            flash("Violation record added.", "success")
        return redirect(url_for("violations"))
    records = Violation.query.order_by(Violation.timestamp.desc()).all()
    return render_template("violations.html", violations=records,
                           vehicles=Vehicle.query.order_by(Vehicle.plate_number).all())


@app.post("/violations/<int:violation_id>/status")
@login_required
def update_violation_status(violation_id):
    violation = db.get_or_404(Violation, violation_id)
    status = request.form.get("status")
    if status in {"Pending", "Reviewed", "Resolved"}:
        violation.status = status
        db.session.commit()
        flash("Violation status updated.", "success")
    return redirect(url_for("violations"))


@app.route("/reports")
@login_required
def reports():
    analyses = VideoAnalysis.query.order_by(VideoAnalysis.processed_at.desc()).all()
    return render_template("reports.html", analyses=analyses,
                           total_vehicles=sum(a.total_vehicles for a in analyses),
                           violations=Violation.query.order_by(Violation.timestamp.desc()).all())


@app.route("/reports/violations.csv")
@login_required
def export_violations():
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["date", "plate", "type", "speed_kmh", "limit_kmh", "status"])
    for item in Violation.query.order_by(Violation.timestamp.desc()).all():
        writer.writerow([item.timestamp.isoformat() if item.timestamp else "",
                         item.vehicle.plate_number if item.vehicle else "Unknown",
                         item.violation_type, item.speed or "", item.speed_limit or "", item.status])
    return Response(output.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=violations-report.csv"})


@app.route("/videos", methods=["GET", "POST"])
@login_required
def videos():
    if request.method == "POST":
        upload = request.files.get("video")
        if not upload or not upload.filename:
            flash("Please select a video file first.", "danger")
            return redirect(url_for("videos"))
        if not _video_allowed(upload.filename):
            flash("Please upload an MP4, MOV, AVI, MKV, or WEBM video.", "danger")
            return redirect(url_for("videos"))
        try:
            road_distance, speed_limit, movement_axis = _parse_analysis_options(request.form)
        except ValueError as error:
            flash(str(error), "danger")
            return redirect(url_for("videos"))

        original_name = secure_filename(upload.filename)
        filename = f"{uuid.uuid4().hex}_{original_name}"
        video = Video(filename=filename, status="processing")
        try:
            upload.save(UPLOAD_DIR / filename)
            db.session.add(video)
            db.session.commit()
            _store_video_analysis(video, road_distance, speed_limit, movement_axis)
            if video.status == "completed":
                flash("Video analysis completed successfully.", "success")
            else:
                flash("Video was saved, but analysis failed. See the report for details.", "warning")
            return redirect(url_for("video_report", video_id=video.id))
        except Exception as error:
            db.session.rollback()
            try:
                (UPLOAD_DIR / filename).unlink(missing_ok=True)
            except OSError:
                pass
            app.logger.exception("Video upload failed")
            flash(f"Upload failed: {error}", "danger")
            return redirect(url_for("videos"))

    all_videos = Video.query.order_by(Video.upload_date.desc()).all()
    return render_template("videos.html", videos=all_videos)


@app.route("/videos/<int:video_id>")
@login_required
def video_report(video_id):
    video = db.get_or_404(Video, video_id)
    analysis = VideoAnalysis.query.filter_by(video_id=video_id).first()
    report = json.loads(analysis.report_json) if analysis else None
    return render_template("analysis.html", video=video, report=report)


@app.post("/videos/<int:video_id>/delete")
@login_required
def delete_video(video_id):
    video = db.get_or_404(Video, video_id)
    filename = video.filename

    # Remove related database records first; these tables do not use cascade
    # deletes because the project also supports older database files.
    Violation.query.filter_by(video_id=video.id).delete(synchronize_session=False)
    VideoAnalysis.query.filter_by(video_id=video.id).delete(synchronize_session=False)
    db.session.delete(video)
    db.session.commit()

    (UPLOAD_DIR / filename).unlink(missing_ok=True)
    for evidence in EVIDENCE_DIR.glob(f"video-{video_id}_*"):
        evidence.unlink(missing_ok=True)

    flash("Video record deleted successfully.", "success")
    return redirect(url_for("videos"))


@app.route("/uploaded-videos/<path:filename>")
@login_required
def uploaded_video(filename):
    return send_from_directory(UPLOAD_DIR, filename, as_attachment=False)


@app.route("/evidence/<path:filename>")
@login_required
def evidence_file(filename):
    return send_from_directory(EVIDENCE_DIR, filename, as_attachment=False)


@app.errorhandler(413)
def upload_too_large(_error):
    flash("Video 200 MB se chhoti honi chahiye.", "danger")
    return redirect(url_for("videos"))


if __name__ == "__main__":
    with app.app_context():
        ensure_demo_admin()
    app.run(debug=True)
