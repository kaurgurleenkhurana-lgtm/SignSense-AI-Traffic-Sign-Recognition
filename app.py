
import os
import logging
import requests
import io
import base64
import uuid

from datetime import datetime
from werkzeug.utils import secure_filename

import numpy as np


from PIL import Image, UnidentifiedImageError

from flask import (
    Flask, render_template, redirect,
    url_for, request, flash, send_file
)

from flask_sqlalchemy import SQLAlchemy

from flask_login import (
    LoginManager, UserMixin,
    login_user, logout_user, login_required,
    current_user
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from dotenv import load_dotenv

from itsdangerous import (
    URLSafeTimedSerializer,
    BadSignature,
    SignatureExpired
)

# PDF REPORT IMPORTS
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle
)
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as PDFImage,
    Table,
    TableStyle
)


# ==================================
# ENVIRONMENT CONFIGURATION
# ==================================

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(
    __name__,
    template_folder="web/templates",
    static_folder="web/static"
)

app.config["SECRET_KEY"] = os.getenv("SECRET_KEY")

if not app.config["SECRET_KEY"]:
    raise RuntimeError(
        "Please add SECRET_KEY to your .env file."
    )

# DATABASE CONFIGURATION

database_url = os.getenv("DATABASE_URL")

if database_url:
    if database_url.startswith("postgres://"):
        database_url = database_url.replace(
            "postgres://",
            "postgresql+psycopg://",
            1
        )
    elif database_url.startswith("postgresql://"):
        database_url = database_url.replace(
            "postgresql://",
            "postgresql+psycopg://",
            1
        )

    app.config["SQLALCHEMY_DATABASE_URI"] = database_url

else:
    app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///signsense.db"

app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

BREVO_API_KEY = os.getenv("BREVO_API_KEY")
BREVO_SENDER_EMAIL = os.getenv("BREVO_SENDER_EMAIL")
BREVO_SENDER_NAME = os.getenv(
    "BREVO_SENDER_NAME",
    "SignSense AI"
)

RESET_TOKEN_SALT = "signsense-password-reset"
RESET_TOKEN_EXPIRY = 30 * 60


# ==================================
# TRAFFIC SIGN MODEL CONFIGURATION
# ==================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "signsense_best_model.keras"
)

ALLOWED_IMAGE_EXTENSIONS = {
    "png", "jpg", "jpeg", "webp", "bmp"
}

CLASS_NAMES = [
    "Speed limit (20 km/h)",
    "Speed limit (30 km/h)",
    "Speed limit (50 km/h)",
    "Speed limit (60 km/h)",
    "Speed limit (70 km/h)",
    "Speed limit (80 km/h)",
    "End of speed limit (80 km/h)",
    "Speed limit (100 km/h)",
    "Speed limit (120 km/h)",
    "No passing",
    "No passing for vehicles over 3.5 tons",
    "Right-of-way at intersection",
    "Priority road",
    "Yield",
    "Stop",
    "No vehicles",
    "Vehicles over 3.5 tons prohibited",
    "No entry",
    "General caution",
    "Dangerous curve to the left",
    "Dangerous curve to the right",
    "Double curve",
    "Bumpy road",
    "Slippery road",
    "Road narrows on the right",
    "Road work",
    "Traffic signals",
    "Pedestrians",
    "Children crossing",
    "Bicycles crossing",
    "Beware of ice/snow",
    "Wild animals crossing",
    "End of all speed and passing limits",
    "Turn right ahead",
    "Turn left ahead",
    "Ahead only",
    "Go straight or right",
    "Go straight or left",
    "Keep right",
    "Keep left",
    "Roundabout mandatory",
    "End of no passing",
    "End of no passing by vehicles over 3.5 tons"
]

_sign_model = None


def get_sign_model():
    """Load the trained CNN model only once."""

    global _sign_model

    if _sign_model is None:

        import tensorflow as tf

        # Force TensorFlow to use CPU instead of GPU
        tf.config.set_visible_devices([], "GPU")

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "Trained model not found: " + MODEL_PATH
            )

        _sign_model = tf.keras.models.load_model(MODEL_PATH)

    return _sign_model


# ==================================
# DATABASE AND LOGIN MANAGER
# ==================================

db = SQLAlchemy(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"


# ==================================
# USER DATABASE MODEL
# ==================================

class User(UserMixin, db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    name = db.Column(
        db.String(100),
        nullable=False
    )

    email = db.Column(
        db.String(120),
        unique=True,
        nullable=False
    )

    password = db.Column(
        db.String(255),
        nullable=False
    )


# ==================================
# PREDICTION HISTORY MODEL
# ==================================

class PredictionHistory(db.Model):

    __tablename__ = "prediction_history"

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id"),
        nullable=False,
        index=True
    )

    prediction = db.Column(
        db.String(160),
        nullable=False
    )

    confidence = db.Column(
        db.Float,
        nullable=False
    )

    image_filename = db.Column(
        db.String(255),
        nullable=False
    )

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow
    )

    user = db.relationship(
        "User",
        backref=db.backref(
            "prediction_history",
            lazy=True
        )
    )


@login_manager.user_loader
def load_user(user_id):

    return db.session.get(
        User,
        int(user_id)
    )


# ==================================
# PASSWORD RESET TOKEN
# ==================================

def generate_reset_token(user):

    serializer = URLSafeTimedSerializer(
        app.config["SECRET_KEY"]
    )

    return serializer.dumps(
        {
            "user_id": user.id,
            "password_hash": user.password
        },
        salt=RESET_TOKEN_SALT
    )


def verify_reset_token(token):

    serializer = URLSafeTimedSerializer(
        app.config["SECRET_KEY"]
    )

    try:

        data = serializer.loads(
            token,
            salt=RESET_TOKEN_SALT,
            max_age=RESET_TOKEN_EXPIRY
        )

        user = db.session.get(
            User,
            data.get("user_id")
        )

        if not user:
            return None

        if user.password != data.get("password_hash"):
            return None

        return user

    except (BadSignature, SignatureExpired):

        return None


# ==================================
# BREVO EMAIL FUNCTION
# ==================================

def send_reset_email(user, reset_link):

    if not BREVO_API_KEY or not BREVO_SENDER_EMAIL:

        logger.error(
            "Brevo API key or sender email is missing."
        )

        return False

    url = "https://api.brevo.com/v3/smtp/email"

    headers = {
        "accept": "application/json",
        "api-key": BREVO_API_KEY,
        "content-type": "application/json"
    }

    payload = {

        "sender": {
            "name": BREVO_SENDER_NAME,
            "email": BREVO_SENDER_EMAIL
        },

        "to": [
            {
                "email": user.email,
                "name": user.name
            }
        ],

        "subject": "Reset Your SignSense AI Password",

        "htmlContent": f"""
        <html>
        <body style="font-family:Arial,sans-serif;color:#25213b;">

            <div style="
                max-width:550px;
                margin:auto;
                padding:30px;
                border-radius:15px;
                background:#f8f5ff;
            ">

                <h2 style="color:#7045c5;">
                    SignSense AI
                </h2>

                <h3>Password Reset Request</h3>

                <p>Hello {user.name},</p>

                <p>
                    We received a request to reset
                    your SignSense AI account password.
                </p>

                <p>
                    This link expires in 30 minutes.
                </p>

                <p style="margin:30px 0;">

                    <a href="{reset_link}"
                       style="
                       background:#7950d8;
                       color:white;
                       padding:13px 24px;
                       text-decoration:none;
                       border-radius:8px;
                       ">

                        Reset My Password

                    </a>

                </p>

                <p>
                    If you did not request this,
                    you can ignore this email.
                </p>

                <p>
                    Regards,<br>
                    SignSense AI Team
                </p>

            </div>

        </body>
        </html>
        """
    }

    try:

        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=15
        )

        if not response.ok:

            logger.error(
                "Brevo API error: %s %s",
                response.status_code,
                response.text
            )

            return False

        logger.info(
            "Brevo accepted the email request."
        )

        return True

    except requests.RequestException as exc:

        logger.error(
            "Brevo connection error: %s",
            exc
        )

        return False


# ==================================
# PUBLIC HOMEPAGE
# ==================================

@app.route("/")
def home():

    return render_template(
        "dashboard.html"
    )


# ==================================
# USER REGISTRATION
# ==================================

@app.route("/signup", methods=["GET", "POST"])
@app.route("/signup.html", methods=["GET", "POST"])
def signup():

    if current_user.is_authenticated:

        return redirect(
            url_for("dashboard")
        )

    if request.method == "POST":

        name = request.form.get(
            "name", ""
        ).strip()

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        confirm_password = request.form.get(
            "confirm_password", ""
        )

        if not name or not email or not password:

            flash(
                "Please complete all required fields.",
                "error"
            )

        elif password != confirm_password:

            flash(
                "Passwords do not match.",
                "error"
            )

        elif len(password) < 8:

            flash(
                "Password must contain at least 8 characters.",
                "error"
            )

        elif User.query.filter_by(
            email=email
        ).first():

            flash(
                "This email is already registered. Please login.",
                "error"
            )

        else:

            hashed_password = generate_password_hash(
                password
            )

            new_user = User(
                name=name,
                email=email,
                password=hashed_password
            )

            db.session.add(new_user)
            db.session.commit()

            flash(
                "Account created successfully. Please login.",
                "success"
            )

            return redirect(
                url_for("login")
            )

    return render_template("signup.html")


# ==================================
# USER LOGIN
# ==================================

@app.route("/login", methods=["GET", "POST"])
@app.route("/login.html", methods=["GET", "POST"])
def login():

    if current_user.is_authenticated:

        return redirect(
            url_for("dashboard")
        )

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        user = User.query.filter_by(
            email=email
        ).first()

        if user and check_password_hash(
            user.password,
            password
        ):

            login_user(user)

            flash(
                "Welcome back!",
                "success"
            )

            return redirect(
                url_for("dashboard")
            )

        flash(
            "Invalid email or password.",
            "error"
        )

    return render_template("login.html")


# ==================================
# USER LOGOUT
# ==================================

@app.route("/logout")
@login_required
def logout():

    logout_user()

    flash(
        "You have been logged out successfully.",
        "success"
    )

    return redirect(
        url_for("home")
    )


# ==================================
# PROTECTED DASHBOARD
# ==================================

@app.route("/dashboard")
@app.route("/dashboard.html")
@login_required
def dashboard():

    return render_template(
        "dashboard.html"
    )


# ==================================
# TRAFFIC SIGN IMAGE PREDICTION
# ==================================

@app.route("/predict", methods=["POST"])
def predict():

    uploaded_file = request.files.get(
        "sign_image"
    )

    if uploaded_file is None or uploaded_file.filename == "":

        flash(
            "Please select a traffic sign image first.",
            "error"
        )

        return redirect(
            url_for("home") + "#recognize"
        )

    extension = (
        uploaded_file.filename.rsplit(".", 1)[-1].lower()
        if "." in uploaded_file.filename
        else ""
    )

    if extension not in ALLOWED_IMAGE_EXTENSIONS:

        flash(
            "Please upload a JPG, JPEG, PNG, WEBP or BMP image.",
            "error"
        )

        return redirect(
            url_for("home") + "#recognize"
        )

    try:

        image_bytes = uploaded_file.read()

        if not image_bytes:

            flash(
                "The selected image is empty.",
                "error"
            )

            return redirect(
                url_for("home") + "#recognize"
            )

        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        preview_buffer = io.BytesIO()

        image.save(
            preview_buffer,
            format="PNG"
        )

        image_data = base64.b64encode(
            preview_buffer.getvalue()
        ).decode("utf-8")

        model_image = image.resize((32, 32))

        image_array = np.asarray(
            model_image,
            dtype=np.float32
        ) / 255.0

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        model = get_sign_model()

        predictions = model.predict(
            image_array,
            verbose=0
        )[0]

        predicted_class = int(
            np.argmax(predictions)
        )

        confidence = (
            float(predictions[predicted_class]) * 100
        )

        predicted_name = CLASS_NAMES[predicted_class]

        # Save history for logged-in users.

        if current_user.is_authenticated:

            upload_folder = os.path.join(
                app.static_folder,
                "uploads",
                "predictions"
            )

            os.makedirs(
                upload_folder,
                exist_ok=True
            )

            image_filename = (
                f"{uuid.uuid4().hex}.png"
            )

            saved_image_path = os.path.join(
                upload_folder,
                image_filename
            )

            image.save(
                saved_image_path,
                format="PNG"
            )

            history_entry = PredictionHistory(
                user_id=current_user.id,
                prediction=predicted_name,
                confidence=confidence,
                image_filename=image_filename
            )

            db.session.add(history_entry)
            db.session.commit()

        return render_template(
            "dashboard.html",
            prediction=predicted_name,
            confidence=confidence,
            image_data=image_data
        )

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ):

        flash(
            "We could not read that image. Please select a valid image file.",
            "error"
        )

        return redirect(
            url_for("home") + "#recognize"
        )

    except FileNotFoundError as error:

        logger.exception(
            "Traffic sign model file is missing."
        )

        flash(
            str(error),
            "error"
        )

        return redirect(
            url_for("home") + "#recognize"
        )

    except Exception:

        logger.exception(
            "Traffic sign prediction failed."
        )

        db.session.rollback()

        flash(
            "Prediction could not be completed. Please try again.",
            "error"
        )

        return redirect(
            url_for("home") + "#recognize"
        )


# ==================================
# PREDICTION HISTORY
# ==================================

@app.route("/history")
@login_required
def prediction_history():

    records = (
        PredictionHistory.query
        .filter_by(user_id=current_user.id)
        .order_by(
            PredictionHistory.created_at.desc()
        )
        .all()
    )

    return render_template(
        "history.html",
        records=records
    )


# ==================================
# DELETE PREDICTION HISTORY
# ==================================

@app.route(
    "/history/delete/<int:record_id>",
    methods=["POST"]
)
@login_required
def delete_prediction_history(record_id):

    record = PredictionHistory.query.filter_by(
        id=record_id,
        user_id=current_user.id
    ).first_or_404()

    image_path = os.path.join(
        app.static_folder,
        "uploads",
        "predictions",
        os.path.basename(record.image_filename)
    )

    db.session.delete(record)
    db.session.commit()

    try:

        if os.path.isfile(image_path):
            os.remove(image_path)

    except OSError:

        logger.warning(
            "Could not remove prediction image: %s",
            image_path
        )

    flash(
        "Prediction record deleted successfully.",
        "success"
    )

    return redirect(
        url_for("prediction_history")
    )


# ==================================
# DOWNLOAD PREDICTION PDF REPORT
# ==================================

@app.route(
    "/history/download/<int:record_id>"
)
@login_required
def download_prediction_report(record_id):

    # Ensure the record belongs to the logged-in user.

    record = PredictionHistory.query.filter_by(
        id=record_id,
        user_id=current_user.id
    ).first_or_404()

    upload_folder = os.path.join(
        app.static_folder,
        "uploads",
        "predictions"
    )

    image_filename = os.path.basename(
        record.image_filename
    )

    image_path = os.path.join(
        upload_folder,
        image_filename
    )

    # Create PDF in memory.

    pdf_buffer = io.BytesIO()

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=letter,
        rightMargin=50,
        leftMargin=50,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "SignSenseTitle",
        parent=styles["Title"],
        fontSize=25,
        textColor=colors.HexColor("#7045c5"),
        alignment=TA_CENTER,
        spaceAfter=8
    )

    subtitle_style = ParagraphStyle(
        "SignSenseSubtitle",
        parent=styles["Normal"],
        fontSize=11,
        textColor=colors.HexColor("#77718b"),
        alignment=TA_CENTER,
        spaceAfter=20
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#7045c5"),
        spaceBefore=12,
        spaceAfter=10
    )

    story = []

    story.append(
        Paragraph(
            "SignSense AI",
            title_style
        )
    )

    story.append(
        Paragraph(
            "AI-Powered Traffic Sign Recognition Report",
            subtitle_style
        )
    )

    story.append(
        Spacer(1, 10)
    )

    story.append(
        Paragraph(
            "Recognized Traffic Sign",
            heading_style
        )
    )

    # Add uploaded image if available.

    if os.path.isfile(image_path):

        try:

            traffic_image = PDFImage(
                image_path,
                width=3.0 * inch,
                height=2.5 * inch,
                kind="proportional"
            )

            story.append(traffic_image)

        except Exception:

            logger.exception(
                "Could not add traffic sign image to PDF."
            )

            story.append(
                Paragraph(
                    "Image could not be displayed.",
                    styles["Normal"]
                )
            )

    else:

        story.append(
            Paragraph(
                "Original uploaded image is unavailable.",
                styles["Normal"]
            )
        )

    story.append(
        Spacer(1, 20)
    )

    story.append(
        Paragraph(
            "Prediction Details",
            heading_style
        )
    )

    # Escape user/model text before inserting into ReportLab Paragraph.
    from xml.sax.saxutils import escape

    report_data = [
        ["Report Information", "Details"],

        ["Report ID", str(record.id)],

        ["Account Holder", escape(current_user.name)],

        [
            "Predicted Traffic Sign",
            escape(record.prediction)
        ],

        [
            "Model Confidence",
            f"{record.confidence:.2f}%"
        ],

        [
            "Prediction Date",
            record.created_at.strftime(
                "%d %B %Y"
            )
        ],

        [
            "Prediction Time",
            record.created_at.strftime(
                "%I:%M:%S %p"
            ) + " UTC"
        ],

        [
            "AI Model",
            "SignSense AI - CNN"
        ],

        [
            "Dataset",
            "German Traffic Sign Recognition Benchmark"
        ]
    ]

    report_table = Table(
        report_data,
        colWidths=[
            2.1 * inch,
            4.0 * inch
        ]
    )

    report_table.setStyle(
        TableStyle([

            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#7045c5")
            ),

            (
                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                colors.white
            ),

            (
                "FONTNAME",
                (0, 0),
                (-1, 0),
                "Helvetica-Bold"
            ),

            (
                "BACKGROUND",
                (0, 1),
                (-1, -1),
                colors.HexColor("#f8f5ff")
            ),

            (
                "TEXTCOLOR",
                (0, 1),
                (-1, -1),
                colors.HexColor("#30234e")
            ),

            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.HexColor("#ded5f0")
            ),

            (
                "PADDING",
                (0, 0),
                (-1, -1),
                10
            ),

            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "MIDDLE"
            )

        ])
    )

    story.append(report_table)

    story.append(
        Spacer(1, 25)
    )

    story.append(
        Paragraph(
            "This report was generated automatically by "
            "SignSense AI using its trained CNN traffic "
            "sign classification model.",
            styles["Normal"]
        )
    )

    story.append(
        Spacer(1, 12)
    )

    story.append(
        Paragraph(
            "SignSense AI | Intelligent Traffic Sign Recognition",
            subtitle_style
        )
    )

    document.build(story)

    pdf_buffer.seek(0)

    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name=(
            f"SignSense_Report_{record.id}.pdf"
        ),
        mimetype="application/pdf"
    )


# ==================================
# FORGOT PASSWORD
# ==================================

@app.route(
    "/forgot-password",
    methods=["GET", "POST"]
)
@app.route(
    "/forgot_password.html",
    methods=["GET", "POST"]
)
def forgot_password():

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).strip().lower()

        user = User.query.filter_by(
            email=email
        ).first()

        if user:

            token = generate_reset_token(user)

            reset_link = url_for(
                "reset_password",
                token=token,
                _external=True
            )

            if not send_reset_email(
                user,
                reset_link
            ):

                flash(
                    "We could not send the email right now. Please try again later.",
                    "error"
                )

                return render_template(
                    "forgot_password.html"
                )

        flash(
            "If an account exists with that email, password reset instructions have been sent.",
            "success"
        )

        return redirect(
            url_for("forgot_password")
        )

    return render_template(
        "forgot_password.html"
    )


# ==================================
# RESET PASSWORD
# ==================================

@app.route(
    "/reset-password/<token>",
    methods=["GET", "POST"]
)
@app.route(
    "/reset_password/<token>",
    methods=["GET", "POST"]
)
def reset_password(token):

    user = verify_reset_token(token)

    if not user:

        flash(
            "This password reset link is invalid or has expired. Please request a new one.",
            "error"
        )

        return redirect(
            url_for("forgot_password")
        )

    if request.method == "POST":

        password = request.form.get(
            "password", ""
        )

        confirm_password = request.form.get(
            "confirm_password", ""
        )

        if not password or not confirm_password:

            flash(
                "Please complete both password fields.",
                "error"
            )

        elif password != confirm_password:

            flash(
                "Passwords do not match.",
                "error"
            )

        elif len(password) < 8:

            flash(
                "Password must contain at least 8 characters.",
                "error"
            )

        else:

            user.password = generate_password_hash(
                password
            )

            db.session.commit()

            flash(
                "Your password has been reset successfully. Please login.",
                "success"
            )

            return redirect(
                url_for("login")
            )

    return render_template(
        "reset_password.html",
        token=token
    )


# ==================================
# CREATE DATABASE AND RUN
# ==================================

with app.app_context():

    db.create_all()


if __name__ == "__main__":

    app.run(debug=False)
