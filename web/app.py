import threading
from functools import wraps

from flask import (
    Flask,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from config import Config
from db import (
    create_scan,
    create_user,
    delete_scan,
    get_user_by_email,
    get_user_by_id,
    get_user_scans,
    init_db,
)
from inference import run_inference
from storage import delete_image, upload_png_bytes


app = Flask(__name__)
app.config.from_object(Config)
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

_db_initialized = False
_db_init_lock = threading.Lock()


def ensure_db_ready() -> None:
    """Veritabanı tablolarını ilk istekte tek seferlik garanti altına alır."""
    global _db_initialized
    if _db_initialized:
        return
    with _db_init_lock:
        if not _db_initialized:
            init_db()
            _db_initialized = True


def allowed_file(filename: str) -> bool:
    """Yüklenen dosya uzantısının izin verilen görsel biçimlerinde olduğunu doğrular."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS
    )


@app.before_request
def load_logged_in_user() -> None:
    """Her istek öncesi oturum açmış kullanıcı bilgisini g.user içine yükler."""
    if request.endpoint == "health" or request.endpoint == "static":
        return

    ensure_db_ready()
    user_id = session.get("user_id")
    g.user = get_user_by_id(user_id) if user_id else None
    if user_id and g.user is None:
        session.clear()


def login_required(view):
    """Yalnızca oturum açmış kullanıcıların erişebileceği rotaları korur."""
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if g.user is None:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped_view


@app.errorhandler(413)
def file_too_large(_error):
    """8 MB üzerindeki yüklemelerde temiz hata mesajı gösterir."""
    flash("Image file is too large. Maximum allowed size is 8 MB.", "danger")
    return redirect(url_for("index"))


@app.route("/health", methods=["GET"])
def health():
    """UptimeRobot ve Render sağlık kontrolü için modeli yüklemeyen hafif uç nokta."""
    return jsonify({"status": "ok"}), 200


@app.route("/register", methods=["GET", "POST"])
def register():
    """E-posta ve parola ile yeni kullanıcı kaydı oluşturur."""
    if g.user is not None:
        return redirect(url_for("index"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if not email or "@" not in email or "." not in email:
            flash("Please enter a valid email address.", "danger")
        elif len(password) < 6:
            flash("Password must be at least 6 characters long.", "danger")
        elif password != confirm:
            flash("Passwords do not match.", "danger")
        elif get_user_by_email(email) is not None:
            flash("An account with this email already exists.", "danger")
        else:
            password_hash = generate_password_hash(password)
            user = create_user(email=email, password_hash=password_hash)
            session.clear()
            session["user_id"] = user["id"]
            flash("Account created successfully.", "success")
            return redirect(url_for("index"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    """Kayıtlı kullanıcıyı e-posta ve parola ile doğrular."""
    if g.user is not None:
        return redirect(url_for("index"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        user = get_user_by_email(email)
        if user is None or not check_password_hash(user["password_hash"], password):
            flash("Invalid email or password.", "danger")
        else:
            session.clear()
            session["user_id"] = user["id"]
            return redirect(url_for("index"))

    return render_template("login.html")


@app.route("/logout", methods=["POST"])
def logout():
    """Kullanıcı oturumunu güvenli biçimde sonlandırır."""
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


@app.route("/", methods=["GET", "POST"])
@login_required
def index():
    """Görsel yükleme, E1 ONNX taraması, Cloudinary kaydı ve sonuç gösterimi."""
    if request.method == "POST":
        file = request.files.get("image")
        if file is None or not file.filename:
            flash("Please select a steel surface image to inspect.", "danger")
            return redirect(url_for("index"))

        if not allowed_file(file.filename):
            flash("Unsupported file format. Use PNG, JPG, BMP, or WEBP.", "danger")
            return redirect(url_for("index"))

        # Güven eşiğini güvenli aralıkta doğrula
        try:
            threshold = float(
                request.form.get("threshold", Config.DEFAULT_SCORE_THRESHOLD)
            )
            threshold = max(0.05, min(0.95, round(threshold, 2)))
        except ValueError:
            threshold = Config.DEFAULT_SCORE_THRESHOLD

        safe_name = secure_filename(file.filename) or "uploaded_image.png"
        image_bytes = file.read()
        if not image_bytes:
            flash("Uploaded file is empty.", "danger")
            return redirect(url_for("index"))

        try:
            # 1. E1 ONNX modeliyle yalnızca model tahmin kutularını üret
            result = run_inference(image_bytes, score_threshold=threshold)

            # 2. Orijinal ve kutulu PNG dosyalarını Cloudinary'ye yükle
            orig_url, orig_pid = upload_png_bytes(
                result["original_png"], user_id=g.user["id"], kind="original"
            )
            res_url, res_pid = upload_png_bytes(
                result["result_png"], user_id=g.user["id"], kind="predicted"
            )

            # 3. Tarama kaydını Neon PostgreSQL'e yaz
            saved_scan = create_scan(
                user_id=g.user["id"],
                original_filename=safe_name,
                original_image_url=orig_url,
                result_image_url=res_url,
                original_public_id=orig_pid,
                result_public_id=res_pid,
                detections=result["detections"],
                score_threshold=threshold,
                inference_ms=result["inference_ms"],
            )
            return redirect(url_for("index", scan_id=saved_scan["id"]))

        except Exception as exc:
            flash(f"Inspection failed: {exc}", "danger")
            return redirect(url_for("index"))

    # GET isteğinde varsa seçili tarama sonucunu getir (Post-Redirect-Get)
    active_scan = None
    scan_id = request.args.get("scan_id", type=int)
    if scan_id is not None:
        recent_scans = get_user_scans(g.user["id"], limit=20)
        active_scan = next((s for s in recent_scans if s["id"] == scan_id), None)

    return render_template(
        "index.html",
        active_scan=active_scan,
        default_threshold=Config.DEFAULT_SCORE_THRESHOLD,
        class_colors=Config.CLASS_COLORS,
    )


@app.route("/history", methods=["GET"])
@login_required
def history():
    """Oturum açmış kullanıcının geçmiş taramalarını en yeniden en eskiye listeler."""
    scans = get_user_scans(g.user["id"], limit=50)
    return render_template(
        "history.html",
        scans=scans,
        class_colors=Config.CLASS_COLORS,
    )


@app.route("/history/<int:scan_id>/delete", methods=["POST"])
@login_required
def remove_scan(scan_id: int):
    """Kullanıcıya ait tarama kaydını Neon'dan ve görselleri Cloudinary'den siler."""
    deleted = delete_scan(scan_id=scan_id, user_id=g.user["id"])
    if deleted is None:
        flash("Scan record not found.", "warning")
    else:
        delete_image(deleted.get("original_public_id"))
        delete_image(deleted.get("result_public_id"))
        flash("Scan removed from history.", "success")

    return redirect(url_for("history"))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)