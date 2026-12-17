import os
import socket
import uuid

import cv2
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "model", "best.pt"))
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
RESULT_DIR = os.path.join(BASE_DIR, "static", "results")
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp"}
MAX_MB = 8
MAX_FILE = 40
DEFAULT_CONF = 0.30

WARNA_KELAS = {
    "gigi berlubang": "#E67300",
    "karang gigi": "#1E78C8",
    "sariawan": "#D63C64",
}

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024

model = None
model_error = None
try:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(MODEL_PATH)
    model = YOLO(MODEL_PATH)
    print("Model berhasil dimuat:", MODEL_PATH)
except Exception as e:
    model_error = "Model best.pt belum ditemukan di folder model/."
    print("Gagal muat model:", e)


def hex_ke_bgr(hex_color):
    h = hex_color.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def bersihkan_folder(folder):
    try:
        files = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if not f.startswith(".") and os.path.isfile(os.path.join(folder, f))
        ]
        files.sort(key=os.path.getmtime, reverse=True)
        for f in files[MAX_FILE:]:
            os.remove(f)
    except OSError:
        pass


def simpan_gambar(file_upload):
    if file_upload is None or not file_upload.filename:
        raise ValueError("Pilih gambar dulu.")

    ext = os.path.splitext(file_upload.filename)[1].lower()
    if ext not in ALLOWED_EXT:
        raise ValueError("Format harus JPG, PNG, atau WEBP.")

    try:
        img = Image.open(file_upload.stream)
        img.load()
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception:
        raise ValueError("File gambar rusak atau tidak bisa dibuka.")

    nama_file = f"{uuid.uuid4().hex}.jpg"
    path = os.path.join(UPLOAD_DIR, nama_file)
    img.save(path, quality=92)
    bersihkan_folder(UPLOAD_DIR)
    return path


def gambar_kotak(img, deteksi):
    h, w = img.shape[:2]
    tebal = max(2, w // 280)
    skala = max(0.5, min(1.1, w / 900))
    tebal_teks = max(1, round(skala * 1.4))

    for d in deteksi:
        x1, y1, x2, y2 = d["bbox"]
        warna = hex_ke_bgr(d["color"])
        cv2.rectangle(img, (x1, y1), (x2, y2), warna, tebal)

        teks = f"{d['kelas']} {d['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, skala, tebal_teks)
        x_label = min(max(0, x1), max(0, w - tw - 10))
        y_atas = max(y1 - th - 10, 0)

        cv2.rectangle(img, (x_label, y_atas), (x_label + tw + 10, y_atas + th + 10), warna, -1)
        cv2.putText(
            img,
            teks,
            (x_label + 5, y_atas + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            skala,
            (255, 255, 255),
            tebal_teks,
            cv2.LINE_AA,
        )
    return img


def deteksi_gambar(path_gambar, conf):
    if model is None:
        raise RuntimeError(model_error or "Model belum siap.")

    hasil = model.predict(source=path_gambar, conf=conf, verbose=False)[0]
    deteksi = []
    for box in hasil.boxes:
        id_kelas = int(box.cls[0])
        nama = model.names[id_kelas]
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        deteksi.append({
            "kelas": nama,
            "confidence": float(box.conf[0]),
            "bbox": [x1, y1, x2, y2],
            "color": WARNA_KELAS.get(nama, "#555555"),
        })

    deteksi.sort(key=lambda x: x["confidence"], reverse=True)

    ringkasan = {}
    for d in deteksi:
        item = ringkasan.setdefault(d["kelas"], {"jumlah": 0, "color": d["color"]})
        item["jumlah"] += 1

    img = cv2.imread(path_gambar)
    if img is None:
        raise ValueError("Gambar gagal dibaca.")

    img = gambar_kotak(img, deteksi)
    nama_hasil = f"{uuid.uuid4().hex}.jpg"
    cv2.imwrite(os.path.join(RESULT_DIR, nama_hasil), img)
    bersihkan_folder(RESULT_DIR)
    return deteksi, ringkasan, nama_hasil


def ambil_conf():
    try:
        nilai = float(request.form.get("conf", DEFAULT_CONF))
    except (TypeError, ValueError):
        nilai = DEFAULT_CONF
    return min(max(nilai, 0.10), 0.90)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", model_ok=model is not None, model_error=model_error, conf=DEFAULT_CONF)


@app.route("/health", methods=["GET"])
def health():
    return jsonify(status="ok", model_ok=model is not None)


@app.route("/predict", methods=["POST"])
def predict():
    conf = ambil_conf()
    file_obj = request.files.get("gambar") or request.files.get("file")
    try:
        path = simpan_gambar(file_obj)
        deteksi, ringkasan, nama_hasil = deteksi_gambar(path, conf)
    except ValueError as e:
        return render_template("index.html", model_ok=model is not None, model_error=model_error, conf=conf, error=str(e)), 400
    except RuntimeError as e:
        return render_template("index.html", model_ok=model is not None, model_error=model_error, conf=conf, error=str(e)), 503
    except Exception as e:
        print("Error deteksi:", e)
        return render_template("index.html", model_ok=model is not None, model_error=model_error, conf=conf, error="Gagal memproses gambar."), 500

    return render_template(
        "index.html",
        model_ok=model is not None,
        model_error=model_error,
        conf=conf,
        hasil={
            "gambar_asli": f"uploads/{os.path.basename(path)}",
            "gambar_hasil": f"results/{nama_hasil}",
            "deteksi": deteksi,
            "ringkasan": ringkasan,
        },
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    conf = ambil_conf()
    file_obj = request.files.get("gambar") or request.files.get("file")
    try:
        path = simpan_gambar(file_obj)
        deteksi, ringkasan, nama_hasil = deteksi_gambar(path, conf)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except RuntimeError as e:
        return jsonify(error=str(e)), 503
    except Exception:
        return jsonify(error="Gagal memproses gambar."), 500

    return jsonify(
        jumlah_objek=len(deteksi),
        deteksi=[{"kelas": d["kelas"], "confidence": round(d["confidence"], 4), "bbox": d["bbox"]} for d in deteksi],
        ringkasan={k: v["jumlah"] for k, v in ringkasan.items()},
        gambar_hasil=request.host_url + f"static/results/{nama_hasil}",
    )


@app.errorhandler(413)
def file_kebesaran(_):
    pesan = f"Ukuran file maksimal {MAX_MB} MB."
    if request.path.startswith("/api/"):
        return jsonify(error=pesan), 413
    return render_template("index.html", model_ok=model is not None, model_error=model_error, conf=DEFAULT_CONF, error=pesan), 413


def pilih_port(host, port_awal):
    for p in dict.fromkeys([port_awal, 8000, 8080, 5050, 5001, 8888]):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, p))
                return p
            except OSError:
                continue
    return 0


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = pilih_port(host, int(os.environ.get("PORT", 8000)))
    app.run(host=host, port=port, debug=False)
