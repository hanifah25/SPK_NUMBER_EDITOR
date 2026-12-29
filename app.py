import os
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from flask import Flask, render_template, request, send_from_directory, abort, url_for
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

DATA_DIR = Path(os.environ.get("DATA_DIR", "/tmp/spk_number_editor"))
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_image(path):
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def get_roi(image, x, y, w, h):
    width, height = image.size
    x1 = max(0, min(width - 1, int(width * x / 100)))
    y1 = max(0, min(height - 1, int(height * y / 100)))
    x2 = max(x1 + 1, min(width, int(width * min(x + w, 100) / 100)))
    y2 = max(y1 + 1, min(height, int(height * min(y + h, 100) / 100)))
    return x1, y1, x2, y2


def correct_spk(image, new_spk, x, y, w, h, threshold=170, add_label=True):
    """Bersihkan area ROI dan tulis teks pengganti di dalam area yang sama."""
    image = image.copy().convert("RGB")
    x1, y1, x2, y2 = get_roi(image, x, y, w, h)

    if x2 - x1 < 5 or y2 - y1 < 5:
        raise ValueError("Area koreksi terlalu kecil. Perbesar lebar atau tinggi area.")

    roi = np.array(image.crop((x1, y1, x2, y2)))
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)

    # Mengikuti metode kode awal: deteksi piksel terang, perluas mask,
    # lalu inpainting pada ROI saja agar area di luar kotak tidak tersentuh.
    mask = np.where(gray > int(threshold), 255, 0).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    cleaned = cv2.inpaint(roi, mask, 3, cv2.INPAINT_TELEA)
    image.paste(Image.fromarray(cleaned), (x1, y1))

    roi_width, roi_height = x2 - x1, y2 - y1
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, int(round(roi_height * 0.055)))
    target_height = max(6, int(roi_height * 0.88))

    (_, base_h), _ = cv2.getTextSize(new_spk, font, 1.0, thickness)
    if base_h <= 0:
        raise ValueError("Teks pengganti tidak dapat dirender.")

    font_scale = target_height / base_h
    (text_w, text_h), baseline = cv2.getTextSize(new_spk, font, font_scale, thickness)
    margin = max(2, int(roi_height * 0.04))

    text_layer = np.zeros(
        (max(1, text_h + baseline + margin * 2), max(1, text_w + margin * 2)),
        dtype=np.uint8
    )
    cv2.putText(
        text_layer, new_spk, (margin, margin + text_h), font,
        font_scale, 255, thickness, cv2.LINE_AA
    )
    points = cv2.findNonZero(text_layer)
    if points is None:
        raise ValueError("Teks pengganti tidak dapat dirender.")
    bx, by, bw, bh = cv2.boundingRect(points)
    text_layer = text_layer[by:by + bh, bx:bx + bw]

    final_h = max(1, int(roi_height * 0.88))
    max_w = max(1, int(roi_width * 0.98))
    final_w = max(1, min(max_w, int(text_layer.shape[1] * final_h / text_layer.shape[0])))
    resized = cv2.resize(
        text_layer, (final_w, final_h),
        interpolation=cv2.INTER_AREA if final_h < text_layer.shape[0] else cv2.INTER_CUBIC
    )

    paste_x = x1 + (roi_width - final_w) // 2
    paste_y = y1 + (roi_height - final_h) // 2
    arr = np.array(image).copy()

    # Bayangan tipis agar teks putih terbaca.
    shadow_x, shadow_y = paste_x + 1, paste_y + 1
    sh_h = min(final_h, arr.shape[0] - shadow_y)
    sh_w = min(final_w, arr.shape[1] - shadow_x)
    if sh_h > 0 and sh_w > 0:
        sh = resized[:sh_h, :sh_w].astype(np.float32) / 255.0 * 0.35
        region = arr[shadow_y:shadow_y + sh_h, shadow_x:shadow_x + sh_w].astype(np.float32)
        arr[shadow_y:shadow_y + sh_h, shadow_x:shadow_x + sh_w] = (
            region * (1.0 - sh[..., None])
        ).clip(0, 255).astype(np.uint8)

    # Teks putih.
    alpha = resized.astype(np.float32) / 255.0
    region = arr[paste_y:paste_y + final_h, paste_x:paste_x + final_w].astype(np.float32)
    arr[paste_y:paste_y + final_h, paste_x:paste_x + final_w] = (
        region * (1.0 - alpha[..., None]) + 255.0 * alpha[..., None]
    ).clip(0, 255).astype(np.uint8)

    result = Image.fromarray(arr)

    if add_label:
        label_arr = np.array(result).copy()
        label_scale = max(0.3, result.width * 0.00045)
        label_thickness = max(1, int(round(label_scale * 2)))
        label_y = min(y2 + max(12, int(result.height * 0.018)), result.height - 5)
        cv2.putText(
            label_arr, "KOREKSI SPK", (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX,
            label_scale, (0, 0, 0), label_thickness + 2, cv2.LINE_AA
        )
        cv2.putText(
            label_arr, "KOREKSI SPK", (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX,
            label_scale, (0, 220, 255), label_thickness, cv2.LINE_AA
        )
        result = Image.fromarray(label_arr)

    return result


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():
    files = [f for f in request.files.getlist("photos") if f and f.filename]
    new_spk = (request.form.get("new_spk") or "").strip()

    if not files:
        return render_template("index.html", error="Silakan pilih minimal satu foto.")
    if not new_spk:
        return render_template("index.html", error="Isi teks atau nomor SPK pengganti.")
    if any(char in new_spk for char in ("/", "\\", "\n", "\r")):
        return render_template("index.html", error="Teks tidak boleh mengandung garis miring atau baris baru.")

    try:
        x = float(request.form.get("x", 0))
        y = float(request.form.get("y", 75))
        w = float(request.form.get("w", 40))
        h = float(request.form.get("h", 8))
        threshold = int(float(request.form.get("threshold", 170)))
        add_label = request.form.get("add_label") == "on"
        if not (0 <= x <= 100 and 0 <= y <= 100 and 1 <= w <= 100 and 1 <= h <= 30):
            raise ValueError
        if x + w > 100 or y + h > 100:
            # ROI tetap dibatasi sampai tepi foto.
            pass
    except (TypeError, ValueError):
        return render_template("index.html", error="Pengaturan area tidak valid.")

    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    batch_dir = OUTPUT_DIR / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)
    records = []

    for number, uploaded in enumerate(files, start=1):
        original_name = secure_filename(uploaded.filename) or f"foto_{number}.jpg"
        if not allowed_file(original_name):
            records.append({
                "original": original_name, "status": "GAGAL",
                "message": "Format harus JPG, JPEG, atau PNG.", "output": None
            })
            continue

        input_path = UPLOAD_DIR / f"{batch_id}_{number}_{original_name}"
        try:
            uploaded.save(input_path)
            original = load_image(input_path)
            corrected = correct_spk(original, new_spk, x, y, w, h, threshold, add_label)
            output_name = f"{Path(original_name).stem}_KOREKSI.jpg"
            if (batch_dir / output_name).exists():
                output_name = f"{Path(original_name).stem}_KOREKSI_{number}.jpg"
            corrected.save(batch_dir / output_name, format="JPEG", quality=95, optimize=True)
            records.append({
                "original": original_name, "status": "BERHASIL",
                "message": "Hasil JPG berhasil dibuat.", "output": output_name
            })
        except Exception as exc:
            records.append({
                "original": original_name, "status": "GAGAL",
                "message": str(exc), "output": None
            })
        finally:
            input_path.unlink(missing_ok=True)

    success = sum(1 for item in records if item["status"] == "BERHASIL")
    return render_template(
        "result.html", records=records, batch_id=batch_id,
        total=len(records), success=success, failed=len(records) - success,
        new_spk=new_spk
    )


@app.route("/download/<batch_id>/<filename>")
def download(batch_id, filename):
    if not batch_id.replace("_", "").isalnum():
        abort(404)
    safe_name = secure_filename(filename)
    folder = OUTPUT_DIR / batch_id
    if not folder.is_dir() or not (folder / safe_name).is_file():
        abort(404)
    return send_from_directory(folder, safe_name, as_attachment=True, download_name=safe_name)


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
