"""Demo lokal pengenalan huruf SIBI dari satu foto."""

import argparse
import base64
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from string import ascii_uppercase

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageOps, UnidentifiedImageError
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
SIZE = 192
MAX_BYTES = 10 * 1024 * 1024


class SibiModel:
    def __init__(self):
        folder = ROOT / "models"
        self.labels = json.loads((folder / "label_sibi.json").read_text(encoding="utf-8"))
        if self.labels != list(ascii_uppercase):
            raise ValueError("Urutan label model harus A–Z.")
        self.model = tf.keras.models.load_model(folder / "sibi_deployment.keras", compile=False)
        with np.load(folder / "sibi_landmark_webcam.npz") as weights:
            self.geometry_layers = [
                (weights[f"w{i}"], weights[f"b{i}"]) for i in range(3)
            ]
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(folder / "hand_landmarker.task")),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
        )
        self.detector = vision.HandLandmarker.create_from_options(opts)

    def preprocess(self, data):
        """Siapkan dua masukan dengan crop dan normalisasi dari notebook proyek."""
        photo, landmarks, _, used_crop = self.prepare_inputs(data)
        return photo, landmarks, used_crop

    def prepare_inputs(self, data):
        with Image.open(BytesIO(data)) as photo:
            if photo.format not in {"PNG", "JPEG"}:
                raise ValueError("Gunakan foto JPG atau PNG.")
            if photo.width * photo.height > 30_000_000:
                raise ValueError("Kurangi ukuran foto hingga maksimal 30 megapiksel.")
            gray = ImageOps.exif_transpose(photo).convert("L")
        bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Foto tidak bisa dibaca.")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        hands = self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).hand_landmarks
        landmarks = np.zeros(63, dtype="float32")
        geometry = landmarks
        used_crop = False
        if hands:
            points = np.array([[p.x, p.y, p.z] for p in hands[0]])
            relative = points - points[0]
            radius = np.sqrt(relative[:, 0] ** 2 + relative[:, 1] ** 2).max()
            x = points[:, 0] * gray.width
            y = points[:, 1] * gray.height
            half = max(x.max() - x.min(), y.max() - y.min()) * 0.75
            cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
            left, right = int(max(cx-half, 0)), int(min(cx+half, gray.width))
            top, bottom = int(max(cy-half, 0)), int(min(cy+half, gray.height))
            if radius > 0 and right > left and bottom > top:
                landmarks = (relative / radius).astype("float32").ravel()
                # Normalize XY in pixel proportions for the live geometry classifier.
                proportion = relative.astype("float32")
                proportion[:, 1] *= gray.height / gray.width
                geometry = (proportion / np.linalg.norm(proportion[:, :2], axis=1).max()).ravel()
                gray = gray.crop((left, top, right, bottom))
                used_crop = True
        pixels = gray.resize((SIZE, SIZE))
        return np.asarray(pixels, dtype="float32")[..., None] / 255.0, landmarks, geometry, used_crop

    def geometry_scores(self, geometry):
        hidden = geometry
        for weights, bias in self.geometry_layers[:-1]:
            hidden = np.maximum(0, hidden @ weights + bias)
        weights, bias = self.geometry_layers[-1]
        logits = hidden @ weights + bias
        values = np.exp(logits - logits.max())
        return values / values.sum()

    def finger_shape_supports_tx(self, cnn_letter, shape_letter, confidence, geometry):
        may_be_x = cnn_letter in ("T", "D") and shape_letter == "X" and confidence >= 0.80
        may_be_t = cnn_letter == "X" and shape_letter == "T" and confidence >= 0.98
        if not (may_be_x or may_be_t):
            return False

        points = geometry.reshape(21, 3)
        palm_length = np.linalg.norm(points[9] - points[0])
        tip_gap = np.linalg.norm(points[8] - points[4])
        if palm_length == 0:
            return False
        if may_be_t:
            return tip_gap <= 0.35 * palm_length

        index_base = points[6] - points[5]
        index_end = points[8] - points[6]
        length_product = np.linalg.norm(index_base) * np.linalg.norm(index_end)
        bent_index = length_product > 0 and np.dot(index_base, index_end) <= 0.88 * length_product
        return bent_index and tip_gap >= 0.50 * palm_length

    def distinguish_c_from_o(self, scores, shape_scores, geometry):
        c, o = self.labels.index("C"), self.labels.index("O")
        if scores.argmax() != c or shape_scores[o] < 0.30:
            return

        points = geometry.reshape(21, 3)
        # Normalisasi jarak antartitik terhadap panjang telapak tangan.
        palm_length = np.linalg.norm(points[9, :2] - points[0, :2])
        tip_distance = np.linalg.norm(points[8] - points[4])
        if palm_length > 0 and tip_distance <= 0.35 * palm_length:
            relative_gap = tip_distance / palm_length
            # Bagi ulang skor C dan O saat kedua ujung jari berdekatan.
            pair_score = scores[c] + scores[o]
            scores[c] = pair_score * relative_gap
            scores[o] = pair_score * (1 - relative_gap)

    def distinguish_u_from_d_and_r(self, scores, shape_scores, geometry):
        d, r, u = (self.labels.index(letter) for letter in "DRU")
        if scores.argmax() not in (d, r) or shape_scores[u] < 0.20:
            return

        points = geometry.reshape(21, 3)[:, :2]
        palm = points[9] - points[0]
        palm_length = np.linalg.norm(palm)
        index_finger = points[8] - points[5]
        middle_finger = points[12] - points[9]
        index_length = np.linalg.norm(index_finger)
        middle_length = np.linalg.norm(middle_finger)
        if palm_length == 0 or min(index_length, middle_length) < 0.70 * palm_length:
            return

        alignment = np.dot(index_finger, middle_finger) / (index_length * middle_length)
        # Urutan kedua ujung jari tetap sama dengan pangkal pada isyarat U.
        across_palm = np.array([palm[1], -palm[0]]) / palm_length
        base_order = np.dot(points[5] - points[9], across_palm)
        tip_gap = points[8] - points[12]
        tip_order = np.dot(tip_gap, across_palm)
        parallel = alignment >= 0.97 and np.linalg.norm(tip_gap) <= 0.30 * palm_length
        uncrossed = base_order * tip_order > 0 and abs(tip_order) >= 0.05 * palm_length
        if parallel and uncrossed:
            scores[u] += 0.60 * (scores[d] + scores[r])
            scores[d] *= 0.40
            scores[r] *= 0.40

    def predict(self, data, require_hand=False):
        photo, landmarks, geometry, used_crop = self.prepare_inputs(data)
        if require_hand and not used_crop:
            return {"landmark_terdeteksi": False, "masukan": None, "prediksi": []}
        probabilities = self.model([photo[None], landmarks[None]], training=False).numpy()[0]
        if require_hand:
            shape_scores = self.geometry_scores(geometry)
            cnn_letter = self.labels[probabilities.argmax()]
            shape_letter = self.labels[shape_scores.argmax()]
            shape_confidence = shape_scores.max()
            # Posisi ibu jari membantu membedakan L dari D pada gambar webcam.
            clear_l = cnn_letter == "D" and shape_letter == "L" and shape_confidence >= 0.98
            clear_tx = self.finger_shape_supports_tx(cnn_letter, shape_letter, shape_confidence, geometry)
            use_shape = clear_l or clear_tx or (shape_confidence >= 0.93 and probabilities.max() < 0.90)
            shape_weight = 0.59 if use_shape else 0.25
            probabilities = (1 - shape_weight) * probabilities + shape_weight * shape_scores
            self.distinguish_c_from_o(probabilities, shape_scores, geometry)
            self.distinguish_u_from_d_and_r(probabilities, shape_scores, geometry)
        top_three = np.argsort(-probabilities)[:3]
        preview = BytesIO()
        Image.fromarray(np.round(photo[..., 0] * 255).astype("uint8")).save(preview, format="PNG")
        return {
            "landmark_terdeteksi": used_crop,
            "masukan": base64.b64encode(preview.getvalue()).decode("ascii"),
            "prediksi": [
                {"huruf": self.labels[i], "skor": float(probabilities[i])} for i in top_three
            ],
        }


class App(BaseHTTPRequestHandler):
    timeout = 10
    routes = {
        "/": ("web/index.html", "text/html; charset=utf-8"),
        "/style.css": ("web/style.css", "text/css; charset=utf-8"),
        "/app.js": ("web/app.js", "text/javascript; charset=utf-8"),
        "/abjad-sibi.webp": ("web/abjad-sibi.webp", "image/webp"),
    }

    def send_content(self, status, payload, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def respond(self, status, payload):
        self.send_content(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                          "application/json; charset=utf-8")

    def do_GET(self):
        route = self.routes.get(self.path)
        if route:
            path, content_type = route
            self.send_content(200, (ROOT / path).read_bytes(), content_type)
        else:
            self.respond(404, {"pesan": "Halaman tidak tersedia."})

    def do_POST(self):
        if self.path != "/prediksi-webcam":
            self.respond(404, {"pesan": "Halaman tidak tersedia."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length > MAX_BYTES:
            self.respond(413, {"pesan": "Ukuran foto maksimal 10 MB."})
            return
        if length <= 0:
            self.respond(400, {"pesan": "Gambar webcam belum tersedia."})
            return
        if self.headers.get_content_type() not in {"image/jpeg", "image/png", "application/octet-stream"}:
            self.respond(415, {"pesan": "Gunakan foto JPG atau PNG."})
            return
        try:
            result = self.server.sibi.predict(self.rfile.read(length), require_hand=True)
        except (UnidentifiedImageError, Image.DecompressionBombError, ValueError, OSError, cv2.error):
            self.respond(400, {"pesan": "Foto tidak dapat diproses. Gunakan JPG atau PNG yang valid, maksimal 30 megapiksel."})
            return
        self.respond(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--foto", type=Path, help="Prediksi satu foto lewat terminal")
    args = parser.parse_args()
    print("Memuat model SIBI dan MediaPipe…", flush=True)
    model = SibiModel()
    try:
        if args.foto:
            if args.foto.stat().st_size > MAX_BYTES:
                raise ValueError("Ukuran foto maksimal 10 MB.")
            result = model.predict(args.foto.read_bytes())
            result.pop("masukan")
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            with HTTPServer(("127.0.0.1", args.port), App) as server:
                server.sibi = model
                print(f"Demo siap di http://127.0.0.1:{server.server_port} (Ctrl+C untuk berhenti)", flush=True)
                server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, Image.DecompressionBombError, cv2.error) as error:
        parser.exit(1, f"Demo tidak dapat dijalankan: {error}\n")
    finally:
        model.detector.close()


if __name__ == "__main__":
    main()
