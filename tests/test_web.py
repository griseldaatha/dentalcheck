import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

WEB_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEB_ROOT))

import app as web_app


class TestDentalWebApp(unittest.TestCase):
    def setUp(self):
        web_app.app.config["TESTING"] = True
        self.client = web_app.app.test_client()

    def tearDown(self):
        for folder in (web_app.UPLOAD_DIR, web_app.RESULT_DIR):
            for p in Path(folder).iterdir():
                if not p.name.startswith(".") and p.is_file():
                    p.unlink(missing_ok=True)

    def test_index_and_health(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"DentalCheck: Deteksi Masalah Kesehatan Gigi", res.data)
        self.assertNotIn(b"Kurva Pelatihan", res.data)

        eval_img = self.client.get("/static/eval/results.png")
        self.assertEqual(eval_img.status_code, 200)
        eval_img.close()

        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.get_json()["model_ok"])

    def test_invalid_file_format(self):
        res = self.client.post(
            "/api/predict",
            data={"gambar": (io.BytesIO(b"bukan gambar"), "tes.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 400)

    def test_missing_model_returns_503(self):
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), color=(220, 220, 220)).save(buf, format="JPEG")
        buf.seek(0)
        with patch.object(web_app, "model", None), patch.object(web_app, "model_error", "Model belum ada"):
            res = self.client.post(
                "/api/predict",
                data={"gambar": (buf, "uji.jpg")},
                content_type="multipart/form-data",
            )
            self.assertEqual(res.status_code, 503)

    def test_real_predict_and_form(self):
        sample_imgs = list(Path(r"C:\KB\UAS\datasets\DentalCheck_v1i\test\images").glob("*.jpg"))
        if not sample_imgs:
            buf = io.BytesIO()
            Image.new("RGB", (256, 256), color=(200, 180, 180)).save(buf, format="JPEG")
            buf.seek(0)
            res = self.client.post(
                "/api/predict",
                data={"gambar": (buf, "uji.jpg"), "conf": "0.30"},
                content_type="multipart/form-data",
            )
            self.assertEqual(res.status_code, 200)
            return

        with open(sample_imgs[0], "rb") as f:
            api_res = self.client.post(
                "/api/predict",
                data={"gambar": (f, sample_imgs[0].name), "conf": "0.30"},
                content_type="multipart/form-data",
            )
        self.assertEqual(api_res.status_code, 200)
        self.assertGreaterEqual(api_res.get_json()["jumlah_objek"], 1)

        with open(sample_imgs[0], "rb") as f:
            html_res = self.client.post(
                "/predict",
                data={"gambar": (f, sample_imgs[0].name), "conf": "0.30"},
                content_type="multipart/form-data",
            )
        self.assertEqual(html_res.status_code, 200)
        self.assertIn(b"Unduh", html_res.data)
        self.assertIn(b"Bounding Box", html_res.data)
        self.assertIn(b"Kurva Pelatihan", html_res.data)


if __name__ == "__main__":
    unittest.main()
