import io, os, re, tempfile, unittest

os.environ["HC_DATA"] = tempfile.mkdtemp()  # tests never touch your real history
import numpy as np
from PIL import Image

import haircare_site as site


def photo():
    out = io.BytesIO()
    pixels = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype="uint8")
    Image.fromarray(pixels).save(out, "PNG")
    out.seek(0)
    return out


def token(client):
    html = client.get("/analysis").get_data(as_text=True)
    return re.search(r'"csrf", "(\w+)"', html).group(1)


class AppTest(unittest.TestCase):
    def test_pages(self):
        client = site.app.test_client()
        for url in ["/", "/analysis", "/assessment", "/education", "/history", "/about"]:
            self.assertEqual(client.get(url).status_code, 200, url)

    def test_bad_file_and_missing_token(self):
        client = site.app.test_client()
        self.assertEqual(client.post("/analyse").status_code, 400)
        bad = {"csrf": token(client), "image": (io.BytesIO(b"text"), "a.jpg")}
        self.assertEqual(client.post("/analyse", data=bad).status_code, 400)

    def test_save_report_privacy_delete(self):
        client, other = site.app.test_client(), site.app.test_client()
        key = token(client)
        data = {"csrf": key, "save": "1", "image": (photo(), "a.png")}
        record = client.post("/analyse", data=data).get_json()["record"]
        fresh = {"csrf": key, "image": (photo(), "a.png")}
        output = client.post("/analyse", data=fresh).get_json()
        self.assertIn("heatmap", output)
        import tensorflow as tf
        import scalp_predictor
        pic = Image.open(photo()).convert("RGB")
        x = tf.image.resize(np.asarray(pic, dtype="float32"), (224, 224))[None]
        self.assertTrue(scalp_predictor.grad_cam(x, 0, pic).startswith("data:image/jpeg"))
        url = f"/report/{record}.pdf"
        self.assertTrue(client.get(url).data.startswith(b"%PDF"))
        self.assertEqual(other.get(url).status_code, 404)
        client.post(f"/history/{record}/delete", data={"csrf": key})
        self.assertEqual(client.get(url).status_code, 404)

    def test_compare_and_photo_privacy(self):
        client, other = site.app.test_client(), site.app.test_client()
        key = token(client)
        ids = [client.post("/analyse", data={"csrf": key, "save": "1", "image": (photo(), "a.png")})
               .get_json()["record"] for _ in range(2)]
        self.assertEqual(client.get(f"/compare?a={ids[0]}&b={ids[1]}").status_code, 200)
        self.assertEqual(client.get(f"/photo/{ids[0]}.jpg").status_code, 200)
        self.assertEqual(other.get(f"/photo/{ids[0]}.jpg").status_code, 404)
        self.assertEqual(other.get(f"/compare?a={ids[0]}&b={ids[1]}").status_code, 404)

    def test_reliability_tiers(self):
        from scalp_predictor import tier_of
        real = {  # numbers from the real test run
            "oiliness": dict(precision=.78, accuracy=.77, always_guess_majority=.54, roc_auc=.85),
            "flakes": dict(precision=.59, accuracy=.69, always_guess_majority=.59, roc_auc=.75),
            "scaling": dict(precision=.15, accuracy=.33, always_guess_majority=.86, roc_auc=.64)}
        self.assertEqual([tier_of(v) for v in real.values()], ["good", "moderate", "unavailable"])

    def test_care_guides(self):
        client = site.app.test_client()
        for sign in ["oiliness", "flakes", "scaling", "hairfall"]:
            self.assertEqual(client.get(f"/care/{sign}").status_code, 200, sign)
        self.assertEqual(client.get("/care/unknown").status_code, 404)
        embed = client.get("/care/flakes?embed=1").get_data(as_text=True)
        self.assertIn("care guide", embed)
        self.assertNotIn("<nav", embed)

    def test_account(self):
        client = site.app.test_client()
        key = token(client)
        form = {"csrf": key, "name": "tester", "password": "long-password", "action": "register"}
        self.assertEqual(client.post("/account", data=form).status_code, 302)
        self.assertEqual(client.get("/admin").status_code, 403)
        client.post("/account/delete", data={"csrf": token(client)})
        form.update(csrf=token(client), action="login")
        self.assertIn(b"Wrong username", client.post("/account", data=form).data)


if __name__ == "__main__":
    unittest.main()
