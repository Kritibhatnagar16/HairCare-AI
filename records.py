"""Private history and PDF reports. Each browser sees only its own records."""
import hashlib, io, json, os, secrets, sqlite3, uuid
from contextlib import closing
from datetime import datetime
from pathlib import Path

from flask import Blueprint, abort, redirect, render_template, request, send_file, session
from PIL import Image, ImageOps
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image as PdfImage, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).parent
DATA = Path(os.environ.get("HC_DATA", ROOT / "instance"))  # never served directly
(DATA / "photos").mkdir(parents=True, exist_ok=True)
MODEL_FILE = ROOT / "models" / "scalp_closeup.keras"
VERSION = hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest()[:8]
bp = Blueprint("records", __name__)


def query(sql, args=()):
    with closing(sqlite3.connect(DATA / "haircare.db")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS records"
                   "(id TEXT PRIMARY KEY, owner TEXT, created TEXT, model TEXT, results TEXT)")
        return db.execute(sql, args).fetchall()


def secret_key():
    path = DATA / "secret.key"
    if not path.exists():
        path.write_text(secrets.token_hex(32))
    return path.read_text()


def csrf_token():
    return session.setdefault("csrf", secrets.token_hex(16))


def check_csrf():
    sent = request.form.get("csrf", "")
    if not sent or not secrets.compare_digest(sent.encode(), session.get("csrf", "").encode()):
        abort(400, "Session expired. Reload the page.")


def save(raw, results):
    record = uuid.uuid4().hex
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    img.thumbnail((1200, 1200))
    img.save(DATA / "photos" / f"{record}.jpg")  # re-saving drops location metadata
    query("INSERT INTO records VALUES (?,?,?,?,?)",
          (record, session.setdefault("owner", uuid.uuid4().hex),
           datetime.now().strftime("%Y-%m-%d %H:%M"), VERSION, json.dumps(results)))
    return record


def mine():
    return query("SELECT id, created, model, results FROM records "
                 "WHERE owner=? ORDER BY created DESC", (session.get("owner", ""),))


def find(record):
    return next((r for r in mine() if r[0] == record), None) or abort(404)


@bp.get("/history")
def history():
    items = [(i, c, json.loads(r)) for i, c, _, r in mine()]
    return render_template("hc/history.html", items=items)


@bp.get("/photo/<record>.jpg")
def photo(record):
    find(record)  # only the owner can see a photo
    return send_file(DATA / "photos" / f"{record}.jpg", mimetype="image/jpeg")


@bp.get("/compare")
def compare():
    first, second = find(request.args.get("a", "")), find(request.args.get("b", ""))
    older, newer = sorted([first, second], key=lambda r: r[1])
    pair = [(r[0], r[1], json.loads(r[3])) for r in (older, newer)]
    return render_template("hc/compare.html", pair=pair)


@bp.post("/history/<record>/delete")
def delete(record):
    check_csrf()
    find(record)
    query("DELETE FROM records WHERE id=?", (record,))
    (DATA / "photos" / f"{record}.jpg").unlink(missing_ok=True)
    return redirect("/history")


@bp.get("/report/<record>.pdf")
def report(record):
    _, created, model, results = find(record)
    photo = DATA / "photos" / f"{record}.jpg"
    with Image.open(photo) as img:
        w, h = img.size
    scale = min(400 / w, 300 / h)
    s, out = getSampleStyleSheet(), io.BytesIO()
    story = [Paragraph("HairCare AI: Close-up Scalp Report", s["Title"]),
             Paragraph(f"Date: {created} | Model version: {model}", s["Normal"]), Spacer(1, 12),
             PdfImage(str(photo), width=w * scale, height=h * scale), Spacer(1, 12)]
    story += [Paragraph(f"<b>{r['sign'].title()}</b>: {r['status']}", s["Normal"])
              for r in json.loads(results)]
    story += [Spacer(1, 12), Paragraph(
        "General care: wash gently, avoid scratching, and note any change over time. "
        "See a dermatologist for pain, redness, sores, sudden hair loss or lasting itching.",
        s["Normal"]), Spacer(1, 12), Paragraph(
        "This is an experimental prototype, not a medical diagnosis.", s["Italic"])]
    SimpleDocTemplate(out).build(story)
    out.seek(0)
    return send_file(out, mimetype="application/pdf", as_attachment=True,
                     download_name="haircare_report.pdf")
