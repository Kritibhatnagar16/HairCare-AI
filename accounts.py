"""Optional accounts. Guests can still use the analysis without one."""
import os, sqlite3

from flask import Blueprint, abort, redirect, render_template, request, session
from werkzeug.security import check_password_hash, generate_password_hash

import records

bp = Blueprint("accounts", __name__)
records.query("CREATE TABLE IF NOT EXISTS users"
              "(id INTEGER PRIMARY KEY, name TEXT UNIQUE, password TEXT)")


def sign_in(user_id, name):
    guest = "" if "user" in session else session.get("owner", "")
    session.clear()
    session.update(user=name, owner=f"user-{user_id}")
    if guest:  # keep what was saved before signing in
        records.query("UPDATE records SET owner=? WHERE owner=?", (session["owner"], guest))
    return redirect("/history")


@bp.route("/account", methods=["GET", "POST"])
def account():
    error = None
    if request.method == "POST":
        records.check_csrf()
        name = request.form.get("name", "").strip().lower()
        password = request.form.get("password", "")
        if request.form.get("action") == "register":
            if len(name) < 3 or len(password) < 8:
                error = "Use a username of 3+ and a password of 8+ characters."
            else:
                try:
                    records.query("INSERT INTO users(name, password) VALUES (?,?)",
                                  (name, generate_password_hash(password)))
                except sqlite3.IntegrityError:
                    error = "That username is taken."
        if not error:
            rows = records.query("SELECT id, password FROM users WHERE name=?", (name,))
            if rows and check_password_hash(rows[0][1], password):
                return sign_in(rows[0][0], name)
            error = "Wrong username or password."
    return render_template("hc/account.html", error=error)


@bp.post("/logout")
def logout():
    records.check_csrf()
    session.clear()
    return redirect("/")


@bp.post("/account/delete")
def delete_account():
    records.check_csrf()
    if "user" not in session:
        abort(403)
    for row in records.mine():
        records.query("DELETE FROM records WHERE id=?", (row[0],))
        (records.DATA / "photos" / f"{row[0]}.jpg").unlink(missing_ok=True)
    records.query("DELETE FROM users WHERE name=?", (session["user"],))
    session.clear()
    return redirect("/")


@bp.get("/admin")
def admin():
    """Totals only: no photos, names or individual results."""
    allowed = os.environ.get("HC_ADMIN", "").lower()
    if not allowed or session.get("user") != allowed:
        abort(403)
    stats = {
        "Registered users": records.query("SELECT COUNT(*) FROM users")[0][0],
        "Saved analyses": records.query("SELECT COUNT(*) FROM records")[0][0],
        "Current model version": records.VERSION,
    }
    return render_template("hc/admin.html", stats=stats)
