"""CADEN Web — Flask backend with per-user session isolation."""
import os
import uuid
import threading
from flask import Flask, request, jsonify, render_template, session, make_response
from werkzeug.utils import secure_filename
from agents.orchestrator import CADENOrchestrator
from agents import session_store as ss

app = Flask(__name__, template_folder="web/templates", static_folder="web/static")
app.secret_key = os.environ.get("SECRET_KEY", "caden-dev-secret-2025")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024   # 10 MB upload cap

UPLOAD_FOLDER = "/tmp/caden_uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

SAMPLE_CSV = os.path.join(os.path.dirname(__file__), "caden", "data", "sample_sales.csv")

# In-memory orchestrator store: user_id → orchestrator
_orchestrators: dict[str, CADENOrchestrator] = {}
_lock = threading.Lock()


# ── USER-ID COOKIE HELPERS ────────────────────────────────────────────────────

def get_user_id() -> str:
    """Return the user's UUID from cookie. Creates one if absent."""
    return request.cookies.get("caden_uid", "")


def _ensure_uid_cookie(response, uid: str):
    """Attach UID cookie to response if not already set."""
    if not request.cookies.get("caden_uid"):
        response.set_cookie(
            "caden_uid", uid,
            max_age=86400 * 30,   # 30-day cookie lifetime
            httponly=True, samesite="Lax",
        )
    return response


def get_or_create_orchestrator(user_id: str) -> CADENOrchestrator:
    with _lock:
        if user_id not in _orchestrators:
            _orchestrators[user_id] = CADENOrchestrator()
        return _orchestrators[user_id]


# ── PAGES ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    uid = get_user_id() or str(uuid.uuid4())
    resp = make_response(render_template("index.html"))
    _ensure_uid_cookie(resp, uid)
    return resp


# ── PIPELINE ──────────────────────────────────────────────────────────────────

@app.route("/api/upload", methods=["POST"])
def upload():
    uid = get_user_id()
    if not uid:
        uid = str(uuid.uuid4())

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    if not f.filename.lower().endswith(".csv"):
        return jsonify({"error": "Only CSV files are supported"}), 400

    filename = secure_filename(f.filename)
    filepath = os.path.join(UPLOAD_FOLDER, f"{uid}_{filename}")
    f.save(filepath)

    return _run_pipeline(filepath, filename, uid)


@app.route("/api/sample", methods=["POST"])
def use_sample():
    """Load the built-in sample dataset."""
    uid = get_user_id() or str(uuid.uuid4())
    resp_data = _run_pipeline(SAMPLE_CSV, "sample_sales.csv", uid)
    # Attach uid cookie to response
    resp = make_response(resp_data)
    _ensure_uid_cookie(resp, uid)
    return resp


def _run_pipeline(filepath: str, filename: str, uid: str):
    """Run CADEN pipeline for a given user and file. Returns jsonify response."""
    # Fresh orchestrator per upload — isolates analysis state
    orch = CADENOrchestrator()
    with _lock:
        _orchestrators[uid] = orch

    try:
        result = orch.run_pipeline(filepath, dataset_name=filename)

        db_sid = ss.create_session(filename, user_id=uid)
        ss.save_session(
            db_sid,
            messages=[],
            anomalies=_make_serializable(orch.anomalies),
            hypotheses=_make_serializable(orch.hypotheses),
            narrative=orch.narrative,
            kpis=_make_serializable(orch.kpis),
        )

        resp = make_response(jsonify({
            "status": "ok",
            "result": _make_serializable(result),
            "session_id": db_sid,
        }))
        _ensure_uid_cookie(resp, uid)
        return resp
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/ask", methods=["POST"])
def ask():
    uid = get_user_id()
    if not uid:
        return jsonify({"error": "No session. Please upload a dataset first."}), 400

    data     = request.get_json()
    question = (data or {}).get("question", "").strip()
    db_sid   = (data or {}).get("db_sid", "")
    if not question:
        return jsonify({"error": "Empty question"}), 400

    orch = get_or_create_orchestrator(uid)
    result = orch.answer_question(question)

    if db_sid:
        ss.save_session(
            db_sid,
            messages=orch.chat_history,
            anomalies=_make_serializable(orch.anomalies),
            hypotheses=_make_serializable(orch.hypotheses),
            narrative=orch.narrative,
            kpis=_make_serializable(orch.kpis),
        )

    return jsonify({"answer": result["answer"], "logs": result["logs"]})


@app.route("/api/presentation", methods=["GET"])
def presentation():
    uid = get_user_id()
    if not uid or uid not in _orchestrators:
        return jsonify({}), 200
    orch = _orchestrators[uid]
    return jsonify(_make_serializable(orch.get_presentation_data()))


# ── SESSION HISTORY (user-scoped) ─────────────────────────────────────────────

@app.route("/api/sessions", methods=["GET"])
def list_sessions():
    uid = get_user_id()
    return jsonify(ss.list_sessions(user_id=uid))


@app.route("/api/sessions/<sid>", methods=["GET"])
def get_session(sid: str):
    uid  = get_user_id()
    data = ss.load_session(sid, user_id=uid)
    if not data:
        return jsonify({"error": "Session not found"}), 404
    return jsonify(data)


@app.route("/api/sessions/<sid>", methods=["DELETE"])
def delete_session(sid: str):
    uid = get_user_id()
    ss.delete_session(sid, user_id=uid)
    return jsonify({"status": "deleted"})


# ── MAINTENANCE ────────────────────────────────────────────────────────────────

@app.route("/api/cleanup", methods=["POST"])
def cleanup():
    """Purge sessions older than 24h. Call from a cron job or uptime monitor."""
    purged = ss.purge_expired()
    return jsonify({"purged": purged})


# ── ERROR HANDLERS ─────────────────────────────────────────────────────────────

@app.errorhandler(413)
def file_too_large(_):
    return jsonify({"error": "File too large. Maximum size is 10 MB."}), 413


# ── UTILS ──────────────────────────────────────────────────────────────────────

def _make_serializable(obj):
    import numpy as np
    import pandas as pd
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_make_serializable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    return obj


if __name__ == "__main__":
    app.run(debug=True, port=5050)
