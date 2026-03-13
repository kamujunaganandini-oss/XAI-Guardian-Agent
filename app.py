"""CADEN Web — Flask backend with per-user session isolation + API abuse protection."""
import os
import uuid
import threading
from flask import Flask, request, jsonify, render_template, make_response
from werkzeug.utils import secure_filename
from agents.orchestrator import CADENOrchestrator
from agents import session_store as ss
from agents.api_guard import guard

app = Flask(__name__, template_folder="web/templates", static_folder="web/static")
app.secret_key = os.environ.get("SECRET_KEY", "caden-dev-secret-2025")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024   # 10 MB

UPLOAD_FOLDER = "/tmp/caden_uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

SAMPLE_CSV = os.path.join(os.path.dirname(__file__), "caden", "data", "sample_sales.csv")

_orchestrators: dict[str, CADENOrchestrator] = {}
_lock = threading.Lock()


# ── IDENTITY HELPERS ──────────────────────────────────────────────────────────

def get_user_id() -> str:
    return request.cookies.get("caden_uid", "")

def get_ip() -> str:
    """Best-effort client IP (works behind Render/Railway reverse proxy)."""
    return (
        request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        or request.remote_addr
        or "unknown"
    )

def _ensure_uid_cookie(response, uid: str):
    if not request.cookies.get("caden_uid"):
        response.set_cookie(
            "caden_uid", uid, max_age=86400 * 30,
            httponly=True, samesite="Lax",
        )
    return response

def get_or_create_orchestrator(uid: str) -> CADENOrchestrator:
    with _lock:
        if uid not in _orchestrators:
            _orchestrators[uid] = CADENOrchestrator()
        return _orchestrators[uid]


# ── PAGES ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    uid  = get_user_id() or str(uuid.uuid4())
    resp = make_response(render_template("index.html"))
    _ensure_uid_cookie(resp, uid)
    return resp


# ── PIPELINE ──────────────────────────────────────────────────────────────────

@app.route("/api/upload", methods=["POST"])
def upload():
    uid = get_user_id() or str(uuid.uuid4())
    ip  = get_ip()

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    if not f.filename.lower().endswith(".csv"):
        return jsonify({"error": "Only CSV files are supported"}), 400

    filename = secure_filename(f.filename)
    filepath = os.path.join(UPLOAD_FOLDER, f"{uid}_{filename}")
    f.save(filepath)
    return _run_pipeline(filepath, filename, uid, ip)


@app.route("/api/sample", methods=["POST"])
def use_sample():
    uid = get_user_id() or str(uuid.uuid4())
    ip  = get_ip()
    resp = make_response(_run_pipeline(SAMPLE_CSV, "sample_sales.csv", uid, ip))
    _ensure_uid_cookie(resp, uid)
    return resp


def _run_pipeline(filepath: str, filename: str, uid: str, ip: str):
    orch = CADENOrchestrator()
    with _lock:
        _orchestrators[uid] = orch
    try:
        # uid + ip flow through to narrative_agent → guard
        result = orch.run_pipeline(filepath, dataset_name=filename, uid=uid, ip=ip)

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
    ip  = get_ip()
    if not uid:
        return jsonify({"error": "No session. Please upload a dataset first."}), 400

    data     = request.get_json() or {}
    question = data.get("question", "").strip()
    db_sid   = data.get("db_sid", "")
    if not question:
        return jsonify({"error": "Empty question"}), 400

    orch   = get_or_create_orchestrator(uid)
    # uid + ip flow through to qa_agent → guard
    result = orch.answer_question(question, uid=uid, ip=ip)

    if db_sid:
        ss.save_session(
            db_sid,
            messages=orch.chat_history,
            anomalies=_make_serializable(orch.anomalies),
            hypotheses=_make_serializable(orch.hypotheses),
            narrative=orch.narrative,
            kpis=_make_serializable(orch.kpis),
        )

    # Surface limit_hit flag to frontend if present
    return jsonify({
        "answer":     result["answer"],
        "logs":       result["logs"],
        "limit_hit":  result.get("limit_hit", False),
        "cached":     result.get("cached", False),
    })


@app.route("/api/presentation", methods=["GET"])
def presentation():
    uid = get_user_id()
    if not uid or uid not in _orchestrators:
        return jsonify({}), 200
    return jsonify(_make_serializable(_orchestrators[uid].get_presentation_data()))


# ── SESSION HISTORY ───────────────────────────────────────────────────────────

@app.route("/api/sessions", methods=["GET"])
def list_sessions():
    return jsonify(ss.list_sessions(user_id=get_user_id()))

@app.route("/api/sessions/<sid>", methods=["GET"])
def get_session(sid: str):
    data = ss.load_session(sid, user_id=get_user_id())
    if not data:
        return jsonify({"error": "Session not found"}), 404
    return jsonify(data)

@app.route("/api/sessions/<sid>", methods=["DELETE"])
def delete_session(sid: str):
    ss.delete_session(sid, user_id=get_user_id())
    return jsonify({"status": "deleted"})


# ── MAINTENANCE & STATUS ───────────────────────────────────────────────────────

@app.route("/api/cleanup", methods=["POST"])
def cleanup():
    """Purge expired sessions + cache. Safe to call from uptime monitor."""
    sessions_purged = ss.purge_expired()
    cache_purged    = guard.purge_cache()
    return jsonify({"sessions_purged": sessions_purged, "cache_purged": cache_purged})

@app.route("/api/status", methods=["GET"])
def status():
    """
    Public endpoint — shows daily usage without revealing internals.
    Frontend can poll this to show a usage banner.
    """
    usage = guard.get_daily_usage()
    return jsonify({
        "calls_used":  usage["calls_used"],
        "calls_cap":   usage["calls_cap"],
        "calls_left":  usage["calls_left"],
        "pct_used":    usage["pct_used"],
        "demo_healthy": usage["calls_left"] > 0,
    })


# ── ERROR HANDLERS ────────────────────────────────────────────────────────────

@app.errorhandler(413)
def file_too_large(_):
    return jsonify({"error": "File too large. Maximum upload size is 10 MB."}), 413

@app.errorhandler(429)
def too_many_requests(_):
    return jsonify({"error": "Too many requests. Please slow down."}), 429


# ── SERIALISER ────────────────────────────────────────────────────────────────

def _make_serializable(obj):
    import numpy as np, pandas as pd
    if isinstance(obj, dict):  return {k: _make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):  return [_make_serializable(v) for v in obj]
    if isinstance(obj, (np.integer,)):   return int(obj)
    if isinstance(obj, (np.floating,)):  return float(obj)
    if isinstance(obj, np.ndarray):      return obj.tolist()
    if isinstance(obj, pd.DataFrame):    return obj.to_dict(orient="records")
    return obj


if __name__ == "__main__":
    app.run(debug=True, port=5050)
