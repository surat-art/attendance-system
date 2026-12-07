"""
LINE Attendance System with Face Recognition
Stack: Python + FastAPI + InsightFace (ArcFace, ONNX) + Google Cloud Vision (OCR) + Google Sheets
"""

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import gc
import httpx
import os
import io
import json
import pickle
import base64
import re
import time
import numpy as np
from datetime import datetime, timedelta, time as dtime
from zoneinfo import ZoneInfo
from google.oauth2 import service_account
from googleapiclient.discovery import build
from google.cloud import vision

# ─── Config ───────────────────────────────────────────────────────────────────
LINE_CHANNEL_SECRET     = os.getenv("LINE_CHANNEL_SECRET", "")
LINE_CHANNEL_TOKEN      = os.getenv("LINE_CHANNEL_TOKEN",  "")
GOOGLE_CREDENTIALS_JSON = os.getenv("GOOGLE_CREDENTIALS_JSON", "")
GOOGLE_CREDS_FILE       = os.getenv("GOOGLE_CREDS_FILE", "google-credentials.json")
SPREADSHEET_ID          = os.getenv("SPREADSHEET_ID", "")
# Default to /data (Railway volume mount path) — fall back to local if not set
EMPLOYEE_DB_FILE        = os.getenv("EMPLOYEE_DB_FILE", "/data/employee_faces.pkl")
USER_MAP_FILE           = os.getenv("USER_MAP_FILE", "/data/user_map.pkl")
THAILAND_TZ             = ZoneInfo("Asia/Bangkok")

def _env_int(key: str, default: int) -> int:
    """อ่าน env var เป็น int — รับค่ารูปแบบ '08' หรือ '08:00' หรือ '08:30' ก็ได้"""
    raw = os.getenv(key, "").strip()
    if not raw:
        return default
    try:
        # รองรับรูปแบบ "HH:MM" → ใช้แค่ HH
        if ":" in raw:
            raw = raw.split(":")[0]
        return int(raw)
    except ValueError:
        print(f"⚠️ env var {key}={raw!r} ไม่ใช่ตัวเลข ใช้ default={default}")
        return default

CLOCK_IN_START  = _env_int("CLOCK_IN_START", 5)
CLOCK_IN_END    = _env_int("CLOCK_IN_END", 10)
CLOCK_OUT_START = _env_int("CLOCK_OUT_START", 15)
CLOCK_OUT_END   = _env_int("CLOCK_OUT_END", 22)

# OT = เวลาที่ทำงาน "นอกช่วงปกติ"
# เข้างานก่อน OT_BEFORE_THRESHOLD = OT (early)
# เลิกงานหลัง OT_AFTER_THRESHOLD  = OT (late)
OT_BEFORE_THRESHOLD = os.getenv("OT_BEFORE_THRESHOLD", "07:30")
OT_AFTER_THRESHOLD  = os.getenv("OT_AFTER_THRESHOLD",  "17:00")
# พักเที่ยง — หักออกจากชั่วโมงทำงานถ้าช่วงทำงานครอบคลุม
LUNCH_BREAK_START = os.getenv("LUNCH_BREAK_START", "12:00")  # ตั้งเป็น "" = ไม่หัก
LUNCH_BREAK_END   = os.getenv("LUNCH_BREAK_END",   "13:00")
# Legacy
STANDARD_WORK_HOURS = float(os.getenv("STANDARD_WORK_HOURS", "8"))
OT_START_HOUR   = _env_int("OT_START_HOUR", 17)

def _hhmm_to_min(s: str) -> int:
    """รูปแบบ 'HH:MM' → minutes since midnight"""
    h, m = s.split(":")
    return int(h) * 60 + int(m)

def _lunch_deduction_minutes(in_min: int, out_min: int) -> int:
    """หักเวลาพักเที่ยงถ้าช่วงทำงานครอบคลุมเต็มช่วงพักเที่ยง"""
    if not LUNCH_BREAK_START or not LUNCH_BREAK_END:
        return 0
    try:
        lunch_start = _hhmm_to_min(LUNCH_BREAK_START)
        lunch_end = _hhmm_to_min(LUNCH_BREAK_END)
    except Exception:
        return 0
    # ทำงานครอบคลุมช่วงพักเที่ยงเต็ม = หักเต็มเวลาพัก
    if in_min <= lunch_start and out_min >= lunch_end:
        return lunch_end - lunch_start
    # ทำงานเริ่มก่อนพักเที่ยง แต่จบในช่วงพักเที่ยง = หักเฉพาะช่วงที่ทับ
    if in_min <= lunch_start and lunch_start < out_min < lunch_end:
        return out_min - lunch_start
    # ทำงานเริ่มในช่วงพักเที่ยง = หักเฉพาะช่วงที่ทับ (จากเวลาเข้า ถึงสิ้นสุดพัก)
    if lunch_start < in_min < lunch_end and out_min >= lunch_end:
        return lunch_end - in_min
    # ทำงานทั้งช่วงในพักเที่ยง (ไม่น่าจะเกิด แต่กันไว้)
    if lunch_start <= in_min and out_min <= lunch_end:
        return out_min - in_min
    return 0

# เวลาเข้างานปกติ — เลยเวลานี้ = สาย (รูปแบบ "HH:MM")
LATE_THRESHOLD_STR = os.getenv("LATE_THRESHOLD", "08:00")
_lh, _lm = LATE_THRESHOLD_STR.split(":")
LATE_THRESHOLD = dtime(int(_lh), int(_lm))

# InsightFace ใช้ cosine similarity (embedding L2-normalized)
# 1.0 = เหมือนเป๊ะ, 0 = ไม่เกี่ยวข้อง — threshold ปกติ 0.35-0.5
FACE_SIMILARITY_THRESHOLD = float(os.getenv("FACE_SIMILARITY_THRESHOLD", "0.35"))

# Cache สำหรับ caption-based project tagging — เก็บ record ล่าสุดของแต่ละ user
# {user_id: {"row": int, "name": str, "ts": float, "sheet_row_index": int}}
_recent_records: dict = {}
RECENT_RECORD_TTL = 300  # 5 นาที — ส่ง #project ตามรูปได้ภายใน 5 นาที

GOOGLE_SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/cloud-vision",
]

app = FastAPI(title="LINE Attendance System")

# ─── CORS ─────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Google Credentials ────────────────────────────────────────────────────────
def get_google_creds():
    if GOOGLE_CREDENTIALS_JSON:
        info = json.loads(GOOGLE_CREDENTIALS_JSON)
        return service_account.Credentials.from_service_account_info(
            info, scopes=GOOGLE_SCOPES
        )
    return service_account.Credentials.from_service_account_file(
        GOOGLE_CREDS_FILE, scopes=GOOGLE_SCOPES
    )

# Singleton clients — สร้างครั้งเดียวเก็บไว้ตลอด
# Service account credentials auto-refresh internally ไม่ต้องสร้างใหม่
_sheets_service = None
_vision_client  = None

def get_sheets_service():
    global _sheets_service
    if _sheets_service is None:
        _sheets_service = build("sheets", "v4", credentials=get_google_creds(),
                                cache_discovery=False)
    return _sheets_service

def get_vision_client():
    global _vision_client
    if _vision_client is None:
        if GOOGLE_CREDENTIALS_JSON:
            info  = json.loads(GOOGLE_CREDENTIALS_JSON)
            creds = service_account.Credentials.from_service_account_info(
                info, scopes=["https://www.googleapis.com/auth/cloud-vision"]
            )
            _vision_client = vision.ImageAnnotatorClient(credentials=creds)
        else:
            _vision_client = vision.ImageAnnotatorClient.from_service_account_file(GOOGLE_CREDS_FILE)
    return _vision_client

# ─── Employee Face Database (เก็บใน Google Sheet — มี cache 60 วิ) ─────────────
_employee_db_cache: dict | None = None
_employee_db_cache_ts: float = 0
_user_map_cache: dict | None = None
_user_map_cache_ts: float = 0
DB_CACHE_TTL = 60  # วินาที

def invalidate_employee_cache():
    global _employee_db_cache, _employee_db_cache_ts
    _employee_db_cache = None
    _employee_db_cache_ts = 0

def invalidate_user_map_cache():
    global _user_map_cache, _user_map_cache_ts
    _user_map_cache = None
    _user_map_cache_ts = 0

def load_employee_db() -> dict:
    """โหลด employees จาก Google Sheet (cache 60 วิ)"""
    global _employee_db_cache, _employee_db_cache_ts
    now = time.time()
    if _employee_db_cache is not None and (now - _employee_db_cache_ts) < DB_CACHE_TTL:
        return _employee_db_cache
    try:
        service = get_sheets_service()
        result = service.spreadsheets().values().get(
            spreadsheetId=SPREADSHEET_ID,
            range="Employees!A2:E",  # E = Photo (base64) column
        ).execute()
        rows = result.get("values", [])
        db: dict = {}
        for r in rows:
            r = (r + [""] * 6)[:6]
            name, model, b64, _ts, photo_b64, active_flag = r
            if not name or not b64:
                continue
            # ถ้า active_flag = "False" = พ้นสภาพ — ไม่โหลดเข้า DB (จำหน้าไม่ได้)
            if active_flag.strip().lower() == "false":
                continue
            try:
                arr = np.frombuffer(base64.b64decode(b64), dtype=np.float32)
                db[name] = {
                    "embedding": arr,
                    "model": model or "buffalo_s",
                    "photo": photo_b64 or "",
                }
            except Exception as e:
                print(f"Decode error for {name}: {e}")
        _employee_db_cache = db
        _employee_db_cache_ts = now
        print(f"📚 โหลด employees จาก Sheet: {len(db)} คน")
        return db
    except Exception as e:
        print(f"Load employees error: {e}")
        return _employee_db_cache or {}

def _find_row_by_value(range_a: str, target: str) -> int:
    """หา row index (1-based) ที่ column A == target — return 0 ถ้าไม่เจอ"""
    try:
        service = get_sheets_service()
        rows = service.spreadsheets().values().get(
            spreadsheetId=SPREADSHEET_ID, range=range_a,
        ).execute().get("values", [])
        for i, r in enumerate(rows):
            if r and r[0] == target:
                return i + 2  # +2: skip header + convert 0→1-indexed
    except Exception as e:
        print(f"Find row error: {e}")
    return 0

def save_single_employee(name: str, embedding, model: str, photo_b64: str = ""):
    """Append หรือ update row ของพนักงานคนนี้ใน Employees sheet"""
    arr = np.asarray(embedding, dtype=np.float32)
    b64 = base64.b64encode(arr.tobytes()).decode("ascii")
    timestamp = datetime.now(THAILAND_TZ).isoformat()
    row = [name, model, b64, timestamp, photo_b64]

    service = get_sheets_service()
    target_row = _find_row_by_value("Employees!A2:A", name)

    if target_row:
        service.spreadsheets().values().update(
            spreadsheetId=SPREADSHEET_ID,
            range=f"Employees!A{target_row}:E{target_row}",
            valueInputOption="RAW",
            body={"values": [row]},
        ).execute()
        print(f"✏️  อัพเดท employee {name} ที่ row {target_row}")
    else:
        service.spreadsheets().values().append(
            spreadsheetId=SPREADSHEET_ID,
            range="Employees!A:E",
            valueInputOption="RAW",
            body={"values": [row]},
        ).execute()
        print(f"➕ เพิ่ม employee {name}")

    invalidate_employee_cache()

# ─── User ID → ชื่อพนักงาน mapping (LINE) — เก็บใน Sheet ──────────────────────
def load_user_map() -> dict:
    global _user_map_cache, _user_map_cache_ts
    now = time.time()
    if _user_map_cache is not None and (now - _user_map_cache_ts) < DB_CACHE_TTL:
        return _user_map_cache
    try:
        service = get_sheets_service()
        result = service.spreadsheets().values().get(
            spreadsheetId=SPREADSHEET_ID,
            range="LineUsers!A2:C",
        ).execute()
        rows = result.get("values", [])
        m: dict = {}
        for r in rows:
            r = (r + [""] * 3)[:3]
            uid, name, _ts = r
            if uid and name:
                m[uid] = name
        _user_map_cache = m
        _user_map_cache_ts = now
        return m
    except Exception as e:
        print(f"Load user_map error: {e}")
        return _user_map_cache or {}

def remember_user(user_id: str, name: str):
    if not user_id or not name:
        return
    current = load_user_map()
    if current.get(user_id) == name:
        return  # ตรงอยู่แล้ว ไม่ต้อง update
    timestamp = datetime.now(THAILAND_TZ).isoformat()
    row = [user_id, name, timestamp]

    service = get_sheets_service()
    target_row = _find_row_by_value("LineUsers!A2:A", user_id)
    if target_row:
        service.spreadsheets().values().update(
            spreadsheetId=SPREADSHEET_ID,
            range=f"LineUsers!A{target_row}:C{target_row}",
            valueInputOption="RAW",
            body={"values": [row]},
        ).execute()
    else:
        service.spreadsheets().values().append(
            spreadsheetId=SPREADSHEET_ID,
            range="LineUsers!A:C",
            valueInputOption="RAW",
            body={"values": [row]},
        ).execute()
    invalidate_user_map_cache()
    print(f"🔗 จำ user {user_id[:8]}... = {name}")

def lookup_user(user_id: str) -> str | None:
    return load_user_map().get(user_id) if user_id else None

# Backwards-compat: เรียกเก่าๆ ในโค้ดอื่น (ไม่ใช้แล้ว แต่กันพังถ้ามีคนเรียก)
def save_employee_db(db: dict):
    """Deprecated — ใช้ save_single_employee แทน"""
    invalidate_employee_cache()

def save_user_map(m: dict):
    """Deprecated — ใช้ remember_user แทน"""
    invalidate_user_map_cache()

def preprocess_image(image_bytes: bytes, max_dim: int = 800) -> bytes:
    """Resize รูปให้ไม่เกิน max_dim px เพื่อลด memory + เร็วขึ้น"""
    try:
        from PIL import Image, ImageOps
        # ใช้ context manager ปิด file handle ทันทีหลังใช้เสร็จ
        with Image.open(io.BytesIO(image_bytes)) as img:
            # หมุนตาม EXIF orientation (รูปจากมือถือมักจะมี)
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            if img.width > max_dim or img.height > max_dim:
                img.thumbnail((max_dim, max_dim))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=92)
            data = buf.getvalue()
            buf.close()
            return data
    except Exception as e:
        print(f"Image preprocess warning: {e}")
        return image_bytes

# ─── InsightFace (ArcFace + ONNX Runtime) ───────────────────────────────────
# Singleton — โหลด model ครั้งเดียวตอน request แรก แล้ว reuse ตลอด
_face_app = None
_face_lock = asyncio.Lock()  # serialize face processing — กัน OOM ตอน concurrent
INSIGHTFACE_MODEL = "buffalo_s"  # 25 MB, ~150 MB total memory ตอนรัน
DETECTION_CONFIDENCE = 0.3   # ลดจาก 0.5 รองรับหน้าเอียง/แสงน้อย
DETECTION_SIZE = int(os.getenv("DETECTION_SIZE", "640"))  # เพิ่มกลับ 640 ตรวจจับได้ดีขึ้น
EMBEDDING_MODEL_NAME = INSIGHTFACE_MODEL

def get_face_app():
    """โหลด InsightFace model — โหลดครั้งเดียวเก็บไว้ตลอด lifetime ของ process"""
    global _face_app
    if _face_app is None:
        import onnxruntime
        from insightface.app import FaceAnalysis
        print(f"⏳ กำลังโหลด InsightFace ({INSIGHTFACE_MODEL})...")
        # ลด memory pool ของ ONNX Runtime — คืน memory เร็วขึ้น
        # disable mem arena = ไม่เก็บ memory pool ระหว่าง inference
        provider_options = [{
            "arena_extend_strategy": "kSameAsRequested",
            "cpu_mem_arena": "0",
        }]
        try:
            _face_app = FaceAnalysis(
                name=INSIGHTFACE_MODEL,
                providers=[("CPUExecutionProvider", provider_options[0])],
                allowed_modules=["detection", "recognition"],
            )
        except Exception:
            # Fallback ถ้า provider_options syntax ไม่รองรับ
            _face_app = FaceAnalysis(
                name=INSIGHTFACE_MODEL,
                providers=["CPUExecutionProvider"],
                allowed_modules=["detection", "recognition"],
            )
        _face_app.prepare(ctx_id=-1, det_size=(DETECTION_SIZE, DETECTION_SIZE),
                          det_thresh=DETECTION_CONFIDENCE)
        print(f"✅ InsightFace loaded ({INSIGHTFACE_MODEL}, det_size={DETECTION_SIZE})")
    return _face_app

def _decode_image(image_bytes: bytes):
    """Decode bytes → numpy array (BGR) สำหรับ InsightFace"""
    import cv2
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise Exception("ไม่สามารถ decode รูปได้ — รูปอาจเสีย")
    return img

def detect_faces(image_bytes: bytes) -> list:
    """ตรวจจับใบหน้าทั้งหมด → list of face objects (มี embedding + det_score)"""
    image_bytes = preprocess_image(image_bytes, max_dim=800)
    img = _decode_image(image_bytes)
    return get_face_app().get(img)

def get_embedding(image_bytes: bytes):
    """Extract face embedding ด้วย InsightFace — return (embedding, model_name)"""
    try:
        faces = detect_faces(image_bytes)
        if not faces:
            raise Exception("ไม่พบใบหน้าในรูป")
        # เลือกใบหน้าที่ confident ที่สุด (เผื่อมีหลายหน้าในรูป)
        best = max(faces, key=lambda f: getattr(f, "det_score", 0))
        if hasattr(best, "normed_embedding") and best.normed_embedding is not None:
            emb = best.normed_embedding.copy()
        else:
            emb = best.embedding.copy() / np.linalg.norm(best.embedding)
        score = best.det_score
        # ปล่อย reference ของ face objects ก่อน return
        del faces, best
        print(f"✅ Embedding สำเร็จ (det_score={score:.3f})")
        return np.asarray(emb, dtype=np.float32), EMBEDDING_MODEL_NAME
    finally:
        # บังคับ Python GC คืน memory ที่ค้างจาก ONNX/numpy
        gc.collect()

def get_embedding_with_photo(image_bytes: bytes, photo_size: int = 150):
    """Extract embedding + crop ใบหน้าเป็น thumbnail base64 — สำหรับ register"""
    import cv2
    try:
        # Resize image ก่อน (ลด memory)
        processed_bytes = preprocess_image(image_bytes, max_dim=800)
        img = _decode_image(processed_bytes)
        faces = get_face_app().get(img)
        if not faces:
            raise Exception("ไม่พบใบหน้าในรูป")

        best = max(faces, key=lambda f: getattr(f, "det_score", 0))
        # Embedding
        if hasattr(best, "normed_embedding") and best.normed_embedding is not None:
            emb = best.normed_embedding.copy()
        else:
            emb = best.embedding.copy() / np.linalg.norm(best.embedding)
        score = float(best.det_score)

        # Crop bounding box ของใบหน้า + เพิ่ม padding 30%
        bbox = best.bbox.astype(int)
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        bw = x2 - x1
        bh = y2 - y1
        pad = 0.3
        x1 = max(0, int(x1 - bw * pad))
        y1 = max(0, int(y1 - bh * pad))
        x2 = min(img.shape[1], int(x2 + bw * pad))
        y2 = min(img.shape[0], int(y2 + bh * pad))
        face_crop = img[y1:y2, x1:x2]

        # Resize เป็นสี่เหลี่ยมจัตุรัส
        face_crop = cv2.resize(face_crop, (photo_size, photo_size))
        # Encode เป็น JPEG quality 80
        ok, buf = cv2.imencode(".jpg", face_crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            photo_b64 = ""
        else:
            photo_b64 = base64.b64encode(bytes(buf)).decode("ascii")

        del faces, best, img, face_crop
        print(f"✅ Embedding + photo สำเร็จ (det_score={score:.3f}, photo={len(photo_b64)} chars)")
        return np.asarray(emb, dtype=np.float32), EMBEDDING_MODEL_NAME, photo_b64
    finally:
        gc.collect()

def register_employee(name: str, image_bytes: bytes):
    """คืน (success, error_message) — เก็บทั้ง embedding และ thumbnail"""
    try:
        vec, model, photo_b64 = get_embedding_with_photo(image_bytes)
        save_single_employee(name, vec, model, photo_b64)
        print(f"✅ ลงทะเบียน {name} สำเร็จ model={model}")
        return True, None
    except Exception as e:
        err = str(e)
        print(f"Register error: {err}")
        return False, err

def _identify_with_embedding(unknown_vec):
    """เปรียบเทียบ embedding กับ DB — return ชื่อพนักงาน หรือ None"""
    unknown_vec = unknown_vec / (np.linalg.norm(unknown_vec) + 1e-8)
    db = load_employee_db()
    if not db:
        print("❌ ไม่มีข้อมูลพนักงานใน DB")
        return None
    best_name = None
    best_sim = -1.0
    for name, data in db.items():
        known_vec = data["embedding"] if isinstance(data, dict) else data
        known_vec = known_vec / (np.linalg.norm(known_vec) + 1e-8)
        if known_vec.shape != unknown_vec.shape:
            print(f"  {name}: ⚠️ dim ไม่ตรง — ข้าม")
            continue
        sim = float(np.dot(unknown_vec, known_vec))
        if sim > best_sim:
            best_sim = sim
            best_name = name
    print(f"Best match: {best_name} sim={best_sim:.3f} threshold={FACE_SIMILARITY_THRESHOLD}")
    return best_name if best_sim > FACE_SIMILARITY_THRESHOLD else None

def identify_face(image_bytes: bytes):
    """Backwards-compat — ตรวจ + identify ในครั้งเดียว"""
    try:
        vec, _ = get_embedding(image_bytes)
        return _identify_with_embedding(vec)
    except Exception as e:
        print(f"Identify error: {e}")
        return None

def detect_and_identify(image_bytes: bytes):
    """ตรวจ + identify ในครั้งเดียว — ประหยัด memory เพราะไม่ทำซ้ำ
    return (status, name)
      status: "ok" / "no_face" / "unknown"
      name: ชื่อพนักงาน (ถ้า status=ok)
    """
    try:
        vec, _ = get_embedding(image_bytes)
    except Exception as e:
        msg = str(e)
        if "ไม่พบใบหน้า" in msg or "no face" in msg.lower():
            return ("no_face", None)
        print(f"Embedding error: {e}")
        return ("no_face", None)
    name = _identify_with_embedding(vec)
    del vec
    if name is None:
        return ("unknown", None)
    return ("ok", name)

# ─── Face presence check (ใช้ InsightFace built-in detection) ─────────────────
def has_face_in_image(image_bytes: bytes) -> bool:
    """ใช้ InsightFace ตรวจ — เร็วกว่าและไม่ต้องเรียก Cloud Vision เพิ่ม"""
    try:
        faces = detect_faces(image_bytes)
        found = len(faces) > 0
        print(f"InsightFace detection: {found} ({len(faces)} faces)")
        return found
    except Exception as e:
        print(f"Face detection error: {e}")
        return False  # ถ้า detect ไม่ได้ = ไม่ผ่าน (ปลอดภัยกว่า)

def load_project_list() -> list:
    """โหลดรายการโครงการจาก Google Sheet tab Projects"""
    try:
        service = get_sheets_service()
        result = service.spreadsheets().values().get(
            spreadsheetId=SPREADSHEET_ID,
            range="Projects!A2:A",
        ).execute()
        rows = result.get("values", [])
        return [r[0].strip() for r in rows if r and r[0].strip()]
    except Exception as e:
        print(f"Load projects error: {e}")
        return []

def extract_project_from_image(image_bytes: bytes) -> str:
    """OCR หาชื่อโครงการในรูป — ลำดับความสำคัญ:
    1. Pattern "โครงการ : XXX" — ตรงไปตรงมาที่สุด
    2. Match กับ Projects sheet (exact name)
    3. ข้อความบริเวณบนสุดของรูป (top 25%)
    4. บรรทัดที่ยาวที่สุด
    """
    try:
        client = get_vision_client()
        image = vision.Image(content=image_bytes)
        resp = client.text_detection(image=image)
        annotations = resp.text_annotations
        if not annotations:
            return ""
        full_text = annotations[0].description if annotations else ""
        print(f"📝 OCR text: {full_text[:200]!r}")

        if not full_text.strip():
            return ""

        # ── Strategy 1: หา "โครงการ : XXX" หรือ "โครงการ: XXX" ──────────────
        # รองรับ : (ASCII), ：(full-width), space ก่อน/หลัง :
        # รองรับทั้งบรรทัดเดียวและคำอยู่บรรทัดถัดไป
        # Pattern: "โครงการ" → optional spaces → colon → optional spaces → ค่า
        m = re.search(r"โครงการ\s*[:：]\s*([^\n]+)", full_text)
        if m:
            project = m.group(1).strip(" .,:-—\t")
            # ตัด " :" ที่อาจมีตามท้าย
            project = project.rstrip(":").strip()
            if project and len(project) >= 2:
                print(f"✅ Project (จาก label 'โครงการ:'): {project}")
                return project

        # ── Strategy 2: Match กับ Projects sheet ─────────────────────────
        projects = load_project_list()
        text_lower = full_text.lower().replace("\n", " ")
        for p in projects:
            if p.lower() in text_lower:
                print(f"✅ Project matched (Projects sheet): {p}")
                return p

        # ── Strategy 3: ข้อความที่อยู่บริเวณ top 25% ของรูป ────────────────
        try:
            all_y = []
            for ann in annotations[1:]:
                for v in ann.bounding_poly.vertices:
                    all_y.append(v.y)
            if all_y:
                min_y, max_y = min(all_y), max(all_y)
                top_thresh = min_y + (max_y - min_y) * 0.25
                top_words = []
                for ann in annotations[1:]:
                    avg_y = sum(v.y for v in ann.bounding_poly.vertices) / 4
                    if avg_y < top_thresh:
                        top_words.append(ann.description)
                top_text = " ".join(top_words).strip()
                # ลบ prefix "โครงการ :" ถ้ามี
                top_text = re.sub(r"^โครงการ\s*[:：]\s*", "", top_text).strip()
                if top_text and 2 <= len(top_text) <= 80:
                    print(f"📌 Project (top region): {top_text}")
                    return top_text
        except Exception as e:
            print(f"Top region detection skipped: {e}")

        # ── Strategy 4: บรรทัดที่ยาวที่สุด (fallback สุดท้าย) ──────────────
        lines = [ln.strip() for ln in full_text.split("\n") if ln.strip()]
        candidates = [ln for ln in lines if 4 <= len(ln) <= 60]
        if candidates:
            best = max(candidates, key=len)
            print(f"📌 Project guess (longest line): {best}")
            return best

        return ""
    except Exception as e:
        print(f"OCR error: {e}")
        return ""

# ─── Google Sheets ─────────────────────────────────────────────────────────────
def get_attendance_type(now: datetime):
    """ตรวจสอบช่วงเวลา — รองรับช่วงข้ามคืน (เช่น 17:00–04:59)"""
    h = now.hour
    # เข้างาน (ไม่ข้ามคืน)
    in_end = CLOCK_IN_END if CLOCK_IN_END > CLOCK_IN_START else 24
    if CLOCK_IN_START <= h < in_end:
        return "เข้างาน"
    # ออกงาน — รองรับกรณีข้ามคืน (CLOCK_OUT_START > CLOCK_OUT_END)
    if CLOCK_OUT_START > CLOCK_OUT_END:
        # เช่น start=17, end=5 → ออกงานถ้า h>=17 หรือ h<5
        if h >= CLOCK_OUT_START or h < CLOCK_OUT_END:
            return "ออกงาน"
    else:
        if CLOCK_OUT_START <= h < CLOCK_OUT_END:
            return "ออกงาน"
    return None

def _format_hour_range(start: int, end: int) -> str:
    """แสดงช่วงเวลาให้เข้าใจง่าย — 0 = 24:00"""
    end_display = end if end > start else 24
    end_str = "24:00" if end_display >= 24 else f"{end_display:02d}:00"
    return f"{start:02d}:00-{end_str}"

def compute_late_minutes(now: datetime) -> int:
    """คำนวณนาทีที่สาย (เทียบกับ LATE_THRESHOLD) — return 0 ถ้าไม่สาย"""
    threshold_today = now.replace(
        hour=LATE_THRESHOLD.hour, minute=LATE_THRESHOLD.minute,
        second=0, microsecond=0,
    )
    if now <= threshold_today:
        return 0
    delta = now - threshold_today
    return int(delta.total_seconds() // 60)

def determine_status(att_type: str, late_min: int) -> str:
    if att_type == "เข้างาน":
        return "สาย" if late_min > 0 else "ปกติ"
    return "ปกติ"

def record_attendance(employee_name: str, att_type: str, now: datetime,
                      project: str = "", user_id: str = "") -> int:
    """บันทึกลง Sheet — return row index (1-based) ที่บันทึก เพื่อใช้แก้ไข project ภายหลัง"""
    service  = get_sheets_service()
    sheet    = service.spreadsheets()
    date_str = now.strftime("%d/%m/%Y")
    time_str = now.strftime("%H:%M")
    days     = ["จันทร์","อังคาร","พุธ","พฤหัส","ศุกร์","เสาร์","อาทิตย์"]
    day_th   = days[now.weekday()]

    late_min = compute_late_minutes(now) if att_type == "เข้างาน" else 0
    status   = determine_status(att_type, late_min)

    row = [
        date_str, day_th, employee_name, att_type, time_str,
        project, status, late_min, now.isoformat(),
    ]
    res = sheet.values().append(
        spreadsheetId=SPREADSHEET_ID,
        range="Attendance!A:I",
        valueInputOption="RAW",
        insertDataOption="INSERT_ROWS",
        body={"values": [row]},
    ).execute()

    # ดึง row index ที่ append (จาก updatedRange เช่น "Attendance!A12:I12")
    updated_range = res.get("updates", {}).get("updatedRange", "")
    m = re.search(r"!A(\d+):", updated_range)
    sheet_row = int(m.group(1)) if m else 0

    # เก็บ record ล่าสุดของ user เพื่อให้ caption ตามมาแก้ project ได้
    if user_id and sheet_row:
        _recent_records[user_id] = {
            "name": employee_name, "ts": time.time(), "sheet_row": sheet_row,
        }
    invalidate_records_cache()  # บังคับโหลดใหม่ตอน dashboard ขอ
    print(f"📝 บันทึก {employee_name} {att_type} {time_str} project='{project}' status={status} row={sheet_row}")
    return sheet_row

def update_project_for_row(sheet_row: int, project: str):
    """อัพเดทคอลัมน์ F (โครงการ) ของ row ที่ระบุ"""
    if not sheet_row:
        return False
    service = get_sheets_service()
    service.spreadsheets().values().update(
        spreadsheetId=SPREADSHEET_ID,
        range=f"Attendance!F{sheet_row}",
        valueInputOption="RAW",
        body={"values": [[project]]},
    ).execute()
    print(f"✏️  แก้ project ของ row {sheet_row} → {project}")
    return True

# ─── Leave message parser (รองรับข้อความเต็มประโยคภาษาไทย) ────────────────────
LEAVE_TRIGGER_KEYWORDS = [
    "ขอลา", "ขออนุญาตลา", "ขออนุญาต ลา",
    "ลาพักร้อน", "ลาป่วย", "ลากิจ", "ลาคลอด", "ลาบวช",
]
LEAVE_REASONS = {
    "พักร้อน": "พักร้อน",
    "ป่วย":   "ป่วย",
    "กิจ":    "กิจธุระส่วนตัว",
    "คลอด":  "คลอดบุตร",
    "บวช":    "บวช",
}

def is_leave_message(text: str) -> bool:
    """เช็คว่าข้อความเป็นการแจ้งลาหรือไม่"""
    if not text:
        return False
    t = text.strip()
    # เริ่มด้วย "ลา" ตรงๆ (รูปแบบเก่า)
    if t.startswith("ลา"):
        return True
    # มี keyword คำขอลา
    return any(kw in t for kw in LEAVE_TRIGGER_KEYWORDS)

def parse_leave_message(text: str, db_names: list, default_now: datetime) -> dict:
    """แตกข้อความลา → {name, date, reason, days}"""
    out = {"name": None, "date": default_now, "reason": "(ไม่ระบุ)", "days": 1}

    # ── 1. หาวันที่ — รูปแบบ dd/mm/yy หรือ dd/mm/yyyy ───────────────────
    date_m = re.search(r"(\d{1,2})\s*[/\-\.]\s*(\d{1,2})\s*[/\-\.]\s*(\d{2,4})", text)
    if date_m:
        d = int(date_m.group(1))
        m = int(date_m.group(2))
        y = int(date_m.group(3))
        # ปีย่อ — "69" → 2569 (พ.ศ.) → 2026 (ค.ศ.)
        if y < 100:
            y += 2500
        if y > 2400:  # พ.ศ. → ค.ศ.
            y -= 543
        try:
            parsed_date = datetime(y, m, d, tzinfo=THAILAND_TZ)
            out["date"] = parsed_date
        except ValueError:
            pass

    # ── 2. หาเหตุผล ─────────────────────────────────────────────────────
    for key, val in LEAVE_REASONS.items():
        if key in text:
            out["reason"] = val
            break

    # ── 3. หาจำนวนวัน — "1 วัน", "2 วัน", "ครึ่งวัน" ─────────────────────
    if "ครึ่งวัน" in text:
        out["days"] = 0.5
    else:
        days_m = re.search(r"(\d+(?:\.\d+)?)\s*วัน", text)
        if days_m:
            try:
                out["days"] = float(days_m.group(1))
            except ValueError:
                pass

    # ── 4. หาชื่อพนักงาน — match กับ DB ─────────────────────────────────
    # เรียงจากชื่อยาวสุดก่อน เพื่อให้ตรงเป๊ะ
    for name in sorted(db_names, key=len, reverse=True):
        if name and name in text:
            out["name"] = name
            break

    return out

def record_leave(employee_name: str, now: datetime, reason: str = ""):
    service = get_sheets_service()
    date_str = now.strftime("%d/%m/%Y")
    row = [date_str, employee_name, reason, now.isoformat()]
    service.spreadsheets().values().append(
        spreadsheetId=SPREADSHEET_ID,
        range="Leaves!A:D",
        valueInputOption="RAW",
        body={"values": [row]},
    ).execute()
    invalidate_records_cache()
    print(f"🏖️ ลา: {employee_name} {date_str} ({reason})")

# Cache attendance + leave records — dashboard refresh ทุก 30 วิ
_records_cache: dict = {"att": None, "att_ts": 0, "leaves": None, "leaves_ts": 0}
RECORDS_CACHE_TTL = 30  # วินาที

def get_attendance_records() -> list:
    now = time.time()
    if _records_cache["att"] is not None and (now - _records_cache["att_ts"]) < RECORDS_CACHE_TTL:
        return _records_cache["att"]
    try:
        service = get_sheets_service()
        result  = service.spreadsheets().values().get(
            spreadsheetId=SPREADSHEET_ID,
            range="Attendance!A2:I",
        ).execute()
        rows = result.get("values", [])
        out = []
        for r in rows:
            r = (r + [""] * 9)
            # Backwards compat: ถ้า col F เป็น ISO timestamp = ข้อมูลเก่า (6 columns)
            if "T" in str(r[5]) and ":" in str(r[5]):
                out.append({
                    "date": r[0], "day": r[1], "name": r[2], "type": r[3],
                    "time": r[4], "project": "", "status": "ปกติ",
                    "late_minutes": 0, "timestamp": r[5],
                })
            else:
                out.append({
                    "date": r[0], "day": r[1], "name": r[2], "type": r[3],
                    "time": r[4], "project": r[5], "status": r[6] or "ปกติ",
                    "late_minutes": int(r[7]) if str(r[7]).strip().isdigit() else 0,
                    "timestamp": r[8],
                })
        _records_cache["att"] = out
        _records_cache["att_ts"] = now
        return out
    except Exception as e:
        print(f"Sheets error: {e}")
        return _records_cache["att"] or []

def get_leave_records() -> list:
    now = time.time()
    if _records_cache["leaves"] is not None and (now - _records_cache["leaves_ts"]) < RECORDS_CACHE_TTL:
        return _records_cache["leaves"]
    try:
        service = get_sheets_service()
        result = service.spreadsheets().values().get(
            spreadsheetId=SPREADSHEET_ID,
            range="Leaves!A2:D",
        ).execute()
        rows = result.get("values", [])
        out = []
        for r in rows:
            r = (r + [""] * 4)[:4]
            out.append({"date": r[0], "name": r[1], "reason": r[2], "timestamp": r[3]})
        _records_cache["leaves"] = out
        _records_cache["leaves_ts"] = now
        return out
    except Exception as e:
        print(f"Leaves error: {e}")
        return _records_cache["leaves"] or []

def invalidate_records_cache():
    _records_cache["att"] = None
    _records_cache["att_ts"] = 0
    _records_cache["leaves"] = None
    _records_cache["leaves_ts"] = 0

# Backwards-compat alias สำหรับ /api/attendance
def get_monthly_summary() -> list:
    return get_attendance_records()

# ─── LINE Helpers ──────────────────────────────────────────────────────────────
async def reply_line(reply_token: str, text: str):
    async with httpx.AsyncClient() as client:
        await client.post(
            "https://api.line.me/v2/bot/message/reply",
            headers={"Authorization": f"Bearer {LINE_CHANNEL_TOKEN}"},
            json={"replyToken": reply_token, "messages": [{"type": "text", "text": text}]},
        )

async def download_line_image(message_id: str) -> bytes:
    async with httpx.AsyncClient() as client:
        resp = await client.get(
            f"https://api-data.line.me/v2/bot/message/{message_id}/content",
            headers={"Authorization": f"Bearer {LINE_CHANNEL_TOKEN}"},
        )
        return resp.content

# ─── LINE Webhook ──────────────────────────────────────────────────────────────
@app.post("/webhook")
async def webhook(request: Request):
    body = await request.json()
    for event in body.get("events", []):
        await handle_event(event)
    return JSONResponse({"status": "ok"})

async def handle_event(event: dict):
    reply_token = event.get("replyToken")
    msg         = event.get("message", {})
    msg_type    = msg.get("type")
    source      = event.get("source", {}) or {}
    user_id     = source.get("userId", "")
    now         = datetime.now(THAILAND_TZ)

    if msg_type == "image":
        image_bytes = await download_line_image(msg["id"])

        # Serialize face processing — ประมวลผลทีละคน กัน memory พุ่งตอนหลายคนส่งพร้อมกัน
        async with _face_lock:
            # ตรวจ + identify ในครั้งเดียว (เดิมทำซ้ำ 2 รอบ — กิน memory 2 เท่า)
            status, name = detect_and_identify(image_bytes)
        if status == "no_face":
            await reply_line(reply_token, "❌ ไม่พบใบหน้าในรูป\nกรุณาถ่ายหน้าตรงกล้อง อย่าหันข้าง และแสงสว่างเพียงพอ")
            return
        if status == "unknown" or not name:
            await reply_line(reply_token, "❓ ไม่พบข้อมูลพนักงานในระบบ\nกรุณาติดต่อ HR เพื่อลงทะเบียน")
            return

        # จำ user_id → name ไว้ใช้กับ command text ตามมา (เช่น "ลา", "#project")
        remember_user(user_id, name)

        att_type = get_attendance_type(now)
        if not att_type:
            await reply_line(
                reply_token,
                f"⏰ ไม่อยู่ในเวลาลงชื่อ\n"
                f"เข้างาน {_format_hour_range(CLOCK_IN_START, CLOCK_IN_END)} / "
                f"ออกงาน {_format_hour_range(CLOCK_OUT_START, CLOCK_OUT_END)}"
            )
            return

        # OCR หาชื่อโครงการในรูป (best-effort)
        project = extract_project_from_image(image_bytes)

        sheet_row = record_attendance(name, att_type, now, project=project, user_id=user_id)
        late_min = compute_late_minutes(now) if att_type == "เข้างาน" else 0

        emoji = "🌅" if att_type == "เข้างาน" else "🌆"
        status_line = ""
        if att_type == "เข้างาน" and late_min > 0:
            status_line = f"⚠️ สาย {late_min} นาที\n"
        project_line = f"🏗️ {project}\n" if project else "🏗️ (ไม่พบชื่อโครงการ — ส่ง #ชื่อโครงการ ตามได้)\n"

        await reply_line(
            reply_token,
            f"{emoji} บันทึกสำเร็จ!\n\n"
            f"👤 {name}\n"
            f"📋 {att_type}\n"
            f"{status_line}"
            f"🕐 {now.strftime('%H:%M น.')}\n"
            f"📅 {now.strftime('%d/%m/%Y')}\n"
            f"{project_line}"
        )

    elif msg_type == "text":
        text = msg.get("text", "").strip()
        text_lower = text.lower()

        # ── ช่วยเหลือ ─────────────────────────────────────────────────
        if text_lower in ["help", "ช่วยเหลือ", "วิธีใช้"]:
            await reply_line(
                reply_token,
                "📖 วิธีใช้ระบบ\n\n"
                f"📸 ส่งรูปถ่ายหน้า — เข้า {_format_hour_range(CLOCK_IN_START, CLOCK_IN_END)} / "
                f"ออก {_format_hour_range(CLOCK_OUT_START, CLOCK_OUT_END)}\n"
                f"⏰ มาหลัง {LATE_THRESHOLD_STR} = สาย\n"
                f"🏗️ ส่ง #ชื่อโครงการ ตามรูป (ภายใน 5 นาที)\n\n"
                "🏖️ แจ้งลา — พิมพ์รูปแบบไหนก็ได้:\n"
                "   • \"ลา ป่วย\" (วันนี้)\n"
                "   • \"ลาพักร้อน 11/5/69\"\n"
                "   • \"นาย ก ขออนุญาตลาพักร้อน วันที่ 11/5/69 2 วันค่ะ\"\n\n"
                "❓ หากระบบไม่จำหน้า ติดต่อ HR"
            )
            return

        # ── ลา ────────────────────────────────────────────────────────
        if is_leave_message(text):
            db_names = list(load_employee_db().keys())
            parsed = parse_leave_message(text, db_names, now)

            # ถ้า parse ไม่เจอชื่อในข้อความ → ใช้ userId mapping (ผู้ส่งแจ้งของตัวเอง)
            name = parsed["name"] or lookup_user(user_id)
            if not name:
                await reply_line(
                    reply_token,
                    "⚠️ ไม่พบชื่อพนักงานในข้อความ และยังไม่เคยส่งรูปถ่าย\n"
                    "กรุณาส่งรูปถ่ายหน้าก่อน 1 ครั้ง หรือพิมพ์ชื่อพนักงานในข้อความ"
                )
                return

            leave_date = parsed["date"]
            reason = parsed["reason"]
            days = parsed["days"]
            try:
                # ลาหลายวัน → บันทึกทีละวัน
                full_days = int(days) if days >= 1 else 1
                for offset in range(full_days):
                    d = leave_date + timedelta(days=offset)
                    record_leave(name, d, reason)
                # บันทึก fraction ของวัน (ครึ่งวัน) แยก
                if days == 0.5:
                    record_leave(name, leave_date, f"{reason} (ครึ่งวัน)")

                # สร้างข้อความตอบกลับ
                if days == 0.5:
                    date_text = f"{leave_date.strftime('%d/%m/%Y')} (ครึ่งวัน)"
                elif full_days > 1:
                    end_date = leave_date + timedelta(days=full_days - 1)
                    date_text = f"{leave_date.strftime('%d/%m/%Y')} - {end_date.strftime('%d/%m/%Y')} ({full_days} วัน)"
                else:
                    date_text = leave_date.strftime('%d/%m/%Y')

                await reply_line(
                    reply_token,
                    f"🏖️ บันทึกการลาแล้ว\n\n"
                    f"👤 {name}\n"
                    f"📅 {date_text}\n"
                    f"📝 {reason}"
                )
            except Exception as e:
                print(f"Leave record error: {e}")
                await reply_line(reply_token, f"❌ บันทึกไม่สำเร็จ: {e}")
            return

        # ── #ชื่อโครงการ — แก้ project ของ record ล่าสุด ─────────────────
        if text.startswith("#"):
            project = text.lstrip("#").strip()
            if not project:
                return
            rec = _recent_records.get(user_id)
            if not rec or (time.time() - rec["ts"]) > RECENT_RECORD_TTL:
                await reply_line(
                    reply_token,
                    "⚠️ ไม่มี record ล่าสุดให้แก้ (เกิน 5 นาทีหลังส่งรูป)"
                )
                return
            try:
                update_project_for_row(rec["sheet_row"], project)
                await reply_line(
                    reply_token,
                    f"✏️ แก้โครงการของ {rec['name']} เป็น \"{project}\" แล้ว"
                )
            except Exception as e:
                print(f"Update project error: {e}")
                await reply_line(reply_token, f"❌ แก้ไม่สำเร็จ: {e}")
            return

# ─── Registration API ──────────────────────────────────────────────────────────
@app.post("/register")
async def register(request: Request):
    form  = await request.form()
    name  = form.get("name")
    file  = form.get("file")
    if not name or not file:
        raise HTTPException(400, "ต้องการ name และ file")
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(400, "ไฟล์รูปว่างเปล่า")
    success, err = register_employee(name, image_bytes)
    if success:
        return {"status": "ok", "message": f"ลงทะเบียน {name} สำเร็จ"}
    # ส่ง error จริงกลับ — ช่วย debug บน frontend
    raise HTTPException(400, f"ประมวลผลรูปไม่สำเร็จ: {err or 'ไม่พบใบหน้าในรูป หรือรูปไม่ชัด'}")

# ─── PDF Generation ─────────────────────────────────────────────────────────────
_THAI_FONT_REGISTERED = False

def _ensure_thai_font():
    """ลงทะเบียน Thai font กับ reportlab — ทำครั้งเดียว"""
    global _THAI_FONT_REGISTERED
    if _THAI_FONT_REGISTERED:
        return
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    candidates = [
        "/usr/share/fonts/truetype/tlwg/Sarabun.ttf",
        "/usr/share/fonts/truetype/tlwg/Loma.ttf",
        "/usr/share/fonts/truetype/tlwg/Garuda.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    bold_candidates = [
        "/usr/share/fonts/truetype/tlwg/Sarabun-Bold.ttf",
        "/usr/share/fonts/truetype/tlwg/Loma-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            pdfmetrics.registerFont(TTFont("ThaiFont", p))
            print(f"📄 PDF font (regular): {p}")
            break
    for p in bold_candidates:
        if os.path.exists(p):
            pdfmetrics.registerFont(TTFont("ThaiFontBold", p))
            print(f"📄 PDF font (bold): {p}")
            break
        else:
            # fallback: ใช้ regular แทน
            pass
    _THAI_FONT_REGISTERED = True

THAI_MONTHS = [
    "", "มกราคม", "กุมภาพันธ์", "มีนาคม", "เมษายน", "พฤษภาคม", "มิถุนายน",
    "กรกฎาคม", "สิงหาคม", "กันยายน", "ตุลาคม", "พฤศจิกายน", "ธันวาคม",
]

def format_hm(minutes) -> str:
    """แปลงนาที → 'H:MM'"""
    try:
        m = int(round(float(minutes)))
    except Exception:
        return "0:00"
    if m <= 0:
        return "0:00"
    return f"{m // 60}:{m % 60:02d}"

def generate_employee_pdf(data: dict) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
    )

    _ensure_thai_font()
    font_regular = "ThaiFont"
    font_bold = "ThaiFontBold"
    # ถ้าไม่มี bold ลงทะเบียน ใช้ regular แทน
    try:
        from reportlab.pdfbase import pdfmetrics
        pdfmetrics.getFont(font_bold)
    except Exception:
        font_bold = font_regular

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=15*mm, rightMargin=15*mm,
                            topMargin=15*mm, bottomMargin=15*mm)
    elems = []

    title_style = ParagraphStyle(
        "Title", fontName=font_bold, fontSize=20, leading=26,
        textColor=colors.HexColor("#1a1a1a"), spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "Sub", fontName=font_regular, fontSize=12, leading=16,
        textColor=colors.HexColor("#666666"), spaceAfter=18,
    )
    section_style = ParagraphStyle(
        "Section", fontName=font_bold, fontSize=14, leading=18,
        textColor=colors.HexColor("#2c3e50"), spaceAfter=8, spaceBefore=14,
    )
    body_style = ParagraphStyle(
        "Body", fontName=font_regular, fontSize=11, leading=14,
    )

    name = data["name"]
    year = data["year"]
    month = data["month"]
    s = data["summary"]

    elems.append(Paragraph(f"รายงานการเข้า-ออกงาน: {name}", title_style))
    elems.append(Paragraph(f"ประจำเดือน {THAI_MONTHS[month]} {year + 543}", subtitle_style))

    # ── Summary cards ─────────────────────────────────────────────────────────
    late_total_min = s.get("total_late_minutes", 0)
    ot_total_min = int(round((s.get("total_ot_hours", 0) or 0) * 60))

    summary_data = [
        ["วันทำงาน", "วันมาสาย", "เวลาสายรวม", "วันลา", "ชม.รวม", "OT รวม"],
        [
            f"{s['work_days']} วัน",
            f"{s['late_days']} วัน",
            format_hm(late_total_min),
            f"{s['absent_days']} วัน",
            f"{s['total_hours']} ชม.",
            format_hm(ot_total_min),
        ],
    ]
    summary_table = Table(summary_data, colWidths=[28*mm, 28*mm, 32*mm, 28*mm, 28*mm, 28*mm])
    summary_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), font_bold),
        ("FONTNAME", (0, 1), (-1, 1), font_bold),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("FONTSIZE", (0, 1), (-1, 1), 14),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#666666")),
        ("TEXTCOLOR", (0, 1), (0, 1), colors.HexColor("#27ae60")),
        ("TEXTCOLOR", (1, 1), (1, 1), colors.HexColor("#e67e22")),
        ("TEXTCOLOR", (2, 1), (2, 1), colors.HexColor("#e67e22")),
        ("TEXTCOLOR", (3, 1), (3, 1), colors.HexColor("#3498db")),
        ("TEXTCOLOR", (4, 1), (4, 1), colors.HexColor("#1a1a1a")),
        ("TEXTCOLOR", (5, 1), (5, 1), colors.HexColor("#9b59b6")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f5f5f5")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#dddddd")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dddddd")),
        ("TOPPADDING", (0, 1), (-1, 1), 12),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 12),
    ]))
    elems.append(summary_table)

    # ── Daily breakdown ───────────────────────────────────────────────────────
    elems.append(Paragraph("ตารางบันทึกรายวัน", section_style))
    daily_data = [["วันที่", "เข้า", "ออก", "ชม.", "OT", "สาย", "สถานะ", "โครงการ"]]
    for d in data["daily"]:
        daily_data.append([
            d["date"],
            d["in_time"] or "-",
            d["out_time"] or "-",
            f"{d['hours']:.1f}" if d["hours"] else "-",
            format_hm(d.get("ot_minutes", 0)) if d.get("ot_minutes") else "-",
            format_hm(d["late_minutes"]) if d["late_minutes"] else "-",
            d["status"],
            ", ".join(d["projects"]) if d["projects"] else "-",
        ])
    if len(daily_data) == 1:
        daily_data.append(["—", "—", "—", "—", "—", "—", "—", "ไม่มีข้อมูล"])

    daily_table = Table(daily_data, colWidths=[22*mm, 16*mm, 16*mm, 13*mm, 13*mm, 13*mm, 16*mm, 51*mm])
    daily_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), font_regular),
        ("FONTNAME", (0, 0), (-1, 0), font_bold),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3498db")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("ALIGN", (-1, 1), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f9f9f9")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    elems.append(daily_table)

    # ── Project breakdown ─────────────────────────────────────────────────────
    if data["projects"]:
        elems.append(Paragraph("สรุปตามโครงการ", section_style))
        proj_data = [["โครงการ", "จำนวนวัน"]]
        for p in data["projects"]:
            proj_data.append([p["name"], f"{p['days']} วัน"])
        proj_table = Table(proj_data, colWidths=[120*mm, 50*mm])
        proj_table.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), font_regular),
            ("FONTNAME", (0, 0), (-1, 0), font_bold),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#34495e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("ALIGN", (1, 0), (1, -1), "CENTER"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f9f9f9")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        elems.append(proj_table)

    # ── Leaves ────────────────────────────────────────────────────────────────
    if data["leaves"]:
        elems.append(Paragraph("รายการลา", section_style))
        leave_data = [["วันที่", "เหตุผล"]]
        for lv in data["leaves"]:
            leave_data.append([lv["date"], lv.get("reason", "")])
        leave_table = Table(leave_data, colWidths=[40*mm, 130*mm])
        leave_table.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), font_regular),
            ("FONTNAME", (0, 0), (-1, 0), font_bold),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#9b59b6")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("ALIGN", (0, 0), (-1, 0), "CENTER"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f9f9f9")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        elems.append(leave_table)

    elems.append(Spacer(1, 12))
    elems.append(Paragraph(
        f"<font color='#999999'>สร้างเมื่อ {datetime.now(THAILAND_TZ).strftime('%d/%m/%Y %H:%M')} โดยระบบลงเวลาพนักงาน</font>",
        body_style,
    ))

    doc.build(elems)
    return buf.getvalue()

# ─── Per-employee summary helpers ───────────────────────────────────────────────
def _parse_thai_date(s: str):
    """รูปแบบ 'dd/mm/YYYY' (พ.ศ. หรือ ค.ศ.) → datetime.date หรือ None"""
    try:
        d, m, y = s.split("/")
        d, m, y = int(d), int(m), int(y)
        if y > 2400:  # พ.ศ. → ค.ศ.
            y -= 543
        return datetime(y, m, d).date()
    except Exception:
        return None

def build_employee_summary(name: str, year: int, month: int) -> dict:
    """สรุปข้อมูลพนักงานคนหนึ่งสำหรับเดือนที่ระบุ"""
    att_records = [r for r in get_attendance_records() if r["name"] == name]
    leave_records = [r for r in get_leave_records() if r["name"] == name]

    # filter month
    def in_month(rec):
        d = _parse_thai_date(rec["date"])
        return d and d.year == year and d.month == month

    att_in = [r for r in att_records if in_month(r)]
    leaves_in = [r for r in leave_records if in_month(r)]

    # group attendance by date
    by_date: dict = {}
    for r in att_in:
        by_date.setdefault(r["date"], []).append(r)

    work_days = 0
    late_days = 0
    total_late_minutes = 0
    total_seconds = 0
    total_ot_minutes = 0
    daily = []
    for date_str, recs in sorted(by_date.items(), key=lambda x: _parse_thai_date(x[0]) or datetime.min.date()):
        in_recs  = [r for r in recs if r["type"] == "เข้างาน"]
        out_recs = [r for r in recs if r["type"] == "ออกงาน"]
        in_time  = in_recs[0]["time"] if in_recs else ""
        out_time = out_recs[-1]["time"] if out_recs else ""
        late_min = max((r["late_minutes"] for r in in_recs), default=0)
        if in_recs:
            work_days += 1
            if late_min > 0:
                late_days += 1
                total_late_minutes += late_min
        # ชั่วโมงทำงาน = out - in - พักเที่ยง (ถ้ามีครบ)
        hours = 0.0
        ot_minutes = 0
        if in_time and out_time:
            try:
                ih, im = map(int, in_time.split(":"))
                oh, om = map(int, out_time.split(":"))
                in_min = ih * 60 + im
                out_min = oh * 60 + om
                gross = max(0, out_min - in_min)
                lunch = _lunch_deduction_minutes(in_min, out_min)
                actual_minutes = max(0, gross - lunch)
                hours = actual_minutes / 60
                total_seconds += actual_minutes * 60
                # OT = เข้างานก่อน OT_BEFORE_THRESHOLD + เลิกงานหลัง OT_AFTER_THRESHOLD
                try:
                    ot_before = _hhmm_to_min(OT_BEFORE_THRESHOLD)
                    ot_after  = _hhmm_to_min(OT_AFTER_THRESHOLD)
                    early_ot = max(0, ot_before - in_min)
                    late_ot  = max(0, out_min - ot_after)
                    ot_minutes = early_ot + late_ot
                    total_ot_minutes += ot_minutes
                except Exception:
                    pass
            except Exception:
                pass
        projects = sorted({r["project"] for r in recs if r["project"]})
        daily.append({
            "date": date_str,
            "in_time": in_time,
            "out_time": out_time,
            "late_minutes": late_min,
            "hours": round(hours, 2),
            "ot_minutes": ot_minutes,
            "ot_hours": round(ot_minutes / 60, 2),
            "projects": projects,
            "status": "สาย" if late_min > 0 else ("ปกติ" if in_recs else "-"),
        })

    absent_days = len(leaves_in)
    total_hours = round(total_seconds / 3600, 2)
    total_ot_hours = round(total_ot_minutes / 60, 2)
    total_late_hours = round(total_late_minutes / 60, 2)

    # project breakdown
    proj_counter: dict = {}
    for r in att_in:
        if r["project"] and r["type"] == "เข้างาน":
            proj_counter[r["project"]] = proj_counter.get(r["project"], 0) + 1

    return {
        "name": name,
        "year": year,
        "month": month,
        "summary": {
            "work_days": work_days,
            "late_days": late_days,
            "absent_days": absent_days,
            "total_hours": total_hours,
            "total_ot_hours": total_ot_hours,
            "total_late_minutes": total_late_minutes,
            "total_late_hours": total_late_hours,
        },
        "daily": daily,
        "leaves": leaves_in,
        "projects": [{"name": k, "days": v} for k, v in sorted(proj_counter.items(), key=lambda x: -x[1])],
        "ot_before_threshold": OT_BEFORE_THRESHOLD,
        "ot_after_threshold": OT_AFTER_THRESHOLD,
        "standard_work_hours": STANDARD_WORK_HOURS,  # legacy
        "ot_start_hour": OT_START_HOUR,  # legacy
    }

# ─── Dashboard API ─────────────────────────────────────────────────────────────
@app.get("/api/attendance")
async def api_attendance():
    return {"records": get_monthly_summary()}

@app.get("/api/employees")
async def api_employees():
    """คืนรายชื่อพนักงานทั้งหมด (รวมพ้นสภาพ) + รูป + สถานะ"""
    service = get_sheets_service()
    result = service.spreadsheets().values().get(
        spreadsheetId=SPREADSHEET_ID,
        range="Employees!A2:F",
    ).execute()
    rows = result.get("values", [])
    employees = []
    for r in rows:
        r = (r + [""] * 6)[:6]
        name, _model, _b64, _ts, photo_b64, active_flag = r
        if not name:
            continue
        active = active_flag.strip().lower() != "false"
        employees.append({"name": name, "photo": photo_b64 or "", "active": active})
    return {"employees": employees}

@app.post("/deactivate")
async def deactivate_employee(request: Request):
    """ทำเครื่องหมายพนักงานว่าพ้นสภาพ (active=False)"""
    data = await request.json()
    name = data.get("name", "").strip()
    if not name:
        raise HTTPException(400, "ต้องการ name")
    row = _find_row_by_value("Employees!A2:A", name)
    if not row:
        raise HTTPException(404, f"ไม่พบพนักงาน {name}")
    service = get_sheets_service()
    service.spreadsheets().values().update(
        spreadsheetId=SPREADSHEET_ID,
        range=f"Employees!F{row}",
        valueInputOption="RAW",
        body={"values": [["False"]]},
    ).execute()
    invalidate_employee_cache()
    return {"status": "ok", "message": f"บันทึก {name} พ้นสภาพแล้ว"}

@app.post("/reactivate")
async def reactivate_employee(request: Request):
    """คืนสภาพพนักงาน (active=True)"""
    data = await request.json()
    name = data.get("name", "").strip()
    if not name:
        raise HTTPException(400, "ต้องการ name")
    row = _find_row_by_value("Employees!A2:A", name)
    if not row:
        raise HTTPException(404, f"ไม่พบพนักงาน {name}")
    service = get_sheets_service()
    service.spreadsheets().values().update(
        spreadsheetId=SPREADSHEET_ID,
        range=f"Employees!F{row}",
        valueInputOption="RAW",
        body={"values": [["True"]]},
    ).execute()
    invalidate_employee_cache()
    return {"status": "ok", "message": f"คืนสภาพ {name} แล้ว"}

@app.get("/api/leaves")
async def api_leaves():
    return {"records": get_leave_records()}

@app.get("/api/projects")
async def api_projects():
    return {"projects": load_project_list()}

@app.get("/api/employee/{name}/summary")
async def api_employee_summary(name: str, month: str | None = None):
    """month รูปแบบ YYYY-MM — default = เดือนปัจจุบัน"""
    now = datetime.now(THAILAND_TZ)
    if month:
        try:
            y, m = month.split("-")
            year, mon = int(y), int(m)
        except Exception:
            raise HTTPException(400, "month ต้องเป็นรูปแบบ YYYY-MM")
    else:
        year, mon = now.year, now.month
    return build_employee_summary(name, year, mon)

def _content_disposition(filename: str) -> str:
    """สร้าง Content-Disposition header ที่รองรับ filename ภาษาไทย (RFC 5987)"""
    from urllib.parse import quote
    # ASCII fallback — แทน non-ASCII ด้วย _
    ascii_safe = "".join(c if ord(c) < 128 else "_" for c in filename)
    # UTF-8 percent-encoded version (browser modern จะใช้ตัวนี้)
    utf8_encoded = quote(filename, safe="")
    return f'attachment; filename="{ascii_safe}"; filename*=UTF-8\'\'{utf8_encoded}'

def _filter_by_date_range(records: list, start: str | None, end: str | None) -> list:
    """กรอง records ตามช่วง start/end (YYYY-MM-DD) — ถ้า None = ไม่กรอง"""
    if not start and not end:
        return records
    start_d = datetime.strptime(start, "%Y-%m-%d").date() if start else None
    end_d = datetime.strptime(end, "%Y-%m-%d").date() if end else None
    out = []
    for r in records:
        d = _parse_thai_date(r["date"])
        if not d:
            continue
        if start_d and d < start_d:
            continue
        if end_d and d > end_d:
            continue
        out.append(r)
    return out

def _records_to_csv(records: list) -> bytes:
    """แปลง records list เป็น CSV bytes (มี BOM สำหรับ Excel)"""
    headers = ["วันที่", "วัน", "ชื่อพนักงาน", "ประเภท", "เวลา",
               "โครงการ", "สถานะ", "นาทีที่สาย"]
    lines = [",".join(headers)]
    for r in records:
        row = [
            r.get("date", ""), r.get("day", ""), r.get("name", ""),
            r.get("type", ""), r.get("time", ""),
            (r.get("project", "") or "").replace(",", " "),
            r.get("status", "ปกติ") or "ปกติ",
            str(r.get("late_minutes", 0) or 0),
        ]
        lines.append(",".join(row))
    csv_text = "\n".join(lines)
    return ("﻿" + csv_text).encode("utf-8")

@app.get("/api/attendance/export.csv")
async def api_attendance_csv(start: str | None = None, end: str | None = None):
    try:
        records = get_attendance_records()
        records = _filter_by_date_range(records, start, end)
        csv_bytes = _records_to_csv(records)
        fn = f"attendance_{start or 'all'}_{end or 'all'}.csv"
        headers = {"Content-Disposition": _content_disposition(fn)}
        return StreamingResponse(io.BytesIO(csv_bytes), media_type="text/csv; charset=utf-8", headers=headers)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, f"Export CSV ผิดพลาด: {e}")

@app.get("/api/employee/{name}/export.csv")
async def api_employee_csv(name: str, start: str | None = None, end: str | None = None):
    try:
        records = [r for r in get_attendance_records() if r["name"] == name]
        records = _filter_by_date_range(records, start, end)
        csv_bytes = _records_to_csv(records)
        fn = f"attendance_{name}_{start or 'all'}_{end or 'all'}.csv"
        headers = {"Content-Disposition": _content_disposition(fn)}
        return StreamingResponse(io.BytesIO(csv_bytes), media_type="text/csv; charset=utf-8", headers=headers)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, f"Export CSV ผิดพลาด: {e}")

@app.get("/api/employee/{name}/report.pdf")
async def api_employee_pdf(name: str, month: str | None = None):
    try:
        now = datetime.now(THAILAND_TZ)
        if month:
            try:
                y, m = month.split("-")
                year, mon = int(y), int(m)
            except Exception:
                raise HTTPException(400, "month ต้องเป็นรูปแบบ YYYY-MM")
        else:
            year, mon = now.year, now.month

        data = build_employee_summary(name, year, mon)
        pdf_bytes = generate_employee_pdf(data)
        fn = f"attendance_{name}_{year}-{mon:02d}.pdf"
        headers = {"Content-Disposition": _content_disposition(fn)}
        return StreamingResponse(io.BytesIO(pdf_bytes), media_type="application/pdf", headers=headers)
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, f"Export PDF ผิดพลาด: {e}")

@app.get("/health")
async def health():
    return {"status": "running", "time": datetime.now(THAILAND_TZ).isoformat()}

@app.get("/debug/storage")
async def debug_storage():
    """ตรวจสอบ storage — ใช้ Google Sheets แทน volume แล้ว"""
    info = {
        "storage_backend": "Google Sheets",
        "spreadsheet_id_set": bool(SPREADSHEET_ID),
    }
    try:
        db = load_employee_db()
        info["employee_count"] = len(db)
        info["employee_names"] = list(db.keys())
    except Exception as e:
        info["employee_error"] = str(e)
    try:
        m = load_user_map()
        info["user_map_count"] = len(m)
    except Exception as e:
        info["user_map_error"] = str(e)
    try:
        info["projects"] = load_project_list()
    except Exception as e:
        info["projects_error"] = str(e)
    return info

@app.get("/")
async def root():
    """เสิร์ฟ dashboard.html ที่ root URL — พนักงานเปิด URL นี้ใช้ได้เลย"""
    dashboard_path = os.path.join(os.path.dirname(__file__), "dashboard.html")
    if os.path.exists(dashboard_path):
        return FileResponse(dashboard_path, media_type="text/html")
    return {"message": "LINE Attendance System is running ✅ (dashboard.html ไม่พบ)"}

@app.get("/api/info")
async def api_info():
    """Endpoint ทดแทน root เก่า — ใช้เช็ค service status"""
    return {"message": "LINE Attendance System is running ✅"}
