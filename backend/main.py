import logging
from PIL import Image
import re
import sqlite3
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi.staticfiles import StaticFiles
from fastapi import Query, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

import config
import factcheck
import db
from model import ModelLoadError
from predictor import InvalidImageError, PredictionError, Predictor
from schemas import ErrorResponse, HealthResponse, PredictionResponse, RootResponse
from security import create_token, decode_token, hash_password, verify_password

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("fakenews.api")

UPLOAD_DIR = Path(__file__).with_name("uploads")
EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def _banner(lines: list) -> None:
    bar = "=" * 40
    print("\n".join([bar, config.API_TITLE, bar, *lines, bar]))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create the database, then load the model ONCE at startup. The server still
    starts if loading fails, so /health can explain exactly what is missing."""
    db.init_db()
    UPLOAD_DIR.mkdir(exist_ok=True)

    app.state.predictor = None
    app.state.load_error = None
    try:
        predictor = Predictor()
        predictor.load()
        app.state.predictor = predictor
        _banner([
            f"Device: {config.DEVICE}",
            f"Model: {config.ARCHITECTURE_NAME}",
            f"Variant: {config.VARIANT}",
            f"Classes: {config.NUM_CLASSES}",
            f"Database: {db.DB_PATH.name}",
            "Model loaded successfully",
        ])
    except ModelLoadError as exc:
        app.state.load_error = str(exc)
        logger.error("MODEL LOADING FAILED:\n%s", exc)
    except Exception as exc:
        app.state.load_error = f"Unexpected error while loading the model: {exc}"
        logger.exception("MODEL LOADING FAILED")
    yield


app = FastAPI(title=config.API_TITLE, description=config.API_DESCRIPTION,
              version=config.API_VERSION, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


# ---------------------------------------------------------------- auth
class SignupRequest(BaseModel):
    name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


bearer = HTTPBearer(auto_error=False)


def current_user(creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer)):
    """Dependency: reject any request that does not carry a valid login token."""
    if creds is None:
        raise HTTPException(401, "Please log in to continue.")
    user_id = decode_token(creds.credentials)
    user = db.get_user_by_id(user_id) if user_id else None
    if user is None:
        raise HTTPException(401, "Your session has expired. Please log in again.")
    return user


def _auth_response(user) -> dict:
    return {
        "token": create_token(user["user_id"]),
        "user": {"name": user["name"], "email": user["email"]},
    }


@app.post("/signup", status_code=201)
def signup(body: SignupRequest):
    name, email = body.name.strip(), body.email.strip().lower()
    if len(name) < 2:
        raise HTTPException(400, "Enter your full name.")
    if not EMAIL_RE.match(email):
        raise HTTPException(400, "Enter a valid email address.")
    if len(body.password) < 8:
        raise HTTPException(400, "Use a password with at least 8 characters.")
    try:
        user_id = db.create_user(name, email, hash_password(body.password))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "An account with this email already exists. Log in instead.")
    return _auth_response(db.get_user_by_id(user_id))


@app.post("/login")
def login(body: LoginRequest):
    user = db.get_user_by_email(body.email.strip().lower())
    if user is None or not verify_password(body.password, user["password_hash"]):
        raise HTTPException(401, "Incorrect email or password.")
    return _auth_response(user)


@app.get("/me")
def me(user=Depends(current_user)):
    return {"name": user["name"], "email": user["email"]}


@app.get("/analytics")
def analytics(days: int = Query(0, ge=0, le=365), user=Depends(current_user)):
    return db.analytics(user["user_id"], days)


@app.get("/history")
def history(user=Depends(current_user), limit: int = Query(50, ge=1, le=50),
            before: Optional[int] = Query(None, ge=1, le=9223372036854775807)):
    rows = db.list_history(user["user_id"], limit + 1, before)
    return {"items": rows[:limit], "next_before": rows[limit-1]["news_id"] if len(rows)>limit else None}


def remove_history(user_id, news_id):
    count, images = db.delete_history(user_id, news_id)
    if news_id is not None and not count:
        raise HTTPException(404, "Prediction not found.")
    failures = 0
    for name in images:
        if not re.fullmatch(r"[0-9a-f]{32}\.(jpg|jpeg|png|webp)", name):
            failures += 1
            continue
        try:
            (UPLOAD_DIR / name).unlink(missing_ok=True)
        except OSError:
            logger.exception("Could not remove a deleted prediction's image")
            failures += 1
    return {"deleted": count, "image_cleanup_failures": failures}


@app.delete("/history/{news_id}")
def delete_prediction(news_id: int, user=Depends(current_user)):
    if not 1 <= news_id <= 9223372036854775807:
        raise HTTPException(404, "Prediction not found.")
    return remove_history(user["user_id"], news_id)


@app.delete("/history")
def clear_history(user=Depends(current_user)):
    return remove_history(user["user_id"], None)


@app.get("/history/{news_id}/image")
def history_image(news_id: int, user=Depends(current_user)):
    image_name = db.get_history_image(user["user_id"], news_id)
    if not image_name:
        raise HTTPException(404, "Analysis image not found.")

    # History records are user-scoped above; also constrain the stored filename
    # to the uploads directory in case the database is edited or corrupted.
    if Path(image_name).name != image_name:
        raise HTTPException(404, "Analysis image not found.")
    image_path = (UPLOAD_DIR / image_name).resolve()
    try:
        image_path.relative_to(UPLOAD_DIR.resolve())
    except ValueError:
        raise HTTPException(404, "Analysis image not found.")
    if not image_path.is_file():
        raise HTTPException(404, "Analysis image not found.")
    # Older records may have an extension that differs from the decoded upload.
    try:
        with Image.open(image_path) as stored:
            mime = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}.get(stored.format)
    except (OSError, ValueError, Image.DecompressionBombError):
        mime = None
    if not mime:
        raise HTTPException(404, "Analysis image unavailable.")
    return FileResponse(image_path, media_type=mime, headers={"Cache-Control": "private, no-store"})


# ---------------------------------------------------------------- public info
@app.get("/", response_model=RootResponse)
def root():
    return {"status": "running", "message": config.API_TITLE}


class ReviewRequest(BaseModel):
    source: str = "factly"
    query: str


@app.post("/fact-check")
def fact_check(body: ReviewRequest, user=Depends(current_user)):
    query = body.query.strip()
    if not 3 <= len(query) <= 180:
        raise HTTPException(400, "Use 3 to 180 characters for the search.")
    if body.source not in factcheck.OPTIONS:
        raise HTTPException(400, "Unknown fact-check publisher.")
    return factcheck.search(query, body.source)


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    loaded = request.app.state.predictor is not None
    return {
        "status": "healthy" if loaded else "unhealthy",
        "model_loaded": loaded,
        "calibrated_news": loaded and getattr(getattr(request.app.state.predictor, "ensemble", None), "calibrated", None) is not None,
        "news_revision": loaded and getattr(getattr(request.app.state.predictor, "ensemble", None), "revision", None) is not None,
        "external_adapter": loaded and getattr(getattr(request.app.state.predictor, "ensemble", None), "adapter", None) is not None,
        "variant": request.app.state.predictor.variant if loaded else None,
        "device": str(config.DEVICE),
        "architecture": config.ARCHITECTURE_NAME,
        "num_classes": config.NUM_CLASSES,
        "detail": None if loaded else request.app.state.load_error,
    }


# ---------------------------------------------------------------- prediction (login required)
@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={400: {"model": ErrorResponse}, 401: {"model": ErrorResponse},
               413: {"model": ErrorResponse}, 500: {"model": ErrorResponse},
               503: {"model": ErrorResponse}},
)
async def predict(
    request: Request,
    explain_result: bool = Form(False),
    text: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
    user=Depends(current_user),
):
    predictor: Optional[Predictor] = request.app.state.predictor
    if predictor is None:
        raise HTTPException(503, "The model is not loaded. Open /health for the reason.")

    # ---- validate text ----
    if text is None or not text.strip():
        raise HTTPException(400, "Text is required.")
    if len(text) > config.MAX_TEXT_CHARS:
        raise HTTPException(400, f"Text is too long (maximum {config.MAX_TEXT_CHARS} characters).")

    # ---- validate image ----
    if image is None or not image.filename:
        raise HTTPException(400, "An image file is required.")
    suffix = Path(image.filename).suffix.lower()
    if suffix not in config.ALLOWED_EXTENSIONS:
        raise HTTPException(400, "Unsupported image type. Allowed: jpg, jpeg, png, webp.")
    data = await image.read(config.MAX_IMAGE_BYTES + 1)
    if not data:
        raise HTTPException(400, "The uploaded image is empty.")
    if len(data) > config.MAX_IMAGE_BYTES:
        raise HTTPException(413, f"Image is too large (maximum {config.MAX_IMAGE_BYTES // 1024 // 1024} MB).")

    # ---- predict (CPU-heavy, so run it off the event loop) ----
    try:
        result = await run_in_threadpool(predictor.predict, text, data, explain_result)
    except InvalidImageError as exc:
        raise HTTPException(400, str(exc))
    except PredictionError:
        raise HTTPException(500, "Prediction failed. See the server log for details.")

    result["warning_threshold"] = 0.65
    result["low_confidence"] = result["confidence"] < result["warning_threshold"]
    result["history_saved"] = await run_in_threadpool(
        save_history, user["user_id"], text.strip(), suffix, data, result
    )
    return result


def save_history(user_id, text, suffix, data, result):
    path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    try:
        path.write_bytes(data)
        db.save_analysis(user_id, text, path.name, result)
        return True
    except Exception:
        logger.exception("Could not save prediction history")
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.exception("Could not remove unrecorded upload")
        return False


frontend = config.BASE_DIR.parent / "frontend"
if frontend.is_dir():
    app.mount("/app", StaticFiles(directory=frontend, html=True), name="frontend")
