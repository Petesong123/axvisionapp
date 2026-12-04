from __future__ import annotations

import hashlib
import json
import logging
import re
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Annotated, Literal

import httpx
import joblib
import numpy as np
from docx import Document
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from app.ml.preprocessing import PREPROCESSING_VERSION, extract_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEPLOYMENT_DIR = PROJECT_ROOT / "deployment"
MODEL_PATH = DEPLOYMENT_DIR / "model.joblib"
SAMPLES_PATH = DEPLOYMENT_DIR / "samples.json"
SAMPLES_DIR = DEPLOYMENT_DIR / "samples"
PREPROCESSING_COPY = DEPLOYMENT_DIR / "preprocessing.py"
PREPROCESSING_SOURCE = Path(__file__).parent / "ml" / "preprocessing.py"
STATIC_DIR = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)
EDUCATIONAL_NOTICE = (
    "이 결과는 KolektorSDD 금속 표면 데이터 기반 교육용 모델의 출력입니다. "
    "임의 제품의 품질·안전·출하 적합성을 보증하지 않습니다."
)
logger = logging.getLogger("uvicorn.error")


class InspectionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    predicted_label: Literal[0, 1]
    defect_score: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)


class ReportDraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    result: InspectionResult
    product_name: str = Field(default="", max_length=120)
    note: str = Field(default="", max_length=1200)


class ReportDraftResponse(BaseModel):
    source: Literal["practice", "gemini"]
    draft_text: str
    model_name: str | None = None


class ReportDownloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    result: InspectionResult
    product_name: str = Field(default="", max_length=120)
    note: str = Field(default="", max_length=1200)
    draft_text: str = Field(min_length=1, max_length=12000)
    source: Literal["practice", "gemini"]
    reviewed: bool


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model_bundle() -> dict[str, object]:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Trained model is missing. Run `python -m scripts.train_model` first."
        )
    if not PREPROCESSING_COPY.is_file() or not PREPROCESSING_SOURCE.is_file():
        raise FileNotFoundError("The versioned preprocessing source is missing.")

    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict):
        raise ValueError("The model artifact has an invalid structure.")
    if bundle.get("preprocessing_version") != PREPROCESSING_VERSION:
        raise ValueError("The model and active preprocessing versions do not match.")

    expected_hash = bundle.get("preprocessing_sha256")
    current_hash = _file_sha256(PREPROCESSING_SOURCE)
    saved_hash = _file_sha256(PREPROCESSING_COPY)
    if not isinstance(expected_hash, str) or expected_hash != current_hash:
        raise ValueError("The model artifact does not match the active preprocessing code.")
    if expected_hash != saved_hash:
        raise ValueError("The saved preprocessing source does not match the model artifact.")
    return bundle


def load_sample_manifest() -> dict[str, dict[str, object]]:
    if not SAMPLES_PATH.is_file():
        return {}
    payload = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
    entries = payload.get("samples")
    if not isinstance(entries, list):
        raise ValueError("The deployment sample manifest has an invalid structure.")

    manifest: dict[str, dict[str, object]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("The deployment sample manifest contains an invalid entry.")
        sample_id = entry.get("id")
        filename = entry.get("filename")
        reference_label = entry.get("reference_label")
        if (
            not isinstance(sample_id, str)
            or not re.fullmatch(r"sample-\d{2}", sample_id)
            or filename != f"{sample_id}.jpg"
            or reference_label not in (0, 1)
            or not (SAMPLES_DIR / filename).is_file()
        ):
            raise ValueError("The deployment sample manifest contains an unsafe entry.")
        manifest[sample_id] = entry
    return manifest


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.model_bundle = None
    application.state.model_error = None
    application.state.sample_manifest = {}
    try:
        application.state.model_bundle = load_model_bundle()
    except FileNotFoundError as error:
        application.state.model_error = str(error)
        logger.warning("%s", error)
    except Exception:
        application.state.model_error = "Model loading failed; inspect the server console."
        logger.exception("Could not load the model bundle.")

    try:
        application.state.sample_manifest = load_sample_manifest()
    except Exception:
        application.state.model_error = (
            application.state.model_error or "Sample loading failed; inspect the server console."
        )
        logger.exception("Could not load the deployment sample manifest.")
    yield


app = FastAPI(
    title="KolektorSDD 교육용 검사",
    description=EDUCATIONAL_NOTICE,
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, object]:
    ready = app.state.model_bundle is not None
    return {
        "ready": ready,
        "model_version": (
            app.state.model_bundle.get("model_version") if ready else None
        ),
        "message": None if ready else app.state.model_error,
    }


@app.get("/api/samples")
async def list_samples() -> dict[str, list[dict[str, str]]]:
    samples = [
        {"id": sample_id, "name": f"시험 샘플 {index:02d}"}
        for index, sample_id in enumerate(sorted(app.state.sample_manifest), start=1)
    ]
    return {"samples": samples}


@app.get("/api/samples/{sample_id}/image")
async def sample_image(sample_id: str) -> FileResponse:
    entry = app.state.sample_manifest.get(sample_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="시험 샘플을 찾을 수 없습니다.")
    image_path = SAMPLES_DIR / str(entry["filename"])
    return FileResponse(image_path, media_type="image/jpeg")


def _decode_upload(image_bytes: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise HTTPException(
                    status_code=415,
                    detail="JPG, PNG, WEBP 이미지 파일만 사용할 수 있습니다.",
                )
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="이미지 해상도는 4천만 픽셀 이하만 사용할 수 있습니다.",
                )
            image.load()
            return image.copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(status_code=400, detail="이미지 파일을 읽을 수 없습니다.") from error


def _predict(application: FastAPI, image: Image.Image) -> tuple[int, float, float]:
    bundle = application.state.model_bundle
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail=application.state.model_error or "학습 모델을 사용할 수 없습니다.",
        )
    model = bundle.get("model")
    threshold = bundle.get("threshold")
    if not isinstance(threshold, (float, int)) or not 0 <= threshold <= 1:
        raise HTTPException(status_code=503, detail="모델 임계값 설정이 올바르지 않습니다.")
    features = extract_features(image).reshape(1, -1)
    classes = np.asarray(model.classes_)
    defect_positions = np.flatnonzero(classes == 1)
    if defect_positions.size != 1:
        raise HTTPException(status_code=503, detail="모델의 불량 클래스 설정이 올바르지 않습니다.")
    defect_score = float(model.predict_proba(features)[0, int(defect_positions[0])])
    predicted_label = int(defect_score >= float(threshold))
    return predicted_label, defect_score, float(threshold)


@app.post("/api/predict")
async def predict(
    file: Annotated[UploadFile | None, File()] = None,
    sample_id: Annotated[str | None, Form()] = None,
) -> dict[str, object]:
    if (file is None) == (sample_id is None):
        raise HTTPException(
            status_code=400,
            detail="사진을 업로드하거나 시험 샘플 하나를 선택해 주세요.",
        )

    sample_reference_label: int | None = None
    if sample_id is not None:
        entry = app.state.sample_manifest.get(sample_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="시험 샘플을 찾을 수 없습니다.")
        sample_path = SAMPLES_DIR / str(entry["filename"])
        image_bytes = sample_path.read_bytes()
        sample_reference_label = int(entry["reference_label"])
    else:
        assert file is not None
        image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(image_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="이미지는 12 MB 이하만 업로드할 수 있습니다.")

    image = _decode_upload(image_bytes)
    predicted_label, defect_score, threshold = _predict(app, image)
    return {
        "predicted_label": predicted_label,
        "label_text": "불량" if predicted_label == 1 else "정상",
        "defect_score": defect_score,
        "threshold": threshold,
        "score_note": "분류기 점수(0~1)이며 정확도나 보정된 실제 불량 확률이 아닙니다.",
        "sample_reference_label": sample_reference_label,
        "model_version": app.state.model_bundle["model_version"],
        "educational_notice": EDUCATIONAL_NOTICE,
    }


def _clean_user_text(value: str) -> str:
    return "".join(character for character in value if character in "\n\t" or ord(character) >= 32).strip()


def _practice_draft(request: ReportDraftRequest) -> str:
    product = _clean_user_text(request.product_name) or "미입력"
    note = _clean_user_text(request.note) or "없음"
    result_text = "불량(1)" if request.result.predicted_label == 1 else "정상(0)"
    return (
        "연습용 보고 초안 — Gemini AI가 생성한 내용이 아닙니다.\n\n"
        f"제품명: {product}\n"
        f"검사 판정: {result_text}\n"
        f"불량 클래스 모델 점수: {request.result.defect_score:.4f} "
        "(정확도 또는 보정된 실제 불량 확률이 아님)\n"
        f"판정 임계값: {request.result.threshold:.4f}\n"
        f"메모: {note}\n\n"
        "검토 항목: 촬영 조건과 검사 대상이 학습 데이터와 유사한지 확인하고, "
        "필요한 경우 담당자가 별도 기준으로 재검사하십시오.\n\n"
        f"고지: {EDUCATIONAL_NOTICE}"
    )


async def _gemini_draft(request: ReportDraftRequest, api_key: str) -> str:
    user_data = {
        "inspection_result": {
            "predicted_label": request.result.predicted_label,
            "label_text": "불량" if request.result.predicted_label == 1 else "정상",
            "defect_model_score": request.result.defect_score,
            "decision_threshold": request.result.threshold,
        },
        "product_name": _clean_user_text(request.product_name),
        "user_note": _clean_user_text(request.note),
    }
    prompt = (
        "다음 JSON 필드만 근거로 한국어 검사 보고서 초안을 작성하세요. "
        "모델 점수는 정확도나 보정된 실제 불량 확률이 아니므로 확률로 부르지 마세요. "
        "교육용 모델 결과이며 제품 품질을 보증하지 않는다는 고지를 포함하세요. "
        "검사 결과를 임의로 바꾸거나 안전·출하 적합성을 단정하지 말고, "
        "사람이 검토할 수 있는 초안임을 밝혀 주세요.\n\n"
        f"{json.dumps(user_data, ensure_ascii=False)}"
    )
    body = {
        "systemInstruction": {
            "parts": [{"text": "당신은 제조 현장 검사 기록의 초안을 작성합니다. " + EDUCATIONAL_NOTICE}]
        },
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": 900},
    }
    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            response = await client.post(
                GEMINI_URL,
                headers={"x-goog-api-key": api_key},
                json=body,
            )
            response.raise_for_status()
    except httpx.TimeoutException as error:
        raise HTTPException(
            status_code=502,
            detail="Gemini 요청 시간이 초과되었습니다.",
        ) from None
    except httpx.HTTPStatusError as error:
        status = error.response.status_code
        if status == 429:
            raise HTTPException(
                status_code=429,
                detail="Gemini 요청 한도에 도달했습니다. AI Studio의 프로젝트별 한도를 확인해 주세요.",
            ) from None
        raise HTTPException(
            status_code=502,
            detail=f"Gemini 요청이 실패했습니다(HTTP {status}). API 키, 권한, 모델명을 확인해 주세요.",
        ) from None
    except httpx.RequestError as error:
        raise HTTPException(
            status_code=502,
            detail="Gemini 서버에 연결하지 못했습니다. 네트워크 상태를 확인해 주세요.",
        ) from None

    try:
        response_payload = response.json()
        candidates = response_payload.get("candidates", [])
        parts = candidates[0]["content"]["parts"]
        draft = "\n".join(
            part["text"] for part in parts if isinstance(part.get("text"), str)
        ).strip()
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise HTTPException(
            status_code=502,
            detail="Gemini가 읽을 수 있는 보고서 초안을 반환하지 않았습니다.",
        ) from error
    if not draft:
        raise HTTPException(
            status_code=502,
            detail="Gemini가 빈 보고서 초안을 반환했습니다.",
        )
    return draft


@app.post("/api/report/draft", response_model=ReportDraftResponse)
async def create_report_draft(
    request: ReportDraftRequest,
    api_key: Annotated[str | None, Header(alias="X-Gemini-API-Key")] = None,
) -> ReportDraftResponse:
    if api_key is None or not api_key.strip():
        return ReportDraftResponse(source="practice", draft_text=_practice_draft(request))
    draft = await _gemini_draft(request, api_key.strip())
    return ReportDraftResponse(
        source="gemini",
        draft_text=draft,
        model_name=GEMINI_MODEL,
    )


@app.post("/api/report/docx")
async def download_report(request: ReportDownloadRequest) -> StreamingResponse:
    if not request.reviewed:
        raise HTTPException(
            status_code=400,
            detail="Word 다운로드 전에 초안을 검토했음을 확인해 주세요.",
        )

    document = Document()
    document.add_heading("금속 표면 검사 보고 초안", level=0)
    document.add_paragraph(EDUCATIONAL_NOTICE)
    document.add_heading("검사 결과", level=1)
    document.add_paragraph(f"제품명: {_clean_user_text(request.product_name) or '미입력'}")
    document.add_paragraph(
        "판정: 불량(1)" if request.result.predicted_label == 1 else "판정: 정상(0)"
    )
    document.add_paragraph(
        f"불량 클래스 점수: {request.result.defect_score:.4f} "
        "(정확도 또는 보정된 실제 불량 확률이 아님)"
    )
    document.add_paragraph(f"판정 임계값: {request.result.threshold:.4f}")
    document.add_paragraph(
        "초안 유형: "
        + ("Gemini 생성 후 사용자 검토" if request.source == "gemini" else "로컬 연습 초안")
    )
    document.add_heading("검토한 보고 내용", level=1)
    for line in request.draft_text.splitlines():
        document.add_paragraph(line)
    note = _clean_user_text(request.note)
    if note:
        document.add_heading("사용자 메모", level=1)
        document.add_paragraph(note)
    document.add_paragraph(EDUCATIONAL_NOTICE)

    output = BytesIO()
    document.save(output)
    output.seek(0)
    return StreamingResponse(
        output,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": 'attachment; filename="inspection-report.docx"'},
    )
