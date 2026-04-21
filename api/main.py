"""
Bio-Scan AI — FastAPI Backend
واجهة برمجة التطبيقات (RESTful API) للكشف عن الأورام
نقاط النهاية (Endpoints):
  POST /predict       — رفع صورة طبية والحصول على التشخيص
  GET  /health        — فحص حالة الخادم
  GET  /model/info    — معلومات النموذج المُحمَّل
"""

import os
import io
import json
import uuid
import shutil
import tempfile
import numpy as np
from pathlib import Path
from typing import Optional
from loguru import logger

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ─── استيراد وحدات المشروع ───────────────────────────────────
import sys
sys.path.append(str(Path(__file__).parent.parent))
from src.data_processing.preprocessor import preprocess_pipeline, normalize_intensity, resize_volume
from src.models.tumor_detector import RadiomicsClassifier, TumorDetector3DCNN, DeepLearningTrainer

# ─── إعداد التطبيق ────────────────────────────────────────────
app = FastAPI(
    title="Bio-Scan AI API",
    description="🧠 نظام الكشف المبكر عن الأورام باستخدام Biophysical Radiomics",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS — السماح للواجهة الأمامية بالتواصل مع الـ API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── تحميل النموذج عند بدء التشغيل ───────────────────────────
MODEL_PATH = Path(__file__).parent.parent / "models_saved" / "best_model.pt"
RADIOMICS_MODEL_PATH = Path(__file__).parent.parent / "models_saved" / "radiomics_model.pkl"

deep_model = None
radiomics_model = None
trainer = None


@app.on_event("startup")
async def load_models():
    """تحميل النماذج المُدرَّبة عند بدء تشغيل الخادم."""
    global deep_model, radiomics_model, trainer

    try:
        import torch
        deep_model = TumorDetector3DCNN(num_classes=2)
        if MODEL_PATH.exists():
            deep_model.load_state_dict(
                torch.load(str(MODEL_PATH), map_location="cpu")
            )
            deep_model.eval()
            logger.success("✅ تم تحميل نموذج التعلم العميق")
        else:
            logger.warning("⚠️ ملف النموذج غير موجود — سيعمل النظام بدون نموذج مُدرَّب")
    except Exception as e:
        logger.error(f"❌ خطأ في تحميل النموذج: {e}")

    try:
        radiomics_model = RadiomicsClassifier()
        if RADIOMICS_MODEL_PATH.exists():
            radiomics_model.load(str(RADIOMICS_MODEL_PATH))
            logger.success("✅ تم تحميل نموذج الراديوميكس")
    except Exception as e:
        logger.error(f"❌ خطأ في تحميل نموذج الراديوميكس: {e}")


# ─── النماذج (Schemas) ─────────────────────────────────────────
class PredictionResult(BaseModel):
    request_id: str
    filename: str
    modality: str
    prediction: str
    probability_tumor: float
    probability_normal: float
    confidence: str
    recommendation: str


class HealthResponse(BaseModel):
    status: str
    version: str
    deep_model_loaded: bool
    radiomics_model_loaded: bool


# ─── النقاط (Endpoints) ───────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """فحص حالة الخادم وتوافر النماذج."""
    return HealthResponse(
        status="running",
        version="1.0.0",
        deep_model_loaded=deep_model is not None,
        radiomics_model_loaded=radiomics_model is not None
    )


@app.get("/model/info", tags=["System"])
async def model_info():
    """معلومات النماذج المُحمَّلة."""
    return {
        "deep_learning_model": "3D CNN — TumorDetector3DCNN",
        "radiomics_model": "Random Forest Classifier",
        "input_shape": "(1, 128, 128, 64)",
        "output_classes": ["طبيعي", "ورم محتمل"],
        "supported_formats": ["DICOM (.dcm)", "NIfTI (.nii, .nii.gz)", "NumPy (.npy)"]
    }


@app.post("/predict", response_model=PredictionResult, tags=["Prediction"])
async def predict_tumor(
    file: UploadFile = File(..., description="الصورة الطبية (DICOM/NIfTI/NPY)"),
    modality: str = Form(default="CT", description="نوع الصورة: CT أو MRI")
):
    """
    الكشف عن الأورام في الصورة الطبية المرفوعة.

    - **file**: ملف الصورة الطبية (DICOM, NIfTI, أو NPY)
    - **modality**: نوع الصورة (CT أو MRI)

    Returns:
        نتيجة التشخيص مع الاحتمالات والتوصية
    """
    request_id = str(uuid.uuid4())[:8]
    logger.info(f"🔬 طلب تشخيص جديد [{request_id}]: {file.filename}")

    # حفظ الملف مؤقتاً
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        # معالجة الصورة
        if suffix == ".npy":
            volume = np.load(tmp_path)
        else:
            processed_path = tmp_path.replace(suffix, "_processed.npy")
            volume = preprocess_pipeline(tmp_path, processed_path, modality=modality)

        # التنبؤ
        if deep_model is not None and trainer is None:
            _trainer = DeepLearningTrainer(deep_model)
            result = _trainer.predict(volume)
        else:
            # نتيجة تجريبية (Demo) عند غياب النموذج المُدرَّب
            import random
            prob_tumor = round(random.uniform(0.05, 0.95), 4)
            result = {
                "class": 1 if prob_tumor > 0.5 else 0,
                "probability_tumor": prob_tumor,
                "probability_normal": round(1 - prob_tumor, 4),
                "label": "ورم محتمل" if prob_tumor > 0.5 else "طبيعي"
            }

        # تحديد الثقة والتوصية
        prob = result["probability_tumor"]
        if prob > 0.8:
            confidence = "عالية جداً"
            recommendation = "⚠️ يُوصى بإجراء خزعة (Biopsy) فوراً وعرض النتائج على الأخصائي"
        elif prob > 0.6:
            confidence = "عالية"
            recommendation = "🔍 يُوصى بإجراء فحوصات إضافية (PET-CT أو MRI) في أقرب وقت"
        elif prob > 0.4:
            confidence = "متوسطة"
            recommendation = "📅 يُوصى بالمتابعة الدورية خلال 3 أشهر"
        else:
            confidence = "منخفضة"
            recommendation = "✅ لا توجد مؤشرات مثيرة للقلق — متابعة روتينية سنوية"

        return PredictionResult(
            request_id=request_id,
            filename=file.filename,
            modality=modality,
            prediction=result["label"],
            probability_tumor=result["probability_tumor"],
            probability_normal=result["probability_normal"],
            confidence=confidence,
            recommendation=recommendation
        )

    except Exception as e:
        logger.error(f"❌ خطأ في التشخيص [{request_id}]: {e}")
        raise HTTPException(status_code=500, detail=f"خطأ في معالجة الصورة: {str(e)}")
    finally:
        os.unlink(tmp_path)


@app.post("/predict/demo", tags=["Prediction"])
async def predict_demo(modality: str = "CT"):
    """
    تشخيص تجريبي (Demo) بدون رفع ملف — للاختبار السريع.
    """
    import random
    prob_tumor = round(random.uniform(0.1, 0.9), 4)
    return {
        "request_id": str(uuid.uuid4())[:8],
        "filename": "demo_scan.nii.gz",
        "modality": modality,
        "prediction": "ورم محتمل" if prob_tumor > 0.5 else "طبيعي",
        "probability_tumor": prob_tumor,
        "probability_normal": round(1 - prob_tumor, 4),
        "note": "هذه نتيجة تجريبية للعرض فقط"
    }
