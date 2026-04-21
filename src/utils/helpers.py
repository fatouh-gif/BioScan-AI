"""
Bio-Scan AI — Utilities Module
دوال مساعدة عامة: تسجيل، تحويل، إدارة ملفات النماذج
"""

import os
import json
import hashlib
import datetime
from pathlib import Path
from loguru import logger


# ─── إعداد نظام التسجيل (Logging) ──────────────────────────
def setup_logger(log_dir: str = "logs", level: str = "INFO"):
    """
    إعداد نظام تسجيل احترافي باستخدام Loguru.

    Args:
        log_dir: مجلد ملفات السجل
        level:   مستوى التسجيل (DEBUG, INFO, WARNING, ERROR)
    """
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(
        log_dir,
        f"bioscan_{datetime.date.today().strftime('%Y%m%d')}.log"
    )
    logger.add(
        log_file,
        rotation="10 MB",
        retention="30 days",
        compression="zip",
        level=level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
        encoding="utf-8"
    )
    logger.info("✅ تم تهيئة نظام التسجيل")


# ─── إدارة الملفات والنماذج ─────────────────────────────────
def get_file_hash(file_path: str) -> str:
    """
    حساب تجزئة SHA256 لملف (للتحقق من سلامة البيانات).

    Args:
        file_path: مسار الملف

    Returns:
        سلسلة نصية تمثل الـ Hash
    """
    sha256 = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            sha256.update(chunk)
    return sha256.hexdigest()


def save_results_json(results: dict, output_path: str):
    """
    حفظ نتائج التشخيص كملف JSON منسق.

    Args:
        results:     قاموس النتائج
        output_path: مسار الحفظ
    """
    results['timestamp'] = datetime.datetime.now().isoformat()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.success(f"💾 تم حفظ النتائج: {output_path}")


def load_results_json(path: str) -> dict:
    """
    تحميل نتائج التشخيص من ملف JSON.

    Args:
        path: مسار الملف

    Returns:
        قاموس النتائج
    """
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def ensure_dir(path: str) -> str:
    """إنشاء المجلد إذا لم يكن موجوداً."""
    os.makedirs(path, exist_ok=True)
    return path


# ─── تحويل البيانات ──────────────────────────────────────────
def softmax(logits: list) -> list:
    """
    تطبيق دالة Softmax على قائمة من القيم.

    Args:
        logits: قائمة الأرقام

    Returns:
        قائمة الاحتمالات (مجموعها = 1)
    """
    import math
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def format_duration(seconds: float) -> str:
    """
    تحويل عدد الثواني إلى صيغة قابلة للقراءة.

    Args:
        seconds: عدد الثواني

    Returns:
        نص مثل "2م 35ث" أو "1.3ث"
    """
    if seconds < 60:
        return f"{seconds:.1f}ث"
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins}م {secs}ث"


def get_model_summary(model) -> dict:
    """
    استخراج ملخص نموذج PyTorch (عدد المعاملات، الأبعاد).

    Args:
        model: نموذج nn.Module

    Returns:
        قاموس يحتوي على معلومات النموذج
    """
    try:
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return {
            "total_params": total,
            "trainable_params": trainable,
            "non_trainable_params": total - trainable,
            "total_params_M": round(total / 1e6, 2)
        }
    except Exception:
        return {}


# ─── تشغيل مباشر للاختبار ────────────────────────────────────
if __name__ == "__main__":
    setup_logger()
    logger.info("تجربة وحدة الأدوات المساعدة")
    print(format_duration(125.7))
    print(softmax([2.0, 1.0, 0.1]))
