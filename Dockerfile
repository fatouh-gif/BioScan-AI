# Bio-Scan AI — Dockerfile
# حاوية Docker للنشر على الخوادم

FROM python:3.11-slim

LABEL maintainer="Bio-Scan AI Team"
LABEL description="Early Tumor Detection using Biophysical Radiomics"

# متغيرات البيئة
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_HOME=/app

WORKDIR $APP_HOME

# تثبيت تبعيات النظام
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libglib2.0-0 libsm6 libxrender1 libxext6 \
    libgl1-mesa-glx ffmpeg && \
    rm -rf /var/lib/apt/lists/*

# تثبيت تبعيات Python
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# نسخ الكود
COPY src/ ./src/
COPY api/ ./api/
COPY models_saved/ ./models_saved/

# إنشاء مجلدات البيانات
RUN mkdir -p data/raw data/processed

# الـ Port
EXPOSE 8000

# تشغيل الـ API
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
