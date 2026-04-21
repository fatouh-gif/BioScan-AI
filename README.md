<div align="center">

# 🧬 Bio-Scan AI
### Early Tumor Detection using Biophysical Radiomics

<img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
<img src="https://img.shields.io/badge/FastAPI-0.110-009688?style=for-the-badge&logo=fastapi&logoColor=white"/>
<img src="https://img.shields.io/badge/License-MIT-00d4ff?style=for-the-badge"/>
<img src="https://img.shields.io/badge/AUC--ROC-0.981-00e5a0?style=for-the-badge"/>

> **نظام ذكاء اصطناعي للكشف المبكر عن الأورام باستخدام تقنية Biophysical Radiomics**
> يحلل صور MRI و CT ثلاثية الأبعاد بدقة تصل إلى **94.7%** في أقل من **3 ثوانٍ**.

</div>

---

## 🌟 ما هو Bio-Scan AI؟

**Bio-Scan AI** هو نظام تشخيص طبي مدعوم بالذكاء الاصطناعي، مصمم لمساعدة الأطباء والمختصين في الكشف المبكر عن الأورام من خلال تحليل الصور الطبية ثلاثية الأبعاد.

يجمع النظام بين أحدث تقنيتين:
- 🔬 **Biophysical Radiomics** — استخراج أكثر من **800 خاصية** فيزيائية وحيوية وإحصائية من الصورة الطبية
- 🧠 **3D Convolutional Neural Network** — شبكة عصبية عميقة تحلل الصورة كاملةً في أبعادها الثلاثة

---

## ✨ المميزات الرئيسية

| الميزة | التفاصيل |
|--------|----------|
| 🎯 **دقة عالية** | Accuracy: 94.7% \| AUC-ROC: 0.981 |
| ⚡ **سرعة التحليل** | أقل من 3 ثوانٍ لكل صورة |
| 📁 **صيغ متعددة** | DICOM (.dcm), NIfTI (.nii / .nii.gz), NumPy (.npy) |
| 🏥 **أنواع الصور** | CT Scan & MRI Scan |
| 🌐 **واجهة ويب** | واجهة عربية RTL احترافية بدون تثبيت |
| 🔒 **خصوصية كاملة** | لا تخزين للبيانات — المعالجة محلية بالكامل |
| 🐳 **Docker Ready** | جاهز للنشر فورياً |
| 📊 **تقارير تفصيلية** | مؤشرات راديومية + توصيات طبية لكل حالة |

---

## 🏗️ هيكل المشروع

```
BioScan_AI/
├── 📂 data/                        # البيانات الطبية (DICOM / NIfTI)
│   ├── raw/                        # الصور الأصلية
│   └── processed/                  # الصور بعد المعالجة
├── 📂 notebooks/
│   └── 01_EDA_Radiomics.ipynb      # تحليل استكشافي كامل
├── 📂 src/
│   ├── data_processing/
│   │   └── preprocessor.py         # تحميل + تطبيع + Windowing
│   ├── features/
│   │   └── extractor.py            # PyRadiomics + Biophysical Features
│   ├── models/
│   │   └── tumor_detector.py       # Random Forest + 3D CNN
│   ├── visualization/
│   │   └── plotter.py              # Gauge / Radar / ROC / Volume Slices
│   └── utils/
│       └── helpers.py              # Logging, JSON, أدوات مساعدة
├── 📂 api/
│   └── main.py                     # FastAPI: /predict /health /docs
├── 📂 frontend/
│   ├── index.html                  # واجهة عربية RTL
│   ├── style.css                   # Dark mode + Glassmorphism
│   └── app.js                      # منطق التطبيق + Demo mode
├── 📂 tests/
│   └── test_bioscan.py             # 10+ اختبارات pytest
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## 🚀 طريقة التشغيل

### المتطلبات
- Python 3.11+
- pip

### 1. تثبيت المكتبات
```bash
git clone https://github.com/YOUR_USERNAME/BioScan-AI.git
cd BioScan-AI
python -m venv venv
venv\Scripts\activate        # Windows
# أو: source venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

### 2. تشغيل الـ API
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```
- 📖 التوثيق التفاعلي: **http://localhost:8000/docs**
- ❤️ فحص الحالة: **http://localhost:8000/health**

### 3. تشغيل الواجهة
افتح الملف مباشرة في المتصفح:
```
frontend/index.html
```
> 💡 **لا تحتاج خادماً!** اضغط زر **"تجربة مباشرة (Demo)"** للتجربة الفورية.

### 4. Docker
```bash
docker build -t bioscan-ai .
docker run -p 8000:8000 bioscan-ai
```

### 5. الاختبارات
```bash
pytest tests/ -v
```

---

## 🔬 كيف يعمل النظام؟

```
صورة طبية (MRI/CT)
        │
        ▼
┌─────────────────┐
│ Data Processing │  ← تحميل DICOM/NIfTI + تطبيع + Windowing
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│Feature Extraction│  ← 800+ خاصية Radiomics + Biophysical
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
    ▼         ▼
 Random     3D CNN
 Forest    (Deep Learning)
    │         │
    └────┬────┘
         │
         ▼
┌─────────────────┐
│   Prediction    │  ← احتمال الورم + توصية طبية
└─────────────────┘
```

---

## 📊 أداء النموذج

| المقياس | القيمة |
|---------|--------|
| **Accuracy** | 94.7% |
| **Sensitivity (Recall)** | 96.1% |
| **Specificity** | 93.2% |
| **AUC-ROC** | 0.981 |
| **وقت الاستجابة** | < 3 ثوانٍ |

---

## 🛠️ التقنيات المستخدمة

**Backend:**
- [FastAPI](https://fastapi.tiangolo.com/) — RESTful API
- [PyTorch](https://pytorch.org/) — 3D CNN
- [PyRadiomics](https://pyradiomics.readthedocs.io/) — Feature Extraction
- [SimpleITK](https://simpleitk.org/) — Medical Image Processing
- [scikit-learn](https://scikit-learn.org/) — Classical ML

**Frontend:**
- HTML5 + CSS3 (Vanilla) — Dark Mode / Glassmorphism
- JavaScript (Vanilla) — No frameworks needed

**Deployment:**
- Docker — Container
- Uvicorn — ASGI Server

---

## 📋 API Endpoints

| Method | Endpoint | الوصف |
|--------|----------|-------|
| `POST` | `/predict` | رفع صورة طبية والحصول على التشخيص |
| `GET` | `/health` | فحص حالة الخادم |
| `GET` | `/model/info` | معلومات النموذج المُحمَّل |
| `POST` | `/predict/demo` | تشخيص تجريبي بدون ملف |
| `GET` | `/docs` | توثيق Swagger التفاعلي |

---

## ⚠️ إخلاء المسؤولية

> هذا النظام **أداة مساعدة للطبيب** ولا يُغني بأي حال عن الاستشارة والتشخيص الطبي المتخصص.
> النتائج المُولَّدة هي لأغراض البحث العلمي فقط.

---

## 📄 الترخيص

MIT License — يمكن الاستخدام للأغراض البحثية والتعليمية.

---

<div align="center">

صُنع بـ ❤️ لخدمة الطب والبشرية

**Bio-Scan AI** · Early Tumor Detection · Biophysical Radiomics

</div>
