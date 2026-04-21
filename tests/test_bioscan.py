"""
Bio-Scan AI — Unit Tests
اختبارات شاملة لجميع وحدات النظام
"""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


# ═══════════════════════════════════════════
# اختبارات معالجة البيانات
# ═══════════════════════════════════════════
class TestDataProcessing:
    """اختبارات وحدة معالجة الصور الطبية."""

    def test_normalize_intensity_basic(self):
        """يتحقق من أن التطبيع ينتج قيماً بين 0 و1."""
        from src.data_processing.preprocessor import normalize_intensity
        arr = np.array([0.0, 50.0, 100.0, 200.0])
        result = normalize_intensity(arr)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_normalize_intensity_constant(self):
        """صورة ثابتة القيم يجب أن تُنتج أصفاراً."""
        from src.data_processing.preprocessor import normalize_intensity
        arr = np.ones((10, 10)) * 42.0
        result = normalize_intensity(arr)
        assert np.all(result == 0.0)

    def test_apply_windowing(self):
        """يتحقق من أن الـ windowing يحصر القيم في [0,1]."""
        from src.data_processing.preprocessor import apply_windowing
        arr = np.linspace(-1000, 3000, 1000)
        result = apply_windowing(arr)
        assert result.min() >= 0.0
        assert result.max() <= 1.0


# ═══════════════════════════════════════════
# اختبارات استخراج الخصائص
# ═══════════════════════════════════════════
class TestFeatureExtraction:
    """اختبارات وحدة استخراج الخصائص الراديومية."""

    def test_biophysical_features_keys(self):
        """يتحقق من وجود جميع مفاتيح الخصائص الفيزيائية الحيوية."""
        from src.features.extractor import RadiomicsExtractor
        extractor = RadiomicsExtractor()
        image = np.random.rand(32, 32, 16).astype(np.float32)
        feats = extractor.extract_biophysical_features(image)
        expected_keys = [
            'bio_mean_intensity', 'bio_std_intensity',
            'bio_kurtosis', 'bio_skewness',
            'bio_adc_proxy', 'bio_high_intensity_ratio'
        ]
        for key in expected_keys:
            assert key in feats, f"مفتاح مفقود: {key}"

    def test_biophysical_features_types(self):
        """يتحقق من أن جميع الخصائص أرقام عائمة."""
        from src.features.extractor import RadiomicsExtractor
        extractor = RadiomicsExtractor()
        image = np.random.rand(20, 20, 10).astype(np.float32)
        feats = extractor.extract_biophysical_features(image)
        for k, v in feats.items():
            assert isinstance(v, float), f"نوع بيانات خاطئ للمفتاح {k}: {type(v)}"

    def test_high_intensity_ratio_range(self):
        """يتحقق من أن نسبة الكثافة العالية في النطاق [0,1]."""
        from src.features.extractor import RadiomicsExtractor
        extractor = RadiomicsExtractor()
        image = np.random.rand(30, 30, 15).astype(np.float32)
        feats = extractor.extract_biophysical_features(image)
        assert 0.0 <= feats['bio_high_intensity_ratio'] <= 1.0


# ═══════════════════════════════════════════
# اختبارات نموذج الذكاء الاصطناعي
# ═══════════════════════════════════════════
class TestAIModels:
    """اختبارات نماذج التعلم الآلي والتعلم العميق."""

    def test_random_forest_train_predict(self):
        """يتحقق من أن نموذج Random Forest يتدرب ويتنبأ بشكل صحيح."""
        from src.models.tumor_detector import RadiomicsClassifier
        clf = RadiomicsClassifier(model_type='random_forest')
        X = np.random.rand(50, 20)
        y = np.array([0] * 25 + [1] * 25)
        clf.train(X, y)
        preds, probs = clf.predict(X[:5])
        assert len(preds) == 5
        assert len(probs) == 5
        assert all(p in [0, 1] for p in preds)
        assert all(0 <= p <= 1 for p in probs)

    def test_random_forest_evaluate(self):
        """يتحقق من أن التقييم يُرجع المفاتيح الصحيحة."""
        from src.models.tumor_detector import RadiomicsClassifier
        clf = RadiomicsClassifier(model_type='random_forest')
        X = np.random.rand(60, 15)
        y = np.array([0] * 30 + [1] * 30)
        clf.train(X[:50], y[:50])
        results = clf.evaluate(X[50:], y[50:])
        assert 'accuracy' in results
        assert 'auc_roc' in results
        assert 0.0 <= results['accuracy'] <= 1.0

    def test_3d_cnn_forward_pass(self):
        """يتحقق من أن الـ 3D CNN تعالج مدخلاً صحيحاً."""
        import torch
        from src.models.tumor_detector import TumorDetector3DCNN
        model = TumorDetector3DCNN(num_classes=2)
        model.eval()
        dummy = torch.randn(1, 1, 32, 32, 16)
        with torch.no_grad():
            out = model(dummy)
        assert out.shape == (1, 2), f"شكل المخرج غير صحيح: {out.shape}"

    def test_3d_cnn_output_classes(self):
        """يتحقق من عدد الفئات في مخرج الـ CNN."""
        import torch
        from src.models.tumor_detector import TumorDetector3DCNN
        for n_classes in [2, 3]:
            model = TumorDetector3DCNN(num_classes=n_classes)
            dummy = torch.randn(2, 1, 32, 32, 16)
            out = model(dummy)
            assert out.shape[1] == n_classes


# ═══════════════════════════════════════════
# اختبارات API
# ═══════════════════════════════════════════
class TestAPI:
    """اختبارات نقاط نهاية الـ FastAPI."""

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from api.main import app
        return TestClient(app)

    def test_health_endpoint(self, client):
        """يتحقق من أن نقطة /health تعمل وتُرجع 200."""
        resp = client.get('/health')
        assert resp.status_code == 200
        data = resp.json()
        assert data['status'] == 'running'
        assert 'version' in data

    def test_model_info_endpoint(self, client):
        """يتحقق من نقطة /model/info."""
        resp = client.get('/model/info')
        assert resp.status_code == 200
        data = resp.json()
        assert 'supported_formats' in data

    def test_predict_demo_endpoint(self, client):
        """يتحقق من نقطة /predict/demo."""
        resp = client.post('/predict/demo', params={'modality': 'MRI'})
        assert resp.status_code == 200
        data = resp.json()
        assert 'probability_tumor' in data
        assert 0.0 <= data['probability_tumor'] <= 1.0
