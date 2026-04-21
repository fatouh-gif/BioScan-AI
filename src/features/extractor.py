"""
Bio-Scan AI — Feature Extraction Module (Radiomics)
استخراج الخصائص الراديومية والفيزيائية الحيوية من الصور الطبية
باستخدام مكتبة PyRadiomics
"""

import os
import numpy as np
import pandas as pd
import SimpleITK as sitk
from radiomics import featureextractor
from pathlib import Path
from loguru import logger
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif


# إعدادات مستخرج الخصائص الراديومية
RADIOMICS_PARAMS = {
    "imageType": {
        "Original": {},
        "Wavelet": {},
        "LoG": {"sigma": [1.0, 2.0, 3.0]}
    },
    "featureClass": {
        "shape": None,
        "firstorder": None,
        "glcm": None,
        "glrlm": None,
        "glszm": None,
        "gldm": None,
        "ngtdm": None
    },
    "setting": {
        "binWidth": 25,
        "resampledPixelSpacing": None,
        "interpolator": "sitkBSpline",
        "verbose": False
    }
}


class RadiomicsExtractor:
    """
    مستخرج الخصائص الراديومية للصور الطبية.
    يدعم الخصائص: الشكل، الكثافة، الملمس (Shape, Intensity, Texture).
    """

    def __init__(self, params: dict = None):
        self.params = params or RADIOMICS_PARAMS
        self.extractor = featureextractor.RadiomicsFeatureExtractor()
        self.extractor.enableAllFeatures()
        logger.info("✅ تهيئة مستخرج الخصائص الراديومية")

    def extract_from_arrays(
        self,
        image_array: np.ndarray,
        mask_array: np.ndarray
    ) -> dict:
        """
        استخراج الخصائص من مصفوفتي الصورة والقناع (Mask).

        Args:
            image_array: مصفوفة الصورة الطبية
            mask_array: مصفوفة القناع (منطقة الاهتمام ROI)

        Returns:
            قاموس يحتوي على جميع الخصائص المستخرجة
        """
        sitk_image = sitk.GetImageFromArray(image_array.astype(np.float32))
        sitk_mask = sitk.GetImageFromArray(mask_array.astype(np.int32))

        try:
            result = self.extractor.execute(sitk_image, sitk_mask)
            features = {
                k: float(v)
                for k, v in result.items()
                if not k.startswith("diagnostics")
            }
            logger.info(f"✅ تم استخراج {len(features)} خاصية راديومية")
            return features
        except Exception as e:
            logger.error(f"❌ خطأ في استخراج الخصائص: {e}")
            return {}

    def extract_biophysical_features(self, image_array: np.ndarray) -> dict:
        """
        استخراج الخصائص الفيزيائية الحيوية (Biophysical Features):
        - معامل الانتشار (ADC-like)
        - التوحيد (Homogeneity)
        - التباين المحلي (Local Contrast)

        Args:
            image_array: مصفوفة الصورة الطبية

        Returns:
            قاموس الخصائص الفيزيائية الحيوية
        """
        features = {}

        # الوسط الحسابي والانحراف المعياري
        features["bio_mean_intensity"] = float(np.mean(image_array))
        features["bio_std_intensity"] = float(np.std(image_array))

        # التحدب (Kurtosis) والالتواء (Skewness)
        from scipy.stats import kurtosis, skew
        flat = image_array.flatten()
        features["bio_kurtosis"] = float(kurtosis(flat))
        features["bio_skewness"] = float(skew(flat))

        # محاكاة معامل ADC (Apparent Diffusion Coefficient)
        features["bio_adc_proxy"] = float(np.percentile(image_array, 10))

        # نسبة حجم الورم (Tumor Volume Ratio)
        threshold = np.mean(image_array) + 2 * np.std(image_array)
        features["bio_high_intensity_ratio"] = float(
            np.sum(image_array > threshold) / image_array.size
        )

        logger.info(f"✅ تم استخراج {len(features)} خاصية فيزيائية حيوية")
        return features


class FeatureSelector:
    """
    اختيار الخصائص الأكثر أهمية وتقليل الأبعاد (Feature Selection).
    """

    def __init__(self, k: int = 50):
        self.k = k
        self.selector = SelectKBest(score_func=f_classif, k=k)
        self.scaler = StandardScaler()
        self.selected_features = None

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        """
        تدريب أداة الاختيار وتحويل البيانات.

        Args:
            X: DataFrame يحتوي على الخصائص
            y: التسميات (0=طبيعي، 1=ورم)

        Returns:
            مصفوفة الخصائص المختارة بعد التطبيع
        """
        X_scaled = self.scaler.fit_transform(X)
        X_selected = self.selector.fit_transform(X_scaled, y)
        self.selected_features = X.columns[self.selector.get_support()].tolist()
        logger.info(f"✅ تم اختيار {len(self.selected_features)} خاصية من أصل {X.shape[1]}")
        return X_selected

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """تحويل بيانات جديدة باستخدام الأداة المُدرَّبة."""
        X_scaled = self.scaler.transform(X)
        return self.selector.transform(X_scaled)


def build_feature_dataframe(
    image_paths: list,
    mask_paths: list,
    labels: list,
    output_csv: str = None
) -> pd.DataFrame:
    """
    بناء DataFrame للخصائص من قائمة صور وأقنعة.

    Args:
        image_paths: قائمة مسارات الصور الطبية (NIfTI)
        mask_paths: قائمة مسارات الأقنعة
        labels: قائمة التسميات (0 أو 1)
        output_csv: مسار حفظ CSV (اختياري)

    Returns:
        DataFrame يحتوي على جميع الخصائص والتسميات
    """
    extractor = RadiomicsExtractor()
    all_features = []

    for img_path, mask_path, label in zip(image_paths, mask_paths, labels):
        try:
            import nibabel as nib
            image = nib.load(img_path).get_fdata()
            mask = nib.load(mask_path).get_fdata()

            radiomics_feats = extractor.extract_from_arrays(image, mask)
            biophysical_feats = extractor.extract_biophysical_features(image)

            combined = {**radiomics_feats, **biophysical_feats, "label": label}
            all_features.append(combined)
        except Exception as e:
            logger.warning(f"⚠️ تخطي: {img_path} — {e}")

    df = pd.DataFrame(all_features)
    if output_csv:
        df.to_csv(output_csv, index=False)
        logger.success(f"💾 تم حفظ الخصائص: {output_csv} ({len(df)} صف)")
    return df
