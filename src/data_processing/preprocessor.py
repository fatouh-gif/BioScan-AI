"""
Bio-Scan AI — Data Processing Module
معالجة الصور الطبية: تحميل DICOM/NIfTI وتنظيفها وتوحيد أبعادها
"""

import os
import numpy as np
import pydicom
import nibabel as nib
import SimpleITK as sitk
from pathlib import Path
from loguru import logger


def load_dicom_series(folder_path: str) -> np.ndarray:
    """
    تحميل سلسلة صور DICOM من مجلد وتحويلها إلى مصفوفة NumPy ثلاثية الأبعاد.

    Args:
        folder_path: المسار إلى مجلد يحتوي على ملفات DICOM

    Returns:
        مصفوفة NumPy ثلاثية الأبعاد (Depth, Height, Width)
    """
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(folder_path)
    if not dicom_names:
        raise ValueError(f"لا توجد ملفات DICOM صالحة في: {folder_path}")
    reader.SetFileNames(dicom_names)
    image = reader.Execute()
    logger.info(f"✅ تم تحميل {len(dicom_names)} شريحة DICOM من: {folder_path}")
    return sitk.GetArrayFromImage(image)


def load_nifti(file_path: str) -> np.ndarray:
    """
    تحميل صورة NIfTI (.nii أو .nii.gz).

    Args:
        file_path: المسار إلى ملف NIfTI

    Returns:
        مصفوفة NumPy ثلاثية الأبعاد
    """
    img = nib.load(file_path)
    data = img.get_fdata()
    logger.info(f"✅ تم تحميل NIfTI: {file_path} | الأبعاد: {data.shape}")
    return data


def normalize_intensity(image: np.ndarray, min_val: float = 0.0, max_val: float = 1.0) -> np.ndarray:
    """
    تطبيع كثافة الصورة إلى نطاق محدد [min_val, max_val].

    Args:
        image: مصفوفة NumPy للصورة
        min_val: الحد الأدنى للنطاق المطلوب
        max_val: الحد الأقصى للنطاق المطلوب

    Returns:
        صورة مطبّعة
    """
    img_min = image.min()
    img_max = image.max()
    if img_max - img_min == 0:
        return np.zeros_like(image)
    normalized = (image - img_min) / (img_max - img_min)
    normalized = normalized * (max_val - min_val) + min_val
    return normalized.astype(np.float32)


def resize_volume(image: np.ndarray, target_shape: tuple = (128, 128, 64)) -> np.ndarray:
    """
    تغيير حجم الصورة الطبية ثلاثية الأبعاد إلى أبعاد موحدة.

    Args:
        image: مصفوفة NumPy ثلاثية الأبعاد
        target_shape: الأبعاد المطلوبة (H, W, D)

    Returns:
        صورة بالأبعاد الجديدة
    """
    sitk_image = sitk.GetImageFromArray(image)
    original_size = sitk_image.GetSize()
    original_spacing = sitk_image.GetSpacing()

    new_spacing = [
        original_spacing[i] * (original_size[i] / target_shape[i])
        for i in range(3)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(target_shape)
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetInterpolator(sitk.sitkLinear)
    resampled = resampler.Execute(sitk_image)

    result = sitk.GetArrayFromImage(resampled)
    logger.info(f"✅ تم تغيير الحجم: {image.shape} → {result.shape}")
    return result


def apply_windowing(image: np.ndarray, window_center: int = 40, window_width: int = 400) -> np.ndarray:
    """
    تطبيق نافذة CT (Windowing) لتحسين التباين.

    Args:
        image: مصفوفة Hounsfield Units (HU)
        window_center: مركز النافذة
        window_width: عرض النافذة

    Returns:
        صورة بعد تطبيق الـ windowing
    """
    lower = window_center - window_width // 2
    upper = window_center + window_width // 2
    windowed = np.clip(image, lower, upper)
    windowed = (windowed - lower) / (upper - lower)
    return windowed.astype(np.float32)


def preprocess_pipeline(input_path: str, output_path: str, modality: str = "CT") -> np.ndarray:
    """
    مسار معالجة بيانات متكامل: تحميل → تطبيع → تغيير الحجم → حفظ.

    Args:
        input_path: مسار الملف أو المجلد المدخل
        output_path: مسار الحفظ (ملف .npy)
        modality: نوع الصورة ("CT" أو "MRI")

    Returns:
        الصورة المعالجة
    """
    # تحميل
    if os.path.isdir(input_path):
        volume = load_dicom_series(input_path)
    else:
        volume = load_nifti(input_path)

    # تطبيق Windowing للـ CT
    if modality == "CT":
        volume = apply_windowing(volume)

    # تطبيع وتوحيد الحجم
    volume = normalize_intensity(volume)
    volume = resize_volume(volume)

    # حفظ
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, volume)
    logger.success(f"💾 تم حفظ الصورة المعالجة: {output_path}")
    return volume
