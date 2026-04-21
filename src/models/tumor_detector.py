"""
Bio-Scan AI — AI Models Module
نماذج الذكاء الاصطناعي للكشف المبكر عن الأورام:
1. نموذج Random Forest (Radiomics-based)
2. نموذج 3D CNN (Image-based Deep Learning)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, roc_auc_score,
    classification_report, confusion_matrix
)
from sklearn.model_selection import cross_val_score
from loguru import logger
import pickle
import os


# ========================================================
# PART 1: نماذج الآلة التقليدية (Machine Learning)
# ========================================================

class RadiomicsClassifier:
    """
    نموذج تصنيف بالخصائص الراديومية باستخدام Random Forest + Gradient Boosting.
    مناسب للكشف الأولي عن الأورام من الخصائص المستخرجة.
    """

    def __init__(self, model_type: str = "random_forest"):
        """
        Args:
            model_type: نوع النموذج ("random_forest", "gradient_boosting", "svm")
        """
        if model_type == "random_forest":
            self.model = RandomForestClassifier(
                n_estimators=300,
                max_depth=15,
                min_samples_split=5,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        elif model_type == "gradient_boosting":
            self.model = GradientBoostingClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                random_state=42
            )
        elif model_type == "svm":
            self.model = SVC(
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                random_state=42
            )
        else:
            raise ValueError(f"نوع النموذج غير مدعوم: {model_type}")

        self.model_type = model_type
        logger.info(f"✅ تهيئة نموذج: {model_type}")

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> dict:
        """
        تدريب النموذج وتقييمه بالتحقق التقاطعي.

        Returns:
            قاموس نتائج التدريب
        """
        self.model.fit(X_train, y_train)
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=5, scoring="roc_auc")
        results = {
            "cv_auc_mean": float(cv_scores.mean()),
            "cv_auc_std": float(cv_scores.std())
        }
        logger.success(f"✅ AUC (CV-5): {results['cv_auc_mean']:.4f} ± {results['cv_auc_std']:.4f}")
        return results

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        تقييم النموذج على بيانات الاختبار.

        Returns:
            قاموس مقاييس الأداء
        """
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]

        results = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "auc_roc": float(roc_auc_score(y_test, y_prob)),
            "report": classification_report(y_test, y_pred, output_dict=True),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()
        }
        logger.info(f"📊 Accuracy: {results['accuracy']:.4f} | AUC-ROC: {results['auc_roc']:.4f}")
        return results

    def predict(self, X: np.ndarray) -> tuple:
        """
        التنبؤ على بيانات جديدة.

        Returns:
            (التسميات، الاحتمالات)
        """
        labels = self.model.predict(X)
        probs = self.model.predict_proba(X)[:, 1]
        return labels, probs

    def save(self, path: str):
        """حفظ النموذج على القرص."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.model, f)
        logger.success(f"💾 تم حفظ النموذج: {path}")

    def load(self, path: str):
        """تحميل النموذج من القرص."""
        with open(path, "rb") as f:
            self.model = pickle.load(f)
        logger.info(f"✅ تم تحميل النموذج: {path}")


# ========================================================
# PART 2: نموذج 3D CNN (Deep Learning)
# ========================================================

class MedicalDataset(Dataset):
    """
    Dataset لتحميل الصور الطبية ثلاثية الأبعاد لـ PyTorch.
    """

    def __init__(self, image_paths: list, labels: list, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = np.load(self.image_paths[idx]).astype(np.float32)
        # إضافة بُعد القناة (Channel)
        image = np.expand_dims(image, axis=0)
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return torch.tensor(image, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


class TumorDetector3DCNN(nn.Module):
    """
    شبكة عصبية ثلاثية الأبعاد للكشف عن الأورام في الصور الطبية.
    بنية: Encoder → Global Average Pooling → Fully Connected
    """

    def __init__(self, num_classes: int = 2, in_channels: int = 1):
        super(TumorDetector3DCNN, self).__init__()

        # Block 1
        self.conv_block1 = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2)
        )

        # Block 2
        self.conv_block2 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2)
        )

        # Block 3
        self.conv_block3 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.Conv3d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2)
        )

        # Block 4 (Attention)
        self.conv_block4 = nn.Sequential(
            nn.Conv3d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.Dropout3d(0.3),
            nn.AdaptiveAvgPool3d(1)
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.conv_block4(x)
        x = self.classifier(x)
        return x


class DeepLearningTrainer:
    """
    مدرّب نموذج التعلم العميق ثلاثي الأبعاد.
    """

    def __init__(self, model: nn.Module, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        logger.info(f"✅ النموذج يعمل على: {self.device}")

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 50,
        lr: float = 1e-4,
        save_path: str = None
    ) -> dict:
        """
        تدريب نموذج التعلم العميق.

        Returns:
            قاموس سجلات التدريب
        """
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss()

        history = {"train_loss": [], "val_loss": [], "val_auc": []}
        best_val_auc = 0.0

        for epoch in range(epochs):
            # التدريب
            self.model.train()
            train_loss = 0.0
            for images, labels in train_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            train_loss /= len(train_loader)

            # التحقق
            val_loss, val_auc = self._validate(val_loader, criterion)
            scheduler.step()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_auc"].append(val_auc)

            logger.info(
                f"Epoch [{epoch+1}/{epochs}] | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val AUC: {val_auc:.4f}"
            )

            # حفظ أفضل نموذج
            if val_auc > best_val_auc and save_path:
                best_val_auc = val_auc
                torch.save(self.model.state_dict(), save_path)
                logger.success(f"💾 أفضل نموذج محفوظ (AUC={val_auc:.4f}): {save_path}")

        return history

    def _validate(self, val_loader: DataLoader, criterion) -> tuple:
        """التحقق من أداء النموذج على بيانات التحقق."""
        self.model.eval()
        val_loss = 0.0
        all_labels = []
        all_probs = []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                probs = torch.softmax(outputs, dim=1)[:, 1]
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        val_loss /= len(val_loader)
        try:
            val_auc = roc_auc_score(all_labels, all_probs)
        except Exception:
            val_auc = 0.0

        return val_loss, val_auc

    def predict(self, image: np.ndarray) -> dict:
        """
        التنبؤ على صورة واحدة.

        Args:
            image: مصفوفة NumPy (H, W, D)

        Returns:
            قاموس النتيجة (الفئة والاحتمال)
        """
        self.model.eval()
        tensor = torch.tensor(
            image[np.newaxis, np.newaxis, ...], dtype=torch.float32
        ).to(self.device)

        with torch.no_grad():
            output = self.model(tensor)
            probs = torch.softmax(output, dim=1).cpu().numpy()[0]

        return {
            "class": int(np.argmax(probs)),
            "probability_normal": float(probs[0]),
            "probability_tumor": float(probs[1]),
            "label": "ورم محتمل" if np.argmax(probs) == 1 else "طبيعي"
        }
