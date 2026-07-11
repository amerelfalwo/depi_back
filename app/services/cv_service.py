import cv2
import numpy as np
from ultralytics import YOLO
from app.core.config import settings

class CVService:
    def __init__(self):
        # يتم تحميل الموديل مرة واحدة باستخدام الإعدادات
        self.model = YOLO(settings.MODEL_PATH)
        self.conf = settings.CONFIDENCE_THRESHOLD
        self.imgsz = settings.IMAGE_SIZE

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        # تنفيذ Inference على الصورة
        results = self.model(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)
        annotated_frame = results[0].plot()
        return annotated_frame

# يتم إنشاء نسخة واحدة (Singleton) لتستخدم في كامل التطبيق
cv_service = CVService()
