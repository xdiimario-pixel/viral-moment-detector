"""Visual detectors: motion, scene cuts, facial emotion, objects (YOLO) and CLIP scene understanding."""
import os
import threading
from pathlib import Path

import cv2
import numpy as np

from ..config import DetectionConfig, DetectionMethod
from ..dsp import percentile_scale
from ..models import DetectionResult
from .base import Detector, VisualDetector, cuda_available


class MotionDetector(VisualDetector):
    def __init__(self, config: DetectionConfig):
        super().__init__(config, DetectionMethod.MOTION)

    def analyze(self, video_path: Path, frame_queue=None) -> list[DetectionResult]:
        fast = self.config.processing_mode == "fast"
        prev = None
        values, stamps = [], []
        for gray, _idx, ts in self.frames(video_path, frame_queue):
            if prev is not None and prev.shape == gray.shape:
                if fast:   # cheap frame differencing
                    diff = cv2.absdiff(cv2.GaussianBlur(gray, (5, 5), 0), cv2.GaussianBlur(prev, (5, 5), 0))
                    values.append(float((diff > 25).mean() * 100))
                else:      # dense optical flow
                    flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)  # type: ignore[arg-type]
                    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                    values.append(float(np.mean(mag)))
                stamps.append(ts)
            prev = gray
        if not values:
            return []
        arr = np.array(values)
        if self.config.use_fixed_motion_scaling:
            scores = np.minimum(arr * self.config.motion_fixed_scale, 100.0)
        else:
            abs_ref = self.config.motion_reference_diff if fast else self.config.motion_reference_flow
            scores = percentile_scale(arr, abs_ref=abs_ref)
        return self.cooldown([self.result(ts, float(s)) for ts, s in zip(stamps, scores)
                              if s > self.config.motion_threshold])


class SceneChangeDetector(VisualDetector):
    def __init__(self, config: DetectionConfig):
        super().__init__(config, DetectionMethod.SCENE_CHANGES)

    def analyze(self, video_path: Path, frame_queue=None) -> list[DetectionResult]:
        results, prev_hist = [], None
        for gray, _idx, ts in self.frames(video_path, frame_queue):
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            if prev_hist is not None:
                change = (1 - cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)) * 100
                if change > self.config.scene_change_threshold:
                    results.append(self.result(ts, change))
            prev_hist = hist
        return self.cooldown(results)


class FaceEmotionDetector(VisualDetector):
    EMOTION_WEIGHTS = {"happy": 1.0, "surprise": 0.9, "angry": 0.6, "fear": 0.5,
                       "sad": 0.2, "disgust": 0.1, "neutral": 0.1}

    def __init__(self, config: DetectionConfig):
        super().__init__(config, DetectionMethod.FACE_EMOTION)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")  # type: ignore[attr-defined]
        self.face_cascade = None if cascade.empty() else cascade

    @staticmethod
    def _largest_face_crop(frame: np.ndarray, faces) -> np.ndarray:
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        m = int(0.2 * max(w, h))   # include some forehead/chin, emotion models expect it
        H, W = frame.shape[:2]
        crop = frame[max(0, y - m): min(H, y + h + m), max(0, x - m): min(W, x + w + m)]
        return cv2.resize(crop, (112, 112))

    def analyze(self, video_path: Path, frame_queue=None) -> list[DetectionResult]:
        """Two phases so the shared frame stream never waits on TensorFlow:
        1. while frames stream: fast OpenCV face detection, keep a small crop of the largest face
           (TensorFlow/DeepFace imports in a background thread meanwhile);
        2. afterwards: emotion model on the crops only (~30 ms each vs ~180 ms on full frames).
        Videos without faces never load TensorFlow at all."""
        if self.face_cascade is None:
            raise RuntimeError("OpenCV face cascade not found")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")      # silence TensorFlow start-up noise
        os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
        loader: dict = {}

        def preload():
            try:
                from deepface import DeepFace
                loader["DeepFace"] = DeepFace
            except Exception as e:   # reported after the stream, so the stream is never interrupted
                loader["error"] = e

        crops: list[tuple[float, np.ndarray]] = []
        preload_thread = None
        for frame, _idx, ts in self.frames(video_path, frame_queue):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
            if len(faces):
                crops.append((ts, self._largest_face_crop(frame, faces)))
                if preload_thread is None:
                    preload_thread = threading.Thread(target=preload, name="DeepFacePreload", daemon=True)
                    preload_thread.start()
        if not crops:
            self.logger.info("No faces found")
            return []
        preload_thread.join()
        if "error" in loader:
            raise loader["error"]
        deepface = loader["DeepFace"]

        results, failures = [], 0
        for ts, crop in crops:
            try:
                analysis = deepface.analyze(crop, actions=["emotion"], enforce_detection=False,
                                            detector_backend="skip")
            except Exception as e:
                failures += 1
                if failures <= 3:
                    self.logger.debug(f"DeepFace failed at {ts:.1f}s: {e}")
                continue
            data = analysis[0] if isinstance(analysis, list) and analysis else analysis
            if not isinstance(data, dict):
                continue
            dominant, scores = data.get("dominant_emotion"), data.get("emotion") or {}
            if not dominant or not scores:
                continue
            raw = float(scores.get(dominant, 0.0))
            score = raw * self.EMOTION_WEIGHTS.get(dominant.lower(), 0.1)
            if score > 25.0:
                results.append(self.result(ts, score, raw / 100))
        if failures:
            self.logger.warning(f"DeepFace failed on {failures}/{len(crops)} faces")
        return self.cooldown(results)


class ObjectDetector(VisualDetector):
    _model = None
    _lock = threading.Lock()
    # COCO class id -> how "clip-worthy" it is. person, bird, cat, dog, car, motorcycle, cup, banana, apple, ball
    VIRAL_WEIGHTS = {0: 0.8, 14: 0.9, 15: 1.0, 16: 1.0, 2: 0.6, 3: 0.6, 41: 0.5, 46: 0.7, 47: 0.7, 32: 0.6}
    BATCH = 16

    def __init__(self, config: DetectionConfig):
        super().__init__(config, DetectionMethod.OBJECT_DETECTION)

    def _load_model(self):
        with ObjectDetector._lock:
            if ObjectDetector._model is None:
                from ultralytics import YOLO
                ObjectDetector._model = YOLO("yolov8n.pt")
                self.logger.info("YOLOv8n loaded")
        return ObjectDetector._model

    def _score(self, res) -> float:
        if res.boxes is None or len(res.boxes) == 0:
            return 0.0
        cls, conf = res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy()
        return max(c * self.VIRAL_WEIGHTS.get(int(k), 0.2) * 100 for k, c in zip(cls, conf))

    def analyze(self, video_path: Path, frame_queue=None) -> list[DetectionResult]:
        model = self._load_model()
        device = 0 if self.config.use_gpu and cuda_available() else "cpu"
        results, frames, stamps = [], [], []

        def flush():
            if not frames:
                return
            with ObjectDetector._lock:   # one model shared across threads
                preds = model(frames, verbose=False, device=device)
            for ts, res in zip(stamps, preds):
                score = self._score(res)
                if score > 25.0:
                    results.append(self.result(ts, score))
            frames.clear()
            stamps.clear()

        for frame, _idx, ts in self.frames(video_path, frame_queue):
            frames.append(frame)
            stamps.append(ts)
            if len(frames) >= self.BATCH:
                flush()
        flush()
        return self.cooldown(results)


class VideoUnderstandingDetector(Detector):
    """Zero-shot CLIP: how strongly sampled frames match 'viral' scene prompts (full mode)."""
    _model = None
    _processor = None
    _lock = threading.Lock()
    PROMPTS = ["funny moment", "emotional crying scene", "argument or fight",
               "surprising shocking moment", "high action movement", "crowd reaction"]

    def __init__(self, config: DetectionConfig):
        super().__init__(config, DetectionMethod.VIDEO_UNDERSTANDING)

    def _load(self):
        with VideoUnderstandingDetector._lock:
            if VideoUnderstandingDetector._model is None:
                from transformers import CLIPModel, CLIPProcessor
                VideoUnderstandingDetector._processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
                if self.config.use_gpu and cuda_available():
                    model = model.to("cuda")
                VideoUnderstandingDetector._model = model.eval()
        return VideoUnderstandingDetector._model, VideoUnderstandingDetector._processor

    def analyze(self, video_path: Path) -> list[DetectionResult]:
        import torch
        from PIL import Image
        model, processor = self._load()
        device = next(model.parameters()).device
        cap = cv2.VideoCapture(str(Path(video_path).resolve()))
        results: list[DetectionResult] = []
        try:
            if not cap.isOpened():
                return []
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            interval = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // max(1, self.config.clip_max_frames))
            images, stamps, idx = [], [], 0

            def flush():
                if not images:
                    return
                inputs = processor(text=self.PROMPTS, images=images, return_tensors="pt", padding=True)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                with torch.no_grad():
                    probs = model(**inputs).logits_per_image.softmax(dim=1)
                for ts, p in zip(stamps, probs):
                    best = float(p.max().cpu().item())
                    if best * 100 > 30.0:
                        results.append(self.result(ts, best * 100, best))
                images.clear()
                stamps.clear()

            while True:
                if idx % interval == 0:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    small = cv2.resize(frame, (224, max(1, int(frame.shape[0] * 224 / frame.shape[1]))))
                    images.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
                    stamps.append(idx / fps)
                    if len(images) >= self.config.clip_batch_size:
                        flush()
                elif not cap.grab():
                    break
                idx += 1
            flush()
        finally:
            cap.release()
        return self.cooldown(results)
