"""LLM re-scoring of top moments with Phi-3-mini (full mode only; heavy)."""
import json
import re
from pathlib import Path

from ..config import DetectionConfig, DetectionMethod
from ..models import DetectionResult
from .base import Detector, cuda_available


class NarrativeAnalysisDetector(Detector):
    MODEL_ID = "microsoft/Phi-3-mini-4k-instruct"

    def __init__(self, config: DetectionConfig):
        super().__init__(config, DetectionMethod.NARRATIVE_ANALYSIS)
        self.model = None
        self.tokenizer = None
        self._load_model()

    def _load_model(self):
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_ID)
            if self.config.use_gpu and cuda_available():
                import torch
                from transformers import BitsAndBytesConfig
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.MODEL_ID, device_map="auto", torch_dtype=torch.float16,
                    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16))
            else:
                self.model = AutoModelForCausalLM.from_pretrained(self.MODEL_ID, device_map="cpu")
            self.logger.info("Phi-3-mini loaded")
        except Exception as e:
            self.logger.error(f"Narrative model unavailable, skipping narrative analysis: {e}")
            self.model = self.tokenizer = None

    def analyze(self, video_path: Path) -> list[DetectionResult]:
        return []   # works per moment, see analyze_moment

    def analyze_moment(self, transcript_text: str) -> float:
        if self.model is None or self.tokenizer is None:
            return 0.0
        import torch
        messages = [{"role": "user", "content":
                     "Rate how engaging this video transcript excerpt would be as a standalone short clip. "
                     'Reply with only JSON like {"score": <0-100>, "reason": "<short>"}.\n\n'
                     f"Transcript: {transcript_text}"}]
        try:
            ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                     return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                out = self.model.generate(ids, max_new_tokens=60, do_sample=False)
            reply = self.tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
            match = re.search(r"\{.*?\}", reply, re.DOTALL)
            if match:
                return max(0.0, min(float(json.loads(match.group())["score"]), 100.0))
        except Exception as e:
            self.logger.debug(f"Narrative analysis failed: {e}")
        return 0.0
