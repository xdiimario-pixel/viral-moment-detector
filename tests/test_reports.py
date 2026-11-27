"""Report round-trip. pipeline.py imports the analyzer (OpenCV etc.), so skip where that stack is absent (CI)."""
import pytest

pytest.importorskip("cv2")
pytest.importorskip("psutil")

from viral_detector.config import ViralityTier
from viral_detector.models import ViralMoment
from viral_detector.pipeline import PipelineResult, list_reports, load_report


def test_report_round_trip(tmp_path):
    video = tmp_path / "talk.mp4"
    m = ViralMoment(start_time=5, end_time=20, duration=15, combined_score=72.5, tier=ViralityTier.TIER_A,
                    method_scores={"llm_judge": 80.0}, clip_path=str(tmp_path / "c.mp4"), clip_start=4.0,
                    clip_end=21.0, ai_title="Plan less", ai_hashtags=["#productivity"], ai_reason="Bold claim")
    transcript = [{"start": 5.0, "end": 7.0, "text": "Hi.", "words": [[5.0, 5.5, "Hi."]]}]
    result = PipelineResult(video, [m], transcript, [], {"x": "err"}, {"audio": 1.0}, 12.3,
                            timeline={"step": 0.5, "duration": 20.0, "threshold": 10.0, "values": [1.0, 2.0]})
    path = tmp_path / "talk" / "report.json"
    result.write_report(path)

    back = load_report(path)
    assert back.video_path == video and back.transcript == transcript
    assert back.moments[0].tier == ViralityTier.TIER_A and back.moments[0].ai_hashtags == ["#productivity"]
    assert back.moments[0].clip_start == 4.0 and back.detector_errors == {"x": "err"}
    assert back.timeline["values"] == [1.0, 2.0]
    assert list_reports(tmp_path) == [path] and list_reports(tmp_path / "missing") == []
