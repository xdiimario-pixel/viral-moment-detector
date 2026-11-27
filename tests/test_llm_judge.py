import json

import pytest

from viral_detector.llm.judge import (
    JudgeCache,
    Judgement,
    TranscriptJudge,
    best_reason,
    build_user_prompt,
    make_windows,
    parse_response,
    window_events,
)
from viral_detector.llm.ollama import OllamaClient, OllamaError


def segments(n=20, length=5.0, words=8):
    return [{"start": i * length, "end": i * length + length - 0.2,
             "text": " ".join(f"w{i}_{k}" for k in range(words)) + "."} for i in range(n)]


# ------------------------------------------------------------------ windows
def test_windows_overlap_and_respect_sentences():
    wins = make_windows(segments(20), window_sec=40, stride_sec=20)
    assert [round(w.start) for w in wins] == [0, 20, 40, 60]
    assert all(w.end - w.start <= 40 for w in wins)
    starts = {s["start"] for s in segments(20)}
    assert all(w.start in starts for w in wins)                 # never mid-sentence
    assert [w.id for w in wins] == list(range(len(wins)))


def test_windows_skip_tiny_text_and_handle_short_transcripts():
    assert make_windows([{"start": 0, "end": 2, "text": "Hi."}]) == []
    one = make_windows(segments(3), window_sec=40, stride_sec=20)
    assert len(one) == 1 and one[0].end == pytest.approx(14.8)


def test_prompt_lists_every_window():
    wins = make_windows(segments(10), window_sec=20, stride_sec=10)
    prompt = build_user_prompt(wins)
    assert all(f"[id {w.id}]" in prompt for w in wins)


# ------------------------------------------------------------------ scoring
def test_judgement_score_weights():
    assert Judgement(10, 10, 10, 10, "").score == pytest.approx(100)
    assert Judgement(hook=0, standalone=10, payoff=10, emotion=0, reason="").score == pytest.approx(60)


def test_parse_response_validates_and_clamps():
    data = {"clips": [
        {"id": 0, "hook": 12, "standalone": 7, "payoff": -3, "emotion": 5, "reason": " ok "},
        {"id": 9, "hook": 5, "standalone": 5, "payoff": 5, "emotion": 5, "reason": "unknown id"},
        {"id": 1, "hook": "bad"},
    ]}
    out = parse_response(data, {0, 1})
    assert list(out) == [0]
    assert (out[0].hook, out[0].payoff, out[0].reason) == (10, 0, "ok")
    assert parse_response("garbage", {0}) == {}


# -------------------------------------------------------------- judge flow
class FakeClient:
    """Rates a window high if it contains the word 'secret'. Can drop ids or fail."""

    def __init__(self, drop_ids=(), fail_batches=False):
        self.calls, self.drop_ids, self.fail_batches = [], set(drop_ids), fail_batches

    def chat_json(self, model, system, user, schema, options=None, keep_alive="5m"):
        ids = [int(part.split("]")[0]) for part in user.split("[id ")[1:]]
        self.calls.append(ids)
        if self.fail_batches and len(ids) > 1:
            raise OllamaError("boom")
        clips = []
        for wid in ids:
            if wid in self.drop_ids and len(ids) > 1:
                continue
            body = user.split(f"[id {wid}]")[1].split("[id ")[0]
            high = "secret" in body
            clips.append({"id": wid, "hook": 9 if high else 2, "standalone": 9 if high else 3,
                          "payoff": 8 if high else 2, "emotion": 7 if high else 1,
                          "reason": "Reveals a secret" if high else "Filler"})
        return {"clips": clips}


def windows_with_secret():
    segs = segments(20)
    segs[9]["text"] = "Here is the secret nobody tells you about planning your week."
    return make_windows(segs, window_sec=40, stride_sec=20)


def test_judge_batches_retries_and_caches(tmp_path):
    wins = windows_with_secret()
    client = FakeClient(drop_ids={1})
    cache = JudgeCache(tmp_path / "cache.json")
    out = TranscriptJudge(client, "m", cache, batch_size=4).judge(wins)
    assert set(out) == {w.id for w in wins}
    assert client.calls == [[0, 1, 2, 3], [1]]                  # batch, then single retry for the dropped id
    assert out[1].reason == "Reveals a secret" and out[0].reason == "Filler"

    client2 = FakeClient()
    again = TranscriptJudge(client2, "m", JudgeCache(tmp_path / "cache.json")).judge(wins)
    assert client2.calls == [] and again[1].score == out[1].score   # fully served from cache
    assert TranscriptJudge(FakeClient(), "other-model", JudgeCache(tmp_path / "cache.json")).cache.get(
        "other-model", wins[0].text) is None                       # cache is per model


def test_judge_survives_failing_batches():
    wins = windows_with_secret()
    client = FakeClient(fail_batches=True)
    out = TranscriptJudge(client, "m", batch_size=4).judge(wins)
    assert set(out) == {w.id for w in wins}                     # every window rescued one by one


# ----------------------------------------------------------- timeline output
def test_window_events_and_best_reason():
    wins = windows_with_secret()
    out = TranscriptJudge(FakeClient(), "m").judge(wins)
    events = window_events(wins, out, step=1.0, min_score=30)
    hot = [t for t, s in events if s > 50]
    assert min(hot) == pytest.approx(wins[1].start) and max(hot) <= wins[2].end
    assert all(s <= 100 for _, s in events)
    reason, score = best_reason(wins, out, 40, 60)
    assert reason == "Reveals a secret" and score > 80
    assert best_reason(wins, {}, 0, 10) is None


# ---------------------------------------------------------- ollama client
def test_check_ready_messages(monkeypatch):
    client = OllamaClient("http://127.0.0.1:9")

    def unreachable(*a, **k):
        raise OllamaError("Ollama not reachable")
    monkeypatch.setattr(client, "_request", unreachable)
    ok, msg = client.check_ready("qwen2.5:3b")
    assert not ok and "Start Ollama" in msg

    monkeypatch.setattr(client, "_request", lambda *a, **k: {"models": [{"name": "qwen2.5:3b"}]})
    assert client.check_ready("qwen2.5:3b")[0]
    ok, msg = client.check_ready("llama3.2")
    assert not ok and "ollama pull llama3.2" in msg


def test_chat_json_parses_structured_reply(monkeypatch):
    client = OllamaClient()
    sent = {}

    def fake(path, payload=None, timeout=None):
        sent.update(payload)
        return {"message": {"content": json.dumps({"clips": []})}}
    monkeypatch.setattr(client, "_request", fake)
    assert client.chat_json("m", "sys", "user", {"type": "object"}) == {"clips": []}
    assert sent["format"] == {"type": "object"} and sent["options"]["temperature"] == 0 and not sent["stream"]

    monkeypatch.setattr(client, "_request", lambda *a, **k: {"message": {"content": "not json"}})
    with pytest.raises(OllamaError):
        client.chat_json("m", "sys", "user", {})
