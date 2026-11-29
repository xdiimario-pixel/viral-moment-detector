from viral_detector.llm.judge import JudgeCache, TranscriptJudge, clean_hashtag, matches_language, parse_copy


def test_clean_hashtag():
    assert clean_hashtag("#Productivity Tips!") == "#productivitytips"
    assert clean_hashtag("مهارات") == "#مهارات"          # non-English hashtags survive
    assert clean_hashtag("  # ") == ""


def test_parse_copy_validates():
    data = {"clips": [
        {"id": 0, "title": '  "Plan less,  get more done"  ', "hashtags": ["#Productivity", "productivity",
                                                                          "time management", "#a", "#b", "#c"]},
        {"id": 1, "title": "", "hashtags": ["#x"]},              # empty title -> dropped
        {"id": 7, "title": "unknown id", "hashtags": []},
    ]}
    out = parse_copy(data, {0, 1})
    assert list(out) == [0]
    assert out[0].title == "Plan less, get more done"
    assert out[0].hashtags == ["#productivity", "#timemanagement", "#a", "#b", "#c"]   # deduped, max 5


class CopyClient:
    def __init__(self):
        self.calls = 0

    def chat_json(self, model, system, user, schema, options=None, keep_alive="5m"):
        self.calls += 1
        ids = [int(part.split("]")[0]) for part in user.split("[id ")[1:]]
        return {"clips": [{"id": i, "title": f"Title {i}", "hashtags": ["#Tag"]} for i in ids]}


def test_write_copy_one_clip_per_request_and_caches(tmp_path):
    clips = [(i, f"clip text number {i}") for i in range(6)] + [(9, "   ")]
    client = CopyClient()
    out = TranscriptJudge(client, "m", JudgeCache(tmp_path / "c.json"), batch_size=4).write_copy(clips)
    assert sorted(out) == [0, 1, 2, 3, 4, 5] and client.calls == 6       # no batching; empty text skipped
    assert out[3].title == "Title 3" and out[3].hashtags == ["#tag"]

    again = CopyClient()
    cached = TranscriptJudge(again, "m", JudgeCache(tmp_path / "c.json")).write_copy(clips[:6])
    assert again.calls == 0 and cached[5].title == "Title 5"


def test_copy_in_another_language_is_rejected():
    english = "Here is the thing nobody tells you. Plan less, not more."
    assert matches_language("Plan Less, Win More 🤯 #productivity", english)
    assert matches_language("Café secrets", english)  # accented Latin is still Latin
    assert not matches_language("😱揭密你不知道的事", english)
    assert matches_language("أسرار التخطيط", "هذا هو السر الذي لا يخبرك به أحد")
