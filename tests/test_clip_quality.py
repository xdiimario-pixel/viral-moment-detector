"""Clip check (intro / transition / question), hashtag relevance, title sanity, touching moments,
and signals that are 'on' everywhere no longer counting as agreement."""
from collections import defaultdict
from pathlib import Path

from viral_detector import scoring
from viral_detector.config import DetectionConfig
from viral_detector.config import DetectionMethod as M
from viral_detector.llm.judge import (
    JudgeCache,
    TranscriptJudge,
    hashtag_coverage,
    looks_like_hashtags,
    parse_clip_verdict,
    relevant_hashtags,
)
from viral_detector.models import DetectionResult


def cfg(**kw) -> DetectionConfig:
    p = Path(".")
    return DetectionConfig(watch_folder=p, output_folder=p, ffmpeg_path=p, ffprobe_path=p, **kw)


def events(items):
    out = defaultdict(list)
    for method, ts, score in items:
        r = DetectionResult(method, ts, score)
        out[r.timestamp].append(r)
    return out


# ----------------------------------------------------------------- AI clip check
def test_parse_clip_verdict():
    v = parse_clip_verdict({"kind": "Transition", "reason": "moderator hands over"})
    assert (v.kind, v.reason) == ("transition", "moderator hands over")
    assert parse_clip_verdict({"kind": "rant", "reason": "x"}) is None
    assert parse_clip_verdict("nope") is None


class KindClient:
    def __init__(self):
        self.calls = 0

    def chat_json(self, model, system, user, schema, options=None, keep_alive="5m"):
        self.calls += 1
        if "welcome" in user.lower():
            return {"kind": "intro", "reason": "host welcomes the guest"}
        if "questions" in user.lower():
            return {"kind": "transition", "reason": "moderator reads a question"}
        return {"kind": "point", "reason": "clear claim"}


def test_check_clips_one_per_request_and_cached(tmp_path):
    clips = [(0, "Welcome everyone to the institute."), (1, "That's how we're getting questions."),
             (2, "I felt I was fighting a mafia."), (3, "  ")]
    client = KindClient()
    out = TranscriptJudge(client, "m", JudgeCache(tmp_path / "c.json")).check_clips(clips)
    assert {k: v.kind for k, v in out.items()} == {0: "intro", 1: "transition", 2: "point"}
    assert client.calls == 3
    again = KindClient()
    assert TranscriptJudge(again, "m", JudgeCache(tmp_path / "c.json")).check_clips(clips)[2].kind == "point"
    assert again.calls == 0


# ----------------------------------------------------------------- titles & hashtags
def test_title_made_of_hashtags_is_detected():
    assert looks_like_hashtags("#industrializationpakistan #povertyprogram #exportboost")
    assert not looks_like_hashtags("Pakistan's Media: A Watchdog Needed #media")


def test_hashtags_must_be_about_the_clip():
    text = ("All I'm saying is that the media in Pakistan is out of control. "
            "The media watchdog should control fake news.")
    words = {"media", "pakistan", "control", "watchdog"}
    assert hashtag_coverage("#pakistanmedia", words) == 1.0
    assert hashtag_coverage("#industrializationpakistan", words) < 0.5
    tags = ["#pakistanmedia", "#industrializationpakistan", "#mediacontrol", "#ukrussia", "#watchdog"]
    assert relevant_hashtags(tags, text) == ["#pakistanmedia", "#mediacontrol", "#watchdog"]
    assert relevant_hashtags(["#ukrussia", "#pakistanmedia", "#aliens"], "media in pakistan") == ["#pakistanmedia"]
    assert relevant_hashtags(["#ukrussia", "#aliens"], "media in pakistan") == ["#ukrussia"]   # never empty


# ----------------------------------------------------------------- scoring
def test_touching_spans_merge_into_one_clip():
    c = cfg(max_clip_duration=60.0)
    # the stress test's Trump meeting, split 0.5 s apart after sentence snapping
    assert scoring.merge_overlaps([(946.25, 975.4), (975.9, 1002.4)], c) == [(946.25, 1002.4)]
    # a real gap stays two clips; too long to merge stays two
    assert len(scoring.merge_overlaps([(0, 10), (15, 25)], c)) == 2
    assert len(scoring.merge_overlaps([(0, 40), (40.5, 80)], c)) == 2


def test_signal_on_everywhere_does_not_count_as_agreement():
    c = cfg(moment_percentile=0)
    always_motion = [(M.MOTION, t / 2, 100) for t in range(0, 400)]           # motion all 200 s
    spike = [(M.AUDIO_ENERGY, t, 90) for t in (100.0, 100.5, 101.0, 101.5)]   # one real audio spike
    moments, tl = scoring.detect_moments(events(always_motion + spike), 200.0, None, c)
    hit = [m for m in moments if m.start_time <= 101 <= m.end_time]
    assert hit, "the audio spike should still produce a moment"
    assert hit[0].signals == ["audio_energy"]          # motion is maxed everywhere, so it's not evidence
    assert tl.rarity("motion_intensity", 100, 20) > 0.9 and tl.rarity("audio_energy", 90, 20) < 0.2


def test_sparse_spikes_from_two_detectors_still_agree():
    c = cfg(moment_percentile=0)
    items = [(M.AUDIO_ENERGY, 50 + k / 2, 85) for k in range(6)] + [(M.FACE_EMOTION, 50 + k / 2, 80) for k in range(6)]
    moments, _ = scoring.detect_moments(events(items), 300.0, None, c)
    assert sorted(moments[0].signals) == ["audio_energy", "face_emotion"]


def test_short_moment_grows_by_whole_sentences():
    c = cfg(min_clip_sec=15.0, max_clip_duration=60.0)
    transcript = [{"start": 0.0, "end": 6.0, "text": "First sentence."},
                  {"start": 6.5, "end": 12.0, "text": "The great line."},
                  {"start": 12.5, "end": 20.0, "text": "Its payoff."},
                  {"start": 21.0, "end": 30.0, "text": "Something else."}]
    # 6 s -> add the next sentence (14 s) -> add the previous one (20.25 s), whole sentences only
    assert scoring.ensure_min_length((6.25, 12.25), transcript, 30.0, c) == (0.0, 20.25)
    assert scoring.ensure_min_length((0.0, 20.0), transcript, 30.0, c) == (0.0, 20.0)   # long enough: untouched


def test_a_tier_needs_a_high_ai_rating_when_the_ai_ran():
    from viral_detector.config import ViralityTier
    from viral_detector.models import ViralMoment
    c = cfg()
    loud_but_ordinary = ViralMoment(0, 10, 10, combined_score=90, tier=ViralityTier.TIER_C,
                                    method_scores={"llm_judge": 70, "audio_energy": 100})
    great_line = ViralMoment(20, 30, 10, combined_score=85, tier=ViralityTier.TIER_C, method_scores={"llm_judge": 85})
    ms = [loud_but_ordinary, great_line]
    scoring.assign_tiers(ms, c)
    assert great_line.tier == ViralityTier.TIER_A and loud_but_ordinary.tier == ViralityTier.TIER_B
    # without the AI judge, the old score-based tiers apply unchanged
    ms = [ViralMoment(0, 10, 10, combined_score=90, tier=ViralityTier.TIER_C, method_scores={"audio_energy": 90})]
    scoring.assign_tiers(ms, c)
    assert ms[0].tier == ViralityTier.TIER_A


def test_clip_opening_with_an_answer_pulls_in_its_question():
    c = cfg()
    transcript = [{"start": 0.0, "end": 4.0, "text": "Thank you, Senator."},
                  {"start": 4.5, "end": 7.0, "text": "How do you sustain a business model"},
                  {"start": 7.0, "end": 9.5, "text": "in which users don't pay for your service?"},
                  {"start": 12.0, "end": 13.5, "text": "Senator, we run ads."},
                  {"start": 14.0, "end": 16.0, "text": "I see. That's great."}]
    s, _ = scoring.refine_span((12.0, 16.0), transcript, 30.0, c)
    assert s == 4.5 - c.boundary_pad_sec           # the whole two-part question, not the "Thank you"
    # a statement before the answer is not pulled in
    transcript[2]["text"] = "in which users don't pay for your service."
    s, _ = scoring.refine_span((12.0, 16.0), transcript, 30.0, c)
    assert s == 12.0 - c.boundary_pad_sec


def test_tiers_are_listed_a_then_b_then_c():
    from viral_detector.config import ViralityTier
    from viral_detector.models import ViralMoment
    ms = [ViralMoment(i, i + 10, 10, combined_score=s, tier=ViralityTier.TIER_C, method_scores={"llm_judge": ai})
          for i, (s, ai) in enumerate(((70, 70), (65, 70), (60, 85)))]
    scoring.assign_tiers(ms, cfg())
    assert ms[0].tier == ViralityTier.TIER_A and ms[0].combined_score == 60   # the only clip allowed an A leads
    assert [m.tier for m in ms] == sorted((m.tier for m in ms), key=["A", "B", "C"].index)


def test_trimmed_leftover_fragment_is_dropped():
    c = cfg(max_clip_duration=30.0)
    # second span mostly overlaps a full-length first one: its 8 s leftover would start mid-thought
    assert scoring.merge_overlaps([(630.0, 653.0), (640.0, 661.0)], c) == [(630.0, 653.0)]
    # a leftover that keeps most of its span survives
    assert scoring.merge_overlaps([(0.0, 28.0), (26.0, 40.0)], c) == [(0.0, 28.0), (28.0, 40.0)]


# ----------------------------------------------------------------- AI side-by-side comparison
def test_parse_ranking_and_groups():
    from viral_detector.llm.judge import comparison_groups, parse_ranking
    assert parse_ranking({"ranking": [3, "1", 3, 9, "x"]}, 4) == [3, 1, 2, 4]   # dedupe, drop junk, append missing
    assert parse_ranking("nope", 3) == [1, 2, 3]
    groups = comparison_groups(9, rounds=2, size=4)
    for r in range(2):   # every clip once per round, no lone singletons
        rnd = groups[r * 2:(r + 1) * 2]
        assert sorted(i for g in rnd for i in g) == list(range(9)) and all(len(g) >= 2 for g in rnd)


def test_combine_rankings_keeps_what_either_method_rates_highly():
    from viral_detector.llm.judge import combine_rankings
    by_score = [0, 1, 2, 3, 4, 5]
    by_ai = [5, 0, 1, 2, 3, 4]          # the AI loves the clip the score ranked last
    merged = combine_rankings(6, by_score, by_ai)
    assert merged[0] == 0 and merged.index(5) < 5   # score's favourite stays first; AI's favourite rises


class CompareClient:
    """Always prefers the clip whose text contains 'great', regardless of the order it's shown in."""
    def __init__(self):
        self.calls = 0

    def chat_json(self, model, system, user, schema, options=None, keep_alive="5m"):
        self.calls += 1
        clips = user.split("[clip ")[1:]
        order = sorted(range(1, len(clips) + 1), key=lambda k: "great" not in clips[k - 1])
        return {"ranking": order}


def test_compare_clips_finds_the_preferred_clip_in_both_orders():
    texts = [f"ordinary clip {i}" for i in range(7)] + ["a great clip"]
    client = CompareClient()
    order = TranscriptJudge(client, "m", JudgeCache(None)).compare_clips(texts, rounds=3)
    assert order[0] == 7 and client.calls == 2 * len(__import__("viral_detector.llm.judge", fromlist=["x"])
                                                     .comparison_groups(8, 3))


def _sentences():
    # (start, end, text): sentence A is split over 3 segments, B over 2
    rows = [(0, 4, "Intro done."), (4.2, 9, "Most of the work is in the details"),
            (9.1, 14, "and I'm one of those people"), (14.1, 19, "who like to focus on one project."),
            (19.5, 24, "Ideas are cheap,"), (24.1, 30, "doing the work is what matters."), (31, 36, "Next topic.")]
    return [{"start": s, "end": e, "text": t} for s, e, t in rows]


def test_snap_extends_a_clip_to_finish_its_sentence():
    c = cfg()
    # ends after "...one of those people" -> grows to "...one project."
    assert scoring.snap_to_sentences((4.0, 14.0), _sentences(), 40.0, c) == (4.2 - c.boundary_pad_sec,
                                                                              19 + c.boundary_pad_sec)


def test_snap_trims_back_when_the_sentence_runs_too_long():
    c = cfg(sentence_snap_sec=3.0)          # can't reach the end of sentence B within 3 s
    _, e = scoring.snap_to_sentences((4.0, 22.0), _sentences(), 40.0, c)
    assert e == 19 + c.boundary_pad_sec     # trimmed back to the end of sentence A


def test_snap_fixes_a_mid_sentence_start():
    c = cfg()
    s, _ = scoring.snap_to_sentences((9.0, 19.0), _sentences(), 40.0, c)   # starts at "and I'm one of..."
    assert s == 4.2 - c.boundary_pad_sec


def test_clip_does_not_end_on_an_unanswered_question():
    c = cfg()
    rows = [(0, 9, "Social media has actually democratized the whole world."),
            (9.5, 14, "Everyone can participate now."),
            (14.5, 20, "Well, I have two related questions on that."),
            (20.5, 26, "What will the government do about it?")]
    t = [{"start": s, "end": e, "text": x} for s, e, x in rows]
    _, e = scoring.snap_to_sentences((0.0, 26.0), t, 40.0, c)
    assert e == 20 + c.boundary_pad_sec      # ends on the last statement, not on the open question
    # a question that is the clip's own hook, answered inside it, is kept
    t2 = t[:3] + [{"start": 20.5, "end": 24, "text": "Why does that matter?"},
                  {"start": 24.5, "end": 30, "text": "Because everyone has a voice."}]
    assert scoring.snap_to_sentences((0.0, 30.0), t2, 40.0, c)[1] == 30 + c.boundary_pad_sec


def test_snap_does_not_trim_a_clip_below_the_minimum_length():
    # Found in an end-to-end run: ensure_min_length grew an 8 s moment to 16 s, it then ended on a
    # question, and trimming the question left an 8 s clip. Reach on to the answer instead.
    c = cfg(min_clip_sec=15.0)
    rows = [(0.0, 8.3, "Someone from GitHub said there are 50 million repositories."),
            (9.5, 13.0, "And what advice do you give to GitHub projects?"),
            (13.5, 16.0, "First of all, you're surprised about where Git has gone,"),
            (16.2, 22.0, "and what advice would you give to projects on Git?"),
            (22.5, 30.0, "So on the surprise part, I'm really surprised."),
            (30.5, 37.0, "Git was meant to solve the problems we had in the kernel.")]
    t = [{"start": s, "end": e, "text": x} for s, e, x in rows]
    s, e = scoring.snap_to_sentences((0.0, 16.5), t, 180.0, c)
    assert e - s >= c.min_clip_sec
    assert e == 30.0 + c.boundary_pad_sec    # ends on the first statement of the answer
    # ...but not across a long pause into a new segment: keep the short clip instead
    t[4]["start"], t[4]["end"] = 40.0, 47.0
    t[5]["start"], t[5]["end"] = 47.5, 52.0
    assert scoring.snap_to_sentences((0.0, 16.5), t, 180.0, c)[1] == 8.3 + c.boundary_pad_sec


def test_role_check_matches_whole_words_only():
    from viral_detector.llm.judge import misattributed_roles
    text = "It was a ghost town. Nobody judged them for the judgement call. Representatives voted."
    assert misattributed_roles("The ghost town nobody talks about", text) == []          # not "host"
    assert misattributed_roles("A judgement call that paid off", text) == []             # not "judge"
    assert misattributed_roles("Representatives finally voted", text) == []             # plural is the same word
    assert misattributed_roles("Senator, meet the host", "Senator, hi. Host, welcome.") == ["Senator", "Host"]


def test_shorten_title_keeps_apostrophes_and_closed_quotes():
    from viral_detector.llm.judge import shorten_title
    long_title = "Why Linus Torvalds thinks most of today's tech innovation is pure hype and nonsense"
    short = shorten_title(long_title)
    assert len(short) <= 70 and "today's" in short and not short.endswith("today")
    quoted = "Linus Torvalds: “most innovation is hype” and why it matters for every open source project"
    assert "“most innovation is hype”" in shorten_title(quoted)
    # a quote the cut leaves open is still dropped
    assert shorten_title("The founder said 'we will never sell this company to anyone at any price, ever' today") \
        == "The founder said"


# ----------------------------------------------------------------- titles: who said it
def test_title_crediting_someone_who_is_only_addressed_is_caught():
    from viral_detector.llm.judge import misattributed_roles
    text = "How do you sustain a business model? Senator, we run ads. I see. That's great."
    assert misattributed_roles("Senator Explains Facebook's Business Model", text) == ["Senator"]
    assert misattributed_roles("'We run ads': how Facebook stays free", text) == []
    # a senator who is actually named as speaking ("Senator Hatch asked...") is fine
    assert misattributed_roles("Senator asks how Facebook stays free",
                               "Senator Hatch asked how Facebook stays free. Senator, we run ads.") == []


class TitleClient:
    """First answer credits the senator; the retry (which names the mistake) doesn't."""
    def __init__(self):
        self.prompts = []

    def chat_json(self, model, system, user, schema, options=None, keep_alive="5m"):
        self.prompts.append(user)
        title = "Senator Explains the Business Model" if len(self.prompts) == 1 else "'We run ads'"
        return {"clips": [{"id": 0, "title": title, "hashtags": ["#facebook", "#ads"]}]}


def test_title_is_retried_once_when_it_credits_the_wrong_person():
    client = TitleClient()
    out = TranscriptJudge(client, "m", JudgeCache(None)).write_copy(
        [(0, "How does Facebook make money? Senator, we run ads.")])
    assert out[0].title == "We run ads" and len(client.prompts) == 2   # fully quoted title: quotes dropped
    assert "only being addressed" in client.prompts[1]


# ----------------------------------------------------------------- AI trim
def test_parse_trim_and_prompt():
    from viral_detector.llm.judge import parse_trim, trim_prompt
    assert parse_trim({"first": 2, "last": 4}, 6) == (2, 4)
    assert parse_trim({"first": 4, "last": 2}, 6) is None and parse_trim({"first": 1}, 6) is None
    assert parse_trim({"first": 1, "last": 9}, 6) is None
    p = trim_prompt([("Hello.", 2.0), ("Big claim.", 5.0), ("Next topic.", 4.0)], 2, 2)
    assert "sentences 2-2" in p and "[2] (5s) (in clip) Big claim." in p and "[3] (4s) Next topic." in p


class FakeTrimJudge:
    def __init__(self, picks):
        self.picks, self.items = picks, None

    def trim_clips(self, items):
        self.items = items
        return self.picks


def _analyzer():
    from viral_detector.analyzer import MomentAnalyzer
    a = MomentAnalyzer.__new__(MomentAnalyzer)
    a.config, a.detector_errors = cfg(), {}
    return a


def test_trim_moves_a_clip_onto_its_hook_and_payoff():
    from viral_detector.config import ViralityTier
    from viral_detector.models import ViralMoment
    t = [{"start": 0, "end": 5, "text": "Earlier point."},
         {"start": 5, "end": 10, "text": "How do you make money?"},
         {"start": 10, "end": 16, "text": "We run ads."},
         {"start": 16, "end": 22, "text": "Whenever a controversy arises, Congress steps in."},
         {"start": 22, "end": 30, "text": "That has been my experience."}]
    # the clip is answer + the next topic; the AI moves it to question + answer
    m = ViralMoment(10.0, 22.0, 12.0, combined_score=50, tier=ViralityTier.TIER_B)
    judge = FakeTrimJudge({0: (2, 3)})
    _analyzer()._trim_clips(judge, [m], t)
    assert judge.items[0][2:] == (3, 4)    # the current clip was sentences 3-4 of the 5 shown
    assert (m.start_time, m.end_time) == (5 - 0.25, 16 + 0.25)
    # a trim that would leave under 8 s is refused
    m = ViralMoment(10.0, 22.0, 12.0, combined_score=50, tier=ViralityTier.TIER_B)
    _analyzer()._trim_clips(FakeTrimJudge({0: (3, 3)}), [m], t)
    assert (m.start_time, m.end_time) == (10.0, 22.0)


def test_trim_that_throws_away_most_of_the_clip_is_refused():
    from viral_detector.config import ViralityTier
    from viral_detector.models import ViralMoment
    t = [{"start": k * 10.0, "end": k * 10.0 + 9.5, "text": f"Sentence {k}."} for k in range(8)]
    m = ViralMoment(20.0, 60.0, 40.0, combined_score=50, tier=ViralityTier.TIER_B)
    _analyzer()._trim_clips(FakeTrimJudge({0: (1, 2)}), [m], t)   # jumps to sentences before the clip
    assert (m.start_time, m.end_time) == (20.0, 60.0)


def test_trim_that_runs_into_another_clip_is_refused():
    from viral_detector.config import ViralityTier
    from viral_detector.models import ViralMoment
    t = [{"start": k * 10.0, "end": k * 10.0 + 9.5, "text": f"Sentence {k}."} for k in range(8)]
    first = ViralMoment(0.0, 19.5, 19.5, combined_score=60, tier=ViralityTier.TIER_A)
    second = ViralMoment(30.0, 59.5, 29.5, combined_score=50, tier=ViralityTier.TIER_B)
    # the AI wants the second clip to start at sentence 1 (10 s), inside the first clip
    _analyzer()._trim_clips(FakeTrimJudge({1: (1, 5)}), [first, second], t)
    assert (second.start_time, second.end_time) == (30.0, 59.5)


def test_long_titles_are_cut_at_a_word_and_never_leave_a_quote_open():
    from viral_detector.llm.judge import shorten_title
    t = "Overcoming ego for real innovation: 'You know, real innovation happens when you get over yourself'"
    short = shorten_title(t)
    assert short == "Overcoming ego for real innovation" and len(short) <= 70
    assert shorten_title("'We run ads': how Facebook stays free") == "'We run ads': how Facebook stays free"
