import re

import pytest

from viral_detector.clipping.reframe import (
    choose_subject,
    crop_size,
    crop_x_expression,
    evaluate_expression_at,
    fit_filter,
    output_size,
    plan_crop_path,
    scaled,
)

SRC_W, CROP_W = 1920, 606   # 1080p source, 9:16 crop


def test_crop_sizes_are_even_and_fit():
    assert crop_size(1920, 1080, "9:16") == (606, 1080)
    assert crop_size(1280, 720, "9:16") == (404, 720)
    assert crop_size(1920, 1080, "1:1") == (1080, 1080)
    assert crop_size(1080, 1920, "9:16") == (1080, 1920)     # already vertical: unchanged
    assert crop_size(720, 1280, "1:1") == (720, 720)


def test_vertical_output_is_a_standard_size():
    # A 720p source crops to 404x720; platforms want 1080x1920
    assert output_size(404, 720, "9:16", 1080) == (1080, 1920)
    assert output_size(606, 1080, "9:16", 1080) == (1080, 1920)
    assert output_size(864, 1080, "4:5", 1080) == (1080, 1350)
    assert output_size(720, 720, "1:1", 1080) == (1080, 1080)
    assert output_size(404, 720, "9:16", 0) == (404, 720)       # 0 keeps the crop size


def test_resize_is_appended_to_both_filter_kinds():
    assert scaled("crop=w=404:h=720:x='10':y=0", (1080, 1920), complex_graph=False) == \
        "crop=w=404:h=720:x='10':y=0,scale=1080:1920:flags=lanczos,setsar=1"
    graph = scaled(fit_filter(404, 720), (1080, 1920), complex_graph=True)
    assert graph.endswith("[vpre];[vpre]scale=1080:1920:flags=lanczos,setsar=1[v]")
    assert graph.count("[v]") == 1          # still exactly one [v] output for -map


def test_no_faces_gives_centre():
    assert plan_crop_path([(0.0, None), (1.0, None)], SRC_W, CROP_W) == [(0.0, (SRC_W - CROP_W) / 2, False)]
    assert plan_crop_path([], SRC_W, CROP_W)[0][1] == (SRC_W - CROP_W) / 2


def test_small_head_movements_are_ignored():
    samples = [(i * 0.5, 960 + (15 if i % 2 else -15)) for i in range(20)]
    path = plan_crop_path(samples, SRC_W, CROP_W)
    assert len(path) == 1 and path[0][1] == pytest.approx(960 - CROP_W / 2, abs=20)


def test_drift_pans_and_speaker_switch_cuts():
    drift = [(i * 0.5, 700 + i * 20) for i in range(20)]          # slow walk to the right
    switch = [(10 + i * 0.5, 1600) for i in range(10)]            # camera cuts to someone else
    path = plan_crop_path(drift + switch, SRC_W, CROP_W)
    xs = [x for _, x, _ in path]
    cuts = [t for t, _, cut in path if cut]
    assert xs == sorted(xs)            # only moves right
    assert cuts == [10.0]              # exactly one hard cut, at the switch
    assert path[-1][1] == 1600 - CROP_W / 2   # centred on the new speaker


def test_missing_faces_hold_last_position():
    samples = [(0.0, 500), (0.5, 500), (1.0, None), (1.5, None), (2.0, 500)]
    assert len(plan_crop_path(samples, SRC_W, CROP_W)) == 1


def test_single_glitch_is_filtered():
    samples = [(i * 0.5, 600.0) for i in range(10)]
    samples[5] = (2.5, 1500.0)        # one false detection on the far side
    path = plan_crop_path(samples, SRC_W, CROP_W)
    assert not any(cut for _, _, cut in path)


def test_expression_matches_reference_and_is_ffmpeg_safe():
    drift = [(i * 0.5, 700 + i * 20) for i in range(20)]
    switch = [(10 + i * 0.5, 1600) for i in range(10)]
    path = plan_crop_path(drift + switch, SRC_W, CROP_W)
    expr = crop_x_expression(path)
    assert "'" not in expr and ":" not in expr      # safe inside crop=...:x='<expr>'
    assert expr.count("(") == expr.count(")")
    for t in [0, 1.3, 4.9, 9.99, 10.0, 12.5, 30]:
        py_expr = re.sub(r"if\(lt\(t,([\d.]+)\),", r"_if(t<\1,", expr.replace("t-", "t - "))
        value = eval(py_expr, {"t": t, "_if": lambda c, a, b: a if c else b})
        assert value == pytest.approx(evaluate_expression_at(path, t), abs=0.2)


def test_expression_is_capped_but_keeps_cuts():
    zigzag = []
    for i in range(400):
        zigzag.append((i * 0.5, 400 if (i // 4) % 2 else 1500))
    path = plan_crop_path(zigzag, SRC_W, CROP_W)
    expr = crop_x_expression(path, max_points=40)
    assert expr.count("if(") <= 41 + 1


PERSON_A = (100, 50, 450, 700)     # x1, y1, x2, y2 (larger than B)
PERSON_B = (900, 80, 1250, 700)


def test_face_on_clothes_is_ignored():
    """Regression: a false face hit on a suit (low in the person box) steered the crop."""
    suit_false_face = (150, 450, 250, 550)
    assert choose_subject([PERSON_A], [suit_false_face], None, 1280) == 275   # person centre, not the suit


def test_face_in_head_region_refines_aim():
    head = (280, 60, 360, 140)      # head off-centre (person pointing with an arm)
    assert choose_subject([PERSON_A], [head], None, 1280) == 320


def test_people_preferred_over_faces_and_largest_wins():
    assert choose_subject([PERSON_A, PERSON_B], [], None, 1280) == 275      # A is larger
    assert choose_subject([], [(500, 100, 560, 160)], None, 1280) == 530     # faces-only fallback
    assert choose_subject([], [], None, 1280) is None


def test_sticks_with_current_speaker():
    # B is slightly smaller than A, but we were already following B
    assert choose_subject([PERSON_A, PERSON_B], [], prev_x=1080, frame_w=1280) == 1075


def test_two_shot_needs_two_similar_people_too_far_apart_for_one_crop():
    from viral_detector.clipping.reframe import is_two_shot
    crop_w = 360   # a 9:16 crop of a 640x360 frame is ~202 px; use a round number here
    host, guest = (40, 60, 200, 360), (440, 50, 600, 360)          # opposite sides, same size
    assert is_two_shot([host, guest], crop_w)
    assert not is_two_shot([host], crop_w)                          # one person: crop and track
    assert not is_two_shot([host, (440, 300, 470, 360)], crop_w)   # second "person" is tiny (audience)
    assert not is_two_shot([(200, 60, 320, 360), (330, 60, 450, 360)], crop_w)   # close enough to share a crop


def test_fit_filter_layout():
    from viral_detector.clipping.reframe import fit_filter
    g = fit_filter(404, 720)
    assert "scale=404:720:force_original_aspect_ratio=increase,crop=404:720" in g and "boxblur" in g
    assert "[vfg0]scale=404:-2[vfg]" in g and g.endswith("[v]")


def test_fit_segments_smooth_flips_and_drop_short_stretches():
    from viral_detector.clipping.reframe import fit_segments
    flags = [False] * 6 + [True] * 10 + [False] * 6 + [True] + [False] * 6   # one long wide shot, one glitch
    samples = [(i * 0.5, f) for i, f in enumerate(flags)]
    assert fit_segments(samples) == [(3.0, 8.0)]
    assert fit_segments([(0.0, True), (0.5, True)]) == []      # under 1.5 s: not worth a layout switch


def test_mixed_filter_switches_layout_only_during_wide_shots():
    from viral_detector.clipping.reframe import mixed_filter
    g = mixed_filter(404, 720, "100+0*t", 0, [(3.0, 8.0), (12.5, 20.0)])
    assert "crop=w=404:h=720:x='100+0*t':y=0" in g
    assert "enable='between(t,3.00,8.00)+between(t,12.50,20.00)'" in g and g.endswith("[v]")


def test_small_people_only_counts_as_a_wide_shot():
    from viral_detector.clipping.reframe import is_two_shot
    thumbnail = (500, 300, 560, 360)                    # a 60 px tall video-call tile in a 360 px frame
    assert is_two_shot([thumbnail], 202, frame_h=360)
    close_up = (200, 20, 440, 360)                       # a real close-up is left to the tracker
    assert not is_two_shot([close_up, thumbnail], 202, frame_h=360)
    assert not is_two_shot([], 202, frame_h=360)         # nobody at all: keep the old behaviour


def test_light_videos_get_no_analysis_copy(tmp_path):
    from pathlib import Path

    from viral_detector.media.frames import analysis_proxy
    # 720p at 30 fps (or 29.97) is read directly; nothing is run, so a bogus ffmpeg path is fine
    assert analysis_proxy(Path("x.mp4"), Path("no-ffmpeg"), tmp_path, 720, 30.0) is None
    assert analysis_proxy(Path("x.mp4"), Path("no-ffmpeg"), tmp_path, 360, 29.97) is None
    # heavy video, but ffmpeg can't run: falls back to the original instead of failing
    assert analysis_proxy(Path("x.mp4"), Path("no-ffmpeg"), tmp_path, 1080, 60.0) is None
