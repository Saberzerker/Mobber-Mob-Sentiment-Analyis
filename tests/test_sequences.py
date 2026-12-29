import json

import numpy as np
import pytest

from scripts.train_sequence import (
    bootstrap_diff,
    build_windows,
    main,
    repeat_last,
    segments,
    split_events,
    window_mse,
)

HEADER = "id,title,page_url,file_url,author,license,license_url,duration_s,width,height,event,notes\n"


def make_clip(n, offset=0, gaps=()):
    """Column 0 is a running frame index so windows can be checked for contiguity; gap rows are NaN."""
    g = np.random.default_rng(offset).dirichlet(np.ones(6), n)
    g[:, 0] = offset + np.arange(n)
    g[list(gaps)] = np.nan
    return g


def test_events_never_split_across_splits():
    events = [f"e{i % 7}" for i in range(30)]  # many clips per event
    for seed in range(5):
        assignment = split_events(events, seed)
        assert set(assignment.values()) == {"train", "val", "test"}
        assert set(assignment) == set(events)  # one split per event, hence per clip


def test_too_few_events_exit():
    with pytest.raises(SystemExit):
        split_events(["a", "a", "b"], 0)


def test_windows_never_cross_gap_or_video():
    a, b = make_clip(40, 0, gaps=[15, 16]), make_clip(30, 1000)
    clips = [{"id": "a", "event": "x", "segs": segments(a)}, {"id": "b", "event": "x", "segs": segments(b)}]
    w = build_windows(clips, lambda s: s[:, :4], window=10)
    assert [len(s) for s in clips[0]["segs"]] == [15, 23]
    assert len(w["X"]) == (15 - 10) + (23 - 10) + (30 - 10)
    steps = np.concatenate([w["X"][:, :, 0], w["Y"][:, :1]], axis=1)
    assert (np.diff(steps, axis=1) == 1).all()  # consecutive frames only
    assert not np.isnan(w["X"]).any() and not np.isnan(w["GY"]).any()


def test_repeat_last_baseline_hand_made():
    x = np.zeros((2, 3, 4), np.float32)
    x[0, -1] = 1
    x[1, -1] = 2
    y = np.array([[3, 1, 1, 1], [2, 2, 2, 2]], np.float32)
    np.testing.assert_allclose(window_mse(repeat_last(x), y), [(4 + 0 + 0 + 0) / 4, 0.0])


def test_bootstrap_resamples_groups():
    diff = np.array([1.0, 1.0, 1.0, 1.0])
    events = np.array(["a", "a", "b", "b"])
    lo, hi = bootstrap_diff(diff, events, np.random.default_rng(0), 200)
    assert lo == hi == 1.0
    assert bootstrap_diff(diff, np.array(["a"] * 4), np.random.default_rng(0)) is None


def test_end_to_end_on_made_up_sequences(tmp_path):
    seq, models = tmp_path / "seq", tmp_path / "models"
    seq.mkdir()
    rows = ""
    for i in range(8):
        np.savez(seq / f"c{i}.npz", group=make_clip(60, 100 * i, gaps=[30]))
        rows += f"c{i},,,,,,,,,,ev{i // 2},\n"  # 4 events, two clips each
    (tmp_path / "videos.csv").write_text(HEADER + rows)
    out = tmp_path / "res" / "sequence.json"
    args = ["--videos-csv", str(tmp_path / "videos.csv"), "--seq-dir", str(seq), "--model-dir", str(models),
            "--out", str(out), "--max-epochs", "3", "--betas", "0.001", "0.01", "--bootstrap", "50"]
    main(args)
    result = json.loads(out.read_text())
    assert (models / "vae.onnx").exists() and (models / "trajectory.onnx").exists()
    split = result["split"]["event_to_split"]
    for clips_in_split, name in ((result["split"]["clips"][s], s) for s in ("train", "val", "test")):
        assert clips_in_split and all(split[f"ev{int(c[1:]) // 2}"] == name for c in clips_in_split)
    assert all(result["counts"][s]["windows"] > 0 for s in ("train", "val", "test"))
    assert result["test"]["verdict"] and result["config"]["seed"] == 42
    with pytest.raises(SystemExit):  # existing outputs are not overwritten
        main(args)
