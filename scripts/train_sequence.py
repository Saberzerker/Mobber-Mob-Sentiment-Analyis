"""Train the group VAE and the trajectory LSTM on extracted emotion sequences.

Run: python -m scripts.train_sequence
Reads data/videos.csv and data/sequences/*.npz, writes models/vae.onnx, models/trajectory.onnx and
results/sequence.json. Clips with the same `event` always land in the same train/val/test split.
CPU only. Losses are per-sample means (reconstruction is the squared error summed over the 6 emotions).
"""
import argparse
import copy
import csv
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from src.export import export_lstm_onnx, export_vae_onnx
from src.trajectory import TrajectoryLSTM, create_sequences
from src.vae import GroupVAE, vae_loss

WINDOW = 10
LATENT = 4
SPLITS = ("train", "val", "test")


def split_events(events, seed):
    """event -> split, ~60/20/20 over the events; every split gets at least one."""
    events = sorted(set(events))
    if len(events) < 3:
        sys.exit(f"Need at least 3 distinct events for train/val/test, found {len(events)}: {events}")
    order = np.random.default_rng(seed).permutation(len(events))
    n_val = n_test = max(1, round(0.2 * len(events)))
    names = ["val"] * n_val + ["test"] * n_test + ["train"] * (len(events) - n_val - n_test)
    return {events[i]: name for i, name in zip(order, names)}


def segments(group):
    """Runs of consecutive rows without NaN, as a list of (L, 6) arrays."""
    ok = ~np.isnan(group).any(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    return [group[a:b] for a, b in zip(edges[::2], edges[1::2])]


def load_clips(csv_path, seq_dir):
    clips = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            path = Path(seq_dir) / f"{row['id']}.npz"
            if not path.exists():
                print(f"warning: {path} missing, clip {row['id']} skipped", file=sys.stderr)
                continue
            group = np.load(path)["group"]
            clips.append(
                {"id": row["id"], "event": row["event"].strip() or row["id"], "frames": len(group),
                 "segs": segments(group)}
            )
    return clips


def build_windows(clips, encode, window=WINDOW):
    """Windows per segment, never across a gap or a video. encode maps (L, 6) -> (L, LATENT)."""
    parts = []
    for i, clip in enumerate(clips):
        gx, gy = create_sequences(clip["segs"], window, dim=6)
        x, y = create_sequences([encode(s) for s in clip["segs"]], window, dim=LATENT)
        parts.append((x, y, gx, gy, np.full(len(x), i), np.full(len(x), clip["event"])))
    return dict(zip(("X", "Y", "GX", "GY", "clip", "event"), (np.concatenate(p) for p in zip(*parts))))


def repeat_last(x):
    return x[:, -1]


def window_mean(x):
    return x.mean(axis=1)


def window_mse(pred, target):
    return ((pred - target) ** 2).mean(axis=1)


def to_simplex(p):
    """Clip negatives and renormalise; an all-zero row becomes uniform."""
    p = np.clip(p, 0, None)
    s = p.sum(axis=1, keepdims=True)
    return np.where(s > 0, p / np.maximum(s, 1e-12), 1.0 / p.shape[1])


def tvd(p, q):
    return 0.5 * np.abs(p - q).sum(axis=1)


def bootstrap_diff(diff, events, rng, n_boot=2000):
    """95% interval of the mean of diff over windows, resampling EVENT groups. None with < 2 groups."""
    names = sorted(set(events))
    if len(names) < 2:
        return None
    sums = np.array([diff[events == e].sum() for e in names])
    counts = np.array([(events == e).sum() for e in names])
    pick = rng.integers(0, len(names), (n_boot, len(names)))
    means = sums[pick].sum(1) / counts[pick].sum(1)
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def verdict(interval):
    if interval is None:
        return "no clear difference (fewer than 2 test event groups, no interval)"
    if interval[1] < 0:
        return "LSTM better than repeat-last (lower error, interval below 0)"
    if interval[0] > 0:
        return "LSTM worse than repeat-last (higher error, interval above 0)"
    return "no clear difference between LSTM and repeat-last (interval includes 0)"


def pooled_and_per_clip(values, clip):
    return {
        "pooled": float(values.mean()),
        "per_video": float(np.mean([values[clip == c].mean() for c in np.unique(clip)])),
    }


def fit(model, n, batch_size, lr, max_epochs, patience, train_loss, val_loss):
    """Adam with early stopping on val_loss; restores the best weights. -> (best val, best epoch, epochs run)."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_epoch, state = float("inf"), 0, None
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(n)
        for start in range(0, n, batch_size):
            loss = train_loss(order[start : start + batch_size])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            value = float(val_loss())
        if value < best:
            best, best_epoch, state = value, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(state)
    model.eval()
    return best, best_epoch, epoch


def vae_eval(vae, x, beta):
    """Deterministic (mu) reconstruction error, KL per latent dim, and the loss they give."""
    mu, logvar = vae.encode(x)
    recon = ((vae.decode(mu) - x) ** 2).sum(1).mean()
    kl = (0.5 * (mu**2 + logvar.exp() - 1 - logvar)).mean(0)
    return recon, kl, recon + beta * kl.sum()


def train_vae(frames_train, frames_val, args):
    x_train, x_val = torch.from_numpy(frames_train).float(), torch.from_numpy(frames_val).float()
    baseline = float(((x_val - x_train.mean(0)) ** 2).sum(1).mean())
    runs = []
    for beta in args.betas:
        torch.manual_seed(args.seed)
        vae = GroupVAE(latent_dim=LATENT)

        def train_loss(idx, vae=vae, beta=beta):
            x = x_train[idx]
            recon, mu, logvar, _ = vae(x)
            return vae_loss(recon, x, mu, logvar, beta)[0] / len(x)

        _, epoch, ran = fit(
            vae, len(x_train), args.batch_size, args.lr, args.max_epochs, args.patience, train_loss,
            lambda vae=vae, beta=beta: vae_eval(vae, x_val, beta)[2],
        )
        with torch.no_grad():
            recon, kl, _ = vae_eval(vae, x_val, beta)
        runs.append({"beta": beta, "val_recon": float(recon), "val_kl_per_dim": kl.tolist(),
                     "best_epoch": epoch, "epochs_run": ran, "model": vae})
        print(f"vae beta={beta}: val recon {float(recon):.5f} (train-mean baseline {baseline:.5f}), "
              f"KL/dim {np.round(kl.numpy(), 3).tolist()}, best epoch {epoch}", flush=True)
    best = min(runs, key=lambda r: r["val_recon"])
    return best, runs, baseline


def train_lstm(w_train, w_val, args):
    torch.manual_seed(args.seed)
    lstm = TrajectoryLSTM(input_dim=LATENT)
    x, y = torch.from_numpy(w_train["X"]), torch.from_numpy(w_train["Y"])
    xv, yv = torch.from_numpy(w_val["X"]), torch.from_numpy(w_val["Y"])
    loss = torch.nn.functional.mse_loss
    best, epoch, ran = fit(
        lstm, len(x), args.batch_size, args.lr, args.max_epochs, args.patience,
        lambda idx: loss(lstm(x[idx]), y[idx]), lambda: loss(lstm(xv), yv),
    )
    print(f"lstm: best val MSE {best:.6f} at epoch {epoch}", flush=True)
    return lstm, {"val_mse": best, "best_epoch": epoch, "epochs_run": ran}


@torch.no_grad()
def evaluate_test(vae, lstm, test_frames, train_mean, windows, rng, n_boot):
    """The one and only look at test data."""
    X, Y, GX, GY, clip, event = (windows[k] for k in ("X", "Y", "GX", "GY", "clip", "event"))
    pred = lstm(torch.from_numpy(X)).numpy()
    decode = lambda z: to_simplex(vae.decode(torch.from_numpy(np.ascontiguousarray(z))).numpy())
    mse = {"lstm": window_mse(pred, Y), "repeat_last": window_mse(repeat_last(X), Y),
           "window_mean": window_mse(window_mean(X), Y)}
    emotion = {"lstm_decoded": tvd(decode(pred), GY), "last_observed_group": tvd(GX[:, -1], GY),
               "decoded_last_mu": tvd(decode(repeat_last(X)), GY)}
    interval = bootstrap_diff(mse["lstm"] - mse["repeat_last"], event, rng, n_boot)
    frames = torch.from_numpy(test_frames).float()
    recon, kl, _ = vae_eval(vae, frames, 0.0)
    return {
        "n_windows": len(X),
        "latent_mse": {k: pooled_and_per_clip(v, clip) for k, v in mse.items()},
        "emotion_tvd": {k: pooled_and_per_clip(v, clip) for k, v in emotion.items()},
        "lstm_minus_repeat_last_mse": {
            "pooled_mean": float((mse["lstm"] - mse["repeat_last"]).mean()),
            "bootstrap95_over_event_groups": interval,
            "n_event_groups": len(set(event)),
        },
        # Added after the first run showed the window mean to be the stronger baseline.
        "lstm_minus_window_mean_mse": {
            "pooled_mean": float((mse["lstm"] - mse["window_mean"]).mean()),
            "bootstrap95_over_event_groups": bootstrap_diff(mse["lstm"] - mse["window_mean"], event, rng, n_boot),
        },
        "vae_test": {"recon": float(recon), "train_mean_baseline_recon": float(((frames - train_mean) ** 2).sum(1).mean()),
                     "kl_per_dim": kl.tolist()},
        "verdict": verdict(interval),
    }


@torch.no_grad()
def check_onnx(vae, lstm, frames, windows, model_dir):
    """Exported models must match PyTorch; returns the max abs differences."""
    def run(name, x):
        session = ort.InferenceSession(str(model_dir / name), providers=["CPUExecutionProvider"])
        return session.run(None, {"input": x})[0]

    f = frames[:256].astype(np.float32)
    w = windows[:256].astype(np.float32)
    diffs = {
        "vae_mu": float(np.abs(run("vae.onnx", f) - vae.encode(torch.from_numpy(f))[0].numpy()).max()),
        "trajectory": float(np.abs(run("trajectory.onnx", w) - lstm(torch.from_numpy(w)).numpy()).max()),
    }
    assert max(diffs.values()) < 1e-4, f"ONNX does not match PyTorch: {diffs}"
    return diffs


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos-csv", type=Path, default=Path("data/videos.csv"))
    parser.add_argument("--seq-dir", type=Path, default=Path("data/sequences"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("results/sequence.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--betas", type=float, nargs="+", default=[0.0001, 0.001, 0.01])
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--force", action="store_true", help="overwrite existing results and models")
    args = parser.parse_args(argv)

    outputs = [args.out, args.model_dir / "vae.onnx", args.model_dir / "trajectory.onnx"]
    existing = [str(p) for p in outputs if p.exists()]
    if existing and not args.force:
        sys.exit(f"Refusing to overwrite {existing}; pass --force")

    started = time.time()
    clips = load_clips(args.videos_csv, args.seq_dir)
    assignment = split_events([c["event"] for c in clips], args.seed)
    by_split = {s: [c for c in clips if assignment[c["event"]] == s] for s in SPLITS}
    frames = {s: np.concatenate([seg for c in cs for seg in c["segs"]] or [np.empty((0, 6))]) for s, cs in by_split.items()}
    empty = [s for s in SPLITS if len(frames[s]) == 0]
    if empty:
        sys.exit(f"No frames with faces in split(s) {empty}; extract more clips")

    vae_run, vae_runs, vae_baseline = train_vae(frames["train"], frames["val"], args)
    vae = vae_run["model"]

    def encode(seg):
        with torch.no_grad():
            return vae.encode(torch.from_numpy(seg).float())[0].numpy()

    windows = {s: build_windows(by_split[s], encode) for s in SPLITS}
    short = [s for s in SPLITS if len(windows[s]["X"]) == 0]
    if short:
        sys.exit(f"No {WINDOW}-frame windows in split(s) {short}; clips are too short or have too many gaps")

    lstm, lstm_info = train_lstm(windows["train"], windows["val"], args)
    train_mean = torch.from_numpy(frames["train"]).float().mean(0)
    test = evaluate_test(vae, lstm, frames["test"], train_mean, windows["test"], np.random.default_rng(args.seed), args.bootstrap)

    args.model_dir.mkdir(parents=True, exist_ok=True)
    export_vae_onnx(vae, args.model_dir / "vae.onnx")
    export_lstm_onnx(lstm, args.model_dir / "trajectory.onnx", window=WINDOW)
    onnx_diff = check_onnx(vae, lstm, frames["test"], windows["test"]["X"], args.model_dir)

    result = {
        "run_id": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        "command": sys.argv if argv is None else ["scripts.train_sequence", *argv],
        "config": {**vars(args), "window": WINDOW, "latent_dim": LATENT, "device": "cpu"},
        "environment": {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
                        "numpy": np.__version__, "commit": git_commit()},
        "split": {"event_to_split": assignment,
                  "clips": {s: [c["id"] for c in by_split[s]] for s in SPLITS}},
        "counts": {s: {"clips": len(by_split[s]), "frames": sum(c["frames"] for c in by_split[s]),
                       "frames_with_faces": len(frames[s]), "windows": len(windows[s]["X"])} for s in SPLITS},
        "vae": {"chosen_beta": vae_run["beta"], "train_mean_baseline_val_recon": vae_baseline,
                "runs": [{k: v for k, v in r.items() if k != "model"} for r in vae_runs]},
        "lstm": lstm_info,
        "test": test,
        "onnx_max_abs_diff": onnx_diff,
        "seconds": time.time() - started,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps({k: test[k] for k in ("latent_mse", "emotion_tvd", "lstm_minus_repeat_last_mse")}, indent=2))
    print("VERDICT:", test["verdict"])
    return result


if __name__ == "__main__":
    main()
