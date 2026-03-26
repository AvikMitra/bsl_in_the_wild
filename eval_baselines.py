"""
eval_baselines.py — Baseline evaluation script for the BSL pipeline.

Runs all baselines and the full contrastive model against annotated test clips
and reports signing activity detection and gloss retrieval metrics.

Expected annotation CSV format (--annotations):
    video_path,start_sec,end_sec,gloss,is_signing
    /data/bobsl/clip01.mp4,0.0,2.4,HELLO,1
    /data/bobsl/clip02.mp4,0.0,1.8,THANK-YOU,1
    ...

    - video_path  : path to the video file for this clip
    - start_sec   : clip start time in seconds
    - end_sec     : clip end time in seconds
    - gloss       : ground-truth BSL gloss label (must appear in vocab)
    - is_signing  : 1 if the person is signing, 0 otherwise

Usage:
    python eval_baselines.py --config config.yaml --annotations test.csv
    python eval_baselines.py --config config.yaml --annotations test.csv --skip-activity
    python eval_baselines.py --config config.yaml --annotations test.csv --skip-retrieval
"""

import argparse
import collections
import csv
import json
import os
import pickle
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml


def load_config(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)


def read_annotations(csv_path):
    """Return list of dicts with keys: video_path, start_sec, end_sec, gloss, is_signing."""
    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "video_path": row["video_path"],
                "start_sec":  float(row["start_sec"]),
                "end_sec":    float(row["end_sec"]),
                "gloss":      row["gloss"].strip().upper(),
                "is_signing": int(row["is_signing"]),
            })
    return rows


def extract_frames(video_path, start_sec, end_sec, fps=25):
    """Return list of BGR frames for the given time range."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    start_frame = int(start_sec * native_fps)
    end_frame   = int(end_sec   * native_fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    for _ in range(end_frame - start_frame):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def compute_activity_metrics(preds, labels):
    """Accuracy, precision, recall for the signing (1) class."""
    tp = sum(p == 1 and l == 1 for p, l in zip(preds, labels))
    fp = sum(p == 1 and l == 0 for p, l in zip(preds, labels))
    fn = sum(p == 0 and l == 1 for p, l in zip(preds, labels))
    tn = sum(p == 0 and l == 0 for p, l in zip(preds, labels))
    acc  = (tp + tn) / len(preds) if preds else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {"accuracy": acc, "precision": prec, "recall": rec}


def compute_retrieval_metrics(ranked_lists, targets, vocab_size):
    """Top-1, Top-5, MRR given per-clip ranked gloss index lists and target indices."""
    top1 = top5 = mrr = 0.0
    n = len(targets)
    for ranked, tgt in zip(ranked_lists, targets):
        if tgt in ranked[:1]:
            top1 += 1
        if tgt in ranked[:5]:
            top5 += 1
        try:
            rank = ranked.index(tgt) + 1
            mrr += 1.0 / rank
        except ValueError:
            pass
    return {
        "top1": top1 / n * 100,
        "top5": top5 / n * 100,
        "mrr":  mrr  / n,
    }


def brightness_predict_activity(frames, threshold=100):
    """Predict signing if mean brightness > threshold."""
    if not frames:
        return 0
    mean_brightness = np.mean([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean()
                                for f in frames])
    return int(mean_brightness > threshold)


def build_mediapipe(cfg):
    import mediapipe as mp
    model_path = cfg.get("sign_detector", {}).get("mediapipe", {}).get(
        "model_path",
        os.path.join(os.path.dirname(__file__), "models", "hand_landmarker.task"),
    )
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"MediaPipe model not found at {model_path}. "
            "Download hand_landmarker.task from Google MediaPipe and place it there."
        )
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.5,
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(opts)


def mediapipe_predict_activity(landmarker, frames):
    """Predict signing if hands are detected in any frame of the clip."""
    import mediapipe as mp
    for frame in frames[::3]:           # sample every 3rd frame for speed
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)
        if result.hand_landmarks:
            return 1
    return 0


def build_vit(device):
    from torchvision.models import ViT_B_16_Weights, vit_b_16
    from torchvision import transforms
    m = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
    m.heads = torch.nn.Identity()
    m.eval().to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224), antialias=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return m, preprocess


@torch.no_grad()
def extract_clip_features(vit, preprocess, frames, device):
    """Return (T, 768) tensor of ViT CLS features for each frame."""
    feats = []
    for frame in frames:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t = preprocess(rgb).unsqueeze(0).to(device)
        feats.append(vit(t).squeeze(0))
    if not feats:
        return torch.zeros(0, 768, device=device)
    return torch.stack(feats)             # (T, 768)


def load_vocab_and_embeddings(cfg, device):
    cslr2_cfg = cfg["sign_detector"]["cslr2"]

    with open(cslr2_cfg["vocab_path"], "rb") as f:
        raw_vocab = pickle.load(f)
    if isinstance(raw_vocab, dict):
        vocab = [None] * len(raw_vocab)
        for gloss, idx in raw_vocab.items():
            vocab[idx] = str(gloss).upper()
    else:
        vocab = [str(g).upper() for g in raw_vocab]

    gloss_to_idx = {g: i for i, g in enumerate(vocab) if g is not None}

    word_embds_path = cslr2_cfg.get("word_embds_path")
    if word_embds_path and os.path.exists(word_embds_path):
        with open(word_embds_path, "rb") as f:
            raw = pickle.load(f)
        raw = torch.as_tensor(np.array(raw), dtype=torch.float32).to(device)
    else:
        raise FileNotFoundError(
            f"word_embds_path not found: {word_embds_path}. "
            "Run the main pipeline once so it caches the embeddings."
        )

    return vocab, gloss_to_idx, raw   # raw: (V, 1024) T5 embeddings


def build_vit_nn_projection(cfg, device):
    """Load video_token_ll weights from checkpoint to project 768→256."""
    checkpoint_path = cfg["sign_detector"]["cslr2"]["checkpoint"]
    ckpt  = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    if any(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}

    proj = torch.nn.Linear(768, 256)
    sub  = {k[len("video_token_ll."):]: v
            for k, v in state.items() if k.startswith("video_token_ll.")}
    proj.load_state_dict(sub, strict=True)
    proj.eval().to(device)
    for p in proj.parameters():
        p.requires_grad_(False)

    text_ll = torch.nn.Linear(1024, 256)
    sub_t = {k[len("text_word_ll."):]: v
             for k, v in state.items() if k.startswith("text_word_ll.")}
    text_ll.load_state_dict(sub_t, strict=True)
    text_ll.eval().to(device)
    for p in text_ll.parameters():
        p.requires_grad_(False)

    return proj, text_ll


@torch.no_grad()
def vit_nn_ranked(feats, video_proj, word_embds_256):
    """
    feats           : (T, 768)
    video_proj      : Linear(768→256)
    word_embds_256  : (V, 256) L2-normalised
    Returns ranked list of gloss indices (most similar first), by mean pooling.
    """
    if feats.shape[0] == 0:
        return list(range(word_embds_256.shape[0]))
    tokens = F.normalize(video_proj(feats), dim=-1)   # (T, 256)
    pooled = tokens.mean(0, keepdim=True)              # (1, 256)
    pooled = F.normalize(pooled, dim=-1)
    sims   = (pooled @ word_embds_256.T).squeeze(0)   # (V,)
    return sims.argsort(descending=True).cpu().tolist()


def build_full_model(cfg, device):
    """Load the trained sign encoder (video encoder + projection heads)."""
    # Import inline to avoid circular deps
    sys.path.insert(0, os.path.dirname(__file__))
    from sign_detector.cslr2_detector import CSLR2Detector
    detector = CSLR2Detector(cfg["sign_detector"]["cslr2"])
    return detector


@torch.no_grad()
def full_model_ranked(detector, feats, word_embds_256):
    """
    feats          : (T, 768) already on device
    Returns ranked gloss indices via temporal encoder + majority vote similarity.
    """
    if feats.shape[0] < detector._buffer_size:
        # pad by repeating last frame
        pad = detector._buffer_size - feats.shape[0]
        feats = torch.cat([feats, feats[-1:].expand(pad, -1)], dim=0)

    enc_out = detector._video_encoder(feats.unsqueeze(0))
    if isinstance(enc_out, tuple):
        enc_out = enc_out[0]
    frame_tokens = enc_out[:, 1:, :]                               # (1, T, 768)
    tokens  = F.normalize(detector._video_token_ll(frame_tokens), dim=-1)  # (1, T, 256)
    pooled  = tokens.mean(1)                                       # (1, 256)
    pooled  = F.normalize(pooled, dim=-1)
    sims    = (pooled @ word_embds_256.T).squeeze(0)               # (V,)
    return sims.argsort(descending=True).cpu().tolist()


@torch.no_grad()
def contrastive_predict_activity(feats, detector, word_embds_256,
                                  threshold=0.3):
    """Predict signing (1) or not-signing (0) using the contrastive model.

    Per the paper: "a frame is classified as signing whenever the buffer is
    full and the top-1 cosine similarity exceeds a fixed threshold of 0.3;
    frames in the buffering phase are classified as not signing."

    feats : (T, 768) — ViT features for the clip; if fewer than buffer_size
            frames are available the clip is treated as still buffering → 0.
    """
    T_buf = detector._buffer_size
    if feats.shape[0] < T_buf:
        return 0   # still buffering

    # Pad to exactly buffer_size by repeating last frame
    if feats.shape[0] > T_buf:
        feats = feats[:T_buf]

    enc_out = detector._video_encoder(feats.unsqueeze(0))
    if isinstance(enc_out, tuple):
        enc_out = enc_out[0]
    frame_tokens = enc_out[:, 1:, :]                                        # (1, T, 768)
    tokens       = F.normalize(detector._video_token_ll(frame_tokens), dim=-1)  # (1, T, 256)
    # Top-1 cosine similarity for each frame token, then take the max over frames
    sims         = (tokens[0] @ word_embds_256.T)                           # (T, V)
    max_sim      = sims.max().item()
    return int(max_sim > threshold)


def main():
    parser = argparse.ArgumentParser(description="BSL baseline evaluation")
    parser.add_argument("--config",          default="config.yaml")
    parser.add_argument("--annotations",     required=True,
                        help="CSV file: video_path,start_sec,end_sec,gloss,is_signing")
    parser.add_argument("--output",          default="eval_results.json")
    parser.add_argument("--skip-activity",   action="store_true",
                        help="Skip signing activity detection evaluation")
    parser.add_argument("--skip-retrieval",  action="store_true",
                        help="Skip gloss retrieval evaluation")
    parser.add_argument("--skip-mediapipe",  action="store_true",
                        help="Skip MediaPipe baseline (requires model file)")
    parser.add_argument("--device",          default=None,
                        help="Override device (cuda/cpu)")
    args = parser.parse_args()

    cfg    = load_config(args.config)
    device = torch.device(args.device or cfg.get("device", "cuda")
                          if torch.cuda.is_available() else "cpu")
    print(f"[eval] Device: {device}")

    annotations = read_annotations(args.annotations)
    print(f"[eval] Loaded {len(annotations)} annotated clips")

    print("[eval] Building ViT-B/16…")
    vit, preprocess = build_vit(device)

    vocab, gloss_to_idx, raw_word_embds = load_vocab_and_embeddings(cfg, device)
    print(f"[eval] Vocabulary: {len(vocab)} glosses")

    retrieval_clips = [a for a in annotations
                       if a["gloss"] in gloss_to_idx]
    missing = len(annotations) - len(retrieval_clips)
    if missing:
        print(f"[eval] {missing} clips have glosses not in vocab — excluded from retrieval")

    results = {}

    # ── Load contrastive model once (used in both activity and retrieval) ─────
    video_proj = text_ll = word_embds_256 = detector = None
    try:
        print("[eval] Building projection heads from checkpoint…")
        video_proj, text_ll = build_vit_nn_projection(cfg, device)
        with torch.no_grad():
            word_embds_256 = F.normalize(text_ll(raw_word_embds), dim=-1)
        print("[eval] Loading full contrastive model…")
        detector = build_full_model(cfg, device)
    except Exception as e:
        print(f"[eval] Contrastive model unavailable ({e}) — skipping its rows")

    if not args.skip_activity:
        print("\n[eval] === Signing Activity Detection ===")

        mp_landmarker = None
        if not args.skip_mediapipe:
            try:
                mp_landmarker = build_mediapipe(cfg)
                print("[eval] MediaPipe loaded")
            except Exception as e:
                print(f"[eval] MediaPipe unavailable ({e}), skipping")

        brightness_preds, mediapipe_preds, contrastive_preds, gt_activity = [], [], [], []

        for i, ann in enumerate(annotations):
            print(f"\r[eval]   clip {i+1}/{len(annotations)}", end="", flush=True)
            frames = extract_frames(ann["video_path"], ann["start_sec"], ann["end_sec"])
            gt_activity.append(ann["is_signing"])

            brightness_preds.append(brightness_predict_activity(frames))

            if mp_landmarker is not None:
                mediapipe_preds.append(
                    mediapipe_predict_activity(mp_landmarker, frames)
                )

            if detector is not None and word_embds_256 is not None:
                feats = extract_clip_features(vit, preprocess, frames, device)
                contrastive_preds.append(
                    contrastive_predict_activity(feats, detector, word_embds_256)
                )

        print()
        results["activity"] = {
            "brightness_threshold": compute_activity_metrics(
                brightness_preds, gt_activity),
        }
        if mediapipe_preds:
            results["activity"]["mediapipe"] = compute_activity_metrics(
                mediapipe_preds, gt_activity)
        if contrastive_preds:
            results["activity"]["contrastive_model"] = compute_activity_metrics(
                contrastive_preds, gt_activity)

        for method, m in results["activity"].items():
            print(f"  {method:30s}  acc={m['accuracy']*100:.1f}%  "
                  f"prec={m['precision']*100:.1f}%  rec={m['recall']*100:.1f}%")

    if not args.skip_retrieval and retrieval_clips:
        print("\n[eval] === Gloss Retrieval ===")

        # Model already loaded above; bail out if unavailable
        if video_proj is None or detector is None:
            print("[eval] Skipping retrieval — contrastive model could not be loaded")
        else:
            freq_counter    = collections.Counter(a["gloss"] for a in retrieval_clips)
            most_common_idx = gloss_to_idx[freq_counter.most_common(1)[0][0]]

            targets         = [gloss_to_idx[a["gloss"]] for a in retrieval_clips]
            random_ranked   = []
            freq_ranked     = []
            vit_nn_ranked_l = []
            full_ranked     = []

            vocab_indices = list(range(len(vocab)))

            for i, ann in enumerate(retrieval_clips):
                print(f"\r[eval]   clip {i+1}/{len(retrieval_clips)}", end="", flush=True)
                frames = extract_frames(ann["video_path"], ann["start_sec"], ann["end_sec"])
                feats  = extract_clip_features(vit, preprocess, frames, device)

                shuffled = vocab_indices.copy()
                random.shuffle(shuffled)
                random_ranked.append(shuffled)

                rest = [i for i in vocab_indices if i != most_common_idx]
                random.shuffle(rest)
                freq_ranked.append([most_common_idx] + rest)

                vit_nn_ranked_l.append(
                    vit_nn_ranked(feats, video_proj, word_embds_256)
                )

                full_ranked.append(
                    full_model_ranked(detector, feats, word_embds_256)
                )

            print()
            results["retrieval"] = {
                "random":            compute_retrieval_metrics(random_ranked,   targets, len(vocab)),
                "frequency_prior":   compute_retrieval_metrics(freq_ranked,     targets, len(vocab)),
                "vit_nn_no_encoder": compute_retrieval_metrics(vit_nn_ranked_l, targets, len(vocab)),
                "contrastive_model": compute_retrieval_metrics(full_ranked,     targets, len(vocab)),
            }

            print(f"  {'Method':30s}  Top-1    Top-5    MRR")
            print(f"  {'-'*60}")
            for method, m in results["retrieval"].items():
                print(f"  {method:30s}  {m['top1']:5.1f}%   {m['top5']:5.1f}%   {m['mrr']:.3f}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[eval] Results saved to {args.output}")


if __name__ == "__main__":
    main()
