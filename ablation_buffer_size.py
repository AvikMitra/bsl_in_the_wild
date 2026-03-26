"""ablation_buffer_size.py — Buffer size ablation (Table 4).

For each T in {8, 16, 32, 64}:
  - Truncates / pads each clip's pre-extracted ViT features to T frames
  - Runs the sign encoder forward pass and nearest-neighbour lookup
  - Records Top-1, Top-5, MRR and mean encoder latency (ms)

The ViT features are extracted once (shared across all buffer sizes) so the
script is not bottlenecked by ViT inference.

Usage:
    python ablation_buffer_size.py \
        --config config.yaml \
        --annotations test.csv \
        --output ablation_results.json

Annotation CSV format (same as eval_baselines.py):
    video_path,start_sec,end_sec,gloss,is_signing
"""

import argparse
import csv
import json
import os
import pickle
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml


# ── Reuse helpers from eval_baselines ────────────────────────────────────────

def _load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def _read_annotations(csv_path):
    rows = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append({
                "video_path": row["video_path"],
                "start_sec":  float(row["start_sec"]),
                "end_sec":    float(row["end_sec"]),
                "gloss":      row["gloss"].strip().upper(),
            })
    return rows


def _extract_frames(video_path, start_sec, end_sec, fps=25):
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


@torch.no_grad()
def _extract_vit_features(vit, preprocess, frames, device):
    from torchvision import transforms
    feats = []
    for frame in frames:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t = preprocess(rgb).unsqueeze(0).to(device)
        feats.append(vit(t).squeeze(0))
    if not feats:
        return torch.zeros(0, 768, device=device)
    return torch.stack(feats)   # (T, 768)


def _compute_retrieval_metrics(ranked_lists, targets):
    top1 = top5 = mrr = 0.0
    n = len(targets)
    for ranked, tgt in zip(ranked_lists, targets):
        if tgt in ranked[:1]:  top1 += 1
        if tgt in ranked[:5]:  top5 += 1
        try:
            mrr += 1.0 / (ranked.index(tgt) + 1)
        except ValueError:
            pass
    return {"top1": top1/n*100, "top5": top5/n*100, "mrr": mrr/n}


# ── Core ablation logic ───────────────────────────────────────────────────────

@torch.no_grad()
def _run_one_buffer_size(T, all_feats, word_embds_256, video_encoder,
                         video_token_ll, targets, device):
    """
    For each clip:
      1. Truncate or repeat-pad features to exactly T frames
      2. Run the sign encoder
      3. Cosine NN lookup → ranked gloss list

    Returns:
        metrics : dict with top1, top5, mrr
        mean_latency_ms : mean encoder + NN wall-clock time over all clips
    """
    ranked_lists = []
    latencies_ms = []

    for feats in all_feats:                 # feats: (Ti, 768)
        Ti = feats.shape[0]

        # Pad by repeating last frame, or truncate
        if Ti == 0:
            feats = torch.zeros(T, 768, device=device)
        elif Ti < T:
            pad   = feats[-1:].expand(T - Ti, -1)
            feats = torch.cat([feats, pad], dim=0)
        else:
            feats = feats[:T]

        inp = feats.unsqueeze(0)            # (1, T, 768)

        t0 = time.perf_counter()

        enc_out = video_encoder(inp)
        if isinstance(enc_out, tuple):
            enc_out = enc_out[0]
        frame_tokens = enc_out[:, 1:, :]   # (1, T, 768)
        tokens  = F.normalize(video_token_ll(frame_tokens), dim=-1)  # (1, T, 256)
        pooled  = F.normalize(tokens.mean(1), dim=-1)                # (1, 256)
        sims    = (pooled @ word_embds_256.T).squeeze(0)             # (V,)

        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        ranked_lists.append(sims.argsort(descending=True).cpu().tolist())

    metrics = _compute_retrieval_metrics(ranked_lists, targets)
    metrics["latency_ms"] = round(float(np.mean(latencies_ms)), 1)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Buffer size ablation (Table 4)")
    parser.add_argument("--config",      default="config.yaml")
    parser.add_argument("--annotations", required=True,
                        help="CSV: video_path,start_sec,end_sec,gloss,is_signing")
    parser.add_argument("--output",      default="ablation_results.json")
    parser.add_argument("--buffer-sizes", nargs="+", type=int,
                        default=[8, 16, 32, 64],
                        help="Buffer sizes T to sweep (default: 8 16 32 64)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg    = _load_config(args.config)
    device = torch.device(
        args.device or (cfg.get("device", "cuda")
                        if torch.cuda.is_available() else "cpu")
    )
    print(f"[ablation] Device: {device}")

    # ── Load model components ─────────────────────────────────────────────────
    sys.path.insert(0, os.path.dirname(__file__))
    from sign_detector.cslr2_detector import (
        _load_components, _get_word_embeddings,
    )
    cslr2_cfg = cfg["sign_detector"]["cslr2"]
    video_encoder, video_token_ll, text_word_ll = _load_components(
        cslr2_cfg["checkpoint"], device
    )

    # ── Vocabulary & word embeddings ──────────────────────────────────────────
    with open(cslr2_cfg["vocab_path"], "rb") as f:
        raw_vocab = pickle.load(f)
    if isinstance(raw_vocab, dict):
        vocab = [None] * len(raw_vocab)
        for gloss, idx in raw_vocab.items():
            vocab[idx] = str(gloss).upper()
    else:
        vocab = [str(g).upper() for g in raw_vocab]
    gloss_to_idx = {g: i for i, g in enumerate(vocab) if g is not None}

    with torch.no_grad():
        raw_word_embds = pickle.load(open(cslr2_cfg["word_embds_path"], "rb"))
        raw_word_embds = torch.as_tensor(
            np.array(raw_word_embds), dtype=torch.float32
        ).to(device)
        word_embds_256 = F.normalize(text_word_ll(raw_word_embds), dim=-1)

    # ── Annotations ──────────────────────────────────────────────────────────
    annotations = _read_annotations(args.annotations)
    clips = [a for a in annotations if a["gloss"] in gloss_to_idx]
    if len(clips) < len(annotations):
        print(f"[ablation] {len(annotations)-len(clips)} clips excluded "
              f"(gloss not in vocab)")
    print(f"[ablation] {len(clips)} clips for retrieval eval")

    targets = [gloss_to_idx[a["gloss"]] for a in clips]

    # ── ViT feature extraction (once, shared across all buffer sizes) ─────────
    print("[ablation] Extracting ViT features (one-time)…")
    from torchvision.models import ViT_B_16_Weights, vit_b_16
    from torchvision import transforms
    vit = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
    vit.heads = torch.nn.Identity()
    vit.eval().to(device)
    for p in vit.parameters():
        p.requires_grad_(False)
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224), antialias=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    all_feats = []
    for i, ann in enumerate(clips):
        print(f"\r[ablation]   clip {i+1}/{len(clips)}", end="", flush=True)
        frames = _extract_frames(ann["video_path"], ann["start_sec"], ann["end_sec"])
        all_feats.append(_extract_vit_features(vit, preprocess, frames, device))
    print()

    del vit  # free GPU memory before running encoder sweeps

    # ── Sweep buffer sizes ────────────────────────────────────────────────────
    results = {}
    print(f"\n{'Buffer T':>8}  {'Top-1':>6}  {'Top-5':>6}  {'Latency (ms)':>13}")
    print("-" * 42)

    for T in args.buffer_sizes:
        metrics = _run_one_buffer_size(
            T, all_feats, word_embds_256, video_encoder,
            video_token_ll, targets, device,
        )
        results[T] = metrics
        print(f"  {T:>6}    {metrics['top1']:>5.1f}  {metrics['top5']:>5.1f}"
              f"  ≈ {metrics['latency_ms']:>5.1f} ms")

    with open(args.output, "w") as f:
        json.dump({str(k): v for k, v in results.items()}, f, indent=2)
    print(f"\n[ablation] Results saved to {args.output}")

    return results


if __name__ == "__main__":
    main()
