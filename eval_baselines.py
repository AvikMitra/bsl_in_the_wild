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
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    start_frame = int(start_sec * vid_fps)
    end_frame   = int(end_sec   * vid_fps)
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
    tp = sum(p == 1 and l == 1 for p, l in zip(preds, labels))
    fp = sum(p == 1 and l == 0 for p, l in zip(preds, labels))
    fn = sum(p == 0 and l == 1 for p, l in zip(preds, labels))
    tn = sum(p == 0 and l == 0 for p, l in zip(preds, labels))
    acc  = (tp + tn) / len(preds) if preds else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {"accuracy": acc, "precision": prec, "recall": rec}


def compute_retrieval_metrics(rankings, targets, vocab_size):
    top1 = top5 = mrr = 0.0
    n = len(targets)
    for ranked, tgt in zip(rankings, targets):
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
    import mediapipe as mp
    for frame in frames[::3]:  # sample every 3rd frame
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
    feats = []
    for frame in frames:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t = preprocess(rgb).unsqueeze(0).to(device)
        feats.append(vit(t).squeeze(0))
    if not feats:
        return torch.zeros(0, 768, device=device)
    return torch.stack(feats)


def load_vocab_and_embeddings(cfg, device):
    cslr2 = cfg["sign_detector"]["cslr2"]

    with open(cslr2["vocab_path"], "rb") as f:
        vocab_raw = pickle.load(f)
    if isinstance(vocab_raw, dict):
        vocab = [None] * len(vocab_raw)
        for gloss, idx in vocab_raw.items():
            vocab[idx] = str(gloss).upper()
    else:
        vocab = [str(g).upper() for g in vocab_raw]

    g2i = {g: i for i, g in enumerate(vocab) if g is not None}

    embds_path = cslr2.get("word_embds_path")
    if embds_path and os.path.exists(embds_path):
        with open(embds_path, "rb") as f:
            raw = pickle.load(f)
        raw = torch.as_tensor(np.array(raw), dtype=torch.float32).to(device)
    else:
        raise FileNotFoundError(
            f"word_embds_path not found: {embds_path}. "
            "Run the main pipeline once so it caches the embeddings."
        )

    return vocab, g2i, raw


def build_vit_nn_projection(cfg, device):
    ckpt_path = cfg["sign_detector"]["cslr2"]["checkpoint"]
    ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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
def vit_nn_ranked(feats, vid_proj, word_embds):
    if feats.shape[0] == 0:
        return list(range(word_embds.shape[0]))
    tokens = F.normalize(vid_proj(feats), dim=-1)
    pooled = tokens.mean(0, keepdim=True)
    pooled = F.normalize(pooled, dim=-1)
    sims   = (pooled @ word_embds.T).squeeze(0)
    return sims.argsort(descending=True).cpu().tolist()


def build_full_model(cfg, device):
    sys.path.insert(0, os.path.dirname(__file__))
    from sign_detector.cslr2_detector import CSLR2Detector
    detector = CSLR2Detector(cfg["sign_detector"]["cslr2"])
    return detector


@torch.no_grad()
def full_model_ranked(detector, feats, word_embds):
    if feats.shape[0] < detector._buffer_size:
        pad = detector._buffer_size - feats.shape[0]
        feats = torch.cat([feats, feats[-1:].expand(pad, -1)], dim=0)

    out = detector._video_encoder(feats.unsqueeze(0))
    if isinstance(out, tuple):
        out = out[0]
    frame_tokens = out[:, 1:, :]
    tokens  = F.normalize(detector._video_token_ll(frame_tokens), dim=-1)
    pooled  = tokens.mean(1)
    pooled  = F.normalize(pooled, dim=-1)
    sims    = (pooled @ word_embds.T).squeeze(0)
    return sims.argsort(descending=True).cpu().tolist()


@torch.no_grad()
def contrastive_predict_activity(feats, detector, word_embds, threshold=0.3):
    T_buf = detector._buffer_size
    if feats.shape[0] < T_buf:
        return 0  # still buffering

    if feats.shape[0] > T_buf:
        feats = feats[:T_buf]

    out = detector._video_encoder(feats.unsqueeze(0))
    if isinstance(out, tuple):
        out = out[0]
    frame_tokens = out[:, 1:, :]
    tokens       = F.normalize(detector._video_token_ll(frame_tokens), dim=-1)
    sims         = (tokens[0] @ word_embds.T)
    max_sim      = sims.max().item()
    return int(max_sim > threshold)


def main():
    parser = argparse.ArgumentParser(description="BSL baseline evaluation")
    parser.add_argument("--config",          default="config.yaml")
    parser.add_argument("--annotations",     required=True,
                        help="CSV file: video_path,start_sec,end_sec,gloss,is_signing")
    parser.add_argument("--output",          default="eval_results.json")
    parser.add_argument("--skip-activity",   action="store_true")
    parser.add_argument("--skip-retrieval",  action="store_true")
    parser.add_argument("--skip-mediapipe",  action="store_true")
    parser.add_argument("--device",          default=None)
    args = parser.parse_args()

    cfg    = load_config(args.config)
    device = torch.device(args.device or cfg.get("device", "cuda")
                          if torch.cuda.is_available() else "cpu")
    print(f"[eval] Device: {device}")

    annotations = read_annotations(args.annotations)
    print(f"[eval] Loaded {len(annotations)} annotated clips")

    print("[eval] Building ViT-B/16…")
    vit, preprocess = build_vit(device)

    vocab, g2i, raw_word_embds = load_vocab_and_embeddings(cfg, device)
    print(f"[eval] Vocabulary: {len(vocab)} glosses")

    clips = [a for a in annotations if a["gloss"] in g2i]
    missing = len(annotations) - len(clips)
    if missing:
        print(f"[eval] {missing} clips have glosses not in vocab — excluded from retrieval")

    results = {}

    vid_proj = text_ll = word_embds = detector = None
    try:
        print("[eval] Building projection heads from checkpoint…")
        vid_proj, text_ll = build_vit_nn_projection(cfg, device)
        with torch.no_grad():
            word_embds = F.normalize(text_ll(raw_word_embds), dim=-1)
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

        brightness_preds, mediapipe_preds, contrastive_preds, labels = [], [], [], []

        for i, ann in enumerate(annotations):
            print(f"\r[eval]   clip {i+1}/{len(annotations)}", end="", flush=True)
            frames = extract_frames(ann["video_path"], ann["start_sec"], ann["end_sec"])
            labels.append(ann["is_signing"])

            brightness_preds.append(brightness_predict_activity(frames))

            if mp_landmarker is not None:
                mediapipe_preds.append(
                    mediapipe_predict_activity(mp_landmarker, frames)
                )

            if detector is not None and word_embds is not None:
                feats = extract_clip_features(vit, preprocess, frames, device)
                contrastive_preds.append(
                    contrastive_predict_activity(feats, detector, word_embds)
                )

        print()
        results["activity"] = {
            "brightness_threshold": compute_activity_metrics(
                brightness_preds, labels),
        }
        if mediapipe_preds:
            results["activity"]["mediapipe"] = compute_activity_metrics(
                mediapipe_preds, labels)
        if contrastive_preds:
            results["activity"]["contrastive_model"] = compute_activity_metrics(
                contrastive_preds, labels)

        for method, m in results["activity"].items():
            print(f"  {method:30s}  acc={m['accuracy']*100:.1f}%  "
                  f"prec={m['precision']*100:.1f}%  rec={m['recall']*100:.1f}%")

    if not args.skip_retrieval and clips:
        print("\n[eval] === Gloss Retrieval ===")

        if vid_proj is None or detector is None:
            print("[eval] Skipping retrieval — contrastive model could not be loaded")
        else:
            freq_counter = collections.Counter(a["gloss"] for a in clips)
            top_idx      = g2i[freq_counter.most_common(1)[0][0]]

            targets      = [g2i[a["gloss"]] for a in clips]
            rand_preds   = []
            freq_preds   = []
            vit_ranked   = []
            full_preds   = []

            vocab_indices = list(range(len(vocab)))

            for i, ann in enumerate(clips):
                print(f"\r[eval]   clip {i+1}/{len(clips)}", end="", flush=True)
                frames = extract_frames(ann["video_path"], ann["start_sec"], ann["end_sec"])
                feats  = extract_clip_features(vit, preprocess, frames, device)

                shuffled = vocab_indices.copy()
                random.shuffle(shuffled)
                rand_preds.append(shuffled)

                rest = [i for i in vocab_indices if i != top_idx]
                random.shuffle(rest)
                freq_preds.append([top_idx] + rest)

                vit_ranked.append(
                    vit_nn_ranked(feats, vid_proj, word_embds)
                )

                full_preds.append(
                    full_model_ranked(detector, feats, word_embds)
                )

            print()
            results["retrieval"] = {
                "random":            compute_retrieval_metrics(rand_preds,  targets, len(vocab)),
                "frequency_prior":   compute_retrieval_metrics(freq_preds,  targets, len(vocab)),
                "vit_nn_no_encoder": compute_retrieval_metrics(vit_ranked,  targets, len(vocab)),
                "contrastive_model": compute_retrieval_metrics(full_preds,  targets, len(vocab)),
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
