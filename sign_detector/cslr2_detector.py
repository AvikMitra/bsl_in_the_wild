"""CSLR2-based BSL sign detector.

Inference pipeline per frame:
  1. Preprocess BGR crop → normalised tensor
  2. Extract 768-dim visual feature with ViT-B/16 (CLS token)
  3. Append feature to a rolling buffer
  4. When buffer is full: run CSLR2 transformer → frame-level token embeddings
  5. Cosine nearest-neighbour match against projected word embeddings → gloss
  6. Temporal majority vote over the buffer → single label + confidence

Required config keys (under sign_detector.cslr2 in config.yaml):
  checkpoint       - path to the model_best.pth checkpoint file
  vocab_path       - path to the vocabulary pickle (dict gloss→idx or list)
  word_embds_path  - path to pre-computed T5-large word embeddings pickle
                     (optional; computed and cached on first run if absent)

Optional config keys:
  buffer_size      - frames to accumulate before running the transformer (default: 32)
  predict_interval - run transformer every N frames (default: 1)
"""

import collections
import copy
import math
import os
import pickle
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torchvision import transforms
from torchvision.models import ViT_B_16_Weights, vit_b_16

from .base import SignDetectorBase



def _clones(module, nb_clones):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(nb_clones)])


class _LayerNorm(nn.Module):
    def __init__(self, size, eps=1e-6):
        super().__init__()
        self.a_2 = nn.Parameter(torch.ones(size))
        self.b_2 = nn.Parameter(torch.zeros(size))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


class _SublayerConnection(nn.Module):
    def __init__(self, size, dropout):
        super().__init__()
        self.norm = _LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class _MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super().__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        self.linears = _clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    @staticmethod
    def attention(query, key, value, mask=None, dropout=None):
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.float().masked_fill(mask == 0, -1e9)
        p_attn = F.softmax(scores, dim=-1)
        if dropout is not None:
            p_attn = dropout(p_attn)
        return torch.matmul(p_attn, value), p_attn

    def forward(self, query, key, value, mask=None):
        if mask is not None:
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)
        query, key, value = [
            l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for l, x in zip(self.linears, (query, key, value))
        ]
        x, self.attn = self.attention(query, key, value, mask=mask,
                                      dropout=self.dropout)
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)


class _PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class _EncoderLayer(nn.Module):
    def __init__(self, size, self_attention, feed_forward, dropout):
        super().__init__()
        self.self_attention = self_attention
        self.feed_forward = feed_forward
        self.sublayer = _clones(_SublayerConnection(size, dropout), 2)
        self.size = size

    def forward(self, x, mask=None):
        x = self.sublayer[0](x, lambda x: self.self_attention(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)


class _Encoder(nn.Module):
    def __init__(self, layer, N, final_norm=True):
        super().__init__()
        self.layers = _clones(layer, N)
        if final_norm:
            self.norm = _LayerNorm(layer.size)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x) if hasattr(self, "norm") else x


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + Variable(self.pe[:, : x.size(1)], requires_grad=False)
        return self.dropout(x)


class _Generator(nn.Module):
    def __init__(self, d_model, vocab):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        return self.proj(x)


class _EncoderWithLinear(nn.Module):

    def __init__(self, encoder, generator, src_embed, d_model=768,
                 contrastive=False):
        super().__init__()
        self.encoder = encoder
        self.generator = generator
        self.src_embed = src_embed
        self.contrastive = contrastive
        self.d_model = d_model
        self.cls_token = (
            nn.Parameter(torch.randn(1, 1, d_model)) if contrastive else None
        )

    def forward(self, src=None, src_mask=None):
        encoder_out, src_mask = self.encode(src, src_mask)
        if self.contrastive:
            return encoder_out, self.generator(encoder_out[:, 1:, :])
        return self.generator(encoder_out)

    def encode(self, src, src_mask):
        if isinstance(src, tuple):
            src, src_mask = src
        src_embeddings = self.src_embed(src)
        if self.contrastive:
            src_embeddings = torch.cat(
                [self.cls_token.expand(src_embeddings.size(0), -1, -1),
                 src_embeddings],
                dim=1,
            )
        return self.encoder(src_embeddings, src_mask), src_mask


def _make_video_encoder(vocab=8697, N=6, d_model=768, d_ff=2048,
                        h=8, dropout=0.1, contrastive=True):
    c = copy.deepcopy
    attn = _MultiHeadedAttention(h, d_model, dropout=dropout)
    ff = _PositionWiseFeedForward(d_model, d_ff, dropout=dropout)
    position = _PositionalEncoding(d_model, dropout)
    model = _EncoderWithLinear(
        encoder=_Encoder(_EncoderLayer(d_model, c(attn), c(ff), dropout), N),
        generator=_Generator(d_model, vocab),
        src_embed=position,
        d_model=d_model,
        contrastive=contrastive,
    )
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model


# ── Visual feature extractor ──────────────────────────────────────────────────

_PREPROCESS = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224), antialias=True),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def _build_vit(device):
    m = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
    m.heads = nn.Identity()
    m.eval().to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


# ── Vocabulary loading ────────────────────────────────────────────────────────

def _load_vocab(vocab_path):
    """Load vocabulary from JSON or pickle.

    Supported formats:
      JSON  {"0": "abandon", "1": "aberdeen", ...}  (idx → gloss, BOBSL default)
      JSON  {"abandon": 0, "aberdeen": 1, ...}       (gloss → idx)
      pkl   list of gloss strings
      pkl   dict gloss → idx  or  idx → gloss
    Returns a list of gloss strings indexed by integer position.
    """
    import json as _json
    ext = os.path.splitext(vocab_path)[1].lower()
    if ext == ".json":
        with open(vocab_path, "r", encoding="utf-8") as f:
            raw = _json.load(f)
        vocab = [None] * len(raw)
        for k, v in raw.items():
            # {"0": "abandon"} → idx is key, gloss is value
            if isinstance(v, str):
                vocab[int(k)] = v.upper()
            else:
                # {"abandon": 0} → gloss is key, idx is value
                vocab[int(v)] = str(k).upper()
    else:
        with open(vocab_path, "rb") as f:
            raw = pickle.load(f)
        if isinstance(raw, dict):
            vocab = [None] * len(raw)
            first_val = next(iter(raw.values()))
            if isinstance(first_val, int):
                # {gloss: idx}
                for gloss, idx in raw.items():
                    vocab[idx] = str(gloss).upper()
            else:
                # {idx: gloss}
                for idx, gloss in raw.items():
                    vocab[int(idx)] = str(gloss).upper()
        else:
            vocab = [str(g).upper() for g in raw]
    return vocab


# ── Checkpoint loading ────────────────────────────────────────────────────────

def _load_components(checkpoint_path, device):
    video_encoder  = _make_video_encoder()
    video_token_ll = nn.Linear(768, 256)
    text_word_ll   = nn.Linear(1024, 256)

    print(f"[CSLR2] Loading checkpoint: {checkpoint_path}")
    ckpt  = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    if any(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}

    def _sub(prefix):
        return {k[len(prefix):]: v
                for k, v in state.items() if k.startswith(prefix)}

    video_encoder.load_state_dict(_sub("video_encoder."), strict=True)
    video_token_ll.load_state_dict(_sub("video_token_ll."), strict=True)
    text_word_ll.load_state_dict(_sub("text_word_ll."), strict=True)

    for m in (video_encoder, video_token_ll, text_word_ll):
        m.eval().to(device)
        for p in m.parameters():
            p.requires_grad_(False)

    return video_encoder, video_token_ll, text_word_ll


# ── Word embeddings ───────────────────────────────────────────────────────────

def _get_word_embeddings(text_word_ll, vocab, word_embds_path,
                         checkpoint_path, device):
    """Return projected, L2-normalised word embeddings (vocab_size, 256)."""
    cache = (
        word_embds_path
        if word_embds_path
        else os.path.join(
            os.path.dirname(checkpoint_path), "word_embds_t5large.pkl"
        )
    )

    if os.path.exists(cache):
        print(f"[CSLR2] Loading word embeddings from {cache}")
        with open(cache, "rb") as f:
            raw = pickle.load(f)
        raw = torch.as_tensor(np.array(raw), dtype=torch.float32).to(device)
    else:
        print(
            "[CSLR2] word_embds_path not found — computing with T5-large "
            f"(one-time ~30 s, cached to {cache})"
        )
        from transformers import T5EncoderModel, T5Tokenizer

        tokenizer = T5Tokenizer.from_pretrained("t5-large")
        t5 = T5EncoderModel.from_pretrained("t5-large").to(device).eval()

        chunks, batch = [], 64
        with torch.no_grad():
            for i in range(0, len(vocab), batch):
                enc = tokenizer(
                    vocab[i : i + batch],
                    padding=True, truncation=True, return_tensors="pt"
                ).to(device)
                out  = t5(**enc).last_hidden_state        # (B, seq, 1024)
                mask = enc["attention_mask"].unsqueeze(-1).float()
                chunks.append(((out * mask).sum(1) / mask.sum(1)).cpu())
        raw = torch.cat(chunks).to(device)
        del t5

        with open(cache, "wb") as f:
            pickle.dump(raw.cpu().numpy(), f)

    with torch.no_grad():
        projected = F.normalize(text_word_ll(raw), dim=-1)  # (vocab, 256)
    return projected


# ── Detector ──────────────────────────────────────────────────────────────────

_BUFFERING = {"label": "buffering…", "confidence": 0.0}


class CSLR2Detector(SignDetectorBase):
    """BSL sign detector backed by cslr2 pretrained weights.

    Maintains an independent frame buffer and frame counter per tracked person
    so that multiple people signing simultaneously are handled correctly.
    Buffers for people who disappear are pruned automatically.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        print(f"[CSLR2] Using device: {self.device}")

        self._buffer_size      = cfg.get("buffer_size", 32)
        self._predict_interval = cfg.get("predict_interval", 1)

        # Per-person state — keyed by person_id (falls back to "default")
        self._buffers  = {}   # person_id -> deque of feature tensors
        self._counts   = {}   # person_id -> frame counter
        self._results  = {}   # person_id -> last prediction dict
        self._last_seen = {}  # person_id -> global frame number

        self._global_frame = 0

        print("[CSLR2] Loading ViT-B/16…")
        self._vit = _build_vit(self.device)

        self._video_encoder, self._video_token_ll, self._text_word_ll = (
            _load_components(cfg["checkpoint"], self.device)
        )

        print("[CSLR2] Loading vocabulary…")
        self._vocab = _load_vocab(cfg["vocab_path"])

        self._word_embds = _get_word_embeddings(
            self._text_word_ll,
            self._vocab,
            cfg.get("word_embds_path"),
            cfg["checkpoint"],
            self.device,
        )

        # Per-stage wall-clock timings (ms) from the most recent predict() call.
        # Keys: "vit_ms", "encoder_ms", "nn_lookup_ms"
        self._last_stage_ms: dict = {}

        print(
            f"[CSLR2] Ready — {len(self._vocab)} glosses, "
            f"buffer {self._buffer_size} frames per person"
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _ensure_person(self, pid):
        if pid not in self._buffers:
            self._buffers[pid]  = collections.deque(maxlen=self._buffer_size)
            self._counts[pid]   = 0
            self._results[pid]  = _BUFFERING

    def _prune_stale(self):
        """Remove state for people not seen in the last buffer_size frames."""
        stale = [
            pid for pid, last in self._last_seen.items()
            if self._global_frame - last > self._buffer_size
        ]
        for pid in stale:
            self._buffers.pop(pid, None)
            self._counts.pop(pid, None)
            self._results.pop(pid, None)
            self._last_seen.pop(pid, None)

    @torch.no_grad()
    def _extract_feature(self, crop_bgr: np.ndarray) -> torch.Tensor:
        import time
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        t = _PREPROCESS(rgb).unsqueeze(0).to(self.device)
        t0 = time.perf_counter()
        feat = self._vit(t).squeeze(0)  # (768,)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self._last_stage_ms["vit_ms"] = (time.perf_counter() - t0) * 1000
        return feat

    @torch.no_grad()
    def _run_inference(self, pid) -> dict:
        import time
        feats = torch.stack(list(self._buffers[pid])).unsqueeze(0)  # (1, T, 768)

        t0 = time.perf_counter()
        enc_out = self._video_encoder(feats)
        if isinstance(enc_out, tuple):
            enc_out = enc_out[0]          # (1, T+1, 768) — first token is CLS
        frame_tokens = enc_out[:, 1:, :]  # (1, T, 768) — skip CLS
        tokens = F.normalize(self._video_token_ll(frame_tokens), dim=-1)  # (1, T, 256)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self._last_stage_ms["encoder_ms"] = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        logits = tokens @ self._word_embds.T                               # (1, T, vocab)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self._last_stage_ms["nn_lookup_ms"] = (time.perf_counter() - t1) * 1000

        preds = logits[0].argmax(dim=-1).cpu().tolist()
        confs = logits[0].max(dim=-1).values.cpu().tolist()

        best     = Counter(preds).most_common(1)[0][0]
        avg_conf = float(np.mean([c for p, c in zip(preds, confs) if p == best]))
        label    = self._vocab[best] or f"gloss_{best}"
        return {"label": label, "confidence": avg_conf}

    def get_stage_timings(self) -> dict:
        """Return a copy of per-stage timings (ms) from the most recent predict() call."""
        return dict(self._last_stage_ms)

    # ── Public API ────────────────────────────────────────────────────────────

    def predict(self, crop: np.ndarray, person_id=None) -> dict:
        pid = person_id if person_id is not None else "default"
        self._global_frame += 1
        self._last_seen[pid] = self._global_frame
        self._ensure_person(pid)

        self._buffers[pid].append(self._extract_feature(crop))
        self._counts[pid] += 1

        if self._global_frame % (self._buffer_size * 2) == 0:
            self._prune_stale()

        if (len(self._buffers[pid]) < self._buffer_size
                or self._counts[pid] % self._predict_interval != 0):
            return self._results[pid]

        self._results[pid] = self._run_inference(pid)
        return self._results[pid]
