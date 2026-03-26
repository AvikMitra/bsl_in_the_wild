import argparse
import copy
import json
import math
import os

import lmdb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import T5EncoderModel, T5Tokenizer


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
        b = query.size(0)
        query, key, value = [
            l(x).view(b, -1, self.h, self.d_k).transpose(1, 2)
            for l, x in zip(self.linears, (query, key, value))
        ]
        x, self.attn = self.attention(
            query, key, value, mask=mask, dropout=self.dropout
        )
        x = x.transpose(1, 2).contiguous().view(b, -1, self.h * self.d_k)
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


class ContrastiveSignModel(nn.Module):

    def __init__(self, d_video=768, d_text=1024, d_proj=256):
        super().__init__()
        self.video_encoder = _make_video_encoder(contrastive=True)

        self.video_seq_ll   = nn.Linear(d_video, d_proj)
        self.video_token_ll = nn.Linear(d_video, d_proj)
        self.text_sent_ll   = nn.Linear(d_text,  d_proj)
        self.text_word_ll   = nn.Linear(d_text,  d_proj)

    def encode_video(self, features):
        enc_out, _ = self.video_encoder(features)
        cls_out    = enc_out[:, 0, :]
        frame_out  = enc_out[:, 1:, :]

        seq_emb   = F.normalize(self.video_seq_ll(cls_out),    dim=-1)
        token_emb = F.normalize(self.video_token_ll(frame_out), dim=-1)
        return seq_emb, token_emb

    def project_text_sent(self, sent_feats):
        return F.normalize(self.text_sent_ll(sent_feats), dim=-1)

    def project_text_word(self, word_feats):
        return F.normalize(self.text_word_ll(word_feats), dim=-1)

    def forward(self, features):
        return self.encode_video(features)


class HNNCELoss(nn.Module):

    def __init__(self, temperature=0.07, hard_neg_threshold=0.5,
                 hard_neg_boost=2.0):
        super().__init__()
        self.temperature        = temperature
        self.hard_neg_threshold = hard_neg_threshold
        self.hard_neg_boost     = hard_neg_boost

    def forward(self, video_emb, text_emb):
        B = video_emb.size(0)
        device = video_emb.device

        S = torch.matmul(video_emb, text_emb.T)
        logits = S / self.temperature

        eye = torch.eye(B, device=device, dtype=torch.bool)
        hard_mask = (~eye) & (S > self.hard_neg_threshold)

        boost = torch.ones_like(logits)
        boost[hard_mask] = self.hard_neg_boost
        logits = logits * boost

        targets = torch.arange(B, device=device)

        loss_v2t = F.cross_entropy(logits,   targets)
        loss_t2v = F.cross_entropy(logits.T, targets)
        return (loss_v2t + loss_t2v) / 2.0


class BOBSLDataset(Dataset):

    def __init__(self, manifest_path, lmdb_path, max_frames=32, feat_dim=768):
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.lmdb_path  = lmdb_path
        self.max_frames = max_frames
        self.feat_dim   = feat_dim
        self._env       = None  # opened lazily

    def _get_env(self):
        if self._env is None:
            self._env = lmdb.open(
                self.lmdb_path,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
            )
        return self._env

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        item     = self.manifest[idx]
        clip_id  = item["clip_id"]
        n_frames = item["num_frames"]
        subtitle = item["subtitle"]

        env = self._get_env()
        frames = []
        with env.begin(write=False) as txn:
            for fi in range(n_frames):
                key  = f"{clip_id}_{fi:06d}".encode()
                val  = txn.get(key)
                if val is None:
                    feat = np.zeros(self.feat_dim, dtype=np.float32)
                else:
                    feat = np.frombuffer(val, dtype=np.float32).copy()
                frames.append(feat)

        # pad or truncate
        if len(frames) < self.max_frames:
            pad = [np.zeros(self.feat_dim, dtype=np.float32)
                   for _ in range(self.max_frames - len(frames))]
            frames = frames + pad
        else:
            frames = frames[: self.max_frames]

        features = torch.from_numpy(np.stack(frames))
        return features, subtitle


def collate_fn(batch):
    features, subtitles = zip(*batch)
    return torch.stack(features, dim=0), list(subtitles)


@torch.no_grad()
def encode_text_batch(subtitles, t5_tokenizer, t5_encoder, device):
    enc = t5_tokenizer(
        subtitles,
        padding=True,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    out       = t5_encoder(**enc).last_hidden_state
    attn_mask = enc["attention_mask"]

    mask_f   = attn_mask.unsqueeze(-1).float()
    sent_emb = (out * mask_f).sum(1) / mask_f.sum(1).clamp(min=1e-9)

    word_embs   = []
    word_counts = []

    for b_idx, subtitle in enumerate(subtitles):
        words = subtitle.split()
        if not words:
            word_embs.append(sent_emb[b_idx].unsqueeze(0))
            word_counts.append(1)
            continue

        single_enc = t5_tokenizer(
            subtitle,
            add_special_tokens=True,
            return_tensors="pt",
        ).to(device)

        wids = single_enc.word_ids(batch_index=0)

        word_token_map = {}
        for tok_pos, wid in enumerate(wids):
            if wid is not None:
                word_token_map.setdefault(wid, []).append(tok_pos)

        token_out = out[b_idx]

        word_vecs = []
        for wid in range(len(words)):
            positions = word_token_map.get(wid, [])
            if positions:
                word_vecs.append(token_out[positions].mean(0))
            else:
                word_vecs.append(sent_emb[b_idx])

        word_embs.append(torch.stack(word_vecs))
        word_counts.append(len(words))

    return sent_emb, word_embs, word_counts


def _sign_retrieval_loss(video_token_emb, word_embs, word_counts,
                         model, hn_loss_fn):
    B = video_token_emb.size(0)
    device = video_token_emb.device

    v_mean = F.normalize(video_token_emb.mean(dim=1), dim=-1)

    clip_word_embs = []
    for i in range(B):
        w_raw  = word_embs[i].to(device)
        w_proj = model.project_text_word(w_raw)
        clip_word_embs.append(F.normalize(w_proj.mean(0), dim=-1))

    t_mean = torch.stack(clip_word_embs, dim=0)

    return hn_loss_fn(v_mean, t_mean)


def train_epoch(model, t5_tokenizer, t5_encoder, loader, optimizer,
                hn_loss_fn, device,
                lambda_sent=0.9, lambda_sign=0.0075):
    model.train()
    total_loss = 0.0
    n_batches  = 0

    pbar = tqdm(loader, desc="  train", leave=False, dynamic_ncols=True)
    for features, subtitles in pbar:
        features = features.to(device)

        sent_emb, word_embs, word_counts = encode_text_batch(
            subtitles, t5_tokenizer, t5_encoder, device
        )

        video_seq_emb, video_token_emb = model.encode_video(features)
        text_sent_emb = model.project_text_sent(sent_emb)

        l_sent = hn_loss_fn(video_seq_emb, text_sent_emb)
        l_sign = _sign_retrieval_loss(
            video_token_emb, word_embs, word_counts, model, hn_loss_fn
        )
        loss = lambda_sent * l_sent + lambda_sign * l_sign

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches  += 1
        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            l_sent=f"{l_sent.item():.4f}",
            l_sign=f"{l_sign.item():.4f}",
        )

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def val_epoch(model, t5_tokenizer, t5_encoder, loader, hn_loss_fn, device,
              lambda_sent=0.9, lambda_sign=0.0075):
    model.eval()
    total_loss = 0.0
    n_batches  = 0

    pbar = tqdm(loader, desc="  val  ", leave=False, dynamic_ncols=True)
    for features, subtitles in pbar:
        features = features.to(device)

        sent_emb, word_embs, word_counts = encode_text_batch(
            subtitles, t5_tokenizer, t5_encoder, device
        )

        video_seq_emb, video_token_emb = model.encode_video(features)
        text_sent_emb = model.project_text_sent(sent_emb)

        l_sent = hn_loss_fn(video_seq_emb, text_sent_emb)
        l_sign = _sign_retrieval_loss(
            video_token_emb, word_embs, word_counts, model, hn_loss_fn
        )
        loss = lambda_sent * l_sent + lambda_sign * l_sign

        total_loss += loss.item()
        n_batches  += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(n_batches, 1)


def _save_checkpoint(path, model, optimizer, epoch, val_loss):
    torch.save(
        {
            "epoch":     epoch,
            "model":     model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_loss":  val_loss,
        },
        path,
    )


def _load_checkpoint(path, model, optimizer, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    start_epoch = ckpt["epoch"] + 1
    best_val    = ckpt.get("val_loss", float("inf"))
    print(
        f"[resume] Loaded checkpoint '{path}'  "
        f"(epoch {ckpt['epoch']}, val_loss={best_val:.4f})"
    )
    return start_epoch, best_val


def main():
    parser = argparse.ArgumentParser(
        description="Train contrastive BSL sign recognition model"
    )
    parser.add_argument("--manifest-train", required=True)
    parser.add_argument("--manifest-val",   required=True)
    parser.add_argument("--lmdb-train",     required=True)
    parser.add_argument("--lmdb-val",       required=True)
    parser.add_argument("--output-dir",     required=True)
    parser.add_argument("--epochs",     type=int,   default=20)
    parser.add_argument("--batch-size", type=int,   default=64)
    parser.add_argument("--lr",         type=float, default=5e-5)
    parser.add_argument("--max-frames", type=int,   default=32)
    parser.add_argument("--device",     default="cuda")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--temperature",         type=float, default=0.07)
    parser.add_argument("--hard-neg-threshold",  type=float, default=0.5)
    parser.add_argument("--hard-neg-boost",      type=float, default=2.0)
    parser.add_argument("--lambda-sent",  type=float, default=0.9)
    parser.add_argument("--lambda-sign",  type=float, default=0.0075)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available()
                          or args.device == "cpu" else "cpu")
    print(f"[train] Using device: {device}")

    print("[train] Building datasets…")
    train_ds = BOBSLDataset(args.manifest_train, args.lmdb_train,
                            max_frames=args.max_frames)
    val_ds   = BOBSLDataset(args.manifest_val,   args.lmdb_val,
                            max_frames=args.max_frames)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
        drop_last=False,
    )
    print(
        f"[train] Train clips: {len(train_ds):,}  "
        f"Val clips: {len(val_ds):,}"
    )

    print("[train] Loading T5-large (frozen)…")
    t5_tokenizer = T5Tokenizer.from_pretrained("t5-large")
    t5_encoder   = T5EncoderModel.from_pretrained("t5-large").to(device).eval()
    for p in t5_encoder.parameters():
        p.requires_grad_(False)
    print("[train] T5-large loaded and frozen.")

    print("[train] Building ContrastiveSignModel…")
    model = ContrastiveSignModel().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    hn_loss = HNNCELoss(
        temperature=args.temperature,
        hard_neg_threshold=args.hard_neg_threshold,
        hard_neg_boost=args.hard_neg_boost,
    )

    start_epoch = 0
    best_val    = float("inf")
    if args.checkpoint is not None:
        start_epoch, best_val = _load_checkpoint(
            args.checkpoint, model, optimizer, device
        )

    best_path = os.path.join(args.output_dir, "model_best.pth")
    last_path = os.path.join(args.output_dir, "model_last.pth")

    print(f"[train] Starting training for {args.epochs} epoch(s)…")
    for epoch in range(start_epoch, args.epochs):
        print(f"\nEpoch [{epoch + 1}/{args.epochs}]")

        train_loss = train_epoch(
            model, t5_tokenizer, t5_encoder, train_loader, optimizer,
            hn_loss, device,
            lambda_sent=args.lambda_sent,
            lambda_sign=args.lambda_sign,
        )
        val_loss = val_epoch(
            model, t5_tokenizer, t5_encoder, val_loader,
            hn_loss, device,
            lambda_sent=args.lambda_sent,
            lambda_sign=args.lambda_sign,
        )

        print(
            f"  train_loss={train_loss:.4f}  "
            f"val_loss={val_loss:.4f}"
            + ("  *** best ***" if val_loss < best_val else "")
        )

        _save_checkpoint(last_path, model, optimizer, epoch, val_loss)

        if val_loss < best_val:
            best_val = val_loss
            _save_checkpoint(best_path, model, optimizer, epoch, val_loss)
            print(f"  Saved best checkpoint → {best_path}")

    print(f"\n[train] Done.  Best val_loss={best_val:.4f}")
    print(f"  Best checkpoint : {best_path}")
    print(f"  Last checkpoint : {last_path}")


if __name__ == "__main__":
    main()
