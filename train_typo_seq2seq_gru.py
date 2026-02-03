#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# -----------------------------
# Vocabulary (char-level)
# -----------------------------
SPECIAL = ["[PAD]", "[BOS]", "[EOS]", "[UNK]"]
PAD, BOS, EOS, UNK = 0, 1, 2, 3

ALPHABET = list("abcdefghijklmnopqrstuvwxyz")


def build_vocab() -> Tuple[Dict[str, int], Dict[int, str]]:
    stoi: Dict[str, int] = {tok: i for i, tok in enumerate(SPECIAL)}
    for ch in ALPHABET:
        stoi[ch] = len(stoi)
    itos = {i: s for s, i in stoi.items()}
    return stoi, itos


def normalize_word(s: str) -> str:
    s = s.strip().lower()
    out = []
    for ch in s:
        if "a" <= ch <= "z":
            out.append(ch)
    return "".join(out)


def encode(s: str, stoi: Dict[str, int], max_len: int) -> Tuple[List[int], int]:
    """
    Encode string to ids with [BOS] ... [EOS], padded to max_len.
    Returns (ids, length)
    length includes BOS/EOS.
    """
    s = normalize_word(s)
    ids = [BOS]
    for ch in s:
        ids.append(stoi.get(ch, UNK))
        if len(ids) >= max_len - 1:
            break
    ids.append(EOS)
    length = len(ids)
    if length < max_len:
        ids.extend([PAD] * (max_len - length))
    else:
        ids = ids[:max_len]
        length = max_len
        ids[-1] = EOS
    return ids, length


def decode(ids: List[int], itos: Dict[int, str]) -> str:
    out = []
    for t in ids:
        if t == BOS or t == PAD:
            continue
        if t == EOS:
            break
        out.append(itos.get(t, ""))
    return "".join(out)


# -----------------------------
# Dataset
# -----------------------------
@dataclass
class Example:
    src: str
    tgt: str


class JsonlPairDataset(Dataset):
    def __init__(self, path: str, stoi: Dict[str, int], max_len: int):
        self.stoi = stoi
        self.max_len = max_len
        self.data: List[Example] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                src = normalize_word(obj.get("src", ""))
                tgt = normalize_word(obj.get("tgt", ""))
                if not src or not tgt:
                    continue
                self.data.append(Example(src=src, tgt=tgt))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        ex = self.data[idx]
        src_ids, src_len = encode(ex.src, self.stoi, self.max_len)
        tgt_ids, tgt_len = encode(ex.tgt, self.stoi, self.max_len)

        dec_in = tgt_ids[:-1]
        dec_out = tgt_ids[1:]

        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(src_len, dtype=torch.long),
            torch.tensor(dec_in, dtype=torch.long),
            torch.tensor(dec_out, dtype=torch.long),
        )


# -----------------------------
# Model: GRU Seq2Seq
# -----------------------------
class Seq2SeqGRU(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        emb_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)

        self.enc = nn.GRU(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dec = nn.GRU(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_dim, vocab_size)

        self.register_buffer("pad_id", torch.tensor(PAD, dtype=torch.long))
        self.register_buffer("bos_id", torch.tensor(BOS, dtype=torch.long))
        self.register_buffer("eos_id", torch.tensor(EOS, dtype=torch.long))

    def encode(self, src_ids: torch.Tensor, src_len: torch.Tensor) -> torch.Tensor:
        x = self.emb(src_ids)
        x = self.dropout(x)
        _, h_n = self.enc(x)
        return h_n

    def decode_teacher(self, dec_in: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
        y = self.emb(dec_in)
        y = self.dropout(y)
        out, _ = self.dec(y, h0)
        out = self.dropout(out)
        logits = self.proj(out)
        return logits

    def forward(
        self, src_ids: torch.Tensor, src_len: torch.Tensor, dec_in: torch.Tensor
    ) -> torch.Tensor:
        h = self.encode(src_ids, src_len)
        logits = self.decode_teacher(dec_in, h)
        return logits

    @torch.jit.export
    def beam_search(
        self,
        src_ids_1d: torch.Tensor,
        beam_size: int = 8,
        max_len: int = 24,
        length_penalty: float = 0.6,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        src = src_ids_1d.unsqueeze(0)
        pad = int(self.pad_id.item())
        T = int(src.size(1))
        l = 0
        for i in range(T):
            if int(src[0, i].item()) == pad:
                break
            l += 1
        if l <= 0:
            l = 1
        src_len = torch.tensor([l], dtype=torch.long, device=src.device)

        h0 = self.encode(src, src_len)

        bos = int(self.bos_id.item())
        eos = int(self.eos_id.item())

        seqs = torch.full((1, 1), bos, dtype=torch.long, device=src.device)
        scores = torch.zeros((1,), dtype=torch.float, device=src.device)
        lengths = torch.ones((1,), dtype=torch.long, device=src.device)

        h = h0

        for step in range(1, max_len):
            beam = int(seqs.size(0))
            last = seqs[:, -1]
            emb = self.emb(last).unsqueeze(1)
            out, h_new = self.dec(emb, h)
            logits = self.proj(out.squeeze(1))
            logp = F.log_softmax(logits, dim=-1)

            ended = last.eq(eos)
            if bool(ended.any().item()):
                neg_inf = torch.tensor(-1e9, device=src.device)
                logp = torch.where(
                    ended.unsqueeze(1),
                    torch.where(
                        torch.arange(logp.size(1), device=src.device)
                        .unsqueeze(0)
                        .eq(eos),
                        logp,
                        neg_inf,
                    ),
                    logp,
                )

            total = scores.unsqueeze(1) + logp
            V = int(total.size(1))
            flat = total.view(-1)
            topk = min(beam_size, int(flat.size(0)))
            top_vals, top_idx = torch.topk(flat, k=topk, largest=True, sorted=True)

            new_seqs = torch.empty(
                (topk, step + 1), dtype=torch.long, device=src.device
            )
            new_scores = torch.empty((topk,), dtype=torch.float, device=src.device)
            new_lengths = torch.empty((topk,), dtype=torch.long, device=src.device)
            new_h = torch.empty(
                (h_new.size(0), topk, h_new.size(2)),
                dtype=h_new.dtype,
                device=src.device,
            )

            for i in range(topk):
                fi = int(top_idx[i].item())
                prev_beam = fi // V
                tok = fi % V

                new_seqs[i, :-1] = seqs[prev_beam]
                new_seqs[i, -1] = tok
                new_scores[i] = top_vals[i]

                prev_len = int(lengths[prev_beam].item())
                if int(seqs[prev_beam, -1].item()) == eos:
                    new_lengths[i] = prev_len
                else:
                    new_lengths[i] = prev_len + 1

                new_h[:, i, :] = h_new[:, prev_beam, :]

            seqs = new_seqs
            scores = new_scores
            lengths = new_lengths
            h = new_h

            if bool(seqs[:, -1].eq(eos).all().item()):
                break

        lp = lengths.to(torch.float) ** length_penalty
        final_scores = scores / lp

        k = min(beam_size, int(seqs.size(0)))
        _, order = torch.topk(final_scores, k=k, largest=True, sorted=True)

        out_seqs = torch.full((k, max_len), pad, dtype=torch.long, device=src.device)
        out_lens = torch.empty((k,), dtype=torch.long, device=src.device)

        for i in range(k):
            b = int(order[i].item())
            cur = seqs[b]
            cur_len = int(lengths[b].item())
            out_lens[i] = cur_len
            copy_len = min(max_len, int(cur.size(0)))
            out_seqs[i, :copy_len] = cur[:copy_len]

        return out_seqs, out_lens


# -----------------------------
# Utils
# -----------------------------
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate(batch):
    src_ids = torch.stack([b[0] for b in batch], dim=0)
    src_len = torch.stack([b[1] for b in batch], dim=0)
    dec_in = torch.stack([b[2] for b in batch], dim=0)
    dec_out = torch.stack([b[3] for b in batch], dim=0)
    return src_ids, src_len, dec_in, dec_out


def compute_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    B, T, V = logits.size()
    logits = logits.view(B * T, V)
    targets = targets.view(B * T)
    return F.cross_entropy(logits, targets, ignore_index=PAD)


def _fmt_time(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    m = int(seconds) // 60
    s = int(seconds) % 60
    h = m // 60
    m = m % 60
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:d}:{s:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="train.jsonl path")
    ap.add_argument("--out_dir", required=True, help="output directory")
    ap.add_argument("--max_len", type=int, default=24)

    ap.add_argument("--emb_dim", type=int, default=64)
    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)

    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--grad_clip", type=float, default=1.0)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])

    # 進捗表示設定
    ap.add_argument(
        "--log_interval", type=int, default=50, help="print progress every N steps"
    )
    ap.add_argument(
        "--log_seconds",
        type=float,
        default=2.0,
        help="print progress at least every N seconds (0=disable)",
    )
    ap.add_argument(
        "--ema", type=float, default=0.98, help="EMA factor for running loss (0-1)"
    )

    args = ap.parse_args()
    set_seed(args.seed)

    stoi, itos = build_vocab()
    vocab_size = len(stoi)

    ds = JsonlPairDataset(args.train, stoi=stoi, max_len=args.max_len)
    if len(ds) == 0:
        raise SystemExit("No training examples loaded.")

    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
        pin_memory=False,
        drop_last=True,
    )

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    model = Seq2SeqGRU(
        vocab_size=vocab_size,
        emb_dim=args.emb_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.layers,
        dropout=args.dropout,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"stoi": stoi, "itos": itos, "max_len": args.max_len},
            f,
            ensure_ascii=False,
            indent=2,
        )

    best_loss = float("inf")

    steps_per_epoch = len(dl)
    total_steps = steps_per_epoch * args.epochs

    global_step = 0
    train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.time()

        total = 0.0
        steps = 0

        # progress state
        ema_loss = None
        last_log_time = time.time()

        for step_idx, (src_ids, src_len, dec_in, dec_out) in enumerate(dl, start=1):
            global_step += 1

            src_ids = src_ids.to(device)
            src_len = src_len.to(device)
            dec_in = dec_in.to(device)
            dec_out = dec_out.to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(src_ids, src_len, dec_in)
            loss = compute_loss(logits, dec_out)

            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

            loss_val = float(loss.item())
            total += loss_val
            steps += 1

            # EMA for smoother display
            if ema_loss is None:
                ema_loss = loss_val
            else:
                ema_loss = args.ema * ema_loss + (1.0 - args.ema) * loss_val

            # logging condition: every N steps OR every N seconds
            now = time.time()
            by_step = args.log_interval > 0 and (step_idx % args.log_interval == 0)
            by_time = args.log_seconds > 0 and (now - last_log_time) >= args.log_seconds

            if by_step or by_time or step_idx == 1 or step_idx == steps_per_epoch:
                last_log_time = now

                # ETA calc (based on average step time so far in this epoch)
                elapsed_epoch = now - epoch_start
                step_time = elapsed_epoch / max(1, step_idx)
                remaining_steps_epoch = steps_per_epoch - step_idx
                eta_epoch = remaining_steps_epoch * step_time

                elapsed_total = now - train_start
                step_time_total = elapsed_total / max(1, global_step)
                remaining_steps_total = total_steps - global_step
                eta_total = remaining_steps_total * step_time_total

                pct = (step_idx / max(1, steps_per_epoch)) * 100.0
                lr = opt.param_groups[0]["lr"]

                print(
                    f"[epoch {epoch}/{args.epochs}] "
                    f"{step_idx:>5}/{steps_per_epoch} ({pct:>6.2f}%) "
                    f"loss={loss_val:.4f} ema={ema_loss:.4f} "
                    f"lr={lr:.2e} "
                    f"eta_epoch={_fmt_time(eta_epoch)} eta_total={_fmt_time(eta_total)}"
                )

        avg = total / max(1, steps)
        print(
            f"[epoch {epoch}] avg_loss={avg:.4f} time={_fmt_time(time.time() - epoch_start)}"
        )

        # checkpoint
        ckpt_path = os.path.join(args.out_dir, "last.pt")
        torch.save({"model": model.state_dict(), "args": vars(args)}, ckpt_path)

        if avg < best_loss:
            best_loss = avg
            torch.save(
                {"model": model.state_dict(), "args": vars(args)},
                os.path.join(args.out_dir, "best.pt"),
            )

    # Export TorchScript (script)
    model.eval()
    scripted = torch.jit.script(model.cpu())
    ts_path = os.path.join(args.out_dir, "typo_gru_seq2seq.pt")
    scripted.save(ts_path)
    print(f"[done] TorchScript saved: {ts_path}")
    
    from torch.utils.mobile_optimizer import optimize_for_mobile

    optimized = optimize_for_mobile(scripted)

    ptl_path = os.path.join(args.out_dir, "typo_gru_seq2seq.ptl")
    optimized._save_for_lite_interpreter(ptl_path)
    print(f"[done] Lite model saved: {ptl_path}")

if __name__ == "__main__":
    main()
