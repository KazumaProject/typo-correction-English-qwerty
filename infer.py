#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import torch

# ---- あなたの train スクリプトと同じ定義が必要 ----
SPECIAL = ["[PAD]", "[BOS]", "[EOS]", "[UNK]"]
PAD, BOS, EOS, UNK = 0, 1, 2, 3
ALPHABET = list("abcdefghijklmnopqrstuvwxyz")


def normalize_word(s: str) -> str:
    s = s.strip().lower()
    out = []
    for ch in s:
        if "a" <= ch <= "z":
            out.append(ch)
    return "".join(out)


def encode(s: str, stoi, max_len: int):
    s = normalize_word(s)
    ids = [BOS]
    for ch in s:
        ids.append(stoi.get(ch, UNK))
        if len(ids) >= max_len - 1:
            break
    ids.append(EOS)
    if len(ids) < max_len:
        ids.extend([PAD] * (max_len - len(ids)))
    else:
        ids = ids[:max_len]
        ids[-1] = EOS
    return torch.tensor(ids, dtype=torch.long)


def decode(ids, itos):
    out = []
    for t in ids:
        t = int(t)
        if t == BOS or t == PAD:
            continue
        if t == EOS:
            break
        out.append(itos.get(str(t), ""))  # vocab.json は key が文字列になりがち
    return "".join(out)


# ---- TorchScript を直接使う（Androidと同じ） ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model_ts", required=True, help="typo_gru_seq2seq.pt (TorchScript)"
    )
    ap.add_argument("--vocab", required=True, help="vocab.json")
    ap.add_argument("--beam_size", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=24)
    ap.add_argument("--length_penalty", type=float, default=0.6)
    args = ap.parse_args()

    with open(args.vocab, "r", encoding="utf-8") as f:
        v = json.load(f)
    stoi = v["stoi"]
    itos = v["itos"]
    max_len = int(v.get("max_len", args.max_len))

    model = torch.jit.load(args.model_ts, map_location="cpu")
    model.eval()

    print("Type a word (Ctrl+C to exit)")
    while True:
        try:
            s = input("> ").strip()
        except KeyboardInterrupt:
            print("\nbye")
            break
        if not s:
            continue

        src = encode(s, stoi, max_len=max_len)  # [T]
        seqs, lens = model.beam_search(
            src,
            args.beam_size,
            args.max_len,
            args.length_penalty,
        )
        # seqs: [K, max_len]
        for i in range(seqs.size(0)):
            hyp = decode(seqs[i].tolist(), itos)
            print(f"  {i+1}. {hyp}")


if __name__ == "__main__":
    main()
