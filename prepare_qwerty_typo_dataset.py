#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
prepare_qwerty_typo_dataset.py

Create (noisy -> clean) typo-correction pairs for English QWERTY typing mistakes,
but keep ONLY "common" English words using wordfreq (Zipf frequency), and
optionally remove NER-like tags (ORG/GPE/etc.) if present in the input.

Additionally (NEW):
  - You can "augment" target vocabulary with wordfreq's top-N common words even
    if they do NOT exist in the input file (e.g., because, the, and, ...).
  - You can also force-add specific words via --augment_words.

Input:
  - Plain text file with one token per line, OR tab/space-separated file.
    We use the FIRST column as the word.
    If your file has a POS/NER tag column, you can filter it (default expects 3rd column).
  - A .zip containing such a .txt/.tsv/.csv file.

Output:
  - JSONL: {"src": "...", "tgt": "..."} per line

Key features:
  - Filters targets (tgt) by "commonness" via wordfreq Zipf frequency
  - Optional: filter out named-entity tags like ORG/GPE/PERSON/etc.
  - QWERTY-adjacent substitutions/inserts more likely than random
  - Deletion, insertion, substitution, transposition supported
  - Optional identity pairs to prevent over-correction
  - Optional dedup of (src,tgt)

Install:
  pip install wordfreq

Example:
  python prepare_qwerty_typo_dataset.py \
    --input /path/to/1-grams_score_cost_pos_combined_with_ner.zip \
    --out train.jsonl \
    --num 500000 \
    --max_words 200000 \
    --min_zipf 3.9 \
    --disable_ner_filter \
    --augment_top_n 50000 \
    --augment_words "because,although" \
    --max_edits 4 \
    --seed 42
"""

import argparse
import json
import os
import random
import re
import zipfile
from dataclasses import dataclass
from heapq import heappush, heappushpop
from typing import Dict, Iterable, List, Optional, Tuple

from wordfreq import zipf_frequency, top_n_list

WORD_RE = re.compile(r"^[a-z]+$")


def open_maybe_zip(input_path: str, zip_inner: Optional[str] = None) -> Iterable[str]:
    """
    Yields lines from:
      - normal text file
      - zip: a specified inner file or the first .txt/.tsv/.csv inside.
    """
    if input_path.lower().endswith(".zip"):
        with zipfile.ZipFile(input_path, "r") as zf:
            inner = zip_inner
            if inner is None:
                names = zf.namelist()
                candidates = [
                    n for n in names if n.lower().endswith((".txt", ".tsv", ".csv"))
                ]
                inner = candidates[0] if candidates else names[0]
            with zf.open(inner, "r") as f:
                for raw in f:
                    yield raw.decode("utf-8", errors="replace")
    else:
        with open(input_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                yield line


def split_cols(line: str) -> List[str]:
    line = line.strip()
    if not line:
        return []
    return re.split(r"\s+", line)


def parse_word_and_tag(
    line: str,
    tag_col: int,
) -> Optional[Tuple[str, Optional[str]]]:
    """
    Parse a line into (word, tag).
    - Word: first column (lowercased).
    - Tag: tag_col column if exists, else None.
      tag_col is 0-based. default expects 2 (third column).
    """
    cols = split_cols(line)
    if not cols:
        return None

    word = cols[0].strip().lower()
    if not word or not WORD_RE.match(word):
        return None

    tag = None
    if tag_col >= 0 and tag_col < len(cols):
        tag = cols[tag_col].strip()

    return word, tag


@dataclass
class WordEntry:
    word: str
    weight: float  # we will use Zipf as weight for sampling


class AliasSampler:
    """
    O(1) weighted sampler using Vose's alias method.
    """

    def __init__(self, weights: List[float], rng: random.Random):
        self.rng = rng
        n = len(weights)
        if n == 0:
            raise ValueError("weights is empty")

        s = sum(weights)
        if s <= 0:
            raise ValueError("sum(weights) must be positive")

        scaled = [w * n / s for w in weights]
        self.prob = [0.0] * n
        self.alias = [0] * n

        small = []
        large = []
        for i, p in enumerate(scaled):
            if p < 1.0:
                small.append(i)
            else:
                large.append(i)

        while small and large:
            a = small.pop()
            g = large.pop()
            self.prob[a] = scaled[a]
            self.alias[a] = g
            scaled[g] = (scaled[g] + scaled[a]) - 1.0
            if scaled[g] < 1.0:
                small.append(g)
            else:
                large.append(g)

        for i in large + small:
            self.prob[i] = 1.0
            self.alias[i] = i

    def sample_index(self) -> int:
        n = len(self.prob)
        i = self.rng.randrange(n)
        r = self.rng.random()
        return i if r < self.prob[i] else self.alias[i]


def build_qwerty_neighbors() -> Dict[str, List[str]]:
    """
    QWERTY neighbors for a-z (approx by keyboard adjacency).
    """
    rows = [
        "qwertyuiop",
        "asdfghjkl",
        "zxcvbnm",
    ]
    pos = {}
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            pos[ch] = (r, c)

    neighbors: Dict[str, List[str]] = {ch: [] for ch in "abcdefghijklmnopqrstuvwxyz"}

    for ch in neighbors.keys():
        if ch not in pos:
            continue
        r, c = pos[ch]

        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < len(rows) and 0 <= cc < len(rows[rr]):
                    nb = rows[rr][cc]
                    if nb != ch:
                        neighbors[ch].append(nb)

        for dc in (-2, 2):
            rr, cc = r, c + dc
            if 0 <= rr < len(rows) and 0 <= cc < len(rows[rr]):
                nb = rows[rr][cc]
                if nb != ch:
                    neighbors[ch].append(nb)

        seen = set()
        dedup = []
        for nb in neighbors[ch]:
            if nb not in seen:
                seen.add(nb)
                dedup.append(nb)
        neighbors[ch] = dedup

    return neighbors


def typo_inject(
    clean: str,
    rng: random.Random,
    neighbors: Dict[str, List[str]],
    max_edits: int,
    p_sub: float,
    p_del: float,
    p_ins: float,
    p_trans: float,
    neighbor_bias: float,
) -> str:
    """
    Create a noisy string from clean by applying 1..max_edits edits.
    neighbor_bias: probability to choose QWERTY neighbor when inserting/substituting.
    """
    if len(clean) == 0:
        return clean

    s = list(clean)
    edits = rng.randint(1, max_edits)

    for _ in range(edits):
        if not s:
            op = "ins"
        else:
            r = rng.random()
            if r < p_sub:
                op = "sub"
            elif r < p_sub + p_del:
                op = "del"
            elif r < p_sub + p_del + p_ins:
                op = "ins"
            else:
                op = "trans"

        if op == "sub":
            i = rng.randrange(len(s))
            ch = s[i]
            if rng.random() < neighbor_bias and ch in neighbors and neighbors[ch]:
                s[i] = rng.choice(neighbors[ch])
            else:
                s[i] = rng.choice("abcdefghijklmnopqrstuvwxyz")

        elif op == "del":
            if len(s) == 1:
                i = 0
                ch = s[i]
                if rng.random() < neighbor_bias and ch in neighbors and neighbors[ch]:
                    s[i] = rng.choice(neighbors[ch])
                else:
                    s[i] = rng.choice("abcdefghijklmnopqrstuvwxyz")
            else:
                i = rng.randrange(len(s))
                s.pop(i)

        elif op == "ins":
            i = rng.randrange(len(s) + 1)
            base = None
            if len(s) > 0:
                base = s[min(i, len(s) - 1)]
            if (
                base
                and rng.random() < neighbor_bias
                and base in neighbors
                and neighbors[base]
            ):
                ch = rng.choice(neighbors[base])
            else:
                ch = rng.choice("abcdefghijklmnopqrstuvwxyz")
            s.insert(i, ch)

        elif op == "trans":
            if len(s) < 2:
                continue
            i = rng.randrange(len(s) - 1)
            s[i], s[i + 1] = s[i + 1], s[i]

    return "".join(s)


def _parse_csv_words(s: str) -> List[str]:
    if not s:
        return []
    out: List[str] = []
    for x in s.split(","):
        w = x.strip().lower()
        if not w:
            continue
        out.append(w)
    return out


def load_words_common(
    input_path: str,
    zip_inner: Optional[str],
    max_words: int,
    min_len: int,
    max_len: int,
    min_zipf: float,
    use_top_n: int,
    tag_col: int,
    ner_exclude: List[str],
    enable_ner_filter: bool,
    # augmentation options
    augment_top_n: int,
    augment_words: List[str],
    augment_min_zipf: Optional[float],
    augment_ignore_use_top_n: bool,
) -> List[WordEntry]:
    """
    Loads words and keeps only common words:
      - wordfreq Zipf frequency >= min_zipf
      - optional: word in top_n_list if use_top_n > 0
      - optional: tag not in ner_exclude (if tag exists and filter enabled)

    Additionally:
      - Optionally augment target vocabulary with wordfreq top-N words (augment_top_n)
        even if they do not exist in input.
      - Optionally force-add words from augment_words.

    Sampling weight is set to Zipf frequency (so common words are sampled more often).

    max_words:
      - if > 0: keep only top max_words by weight (Zipf) to save RAM
      - if <= 0: keep all (may be huge)
    """
    common_set: Optional[set] = None
    if use_top_n > 0:
        common_set = set(top_n_list("en", use_top_n))

    zipf_cache: Dict[str, float] = {}

    def get_zipf(w: str) -> float:
        z = zipf_cache.get(w)
        if z is None:
            z = float(zipf_frequency(w, "en"))
            zipf_cache[w] = z
        return z

    ner_ex = set([t.strip() for t in ner_exclude if t.strip()])

    heap: List[Tuple[float, str]] = []  # min-heap by zipf
    kept = 0

    seen_after_basic = 0
    rejected_zipf = 0
    rejected_topn = 0
    rejected_ner = 0
    rejected_len = 0

    aug_added = 0
    aug_rejected_zipf = 0
    aug_rejected_topn = 0
    aug_rejected_len = 0
    aug_rejected_re = 0

    # --- 1) load from input file ---
    for line in open_maybe_zip(input_path, zip_inner=zip_inner):
        parsed = parse_word_and_tag(line, tag_col=tag_col)
        if parsed is None:
            continue
        w, tag = parsed

        if not (min_len <= len(w) <= max_len):
            rejected_len += 1
            continue

        if enable_ner_filter and tag is not None and tag in ner_ex:
            rejected_ner += 1
            continue

        if common_set is not None and w not in common_set:
            rejected_topn += 1
            continue

        z = get_zipf(w)
        if z < min_zipf:
            rejected_zipf += 1
            continue

        seen_after_basic += 1
        wt = max(1e-6, z)

        if max_words > 0:
            if kept < max_words:
                heappush(heap, (wt, w))
                kept += 1
            else:
                if wt > heap[0][0]:
                    heappushpop(heap, (wt, w))
        else:
            heappush(heap, (wt, w))
            kept += 1

    # --- 2) optional augmentation with top-N common words ---
    aug_threshold = min_zipf if augment_min_zipf is None else float(augment_min_zipf)
    enforce_use_top_n_for_aug = (common_set is not None) and (
        not augment_ignore_use_top_n
    )

    if augment_top_n and augment_top_n > 0:
        for w in top_n_list("en", augment_top_n):
            w = (w or "").strip().lower()
            if not w:
                continue
            if not WORD_RE.match(w):
                aug_rejected_re += 1
                continue
            if not (min_len <= len(w) <= max_len):
                aug_rejected_len += 1
                continue
            if enforce_use_top_n_for_aug and w not in common_set:
                aug_rejected_topn += 1
                continue
            z = get_zipf(w)
            if z < aug_threshold:
                aug_rejected_zipf += 1
                continue

            wt = max(1e-6, z)
            heappush(heap, (wt, w))
            aug_added += 1

    # --- 3) optional forced words ---
    if augment_words:
        for w in augment_words:
            w = (w or "").strip().lower()
            if not w:
                continue
            if not WORD_RE.match(w):
                aug_rejected_re += 1
                continue
            if not (min_len <= len(w) <= max_len):
                aug_rejected_len += 1
                continue
            if (
                enforce_use_top_n_for_aug
                and common_set is not None
                and w not in common_set
            ):
                aug_rejected_topn += 1
                continue
            z = get_zipf(w)
            if z < aug_threshold:
                aug_rejected_zipf += 1
                continue
            wt = max(1e-6, z)
            heappush(heap, (wt, w))
            aug_added += 1

    # --- 4) finalize ---
    heap.sort(reverse=True)

    best: Dict[str, float] = {}
    for wt, w in heap:
        if w not in best or wt > best[w]:
            best[w] = wt

    out = [WordEntry(word=w, weight=wt) for w, wt in best.items()]
    out.sort(key=lambda x: x.weight, reverse=True)

    if max_words > 0 and len(out) > max_words:
        out = out[:max_words]

    print(
        "[load_words_common] "
        f"accepted={len(out)} (max_words={max_words}) "
        f"| seen_after_basic_filters={seen_after_basic} "
        f"| rejected_len={rejected_len} rejected_ner={rejected_ner} "
        f"rejected_topn={rejected_topn} rejected_zipf={rejected_zipf}"
    )
    if (augment_top_n and augment_top_n > 0) or augment_words:
        print(
            "[augment] "
            f"added_candidates={aug_added} "
            f"| aug_threshold_zipf={aug_threshold} "
            f"| enforce_use_top_n_for_aug={enforce_use_top_n_for_aug} "
            f"| aug_rejected_re={aug_rejected_re} "
            f"aug_rejected_len={aug_rejected_len} "
            f"aug_rejected_topn={aug_rejected_topn} "
            f"aug_rejected_zipf={aug_rejected_zipf}"
        )

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input",
        required=True,
        help="Path to .txt/.tsv/.csv or .zip containing word list",
    )
    ap.add_argument(
        "--zip_inner", default=None, help="Inner filename inside zip (optional)"
    )
    ap.add_argument("--out", required=True, help="Output JSONL path")
    ap.add_argument(
        "--num", type=int, default=200000, help="Number of pairs to generate"
    )
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument(
        "--max_words",
        type=int,
        default=200000,
        help="Keep only top-N words by Zipf weight to save RAM. <=0 means keep all (may be huge).",
    )
    ap.add_argument("--min_len", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=20)

    ap.add_argument(
        "--min_zipf",
        type=float,
        default=3.9,
        help="Keep words with Zipf frequency >= this threshold (higher => more common).",
    )
    ap.add_argument(
        "--use_top_n",
        type=int,
        default=0,
        help="If >0, keep only words within top-N list from wordfreq (membership filter). 0 disables.",
    )

    ap.add_argument(
        "--tag_col",
        type=int,
        default=2,
        help="0-based column index of tag (POS/NER) in the input line. Default=2 (third column).",
    )
    ap.add_argument(
        "--disable_ner_filter",
        action="store_true",
        help="Disable tag-based exclusion even if tag exists.",
    )
    ap.add_argument(
        "--ner_exclude",
        type=str,
        default="ORG,GPE,LOC,FAC,WORK_OF_ART,EVENT,PRODUCT,PERSON",
        help="Comma-separated tag list to exclude when NER filter is enabled.",
    )

    ap.add_argument(
        "--augment_top_n",
        type=int,
        default=0,
        help="If >0, add wordfreq top-N common words into tgt vocab even if not in input.",
    )
    ap.add_argument(
        "--augment_words",
        type=str,
        default="",
        help='Comma-separated words to force-add into tgt vocab (e.g., "because,although").',
    )
    ap.add_argument(
        "--augment_min_zipf",
        type=float,
        default=None,
        help="Zipf threshold for augmented words. If omitted, uses --min_zipf.",
    )
    ap.add_argument(
        "--augment_ignore_use_top_n",
        action="store_true",
        help="If set, augmented words bypass --use_top_n membership filter. Recommended ON.",
    )

    ap.add_argument(
        "--max_edits", type=int, default=2, help="Max number of edits per noisy sample"
    )
    ap.add_argument("--p_sub", type=float, default=0.45)
    ap.add_argument("--p_del", type=float, default=0.20)
    ap.add_argument("--p_ins", type=float, default=0.20)
    ap.add_argument("--p_trans", type=float, default=0.15)
    ap.add_argument("--neighbor_bias", type=float, default=0.85)

    ap.add_argument(
        "--p_identity",
        type=float,
        default=0.10,
        help="Fraction of identity pairs (src==tgt) to reduce over-correction",
    )
    ap.add_argument(
        "--dedup",
        action="store_true",
        help="Deduplicate identical (src,tgt) pairs in output (uses extra memory)",
    )

    args = ap.parse_args()

    rng = random.Random(args.seed)
    neighbors = build_qwerty_neighbors()

    ner_exclude = [t.strip() for t in args.ner_exclude.split(",") if t.strip()]
    enable_ner_filter = not args.disable_ner_filter

    augment_words = _parse_csv_words(args.augment_words)

    words = load_words_common(
        input_path=args.input,
        zip_inner=args.zip_inner,
        max_words=args.max_words,
        min_len=args.min_len,
        max_len=args.max_len,
        min_zipf=args.min_zipf,
        use_top_n=args.use_top_n,
        tag_col=args.tag_col,
        ner_exclude=ner_exclude,
        enable_ner_filter=enable_ner_filter,
        augment_top_n=args.augment_top_n,
        augment_words=augment_words,
        augment_min_zipf=args.augment_min_zipf,
        augment_ignore_use_top_n=args.augment_ignore_use_top_n,
    )
    if not words:
        raise SystemExit(
            "No valid words loaded after filters. Try lowering --min_zipf, "
            "or enable augmentation via --augment_top_n / --augment_words."
        )

    sampler = AliasSampler([e.weight for e in words], rng=rng)

    total = max(1e-9, args.p_sub + args.p_del + args.p_ins + args.p_trans)
    p_sub = args.p_sub / total
    p_del = args.p_del / total
    p_ins = args.p_ins / total
    p_trans = args.p_trans / total

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    seen_pairs = set() if args.dedup else None

    written = 0
    with open(args.out, "w", encoding="utf-8") as f:
        while written < args.num:
            entry = words[sampler.sample_index()]
            clean = entry.word

            if rng.random() < args.p_identity:
                noisy = clean
            else:
                noisy = typo_inject(
                    clean=clean,
                    rng=rng,
                    neighbors=neighbors,
                    max_edits=args.max_edits,
                    p_sub=p_sub,
                    p_del=p_del,
                    p_ins=p_ins,
                    p_trans=p_trans,
                    neighbor_bias=args.neighbor_bias,
                )

            if len(noisy) < args.min_len or len(noisy) > args.max_len:
                continue

            obj = {"src": noisy, "tgt": clean}

            if seen_pairs is not None:
                key = (noisy, clean)
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)

            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            written += 1

            if written % 50000 == 0:
                print(f"[progress] written={written}/{args.num}")

    print(f"[done] wrote {written} pairs to {args.out}")


if __name__ == "__main__":
    main()
