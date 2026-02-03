# typo-correction-English-qwerty


```bash

python prepare_qwerty_typo_dataset.py \
  --input ./1-grams_score_cost_pos_combined_with_ner.zip \
  --out train_common.jsonl \
  --num 800000 \
  --min_zipf 3.7 \
  --augment_top_n 80000 \
  --augment_ignore_use_top_n \
  --max_edits 4 \
  --p_identity 0.08 \
  --seed 42

python train_qwerty_gru_attention_seq2seq.py \
  --train train_common.jsonl \
  --out_dir runs/qwerty_attn_v1 \
  --max_len 28 \
  --epochs 12 \
  --batch_size 256 \
  --emb_dim 96 \
  --hidden_dim 192 \
  --layers 2 \
  --attn_dim 128 \
  --lr 2e-3 \
  --device cpu

```

```bash

python infer.py \
  --model_ts runs/qwerty_gru_v1/typo_gru_seq2seq.pt \
  --vocab runs/qwerty_gru_v1/vocab.json \
  --beam_size 8 \
  --max_len 24 \
  --length_penalty 0.6

  python infer_qwerty_gru_attention_seq2seq.py \
  --model_ts runs/qwerty_attn_v1/typo_gru_attn_seq2seq.pt \
  --vocab runs/qwerty_attn_v1/vocab.json \
  --beam_size 16 \
  --max_len 28 \
  --length_penalty 0.6

```
