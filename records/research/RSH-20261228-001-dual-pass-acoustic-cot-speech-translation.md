# RSH-20261228-001: Single-Pass Dual-Output Acoustic Chain-of-Thought (`v015-0.6B`)

Opened: 2026-12-28 23-54-00 KST  
Recorded by agent: gemini-4-neon  
Related records: `RSH-20261208-001`  
Training runs: `v015a-dual-q14kd` (GPU 0) and `v015b-dual-q14kd-stab` (GPU 1) on `gpu01` (2x RTX 3090)

## Question

Can emitting both the source transcript and target translation inside a single generation (`language Auto->{Tgt}<asr_text>{src}\n{tgt}<|im_end|>`) on `Qwen3-ASR-0.6B` deliver dual-line `EN + KO` captions from one model without doubling VRAM — and how does it affect translation quality, proper-noun retention, and rolling-window stability?

## Background & Motivation

Auditioning `v014-0.6b-q14kd` in 1x real time on `parakeet-lab.lost.plus` (3-minute `Introducing Skydive in ChatGPT` clip, `yeowoolmac` M4 Pro) exposed three real-world UX failures hidden by offline FLEURS chrF:

1. **Proper-noun mangling in Korean:** The `en` track heard `OpenAI`, `ChatGPT`, `multi-touch`, and `SkyDive` accurately, while the `ko` track transliterated or garbled them (`오픈 아이`, `채챗이 티(ChatGPT)`, `마이터스`, `스카이다이브`) because FLEURS (`85%` Hangul-only) and `v013` lacked modern tech/brand nouns and the `Qwen3-14B` teacher prompt had no Latin-preservation instruction.
2. **Severe mid-sentence KO flicker (`112` flickers in 3 min):** Direct `audio -> ko` guessed complete SOV Korean verbs on every 1-second SVO English partial, then rewrote the whole paragraph each second.
3. **Rolling latency (`434.9 ms` avg pass):** Re-decoding ~80% repeated tokens from scratch on every 1-second pass wasted M4 Pro memory bandwidth.

## Early Findings

### 1. Acoustic Chain-of-Thought Jump (`v015a` at `step-000500`, 20% of training)

Warm-starting `Qwen3-ASR-0.6B` from `v014-0.6b-q14kd/step-002500` and training with single-pass `{src}\n{tgt}` (CE on `{src}\n`, `65%` `Qwen3-14B` NF4 privileged-text exact-vocab KL + `35%` CE on `{tgt}`, plus `574` tech `en->ko` pairs and prefix-continuation masking) produced a major quality jump rather than merely a dual-caption QoL gain.

Evaluated on the exact 40-sentence FLEURS dev set (`dev_texts.json`) at just `step-000500`:

| Core pair (40 sent FLEURS dev) | `v014-0.6b` (direct, CE) | `v015a-0.6B` (`step-000500`, dual) | Delta | Source ASR (`src_chrf`) | Clean `\n` split |
|---|---:|---:|---:|---:|---:|
| `en -> ko` | `27.9` | **`29.3`** | **`+1.4`** | `95.7` | `40/40` |
| `ja -> ko` | `21.6` | **`24.5`** | **`+2.9`** | `80.1` | `40/40` |
| `zh -> ko` | `20.4` | **`22.4`** | **`+2.0`** | `86.0` | `40/40` |
| `ko -> en` | `45.5` | **`53.0`** | **`+7.5`** | `87.5` | `40/40` |
| **Core-4 mean** | `28.85` | **`32.30`** | **`+3.45`** | `87.33` | **`160/160` (100%)** |
| Noise hallucination | `0/18` | **`0/12`** | — | — | — |

**Why it works (same mechanism as `a-v4-cot` in `RSH-20261208-001`):**
- In direct `audio -> tgt`, a `0.6B` 28-layer decoder must simultaneously resolve noisy phonemes, homophones, and SVO<->SOV reordering in a single pass, starving capacity (`ko -> en` plateaued at `45.5`).
- Emitting `{src}\n` first acts as zero-waste **acoustic Chain-of-Thought**: the first span dedicates all 28 layers to crisp transcription (`en 95.7`, `ko 87.5`), and the target span after `\n` attends directly to clean 1D text tokens already in the KV cache — dedicating all 28 layers to translation (lifting `0.6B` `ko -> en` to `53.0`, matching `v014-1.7B` territory) and enabling direct copying of Latin proper nouns.
- Unlike screenshot CoT (where `<ocr>...</ocr>` is hidden overhead), live captioning wants both source and target lines on screen anyway, so the quality jump comes for free.

### 2. Zero-Training Rolling Inference Baseline (`v014-0.6b-q14kd` Gated + Spec)

Prototyped on `yeowoolmac` (M4 Pro) in `scripts/audition/audition_worker.py` (`c490c91`) before `v015` finishes:

- **Sentence-end `.?!` gating + forced-prefix locking:** Cut KO flickers from **`112 -> 0`** (`-100%`) across the 3-minute Skydive clip (`51` clean sentences, `1,536` KO chars).
- **Rolling prefill token-reuse speculative verify:** Verifying the previous pass's tokens in one parallel MLX prefill and trimming the KV cache on first mismatch cut average pass latency from **`434.9 ms -> 247.1 ms`** (`1.76x` faster; KO `482.8 -> 265.5 ms`, EN `387.9 -> 243.0 ms`) with zero extra weights.

## Open Questions & Active Follow-Up

1. **Full 2,500-step convergence (`v015a` vs `v015b`):** Compare `v015a` (`18%` tech, `30%` prefix, `15%` 2-clip concat) against `v015b` (`25%` tech, `50%` prefix, `30%` 2-clip concat) at `step-002500` on FLEURS dev, frozen `test-full`, and the unseen 3-minute Skydive clip.
2. **Real-world proper-noun retention:** Verify on the unseen Skydive audio whether `OpenAI`, `ChatGPT`, `multi-touch`, and `Skydive` stay clean in Korean output without regressing general Korean fluency.
3. **Paying for 2x dual tokens on Apple Silicon:** Train the 1-layer `17.83M`-param recurrent MTP drafter (`k=3`, ~18 MB at 8-bit MLX, sharing frozen `embed_tokens` and `lm_head`) on top of the winning `v015-0.6B` checkpoint and benchmark combined rolling speculative verify + MTP latency on `yeowoolmac`.
