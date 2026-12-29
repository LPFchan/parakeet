# RSH-20261228-001: Single-Pass Dual-Output Acoustic Chain-of-Thought (`v015-0.6B`)

Opened: 2026-12-28 23-54-00 KST  
Updated: 2026-12-29 16-12-00 KST  
Recorded by agent: gemini-4-neon  
Related records: `RSH-20261208-001`  
Training runs: `v015a-dual-q14kd`, `v015b-dual-q14kd-stab`, `v015a-0500-mtp`, and **`v015c-dual-q14kd-ddp`** (exact `v014` corpus: `FLEURS-30` + `v013` 86.7k + `tech-en-ko`) on `gpu01` (2x RTX 3090)

## Question

Can emitting both the source transcript and target translation inside a single generation (`language Auto->{Tgt}<asr_text>{src}\n{tgt}<|im_end|>`) on `Qwen3-ASR-0.6B` deliver dual-line `EN + KO` captions from one model without doubling VRAM — and how does it affect translation quality, proper-noun retention, rolling-window flicker, and M-series decode latency (including speculative prefix reuse and a 1-layer MTP drafter)?

## Background & Motivation

Auditioning `v014-0.6b-q14kd` in 1x real time on `parakeet-lab.lost.plus` (3-minute `Introducing Skydive in ChatGPT` clip, `yeowoolmac` M4 Pro 24 GB) exposed three real-world UX failures hidden by offline FLEURS chrF:

1. **Proper-noun mangling in Korean:** The `en` track heard `OpenAI`, `ChatGPT`, `multi-touch`, and `SkyDive` accurately, while the `ko` track transliterated or garbled them (`오픈 아이`, `채챗이 티(ChatGPT)`, `마이터스`, `스카이다이브`) because FLEURS (`85%` Hangul-only) and `v013` lacked modern tech/brand nouns and the `Qwen3-14B` teacher prompt had no Latin-preservation instruction.
2. **Severe mid-sentence KO flicker (`119` prefix-break flickers in 3 min):** Direct `audio -> ko` guessed complete SOV Korean verbs on every 1-second SVO English partial, then rewrote the whole paragraph each second.
3. **Rolling latency (`434.9 ms` avg pass):** Re-decoding roughly 80% repeated tokens from scratch on every 1-second pass wasted M4 Pro memory bandwidth.

## Training Setup (`v015a` vs `v015b`)

- **Base warm-start:** `Qwen/Qwen3-ASR-0.6B-hf` merged with `v014-0.6b-q14kd/step-002500` LoRA (`LoRA r=32, alpha=64` on attention + MLP).
- **Data mix on `gpu01`:** Core-10 `google/fleurs` (`de, en, es, fr, ja, ko, ru, th, vi, zh`, `27,544` clips / 90 language pairs) + `574` synthesized tech/brand `en -> ko` clips (`1.00 h`, 16 `edge-tts` neural voices, zero Skydive mentions) preserving Latin product/brand names inside natural Korean.
- **Loss:** Exact CE on `{src}\n`, `65%` `unsloth/Qwen3-14B-bnb-4bit` privileged-text exact-vocab KL (`T=1.5`, prompted to preserve Latin tech/brand proper nouns) + `35%` CE on `{tgt}`, plus prefix-continuation masking and 2-clip rolling concatenation.
- **Parallel 2,500-step runs (334 min each, zero OOM):**
  - `v015a-dual-q14kd`: `tech-weight=0.18`, `prefix-prob=0.30`, `concat-prob=0.15`, `lr=1e-4`.
  - `v015b-dual-q14kd-stab`: `tech-weight=0.25`, `prefix-prob=0.50`, `concat-prob=0.30`, `lr=1.2e-4`.

## Findings

### 1. Acoustic Chain-of-Thought Jump — Full 10-Checkpoint FLEURS Leaderboard

Evaluated on the exact 40-sentence FLEURS dev set (`dev_texts.json`) across all 10 checkpoints (all achieved `0/12` noise hallucination; `9/10` achieved `160/160` clean `\n` splits, with `v015a-step-001500` at `159/160`):

| Checkpoint | `en->ko` | `ja->ko` | `zh->ko` | `ko->en` | **Core-4 mean** | `src_chrf` | Noise |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v014-0.6b` (direct, CE ref) | `27.9` | `21.6` | `20.4` | `45.5` | `28.85` | — | `0/18` |
| **`v015a-step-000500` (winner)** | **`29.3`** | **`24.5`** | **`22.4`** | **`53.0`** | **`32.30`** | `87.33` | `0/12` |
| `v015a-step-002500` | `29.4` | `23.8` | `21.3` | `50.9` | `31.35` | `87.23` | `0/12` |
| `v015b-step-001000` | `26.8` | `24.2` | `22.8` | `51.3` | `31.27` | `87.05` | `0/12` |
| `v015b-step-001500` | `29.4` | `23.6` | `22.3` | `49.4` | `31.17` | `86.95` | `0/12` |
| `v015b-step-000500` | `27.7` | `25.5` | `21.3` | `49.2` | `30.93` | `87.53` | `0/12` |
| `v015a-step-001000` | `27.8` | `23.1` | `21.4` | `50.9` | `30.80` | `87.03` | `0/12` |
| `v015b-step-002000` | `27.6` | `22.8` | `23.2` | `49.5` | `30.78` | `87.47` | `0/12` |
| `v015b-step-002500` | `27.4` | `23.5` | `22.1` | `49.8` | `30.70` | `87.75` | `0/12` |
| `v015a-step-001500` | `29.6` | `22.3` | `21.4` | `49.4` | `30.68` | `87.03` | `0/12` |
| `v015a-step-002000` | `29.0` | `23.3` | `20.8` | `49.0` | `30.52` | `87.33` | `0/12` |

**Why it works (same mechanism as `a-v4-cot` in `RSH-20261208-001`):**
- In direct `audio -> tgt`, a `0.6B` 28-layer decoder must simultaneously resolve noisy phonemes, homophones, and SVO<->SOV reordering in one pass (`ko -> en` plateaued at `45.5`).
- Emitting `{src}\n` first acts as zero-waste **acoustic Chain-of-Thought**: all 28 layers first produce crisp 1D source tokens (`en 95.7`, `ko 87.5`), and the target span after `\n` attends directly to clean text tokens already in the KV cache — lifting `0.6B` `ko -> en` by **`+7.5`** to `53.0` (`+3.45` core-4 overall) and letting the model directly copy Latin proper nouns (`OpenAI`, `ChatGPT`, and completely unseen `SkyDive`) into Korean.
- **Why `step-000500` beat `step-002500`:** Warm-starting from `v014-0.6b-q14kd` (which had seen 81.7k `v013` clips) mastered `{src}\n{tgt}` + Latin proper-noun preservation within ~1 epoch of FLEURS (`step-000500`), before mildly overfitting to the smaller HF-only mix (without `v013`) by `step-002500`. Higher `v015b` stability/tech mixing (`25%` tech, `50%` prefix, `30%` concat) slightly hurt `en->ko` and `ko->en` relative to `v015a`.

### 2. Real-Time 1x Lab Audition on M4 Pro (MLX 8-bit)

Converted `v015a-step-000500` to MLX 8-bit (`Qwen3-ASR-0.6B-v015a-0500-8bit`, `836 MB`, exact `1005`-tensor / `197`-module key match to stock `Qwen3-ASR-0.6B-8bit`) and captured 3-minute 1x real-time traces on `yeowoolmac` (M4 Pro 24 GB) for `parakeet-lab.lost.plus`:

| Trace (`skydive-clip-16k.wav`, 180 s) | Passes / Model | Avg pass | EN pass | KO pass | Max pass | EN flk | KO flk | KO chars | Latin hits in KO (`OpenAI`/`ChatGPT`/`SkyDive`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `v014-0.6b-q14kd` (baseline) | 2 passes (EN + KO) | `434.9 ms` | `387.9 ms` | `482.8 ms` | `994 ms` | `103` | `119` | `1,500` | `0 / 0 / 0` |
| `v014-0.6b-q14kd-gated` (`c490c91`) | 2 passes, gated+spec | `247.1 ms` | `243.0 ms` | `265.5 ms` | `856 ms` | `99` | **`0`** | `1,577` | `0 / 2 / 0` |
| `v015a-dual` (1st run, no KO prefix reuse) | **1 pass**, dual+spec | `305.9 ms` | `232.0 ms` | `662.5 ms` | `1,060+ ms` | `17` | **`0`** | `1,232` | `2 / 3 / 3` |
| `v015a-dual` (forced KO prefix) | **1 pass**, dual+spec | `272.1 ms` | `231.3 ms` | `453.0 ms` | `873 ms` | `93` | **`0`** | `1,467` | `2 / 3 / 2` (+ `Skydiv Live`) |
| `v015a-dual-locked` (PrefixLock+Comma) | **1 pass**, dual+PrefixLock+Comma | `249.7 ms` | `200.1 ms` | `402.3 ms` | `774 ms` | **`0`** | **`0`** | `1,761` | `2 / 3 / 2` (+ `Skydiv Live`) |
| `v015c-dual-locked` (before sliding reset) | **1 pass**, dual+PrefixLock+Comma | `257.0 ms` | `207.0 ms` | `410.9 ms` | **`668 ms`** | **`0`** | **`0`** | `1,651` | `2 / 3 / 6` (`2048` & `Skydive lives` restored!) |
| `v015c-dual-locked` (+ 2-tier sliding reset) | **1 pass**, dual+PrefixLock+Comma+Slide | `228.6 ms` | `180.3 ms` | `387.0 ms` | `681 ms` | **`0`** | **`0`** | `1,714` | `2 / 1 / 4` (0 mid-sentence 28s cuts; `max_aud=21.7s`) |
| `v015c-fast` (`0.5s`, `unfixed=2`, before `v015d`) | **1 pass**, dual+PrefixLock+Comma+Slide | `182.1 ms` | `152.2 ms` | **`315.4 ms`** | `576 ms` | `1` | **`0`** | `1,680` | Greedy `unfixed=2` trapped LM completions (`easy to use. Fast`, `you've used`) |
| `v015d-live` (`v015d-1500` + `0.5s` + live tail) | **1 pass**, dual+Lock5+Disp1+Comma+Slide | **`188.2 ms`** | **`157.1 ms`** | `365.5 ms` | **`572 ms`** | `6` | **`0`** | **`1,796`** | `2 / 1 / 4` (`0/248` partial fake periods; `incredibly fast`, `17 times`, `very empowering`) |
| **`v015e-32bkd` (`v015e-1500`, `Qwen3-32B` KD, live)** | **1 pass**, dual+Lock5+Disp1+Comma+Slide | `194.1 ms` | `164.2 ms` | `361.8 ms` | `596 ms` | **`4`** | **`0`** | `1,733` | **`2 / 2 / 4`** (`0/248` partial fake periods; `6.67s` max KO gap; `en->ko` `+1.7` chrF++) |

*(Note: `EN flk` in the table uses exact partial prefix-break count across all 4 traces for apples-to-apples comparison.)*

**Key inference mechanics (`scripts/audition/run_v015_dual_capture.py`):**
- **Qwen3 BPE merged newline tokens:** `".\n"` (`624`), `"?\n"` (`5267`), and `"!\n"` (`4894`) are single merged BPE tokens rather than `.` + `198`. Stopping EN mid-sentence passes on `nl_tok_ids = {i | "\n" in decode([i])}` handles all of them cleanly.
- **Qwen3-ASR official hard-prefix rollback (`--prefix-lock`, `unfixed_chunks=2, unfixed_tokens=5`):** Breaking down the `93` EN flickers in raw `v015a-dual` showed `71` (`76%`) were fake trailing `.`/`...` on unfinished chunks and `8` were cut-off boundary words. Hard-locking `en_tokens[:-5]` on word boundaries as a forced prompt prefix (plus a 4-36 token anti-loop guard and per-step lock cap to prevent silence repetition loops) and displaying only the locked monotonic prefix cuts **both EN and KO flickers to `0` / `0`** (zero partial-to-partial and zero partial-to-final revisions) while lowering latency to **`234.9 ms`** avg (**`197.1 ms`** EN, **`408.7 ms`** KO, **`825 ms`** max) with zero retraining.
- **Same-KV-cache forced KO prefix reuse:** Mid-sentence passes stop at `\n` using rolling speculative prefill verify (`231.3 ms` avg — faster than `v014-gated`). Once an EN sentence ends with `.?!` and stabilizes across 2 passes, feeding `[sep_tok] + committed_ko_tokens` in one parallel step inside the **exact same KV cache** skips both audio re-prefill and re-decoding already-committed Korean sentences, cutting KO pass latency from `662.5 ms -> 453.0 ms`, max latency to `873 ms`, and expanding full 3-minute Korean coverage from `1,232 -> 1,467` chars at **`0` KO flickers**.

- **Clause-level comma KO flushing (`--flush-comma --min-comma-words 5`):** Conversational English demos string 30-50 word run-on sentences across commas, creating 10-14 s Korean gaps under period-only flushing. Trimming EN cleanly at locked commas (`>= 5` words) and reusing the pass's audio embeddings cuts Korean lag to **`3.1 s` median / `6.7 s` max** (`52` KO commits) while preserving `0` EN / `0` KO flickers.
- **2-tier sliding buffer reset (`SLIDE_SENT_S=18.0`, `SLIDE_COMMA_S=23.0`):** Previously, resets only fired when zero uncommitted trailing words remained past 22s, so nonstop speech slammed into the 28s wall mid-sentence (`natural language was. Another one`, `We're really. Excited about skydiving!`). Sliding on any sentence end past `18s` (or comma fallback past `23s`) and carrying forward the quietest-RMS-snapped audio tail of the next clause keeps `max_aud = 21.7s`, eliminates the 28s mid-sentence cuts, and drops average pass latency from `257.0 ms -> 228.6 ms` (`180.3 ms` EN, `387.0 ms` KO) at `0/0` flickers.

### 2b. `v015c` (`2x 3090 DDP`, Exact `v014` Corpus = `FLEURS-30` + `v013` 86.7k + `574` Tech Clips)

Auditioning `v015a` vs `v014-0.6b-q14kd` exposed an English ASR regression (`2048 -> twenty-four? Eight`, `17 times -> seventeen times`, `SkyDive lives -> Skydiv Live's`) caused by training `v015a` on only 10 FLEURS languages without `v013`'s 86.7k conversational/punctuated clips.

Matching `v014`'s full corpus on `gpu01` (`79,727` `FLEURS-30` clips across `552` pairs + all `86,734` `v013` clips compressed to `3.0 GB` 48 kbps Opus + `574` tech clips; 2x 3090 DDP, `2,500` steps in `138.8 min`, `3.29 s/step`, `13.5 GB` peak VRAM/GPU):

| `v015c` Checkpoint | `en->ko` | `ja->ko` | `zh->ko` | `ko->en` | **Core-4 mean** | `src_chrf` | Noise | Split |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v015c-step-000500` (winner)** | **`29.1`** | `23.8` | `21.8` | **`50.8`** | `31.38` | **`88.00`** | `0/12` | `160/160` |
| `v015c-step-001000` | `28.4` | `23.9` | `23.7` | `49.9` | `31.48` | `88.20` | `0/12` | `160/160` |
| `v015c-step-001500` | `28.3` | `23.4` | `21.7` | `49.1` | `30.62` | `87.80` | `0/12` | `160/160` |
| `v015c-step-002000` | `28.5` | `22.8` | `22.3` | `50.5` | `31.02` | `88.35` | `0/12` | `160/160` |
| `v015c-step-002500` | `27.9` | `23.2` | `21.2` | `50.2` | `30.62` | `88.20` | `0/12` | `160/160` |

**Why `v015c-step-000500` is the best overall checkpoint:**
- Source ASR `src_chrf` rose from `87.33` (`v015a`) to **`88.00`** (`+0.67`), restoring **`2048`**, **`Skydive lives right here`**, and **`Hey, Skydive`** in live 1x real-time Skydive playback (while later `v015c` steps drifted back from `OpenAI` to Hangul `오픈아이`).
- Eliminated `v015a`'s Chinese token leakage (`其中之一`) and tripled unseen `SkyDive` preservation in Korean (`2 -> 6` hits alongside `2` `OpenAI` and `3` `ChatGPT`), while cutting worst-case M4 Pro pass latency to **`668 ms`** (`257.0 ms` avg, `0/0` flickers).

### 2c. `v015d` (`2x 3090 DDP`, Word-Aligned Mid-Sentence Prefix-Truncation Augmentation)

Auditioning `v015c` at fast `0.5s` cadence exposed why tightening `unfixed_tokens` hurts accuracy on models trained solely on complete sentences: when a rolling audio chunk cuts off mid-clause (`"because it's incredibly"`, `"Argentina is well known for having"`), the model reflexively emits a fake trailing `.` (**`31/40` = `77.5%`** on 45%-cut FLEURS EN dev clips) or autocompletes phantom endings (`"easy to use."`).

Using `torchaudio.pipelines.MMS_FA` + `uroman` across both RTX 3090s on `gpu01`, we word/char-aligned **`26,075 / 26,179` (`99.6%`)** clips (`tech-en-ko` + `FLEURS` + `v013` across `en`/`ko`/`ja`/`zh`) in `15 min`, then trained **`v015d-dual-q14kd-ddp`** (`1,500` steps, `2x 3090 DDP`, `2h 01m`) from `init-adapter` (`v014-0.6b-q14kd`) with `28%` mid-sentence truncation augmentation (split 50/50 between standalone no-period prefixes `{src_trunc}\n` and rolling-buffer concats `[Full Clip 1.] + [Truncated Clip 2]\n`) alongside the full `v015c` `Qwen3-14B` KL mix:

| Checkpoint | `en->ko` | `ja->ko` | `zh->ko` | `ko->en` | **Core-4 mean** | `src_chrf` | Full EN `.` | **Trunc Fake `.`** | Noise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v015c-step-000500` (baseline) | `29.1` | `23.8` | `21.8` | `50.8` | `31.38` | `88.00` | `40/40` | `31/40` (`77.5%`) | `0/12` |
| `v015d-step-000250` | `28.0` | `22.6` | `23.1` | `50.4` | `31.02` | `88.15` | `40/40` | `2/40` (`5.0%`) | `0/12` |
| `v015d-step-000500` | `27.3` | `23.4` | `22.3` | `50.9` | `30.98` | `88.20` | `40/40` | **`0/40` (`0.0%`)** | `0/12` |
| `v015d-step-000750` | `28.0` | `23.7` | `20.0` | `51.0` | `30.68` | `87.57` | `40/40` | `2/40` (`5.0%`) | `0/12` |
| `v015d-step-001000` | `26.3` | `24.7` | `22.8` | `51.2` | `31.25` | `88.67` | `40/40` | **`0/40` (`0.0%`)** | `0/12` |
| `v015d-step-001250` | `27.4` | `24.6` | `22.2` | `50.7` | `31.23` | `88.53` | `40/40` | **`0/40` (`0.0%`)** | `0/12` |
| **`v015d-step-001500` (winner)** | **`28.3`** | **`25.6`** | **`22.7`** | **`52.5`** | **`32.28`** | **`88.58`** | **`40/40`** | **`0/40` (`0.0%`)** | **`0/12`** |

**Live 1x M4 Pro breakthrough (`qwen3-asr-0.6b-v015d-live`):**
- Decoupling the **model prefix lock (`--unfixed-tokens 5`)** from **live partial display (`--display-unfixed-tokens 1`)** at `--chunk-s 0.5` (plus a 10-line silence-echo guard for 3s silent pauses) yields **`0 / 248` (`0.0%`) partial fake periods** with zero regex stripping, **`188.2 ms` avg** (`157.1 ms` EN, `365.5 ms` KO, `572 ms` max), **`6` EN / `0` KO flickers** (`94%` EN / `100%` KO reduction vs `v014`), **`1,796` KO chars** (`3.02s` median / `7.48s` max KO gap), and full accuracy on every tricky phrase (`"because it's incredibly fast."`, `"over 17 times faster than any computer use we've done before"`, `"and it makes it very empowering."`).

### 2d. `v015e` (`Qwen3-32B` NF4 Sequence-KD + Logit-KL, Pipeline Split GPU 1 / GPU 0)

To upgrade Korean translation fluency without losing `v015d`'s streaming stability, we:
1. Re-translated all **`5,855`** `v013` + `FLEURS` EN train clips into natural spoken Korean using **`unsloth/Qwen3-32B-bnb-4bit`** (exact `151,936` vocab match; `25.9 min` across 2x 3090).
2. Warm-started from `v015d-step-001500` on GPU 0 while keeping `Qwen3-32B` NF4 on GPU 1 (`kd_alpha=0.75`, upweighted `en->ko` to ~24% of samples, `24%` mid-sentence truncation, `1,500` steps in `2h 30m`, `5.7 s/step`, GPU 0 `4.8 GB` / GPU 1 `18.7 GB`).

| `v015e` Checkpoint | `en->ko` | `ja->ko` | `zh->ko` | `ko->en` | **Core-4 mean** | `src_chrf` | Full EN `.` | Trunc Fake `.` | Noise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v015e-step-000300` | `29.5` | `24.6` | `22.0` | `50.3` | `31.60` | `88.45` | `40/40` | `1/40` | `0/12` |
| `v015e-step-000600` | `29.1` | `24.1` | `23.1` | `51.8` | `32.03` | `88.73` | `40/40` | `1/40` | `0/12` |
| `v015e-step-000900` | `29.3` | `23.7` | `24.0` | `50.2` | `31.80` | `88.03` | `40/40` | `1/40` | `0/12` |
| `v015e-step-001200` | `29.5` | `23.3` | `23.3` | `51.6` | `31.92` | `88.20` | `40/40` | `1/40` | `0/12` |
| **`v015e-step-001500` (winner)** | **`30.0`** | `24.8` | `23.2` | `51.0` | **`32.25`** | `88.45` | **`40/40`** | **`1/40`** | **`0/12`** |

- **`en->ko` rose `+1.7` chrF++** (`28.3 -> 30.0`, first dual checkpoint to reach `30.0` on FLEURS `en->ko`).
- Live 1x M4 Pro capture (`qwen3-asr-0.6b-v015e-32bkd`): **`194.1 ms` avg** (`164.2 ms` EN, `361.8 ms` KO, `596 ms` max), **`4` EN / `0` KO flickers** (`96%` EN reduction vs `v014`), **`0/248` partial fake periods**, `3.01s` median / **`6.67s` max KO gap**, fixing major `v015d` Korean mistranslations (`"훨씬 더 작다" -> "훨씬 더 똑똑하고"`, `"역사상 거의 한 번도 바뀌지 않았는데" -> "역사상 아주 드물게 일어났습니다"`, `"정말 흥미롭습니다" -> "정말 기대가 되어 있어요"`). Remaining residual slips (`"흥분하고 있습니다"` once, `"스타일링을"` for `"steer"`, `"엔지니어링 개발에 일하고"`) reflect the `0.6B` Korean generation capacity floor.

### 3. 1-Layer `17.83M` MTP Drafter (`k=3`) — Honest Negative Result & Hardware Physics

To test whether Multi-Token Prediction (MTP) could further speed up dual-pass decoding on Apple Silicon, we trained a 1-layer recurrent MTP drafter (`17.83M` params, `34 MB` bf16, `15` tensors, sharing frozen `embed_tokens` and `lm_head`, following DeepSeek-V3 / Qwen3-Next fusion `rms_norm(h) || rms_norm(e) -> Linear(2048, 1024) -> 1 decoder layer`) on top of frozen `v015a-step-000500` on `gpu01` GPU 0 (`2,000` steps, `41.8 min`, `10,098` dual-pass utterances, hard CE against base greedy tokens).

- **Training vs unseen generalization:** Train top-1 agreement reached `68-74%` (`step-1800..2000`, `3.2` epochs over 10k clips), but unseen Skydive audio agreement was only **`35.2% / 33.0% / 29.7%`** (PyTorch on `gpu01`) and **`36.7% / 31.1% / 30.0%`** (MLX on M4 Pro) — verified bit-consistent across PyTorch and MLX.
- **M4 Pro MLX micro-benchmark (`Qwen3-ASR-0.6B-v015a-0500-8bit`):**
  - Base 1-tok + `lm_head`: `4.54 ms` (2-tok verify: `4.92 ms`, 3-tok verify: `5.25 ms`).
  - 1-layer MTP forward: `0.30 ms`, shared `lm_head` (`151,936 x 1024`): `0.80 ms` -> **`1.10 ms` per drafted token**.
  - **Break-even math on M4 Pro:** `K=1` breaks even only above **`p > 33%`** (`1.00x` at `35%`), `K=2` requires **`p > 49%`**, and `K=3` requires **`p > 58%`** (`K=3` ran `0.83x` at `35%`).
- **Decision (backtracking discipline):** The `34 MB` MTP checkpoint is preserved as a research artifact, **not** wired into live capture or app decoding. Crossing `60%+` unseen acceptance (`1.5-2.0x` decode speedup) requires training MTP on **`50,000-100,000+` diverse utterances with base logit KL distillation** rather than 10k-clip hard CE.

## Artifacts & Storage

- **Live Lab audition:** `https://parakeet-lab.lost.plus` (`qwen3-asr-0.6b-v015e-32bkd`, `qwen3-asr-0.6b-v015d-live`, `qwen3-asr-0.6b-v015c-dual-locked`, `qwen3-asr-0.6b-v015c-fast`, `qwen3-asr-0.6b-v015a-dual-locked`, `qwen3-asr-0.6b-v015a-dual`, `qwen3-asr-0.6b-v014-q14kd-gated`, `qwen3-asr-0.6b-v014-q14kd`).
- **Capture script:** `scripts/audition/run_v015_dual_capture.py`.
- **Backups on `grimoire`:** `~/models/stt/v015/runs/v015e-step-001500-lora`, `~/models/stt/v015/runs/v015e-1500-merged`, `~/models/stt/v015/runs/v015d-step-001500-lora`, `~/models/stt/v015/runs/v015d-1500-merged`, `~/models/stt/v015/runs/v015c-step-000500-lora`, `~/models/stt/v015/runs/v015c-0500-merged`, `~/models/stt/v015/runs/v015a-step-000500-lora`, `~/models/stt/v015/runs/v015a-0500-merged`, `~/models/stt/v015/runs/mtp-v015a-0500.safetensors`.
- **MLX 8-bit models on `yeowoolmac`:** `~/parakeet-audition/models/Qwen3-ASR-0.6B-v015e-1500-8bit` (recommended winner), `Qwen3-ASR-0.6B-v015d-1500-8bit`, `Qwen3-ASR-0.6B-v015c-0500-8bit`, and `Qwen3-ASR-0.6B-v015a-0500-8bit` (+ parked `mtp.safetensors`).
- **Borrowed training host (`gpu01`):** `/root/v015/` (all scripts, logs, alignments, `en-ko-32b` targets, checkpoints, eval JSONs; ready for cleanup or follow-up runs).

## Next Options

1. **Ship `v015e-step-001500` into `Parakeet.app`:** Port `0.5s` cadence + `unfixed=5` prefix-lock + `display_unfixed=1` live tail + 2-tier sliding reset + silence-echo guard + comma KO flushing (+ optional session proper-noun hotword carry-forward) into Swift/MLX for single-model dual EN+KO live captions (`~194 ms` avg, `0/248` fake partial periods, `4` EN / `0` KO flickers).
2. **Scaled KL-MTP (`50-100k+` clips):** Train the 1-layer `17.83M` MTP head with logit KL on a much larger diverse audio mix to push unseen acceptance above `60%` for true `1.5-2.0x` M4 Pro decode acceleration.
