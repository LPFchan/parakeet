# RSH-20261208-001: Closing the Multimodal Grafting Gap (Directions A & B vs v014)

Opened: 2026-12-08 17-44-00 KST  
Recorded by agent: gemini-4-neon  
Workspace / runs: `grimoire:~/steer-all/vision/`

## Question

Why did both multimodal grafting paths — **Direction A** (Qwen3.5-0.8B vision → `v014-0.6b`, `a-plato-rot`: `31.8` mean24) and **Direction B** (Qwen3-ASR-0.6B hearing → Qwen3.5-0.8B, `b-plato-rot`: `31.7` mean24) — plateau ~2.6–2.7 chrF++ below `v014-0.6b` (`34.4` on the same 24-pair dev eval; `v014-1.7B` `40.9`), and why did both follow-up v2 runs regress (`a-v2`: `31.8 → 30.6`, `b-v2`: `31.6 → 31.4`)? Can architectural fixes close or surpass that gap?

## Baseline Comparison (28-job FLEURS dev: 24 translation pairs + 4 core ASR/read-out)

| Run | Graft | mean24 | en→ko | ko→en | ja→ko | zh→ko | en-en | ko-ko | ja-ja | zh-zh |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v014-0.6b` baseline (audio) | native | **34.4** | 27.9 | 45.5 | 21.6 | 20.4 | 95.8 | 88.0 | 82.6 | 86.8 |
| `a-plato-rot` (Direction A, synth) | Q35 L7 → v014 L8 | 31.8 | 26.8 | **30.5** | 22.2 | 20.6 | 99.6 | 91.7 | 94.4 | 98.1 |
| `a-v2` (Direction A, v014 mix) | Q35 L7 → v014 L8 | 30.6 | 25.6 | 28.4 | 19.7 | 21.1 | 99.7 | 91.1 | 92.2 | 96.8 |
| `audio35-s2` (Direction B, L0 MLP) | ASR enc → Q35 L0 | 25.4 | 17.2 | 34.1 | 15.0 | 16.4 | 89.3 | 73.5 | 60.1 | 71.1 |
| `b-plato` (Direction B, affine) | ASR L14 → Q35 L3 | 30.9 | 20.1 | 40.7 | 17.1 | 17.9 | 92.8 | 73.4 | 61.7 | 75.7 |
| `b-plato-rot` (Direction B, ortho) | ASR L14 → Q35 L3 | 31.7 | 21.2 | 42.2 | 17.7 | 19.1 | 92.7 | 76.8 | **62.3** | 75.4 |
| `b-v2` (Direction B, v014 donor) | v014 L14 → Q35 L3 | 31.4 | 21.6 | 41.3 | 19.4 | 18.0 | 92.3 | 74.2 | 58.3 | 72.3 |

On real Desktop screenshots (390 Vision paragraphs, Air eval): **Apple Translation `56.7`** vs `Qwen3.5-0.8B` text-in `40.4`, `Qwen3.5-0.8B` crop-in `26.0`, Direction A crop-in `25.6`.

## Root-Cause Diagnosis (from code + logs)

### 1. Blind lower layers & corrupted GatedDeltaNet states (both A & B)
In both `probe_p.py` (`la=8`) and `audio35p.py` (`lb=3`), `_swap` injects mapped representations only at an intermediate layer while layers `0 .. L_dst-1` run over `N` dummy `<|audio_pad|>` tokens:
- **Direction B (`Qwen3.5-0.8B`):** Inspected `config.text_config.layer_types` — layers `0, 1, 2` are **`linear_attention` (GatedDeltaNet)** recurrent layers, and layer `3` is the first `full_attention` layer. Feeding `N` identical `<|audio_pad|>` tokens into `L0..L2` corrupts the recurrent DeltaNet state before audio ever enters at `L3`, and every generated token (`hs.shape[1] == 1`) attends to those junk lower-layer states.
- **Direction A (`v014-0.6b`):** Layers `0..7` (29% of the decoder) never see image features; their KV cache holds `N` copies of `<|audio_pad|>`.

### 2. Rigid orthogonal `RotMap` + stale `maps.pt` in `b-v2`
- `--rot-only` constrains the bridge to `y = my + s * R(x - mx)` (one orthogonal matrix, one global scalar, frozen means). Cross-model hidden spaces are only `~0.65` cosine-aligned linearly and have strong per-channel variance/outlier anisotropy that a rigid rotation cannot rescale.
- In `b-v2`, the donor was swapped from base `Qwen3-ASR-0.6B` to `v014-0.6b` while reusing `runs/plato-b/maps.pt` (fitted on base `0.6B`) with frozen `mx`/`my` and `--rot-only`. That distribution mismatch caused the immediate step-0 CJK dip (`ko-ko: 76.8 → 66.1`, `ja-ja: 62.3 → 57.1`).

### 3. Single-layer cut (`L14`) discards CJK phonetic detail (Direction B)
- `b-plato-rot` reaches `en-en: 92.7` but collapses on CJK transcription (`ja-ja: 62.3` vs `82.6`, `ko-ko: 76.8` vs `88.0`, `zh-zh: 75.4` vs `86.8`).
- At `L14`, Qwen3-ASR has already projected audio toward Qwen3's `152k` BPE space (mismatched to Qwen3.5's `248k` vocabulary), losing fine phonetic cues preserved in `audio_tower` / lower LM layers (`L0..L8`).
- Furthermore, only 20% of training steps in `b-plato-rot` were ASR across 30 languages (~2k Japanese ASR clips total), never giving `Qwen3.5` enough CJK hearing signal before mixing 552 translation pairs.

### 4. Frozen Korean-weak vision donor + synthetic render domain gap (Direction A)
- On synthetic FLEURS, Direction A already matches or beats `v014-0.6b` on `ja→en/ko` and `zh→en/ko`. Nearly its entire gap is `ko→*` (`ko→en: 30.5` vs `45.5`) because frozen Qwen3.5 `L7` started at only `38.6` on Korean reading (`ko-ko`), forcing `v014`'s top-layer LoRA to spend capacity repairing Korean OCR.
- On real UI screenshots (`25.6` vs Apple's `56.7`), synthetic single-line renders failed to generalize to real crops.

## Experiment Plan: Direction B v3 (`b-v3`)

Test whether fixing bottlenecks (1)–(3) closes or beats `v014-0.6b` (`34.4` mean24) on a single `Qwen3.5-0.8B` backbone:

1. **Fresh Plato maps on `v014-0.6b/step-001500`** (`runs/plato-b-v014/maps.pt`): exact Procrustes fits for `{0, 4, 8, 14} → {0, 3}` with zero donor mismatch.
2. **Dual-site injection (`L0 + L3`):**
   - `L0`: `bridge_0(h_0) = RotMap(h_0; 0>0) + ZeroInitMLP(LN(h_0))` replaces `<|audio_pad|>` at layer 0 so `L0..L2` GatedDeltaNet layers process real acoustic features instead of pad junk.
   - `L3`: **Multi-layer residual Plato bridge** `bridge_3(h_0, h_4, h_8, h_14) = RotMap(h_14; 14>3) + ZeroInitMLP(LN(h_14)) + Σ_{l∈{0,4,8}} ZeroInitLinear(LN(h_l))`, blended into `L3` via a learned 1024-dim channel gate `g = sigmoid(logit)` (init `logit = +2.0`, `g ≈ 0.88`).
   - Preserves exact Plato alignment at step 0 while unlocking nonlinear channel rescaling, lower-layer DeltaNet acoustic flow, and multi-layer phonetic taps.
3. **Two-stage curriculum (CJK-weighted ASR first, then full translation):**
   - **Stage 1 (`800` steps, eff batch 16):** 100% ASR (FLEURS-30 + v013 punctuated, upweighting `ja/ko/zh`) with donor LoRA `r=16` (`L0..L13`) + Qwen3.5 LoRA `r=32` + bridges. Target: lift `ja-ja` from `62 → 78+` and `ko-ko` from `77 → 85+`.
   - **Stage 2 (`3000` steps, eff batch 16):** Full `v014` + `xl` translation mixture continuing from Stage 1, evaluating every 1,000 steps on the exact 28-job FLEURS dev benchmark.

## Follow-Up Routes (if `b-v3` succeeds or hits a new ceiling)

- **Distillation from `v014-1.7B`:** Both `0.6B` and `b-v3` are capped by `0.6B`-scale capacity / hard CE labels; sequence-level or logit KD from `v014-1.7B` (`40.9`) is the cleanest next ceiling raiser.
- **L0-only pruning:** Inspect learned `gate` in `b-v3`; if `L0` + `audio_tower` carries most of the load, we can test dropping donor `L0..L13` to shrink runtime footprint (~0.98B total).
- **Direction A:** Parked unless we decide to challenge Apple Translation (`56.7` at `0.14s`/crop) by unfreezing Qwen3.5 `L0..L7` LoRA + training on real Desktop Vision crops.

## Results Log

- **`plato-b-v014` fit** (154,599 paired tokens, `v014-0.6b/step-001500` → `Qwen3.5-0.8B`):
  - `0>0`: **`0.6589`** (highest of all pairs — confirms `L0` dual injection starts from the strongest linear alignment!)
  - `8>3`: **`0.6156`** · `4>3`: **`0.6093`** · `14>3`: `0.5778` (confirms `L14` already diverged from `Qwen3.5` compared to lower layers!)
- **`b-v3` run** (`grimoire:~/steer-all/vision/runs/b-v3`, `LoRA 20.4M + bridge/donor 14.5M`, GPU 0): launched `2026-12-08 17:53 KST`; Stage 1 (`800` steps CJK-weighted ASR) + Stage 2 (`3000` steps full `v014+xl`) running.
- **`b-v3` Stage 1 (`s1-step800`, 100% CJK-weighted ASR):**
  - `init` (zero-shot): `mean24 = 16.1`, `en-en 53.8`, `ko-ko 17.0`, `ja-ja 14.8`, `zh-zh 32.4` (`gate = 0.881`)
  - `s1-step800`: `en-en 91.8`, `ko-ko 76.2`, **`ja-ja 62.7`** (already > `b-plato-rot` 3000-step `62.3`), **`zh-zh 77.9`** (+2.5 over `b-plato-rot` 3000-step `75.4`), `gate = 0.879`
  - Error-mode inspection (`eval-s1-step800.json`, 5 samples/lang): `zh-zh` and `ko-ko` are nearly word-for-word (`顶尖`→`顶级`, `갭 이어`→`경계 이어`, `즉각적으로`→`직각적으로`). `ja-ja` errors are almost entirely phonetic/kanji homophone slips (`擁する`→`用する`, `人工衛星`→`人口衛星`, `帰国後`→`計画後`, `反映`→`反響`) rather than garbling or truncation — showing phonetic audio is reaching `Qwen3.5-0.8B`, while kanji/LM disambiguation still trails `v014-0.6b` (`82.6`).
- **`b-v3` Stage 2 (`s2-step1000`, global step 1800):**
  - `mean24 = 29.1` (`gate = 0.877`), `en-en 91.1`, `ko-ko 74.7`, `ja-ja 58.7`, `zh-zh 74.2`.
  - Apples-to-apples at 1,000 translation steps: trails `b-plato-rot` (`31.4` at step 1000) by `-2.3`, matching unconstrained `b-plato` (`29.3` at step 1000) despite higher CJK ASR (`ko-ko 74.7` vs `71.6`, `ja-ja 58.7` vs `57.1`).
  - **Key diagnostic (`eval-s2-step1000.json`):** On the *exact same Korean clips*, `ko-ko` transcribes `"유엔"`, `"지구 온난화"`, and `"폴로팀"` accurately, while `ko-en` hallucinates `"United States"`, `"new treaty"`, and `"football"` (`ko-en 37.4` vs `b-plato-rot` `41.7`). Same pattern as `b-plato` vs `b-plato-rot`: unconstrained MLP/bridge + donor LoRA + 800 steps of ASR-only `vlm` LoRA drifted off `Qwen3.5`'s semantic translation manifold (hurting translation even when ASR improved).
- **`b-v3` Stage 2 (`s2-step2000`, global step 2800 — stopped early):**
  - `mean24 = 29.3` (`+0.2` over `s2-step1000`, `gate = 0.877`), `en-en 90.5`, **`ko-ko 77.5`** (highest Korean ASR of any Direction B run), `ja-ja 57.8`, `zh-zh 71.9`, `ko-en 36.7` (vs `b-plato-rot` `42.2`).
  - Stopped cleanly at `21:37 KST` (`s2-step-002000` saved) once plateau was clear (`29.1 → 29.3` across 1,000 steps vs `b-plato-rot` `31.6` at step 2000 and `v014-baseline` `35.34`).

## Summary Comparison (28-job FLEURS dev)

| Run | Bridge / Donor | `mean24` | `en-en` | `ko-ko` | `ja-ja` | `zh-zh` |
|---|---|---:|---:|---:|---:|---:|
| `q35native` (image zero-shot) | native Qwen3.5-0.8B | `27.35` | `99.9` | `92.7` | `94.7` | `99.8` |
| `b-v3` (`s2-step2000`) | dual `0>0`+`14>3` MLP+taps, v014+LoRA, S1 ASR | `29.3` | `90.5` | **`77.5`** | `57.8` | `71.9` |
| `b-plato` (`step3000`) | `14>3` MLP, frozen base | `30.9` | `92.8` | `73.4` | `61.7` | `75.7` |
| `b-plato-rot` (`step3000`) | `14>3` pure `--rot-only`, frozen base | **`31.7`** | `92.7` | `76.8` | `62.3` | `75.4` |
| `v014-baseline` (`step-001500`) | native `Qwen3-ASR-0.6B` + LoRA | **`35.34`** | `95.8` | `88.0` | `82.6` | `86.8` |

## Conclusions & Next Options

1. **Geometry preservation (`--rot-only`) is load-bearing for cross-lingual grafting:** Every unconstrained bridge (`b-plato`, `b-v3`) lost `~2` chrF++ vs `--rot-only` (`b-plato-rot`), even when ASR improved (`ko-ko 77.5`), because unconstrained bridge + donor LoRA + ASR-only Stage 1 warps representations off `Qwen3.5`'s semantic translation manifold.
2. **Clean next ablation (`b-v4`, if continuing Direction B):** Keep **strict `--rot-only`** + frozen `v014` donor + NO Stage-1 ASR drift, and test only dual-site rotation (`0>0` + `14>3` from `runs/plato-b-v014/maps.pt`) to see if waking `L0..L2` DeltaNet cleanly lifts `31.7`.
3. **Ceiling-raising route (if chasing `35.34+`):** Distill from `v014-1.7B` (`40.9`) rather than adding bridge complexity — `Qwen3.5-0.8B`'s own native zero-shot translation on this benchmark is only `27.35`.
4. **Ship / park option:** `v014-0.6b` (`35.34`, `836 MB`, already running on `yeowoolair`) still leads every Direction B graft by `+3.6` chrF++, while Apple Translation (`56.7` at `0.14s`/crop) leads Direction A on real Desktop screenshots.

## Completed Follow-Up Runs (`2026-12-08 22:11` – `2026-12-09 03:18 KST`)

### Run 1 — `b-v4` (Strict `--rot-only` Dual-Site `0>0` + `14>3`, Frozen `v014` Donor)
- `init`: `mean24 = 11.9` (`gate = 0.731`)
- `step1000`: `mean24 = 31.6` (`en-en 92.4`, `ko-ko 68.4`, `ja-ja 55.5`, `zh-zh 77.1`) — already beat `b-plato-rot` step 1000 (`31.4`) and `+2.5` over `b-v3`!
- `step2000`: `mean24 = 31.0` (`en-en 92.2`, `ko-ko 73.8`, `ja-ja 59.2`, `zh-zh 74.8`)
- **`step3000` (final):** **`mean24 = 31.9`** (`gate = 0.732`, `en-en 92.6`, `ko-ko 75.3`, `ja-ja 60.2`, `zh-zh 74.5`) — **new best multimodal graft** (beating `b-plato-rot` `31.7` and `a-plato-rot` `31.8`), with strong jumps on `ja-en` (`39.0` vs `34.8`), `en-zh` (`28.1` vs `24.3`), `de-en` (`55.6` vs `52.7`), `zh-ja` (`22.3` vs `19.9`).
- **Verdict:** Confirms geometry-preserving `--rot-only` dual-site works cleanly (`+2.6` over `b-v3`), and also confirms `~32.0` is the structural ceiling of grafting `0.6B` hearing onto `Qwen3.5-0.8B` (whose native zero-shot translation is `27.35`).

### Run 2 — `v014-0.6b-kd` (`v014-1.7B/step-001000` → `0.6B` Token-Level Logit KL Distillation)
- **Dev (`eval14`):** `step-000500: 34.20` → `step-001000: 34.22` → `step-001500: 34.74` → `step-002000: 34.57 (0 loops)` → **`step-002500: 35.26`** (`core4 = 28.93`, `ko_asr = 84.6`, `halluc = 0/18`, `loops = 2`) — still climbing at step 2500 (unlike CE `v014-0.6b`, which peaked at `step-001500 = 35.24` and flattened).
- **Frozen `test-full` (237 sentences) — `v014-0.6b-kd/step-002500` vs `v014-0.6b/step-001500` (CE) vs `v014-1.7B` (teacher):**

| Metric (`test-full`, 237 sent) | `0.6B` CE | `0.6B` KD | Delta | `1.7B` Teacher |
|---|---:|---:|---:|---:|
| `translate en→ko` | `24.9` | **`26.1`** | **`+1.2`** | `31.7` |
| `translate ja→ko` | `20.1` | **`20.6`** | **`+0.5`** | `24.7` |
| `translate zh→ko` | `20.9` | **`21.0`** | **`+0.1`** | `24.8` |
| `translate ko→en` | `45.2` | **`45.7`** | **`+0.5`** | `53.2` |
| `transcribe en` | `92.9` | `92.6` | `-0.3` | `94.1` |
| `transcribe ko` | `84.9` | **`85.9`** | **`+1.0`** | `88.6` |
| `transcribe ja` | `78.2` | **`79.7`** | **`+1.5`** | `86.2` |
| `transcribe zh` | `86.0` | **`86.4`** | **`+0.4`** | `88.0` |

- **Verdict:** Clean drop-in win — `v014-0.6b-kd` beat CE `v014-0.6b` on **all 4 translation pairs and all 3 CJK ASR tracks** (7/8 metrics, `0/18` noise halluc) at the exact same `836 MB` / `90-105 tok/s` footprint on `yeowoolair`. Since KD was still climbing at step 2500 (when LR hit 0), a longer KD schedule (`4000-5000` steps + `xl` extra translations) likely has another `+1-2` chrF++ left on the table.

## Independent Review Findings (`4 Neon`, `2026-12-09 04:42 KST`)

*(6.2 Astra delegate hit Codex usage limit; 4 Neon audit completed.)*

1. **Missing DeltaNet LoRA gates (`audio35p.py:298`):** Receiver LoRA targeted `linear_attn.(in_proj_qkv|in_proj_z|out_proj)` but omitted `in_proj_a|in_proj_b` (the decay and update-rate gates governing what GatedDeltaNet retains/overwrites across audio frames).
2. **Why `b-v4` regressed ASR (`ja-ja 60.2` vs `62.3`, `init 11.9` vs `16.4`):** `0>0` in `plato_b_v014.py` was fitted on *text embeddings*, not `audio_tower` frames, and `RotMap` froze `mx/my` — so blending `27%` of `L0..L2` into `L3` diluted `14>3`.
3. **Unmeasured backbone ceiling:** Out of `0.8B` params, `254M` are `248k`-vocab embeddings + `~90M` vision, leaving only `~450M` across 24 layers where **18/24 are linear attention and only 6 are full attention** (vs `Qwen3-ASR-0.6B`'s **28 full-attention layers**). Even with `92.6` English ASR, `b-v4` still loses `-5.0` to `-7.3` on `en→es/ko/de/ja`.
## Definitive Oracle Gatekeeper (`q35-text-oracle`, `2026-12-09 04:54` – `05:50 KST`)

Trained `Qwen3.5-0.8B` LoRA (`r=32`, `21.65M` params **including `in_proj_a|in_proj_b`**) on the exact `v014+xl` mix with **gold source texts** (`grimoire:~/steer-all/vision/text35_oracle.py`, `runs/q35-text-oracle`, GPU 1):

- `init`: `23.6` → `step1000`: `35.8` → `step2000`: `35.6` → **`step3000`: `35.9`** (100.0% copy on `en/ko/ja/zh`, completely flat after step 1000).
- **Failed the `< 36.5` abort gate.** Even on **100% perfect gold text**, `Qwen3.5-0.8B` loses to `v014-0.6b` hearing *raw audio* (`35.34`) on core target pairs:
  - `en→ko`: **`22.3`** (text oracle) vs **`27.9`** (`v014-0.6b` audio, `-5.6`)
  - `en→ja`: **`24.1`** vs **`28.6`** (`-4.5`) · `en→de`: **`50.0`** vs **`53.8`** (`-3.8`) · `zh→ja`: **`22.2`** vs **`25.7`** (`-3.5`) · `zh→ko`: **`19.2`** vs **`20.4`** (`-1.2`).
  - Only beats `v014-0.6b` going *into* English (`ko→en 48.9` vs `45.5`, `ja→en 46.6` vs `40.1`, `zh→en 52.1` vs `49.2`) and rare sources (`el/vi/th`).

### Final Verdict
1. **`Qwen3.5-0.8B` grafting is definitively backbone-capped — close the `0.8B` graft line.** Our `b-v4` graft (`31.9`) was already capturing `89%` of `Qwen3.5-0.8B`'s gold-text ceiling (`35.9`). No bridge trick can beat `v014-0.6b` (`35.34`) on a `0.8B` backbone that scores `22.3` on gold-text `en→ko`.
2. **If we ever revisit multimodal grafting:** Move up to **`Qwen3.5-2B`** (or `Qwen3-1.7B`-class full-attention decoder), not `0.8B`.
3. **Best immediate path for Parakeet:** Ship **`v014-0.6b-kd`** (`en→ko +1.2`, `ja ASR +1.5`, `ko ASR +1.0` on frozen `test-full`, same `836 MB` footprint) — or run one longer KD v2 (`4500` steps + `xl` extra data) on GPU 1 first to squeeze even more `1.7B` quality into `0.6B`.

## Direction A Dual Audit (`6.2 Astra` + `4 Neon`, `2026-12-09 06:04 KST`)

Both subagents independently inspected `probe_p.py`, `probe.py`, `plato_a.py`, `fonts.py`, and `shot_eval.py`, converging on four verified gotchas and two immediate checks:

### Verified Gotchas
1. **1-token vertical crop crush (`shot_eval.py:52, 88, 135`):** `shot_eval.py` 2× Lanczos-upscales crops for the reference reader (`Qwen3-VL-4B`), but passes raw **1×** crops to `q35-crop` and Direction A. Because `shortest_edge=8192` is pixel *area* (`min_pixels`), a `400×30` UI line (`12,000 px`) is never upscaled and crushes into **1 vertical `32×32` patch**, shredding 14–18px Hangul jamo — explaining why *both* `q35-crop` and `A` collapsed identically to `25.6` while `q35-text` hit `40.4`.
2. **Pre-`L7` hook + wasted `L0–L7` LoRA (`probe_p.py:70, 103`):** Pre-hooking `Qwen3.5` *before* `L7` (its 2nd full-attention layer) leaves `L0–L6` with only 1 full-attention layer (`L3`); meanwhile 29% of `v014` LoRA params sit in `L0–L7` seeing only dummy `<|audio_pad|>` tokens.
3. **Hangul sub-byte alignment bug (`plato_a.py:55`):** `ib = {end: j}` maps all partial UTF-8 byte fragments of a Hangul char in Qwen3's 152k BPE onto the single final byte token in Qwen3.5's 248k BPE, and the map is fit text→text while deployed image→audio-slot.
4. **`bf16` ULP weight stall in `shot-v3` (`probe.py:49, 185`):** Updating `visual` in pure `bfloat16` at `lr=5e-5` falls below `bf16` ULP, stalling updates.

### Unanimous Ranked Next Steps (if exploring screenshot translate further)
1. **Apple Vision OCR → text-in `v014` (`1.7B` & `0.6B-KD`):** Zero vision encoder, zero extra RAM; test zero-shot text-in first, or a tiny switchable text LoRA on `v014`'s 28-layer LM.
2. **10-min 2× crop diagnostic (`shot_eval.py`):** Re-score `a-plato-rot` and `q35-crop` at `min_height ≥ 64px` (2× upscale) on both copy and translate to separate pixel-starvation from translation errors.
3. **Only for hard-OCR niches (manga / vertical JP / stylized HUDs where Apple Vision fails):** Confidence-routed fallback using an OCR-native donor (`Qwen3-VL-2B` / `PaddleOCR-VL` / `LightOnOCR-2`) rather than frozen `Qwen3.5-0.8B`, plus audio-to-vision KD from `v014`.
4. **Product default:** Keep Apple Vision + Apple Translation (`56.7`, `0.14s`/crop) for standard macOS UI screenshots.

## Direction A Real-Screenshot Diagnostics (`shot_diag.py`, `2026-12-09 06:32 KST`)

Tested 2× crop upscaling (`min_height ≥ 64px`), `A-2x-copy` (OCR vs `Qwen3-VL-4B` clean), and zero-shot Apple Vision OCR → `v014` text-in on all **390 real Desktop paragraphs** (`grimoire:~/steer-all/vision/shot_diag.py`, `shots/run/diag_scores.json`):

| System | `en→ko` | `ja→ko` | `ko→en` | `zh→ko` | **All** |
|---|---:|---:|---:|---:|---:|
| Apple Translation (Air) | 55.3 | 50.7 | 61.1 | 42.0 | **56.7** |
| **`v014-1.7B` text-in (zero-shot, instr)** | **44.1** | **35.7** | **54.0** | **35.9** | **47.2** |
| `Qwen3.5-0.8B` text-in | 39.2 | 34.9 | 45.4 | 19.4 | 40.4 |
| `v014-0.6b-kd` text-in (zero-shot, instr) | 38.0 | 25.2 | 43.1 | 26.3 | 37.7 |
| `Qwen3.5-0.8B` crop (2× vs 1×) | 35.6 (37.7) | 25.4 (24.1) | 25.3 (21.2) | 20.7 (14.8) | 28.0 (26.0) |
| Direction A (`a-plato-rot`) crop (2× vs 1×) | 30.7 (32.1) | 15.1 (15.1) | 29.3 (26.5) | 22.7 (17.2) | 26.7 (25.6) |
| **Direction A (`a-plato-rot`) 2× OCR copy (vs clean)** | **91.7** | **71.1** | **83.8** | **73.1** | **84.9** |

**Key Mechanistic Discovery:**
- **`A-2x` is NOT blind!** On the exact same 2× Korean crops, `A-2x-copy` reads almost verbatim (`1. 라운지멤버 연장 신청서 제출(1개월 별로 신청 가능)`, `83.8` chrF Korean / `91.7` English / `84.9` all), **yet** `A-2x` translate turns those exact same features into phonetic gibberish (`동아시아: 액체의 기본 = 뜨거움/미지근함` → `"Tongaria: The root of the word is tongor or mijgur"`, `일체형 포켓코일 매트리스` → `"USPS post office"`).
- This directly confirms **Bug #2 (pre-`L7` cut + wasted `L0–L7` LoRA)** and **Bug #3 (`plato_a.py` Hangul byte-offset collapse)**: visual Korean features enter `v014` `L8` off `v014`'s semantic Korean manifold — `v014`'s LoRA learned to *read them out*, not *translate* them!
- Meanwhile, **`v014-1.7B` zero-shot text-in hit `47.2`** (`+6.8` above `Qwen3.5-0.8B` text-in, `+16.5` on `zh→ko`) without a single step of text-translation training.

## Phase 1–3 Experiments (`2026-12-09 06:45 KST`, GPU 1)

### Phase 1 — `v014-1.7B` Switchable Text-Translation LoRA (`text17b_lora.py`, `28 min`)
- `34.87M` LoRA params on `v014-1.7B`, `2,000` steps on `v014+xl` parallel text (zero screenshot training data).
- Real Desktop screenshots (`390` paragraphs, Apple Vision text in):
  - Zero-shot: `all = 47.2` (`en-ko 44.1`, `ja-ko 35.7`, `ko-en 54.0`, `zh-ko 35.9`)
  - `step1000`: `all = 50.8` (`en-ko 49.0`, `ja-ko 33.4`, `ko-en 59.1`, `zh-ko 37.7`)
  - **`step2000`:** **`all = 53.1`** (`en-ko 50.8`, `ja-ko 41.1`, **`ko-en 59.9`** vs Apple `61.1`, `zh-ko 38.1`) — **`+12.7`** above `Qwen3.5-0.8B` text-in (`40.4`), within `3.6` of Apple Translation (`56.7`), and still climbing!
- **Phase 2 — `plato_a_v3` (exact-span Hangul fix + `lB ∈ {4,7,8,11,12}` sweep on `v014-0.6b-kd`):**
  - Exact unique `(start, end)` span alignment (`128,345` paired tokens) lifted zero-shot Korean reading **`38.6 → 48.2`** (`+9.6`) and zero-shot `ko→en` **`23.4 → 29.3`** (`+5.9`) at winner **`7 → 6`** (full 40-sent zero-shot: `25.1` vs `7 → 8` `23.7`).
- **Phase 3 — `a-v3` (`probe_p_v3.py`, `7 → 6`, `L6–L27` LoRA only, diagonal `RotMap`, `v014-0.6b-kd` receiver, `4,500` steps):**
  - Synthetic 28-job FLEURS dev: `init 24.9` → `step1500 32.3` → `step3000 32.7` → **`step4500 32.7`** — **new all-time multimodal graft record** (`+0.9` over `a-plato-rot` `31.8`, `+0.8` over `b-v4` `31.9`), lifting `ko→en` `30.5 → 32.5`, `ko→ja` `18.2 → 20.3`, `ko→fr` `28.9 → 30.6`, `ko-ko 93.7`, `ja-ja 93.7`, `zh-zh 97.9`, `en-en 99.4`.
  - Real Desktop screenshots (`390` paragraphs, 2× crops): **OCR copy = `85.4`** (`en 92.7`, `ko 83.2`, `ja 72.1`, `zh 76.0`), **translate = `26.8`** (`en→ko 31.1`, `ja→ko 16.3`, `ko→en 28.7`, `zh→ko 22.3`).
- **Two-Step Bottleneck Proof (`2026-12-09 14:05 KST`):** Feeding Direction A's **OWN** OCR output (`A-copy`, `84.9` chrF) directly into `v014` proves the vision head + Plato rotation is **NOT** losing the content:
  - `A-copy → v014-0.6b-kd` (zero-shot text): **`36.3`** (`+9.5` over single-pass `26.8`; `ko→en 40.7` vs `28.7`, `ja→ko 26.1` vs `16.3`)
  - `A-copy → v014-1.7B` text-LoRA: **`49.8`** (**`+23.0`** over single-pass `26.8`; `ko→en 56.7`, only `3.3` behind Apple Vision OCR `53.1`!)
  - **Root cause:** Single-pass computational bottleneck — the 2D image patches entering `v014` `L6` are still glyph-level (not word-level concepts), so `L6–L27` can spend its 22 layers *either* decoding 2D glyphs to text (`85.4`) *or* translating clean text (`40.7–56.7`), not both simultaneously in one pass.
  - **Direct fixes:** (1) **`a-v4-cot`:** single-model inline Read-then-Translate (`<ocr>...</ocr>translation`) inside one generation; (2) **`a-v4-deep`:** unfreeze `Qwen3.5` `L0–L6` LoRA so word assembly happens *before* `L6`.

## `a-v4` Breakthrough Runs (`2026-12-09 14:18 KST`, GPU 1)

### Run 1 — `a-v4-cot` (Inline `<ocr>src</ocr>tgt`, Warm-Start from `a-v3`, `3,000` steps) — **MAJOR BREAKTHROUGH**
- **28-job FLEURS dev (`mean24`):** `step1500: 36.5` → **`step3000: 37.4`** (**`+4.7` over `a-v3` `32.7`, `+2.1` ABOVE native `v014-0.6b` audio `35.34`!!**)
  - `ko→en`: **`48.0`** (`+15.5` over `a-v3` `32.5`, `+2.5` over `v014-0.6b` `45.5`)
  - `ja→en`: **`45.8`** (`+5.7` over `v014-0.6b`), `ja→ko`: **`25.8`** (`+4.2`), `zh→ko`: **`23.7`** (`+3.3`), `en→ko`: **`28.9`** (`+1.0`), `en→ja`: **`30.1`** (`+1.5`), `en-en 99.8`, `ko-ko 95.0`, `ja-ja 95.5`, `zh-zh 97.3`.
- **390 Real Desktop Screenshots (2× crops, ONE unified model, zero Apple Vision):**
  - **Translate:** **`35.5`** (**`+8.7`** over `a-v3` `26.8`! `ko→en` jumped **`+14.1`** from `28.7 → 42.8`, `en→ko` `31.1 → 35.4`, `ja→ko` `16.3 → 19.9`, `zh→ko 22.4`) — closing `98%` of the gap to `A-copy → 0.6B-KD` (`36.3`) and `94%` of `Apple Vision → 0.6B-KD` (`37.7`)!
  - **OCR (from `<ocr>...</ocr>`):** **`87.6`** (`en 95.0`, `zh 89.7`, `ko 87.4`, `ja 70.7`).
  - Example (`SCR-20260422-lafw-44`): `a-plato-rot` *"The Rauliz Temple Installation Training Center"* → **`a-v4-cot`** *"1. Submit a member extension application (1 month per person)"*.
- **Run 2 — `a-v4-deep`** (true single-pass, unfrozen `Qwen3.5 L0–L6` `fp32` LoRA `6.41M` + `v014 L6–L27` LoRA `15.86M`, `3,000` steps):
  - **28-job FLEURS dev (`mean24`):** `step1500: 31.9` → **`step3000: 33.0`** (new best *single-pass* graft, `+0.3` over `a-v3` `32.7`, `+1.2` over `a-plato-rot` `31.8`; `en→ko 27.6`, `en→ja 29.1`, `en→zh 31.7`, `zh→en 50.0`, `ko→en 32.4`).
  - **390 Real Desktop Screenshots (2× crops):** **Translate = `28.9`** (`+2.1` over `a-v3` `26.8` — `ja→ko` jumped `+7.1` from `16.3 → 23.4`, `en→ko 33.8`, `zh→ko 23.6`, **but `ko→en` stayed `28.8`**); **OCR copy = `85.4`** (`en 93.1`, `ko 85.0`, `zh 75.8`, `ja 69.6`).
  - **Clean contrast:** Unfreezing `Qwen3.5 L0–L6` improves single-pass (`26.8 → 28.9`, especially `ja→ko +7.1`), but 7 mostly-linear donor layers still cannot assemble 2D Hangul into word semantics in one shot (`ko→en 28.8`). Routing through inline `<ocr>...</ocr>` (`a-v4-cot`) feeds clean 1D tokens back through all 28 layers of `v014`, jumping `+14.0` on real `ko→en` (`42.8`) and beating native `v014-0.6b` audio on FLEURS (`37.4` vs `35.34`).
  - **Natural next step if pushing Direction A to 50+:** **`a-v5-17b-cot`** — graft `Qwen3.5` eyes onto **`v014-1.7B`** with inline `<ocr>...</ocr>`, then distill into `0.6B`.

## `a-v5` (`1.7B` Teacher → `0.6B` Logit KD) & `a-v6` (`Qwen3.5-9B` Sequence KD → `0.6B`) (`2026-12-09 22:01` – `2026-12-10 05:03 KST`, GPU 1)

### 1. `plato_a_17b` + `a-v5-17b-cot` (`1024 → 2048` Rectangular Isometric Procrustes, `v014-1.7B`, `4,500` steps)
- **`plato_a_17b` (`128,345` exact-span pairs):** Rectangular isometric SVD (`R^T R = I_{1024}`) from `Qwen3.5-0.8B` `L7` (`1024`-dim) into `v014-1.7B` (`2048`-dim). Held-out centered cosine: `7>4: 0.583`, `7>6: 0.646`, `7>8: 0.674`; selected **`7 → 4`** (`24` full-attention layers `L4-L27`, `29.88M` LoRA params).
- **28-job FLEURS dev (`mean24`):** `step1500: 38.3` → `step3000: 39.2` → **`step4500: 39.4`** (`+2.0` over `a-v4-cot` `37.4`, `+4.1` over `v014-0.6b` native audio `35.34`; `en-ko 31.4`, `en-ja 34.7`, `en-zh 37.3`, `ko-en 48.0`, `ja-en 50.2`, `ja-ko 25.6`, `zh-ko 24.4`). OCR copy: **`en 99.8`, `ja 98.5`, `zh 98.1`, `ko 96.3`**.
- **390 Real Desktop Screenshots (2× crops):**
  - **Translate:** **`40.7`** (`+5.2` over `a-v4-cot` `35.5` — `en→ko 42.7`, `ko→en 41.6`, **`ja→ko 37.7`** (`+10.9`), **`zh→ko 33.1`** (`+10.1`)).
  - **OCR copy:** **`90.8`** (`en 95.6`, `zh 90.4`, `ko 90.3`, **`ja 79.6`** (`+8.9`)).

### 2. `a-v5-06b-cot-kd` (Exact Token-Level Logit KL `a-v5-17b-cot → 0.6B`, `3,500` steps)
- Exact full-vocab (`151,936`) supervised-token KL (`T=2.0`, `50% KL + 50% CE`) with one shared `Qwen3.5 L0-L7` forward pass, warm-started from `a-v4-cot` (`v014-0.6b-kd` receiver, `7 → 6`).
- **28-job FLEURS dev:** `step1750: 36.3` → **`step3500: 36.9`** (`en-ko 29.2`, `ko-en 48.1`; OCR `en 99.8`, `zh 98.0`, `ja 96.7`, `ko 95.0`).
- **390 Real Desktop Screenshots (2× crops):** **OCR copy jumped `87.6 → 89.1`** (`+1.5`; `ja` `+5.2` to `75.9`), **translate = `35.1`** (`en→ko` up `36.7 → 38.1`, `ko→en 39.4`, `zh→ko 23.1`, `ja→ko 22.1`). Confirms logit KD from `1.7B` sharpened OCR and `en→ko`, while synthetic-only data remained the main bottleneck for real Desktop phrasing.

### 3. `Qwen3.5-9B` Teacher Benchmark (`eval_q35_9b.py`) + 16k Sequence KD (`gen_q35_9b_kd.py`)
- **`Qwen/Qwen3.5-9B` benchmark (zero-shot, `enable_thinking=False`):**
  - **390 Real Desktop Screenshots (2×):** **Image → Translate = `54.9`** (`en→ko 59.6`, `ko→en 57.4`, `ja→ko 44.4`, `zh→ko 40.2`); **Apple Vision OCR → `9B` text = `57.1`** (`ko→en 63.9`, **beating Apple Translation `56.7`**); **OCR copy = `96.0`** (`en 98.8`, `zh 99.4`, `ko 94.9`, `ja 89.7`).
  - **28-job FLEURS dev (image-in):** **`42.4`** (`en-ko 31.7`, `ko-en 52.8`, `ja-ko 26.0`, `zh-ko 26.0`; OCR `en 100.0`, `zh 99.7`, `ko 99.5`, `ja 98.6`).
- **Teacher dataset (`runs/q35-9b-kd/pairs.jsonl`):** Generated **`16,150`** clean `9B` translations (`2,370` disjoint real macOS UI strings strictly excluding all `224` eval screenshots + `13,780` non-eval corpus pairs across all 24 directions).

### 4. `a-v6-06b-9bkd` (`Qwen3.5-9B` Sequence-Level `<ocr>src</ocr>tgt` KD → `0.6B`, `3,000` steps) — **NEW ALL-TIME `0.6B` RECORDS**
- Warm-started from `a-v5-06b-cot-kd`, trained `3,000` steps (`75%` `9B` `<ocr>src</ocr>tgt` pairs + `25%` FLEURS anchor, `35%` mild screenshot downscale/blur augmentation).
- **28-job FLEURS dev (`mean24`):** `step1500: 37.8` → **`step3000: 38.0`** (**new `0.6B` record**, `+2.7` above native `v014-0.6b` audio `35.34`; `ko→en 48.9`, `ja→en 48.9`, **`ja→ko 26.2`** — beating both `a-v5-17b-cot` `25.6` and `Qwen3.5-9B` `26.0` on FLEURS — `zh→ko 24.1`, `en-en 99.9`, `zh-zh 98.5`, `ja-ja 97.4`, `ko-ko 94.9`).
- **390 Real Desktop Screenshots (2× crops):**
  - **Translate:** **`37.8`** (**new `0.6B` record**, `+2.3` over `a-v4-cot` `35.5`, `+2.7` over `a-v5-06b-cot-kd` `35.1`, `+11.0` over `a-v3` `26.8`, `+9.4` over native `Qwen3.5-0.8B` crop-2x `28.4`):
    - **`en→ko: 42.4`** (`+5.7` over `a-v4-cot`, matching `a-v5-17b-cot`'s `42.7`!)
    - **`ko→en: 43.0`** (beats `a-v5-17b-cot`'s `41.6`!)
    - **`zh→ko: 27.9`** (`+4.9` over `a-v4-cot`)
    - `ja→ko: 20.6` (limited by zero disjoint `ja` UI strings in `paras.jsonl` and slight kanji blur from the 35% blur aug: `ja` OCR `75.9 → 70.9`).
  - **OCR copy:** `86.7` (`en 92.4`, `zh 91.5`, `ko 89.3`, `ja 70.9`).

### 5. `a-v6-17b-9bkd` (`Qwen3.5-9B` Sequence KD → `1.7B` Grafted Vision-CoT, `3,000` steps, `2026-12-10 06:21` – `08:00 KST`) — **NEW ALL-TIME GRAFTED RECORD**
- Warm-started from `a-v5-17b-cot`, trained `3,000` steps (`lr=8e-5`) on the same `16,150` `9B` pairs + FLEURS anchor with sharp-CJK rendering (no Gaussian blur on CJK).
- **28-job FLEURS dev:** `step1500: 39.6` (peak grafted record) → **`step3000: 39.5`** (**`en→ko 32.6`** — beats `Qwen3.5-9B` `31.7`!; `ja→ko 26.1`; OCR **`en 99.7`, `zh 99.4`, `ja 98.3`, `ko 97.1`**).
- **390 Real Desktop Screenshots (2× crops):**
  - **Translate:** **`41.3`** (**new all-time grafted record**, `+0.6` over `a-v5-17b-cot` `40.7`) — **`en→ko` jumped `42.7 → 46.3` (`+3.6`)**, **`ko→en` `41.6 → 42.8` (`+1.2`)**, **`zh→ko` `33.1 → 34.3` (`+1.2`)**, `ja→ko 30.4` (down from `37.7` due to only `1,600` corpus `ja` sentences and `0` `ja` UI strings in the `9B` dataset).
  - **OCR copy:** `89.8` overall, with new grafted records on **`ko` (`91.8`)** and **`zh` (`92.0`)** (`en 93.3`, `ja 78.0`).

### 6. `a-v7-06b-straight-9bkd` (Straight Cold-Start `Qwen3.5-9B → 0.6B` Grafted Vision-CoT, `4,500` steps, `2026-12-10 08:01` – `09:41 KST`)
- Fresh `plato-a-v3` (`7 → 6`, `v014-0.6b-kd` receiver, fresh `L6-L27` LoRA `r=32`), skipping `1.7B` completely (`lr=2e-4 / 1.5e-4`, sharp-CJK rendering).
- **28-job FLEURS dev:** `step1500: 36.5` → `step3000: 36.8` → **`step4500: 37.3`** (`+2.0` above native `v014-0.6b` audio `35.34`; OCR `en 99.7`, `zh 97.6`, `ja 95.7`, `ko 91.5`).
- **390 Real Desktop Screenshots (2× crops):**
  - **Translate:** **`37.1`** (`+1.6` over `a-v4-cot` `35.5`, `+2.0` over `a-v5-06b-cot-kd` `35.1`, within `0.7` of 4-stage `a-v6-06b-9bkd` `37.8` in one single cold-start run!) — **new `0.6B` `en→ko` record `44.1`** (even beating `a-v5-17b-cot` `42.7`!), `ko→en 41.5`, `zh→ko 27.4`, `ja→ko 19.0`.
  - **OCR copy:** `86.6` overall — **new all-time grafted `en` OCR record `95.7`** and `zh 91.9` (`ko 88.7`, `ja 64.6`).
- **Clean ablation verdict:** Straight `9B → 0.6B` works right out of the box without needing the `1.7B` intermediate step (beating both `a-v4-cot` and `1.7B` logit-KD, and setting `0.6B`'s `en→ko` and `en` OCR records). Multi-stage warm-start (`a-v6-06b-9bkd`) keeps a small `+0.7` edge on `ko`/`ja` (`37.8` / `38.0`) because of extra prior CJK exposure (`v013-extra`).

### 7. `Qwen3-14B` (4-bit NF4) Benchmark + `a-v8-06b-q14kd` (Privileged-Text Exact-Vocab `151,936` Logit KL → `0.6B`, `2026-12-10 12:08` – `14:22 KST`) — **MAJOR `0.6B` BREAKTHROUGH**
- **Why `Qwen3-14B` works for exact logit KL:** Verified bit-for-bit identical token IDs (`151,936` vocab, `EOS=151645`) with `Qwen3-ASR-0.6B` and `1.7B` across EN/KO/JA/ZH. Loaded in 4-bit NF4 via `bitsandbytes` (`9.29 GB` VRAM, leaving ample headroom on GPU 1).
- **`Qwen3-14B` NF4 Teacher Benchmark (`eval_q3_14b.py`):**
  - **24-pair FLEURS dev (gold text):** **`44.1`** (`+1.7` above `Qwen3.5-9B` `42.4`! `ko→en 57.2`, `ja→en 56.3`, `ja→ko 26.8`, `ko→fr 52.5`).
  - **390 Real Desktop Screenshots (Apple Vision text-in):** **`55.5`** (`en→ko 53.6`, **`ja→ko 43.1`** beating `9B` text `42.2`, **`ko→en 62.5`** beating Apple `61.1`, `zh→ko 39.0`).
- **Privileged-Text Cross-Modal Logit KL (`probe_p_06b_q14kd.py`, `3,000` steps, warm-start from `a-v6-06b-9bkd`):**
  - Teacher (`Qwen3-14B` NF4) sees **clean gold source text** and outputs exact `151,936`-vocab translation probabilities (`T=2.0`, `70% KL + 30% CE`); student (`0.6B` Vision-CoT) sees **only the screenshot**, writes `<ocr>src</ocr>` via CE, and matches `14B`'s exact probabilities on every translated token. Data mix: `35%` `9B` UI/corpus + `37%` `v013+xl` + `28%` FLEURS, sharp-CJK rendering (`13.9 GB` peak VRAM).
  - **390 Real Desktop Screenshots (2× crops):** **`39.8`!!** (**new `0.6B` record by `+2.0`**, `+4.3` over `a-v4-cot` `35.5`, **`+2.1` ABOVE `Apple Vision OCR → v014-0.6b-kd` text-in (`37.7`)**, and within `1.5` of `1.7B` `a-v6-17b-9bkd` `41.3`!):
    - **`en→ko: 47.6`** (**new ALL-TIME grafted record — beats BOTH `1.7B` models `46.3` and `42.7`!**)
    - **`ja→ko: 23.7`** (new `0.6B` record, up `+3.1` from `20.6`!)
    - **`ko→en: 42.9`**, **`zh→ko: 27.6`**
    - **OCR copy:** `85.7` (`en 95.7` tied all-time grafted record, `zh 88.7`, `ko 84.3`, `ja 64.8`).
  - **28-job FLEURS dev:** `step1500: 37.6` → **`step3000: 37.7`** (`+2.4` above native `v014-0.6b` audio `35.34`; `zh→en 52.3`, `fr→en 62.6`, `ko→fr 43.4`, `en-en 99.5`, `zh-zh 98.0`, `ja-ja 96.1`, `ko-ko 93.9`).

### 8. Back-to-Back `Qwen3-14B` Privileged-Text Prob KD on `1.7B` Grafted Vision & `0.6B` Audio (`2026-12-10 20:29` – `2026-12-11 02:37 KST`, GPU 1) — **ALL-TIME RECORDS ON BOTH**

#### Job 1 — `a-v8-17b-q14kd` (`Qwen3-14B` NF4 → `1.7B` Grafted Vision-CoT, `3,000` steps)
- Warm-started from `a-v6-17b-9bkd` (`L7 → L4`, `batch=2 × 4`, `lr=8e-5`, `70% KL + 30% CE`, peak `16.4 GB` VRAM).
- **28-job FLEURS dev:** `step1500: 39.6` → **`step3000: 39.9`** (**new all-time grafted FLEURS record**, within `1.0` of native `v014-1.7B` audio `40.9`; **`zh→en 56.5`** and **`ja→ko 26.9`** both beat `Qwen3-14B` and `Qwen3.5-9B`; `ko→en` jumped `47.4 → 51.3`; OCR `en 99.8`, `zh 99.1`, `ja 97.9`, `ko 96.3`).
- **390 Real Desktop Screenshots (2× crops):** **`42.3`** (**new all-time grafted real-Desktop record**, `+1.0` over `a-v6-17b-9bkd` `41.3`, `+16.7` over original `a-plato-rot` `25.6`):
  - **`en→ko: 49.3`** (`+3.0`, nearly matching Apple Vision → `1.7B` text-LoRA `50.8` without Apple Vision!)
  - **`ko→en: 43.8`** (new all-time grafted record), `zh→ko 33.0`, `ja→ko 30.4`, OCR `88.7` (`en 95.6`, `ko 89.7`, `zh 89.4`, `ja 71.7`).

#### Job 2 — `v014-0.6b-q14kd` (`Qwen3-14B` NF4 → `0.6B` Live Speech Translator `v014`, `2,500` steps) — **DROP-IN APP UPGRADE**
- Script: `grimoire:~/models/stt/translate-lora-20261120/code/train_v014_q14kd.py` (warm-started from `v014-0.6b-kd/step-002500`, `65%` `Qwen3-14B` privileged-text KL + `35%` CE on `75%` translation buckets, pure CE on `25%` ASR & silence buckets, `13.7 GB` peak VRAM).
- **`eval14` dev progression:** `step-000500: 35.82` → `step-001000: 35.51` → `step-001500: 35.75 (0 loops)` → `step-002000: 35.87 (0 loops, ko_asr 85.1)` → **`step-002500: 35.93`** (`+0.67` over `v014-0.6b-kd` `35.26`, `0/18` noise halluc, `1` loop, `50/50` auto lang-ID on all 4 core languages).
- **Frozen `test-full` (`237` sentences) — Massive Win Across All 4 Speech Translation Pairs (Same `836 MB` Footprint):**

| Metric (`test-full`, 237 sent) | `0.6B` CE (`v014`) | `0.6B` + `1.7B` KD | **`0.6B` + `14B` Prob KD** | Gain vs CE | `1.7B` Audio |
|---|---:|---:|---:|---:|---:|
| `eval14` dev `mean24` | `35.24` | `35.26` | **`35.93`** | **`+0.69`** | `40.9` |
| `translate en→ko` | `24.9` | `26.1` | **`26.5`** | **`+1.6`** | `31.7` |
| `translate ja→ko` | `20.1` | `20.6` | **`22.1`** | **`+2.0`** | `24.7` |
| `translate zh→ko` | `20.9` | `21.0` | **`21.9`** | **`+1.0`** | `24.8` |
| `translate ko→en` | `45.2` | `45.7` | **`47.8`** | **`+2.6`** | `53.2` |
| `transcribe en` | `92.9` | `92.6` | **`93.1`** | `+0.2` | `94.1` |
| `transcribe ja` | `78.2` | **`79.7`** | `78.8` | `+0.6` | `86.2` |
| `transcribe zh` | `86.0` | **`86.4`** | `86.2` | `+0.2` | `88.0` |
| `transcribe ko` | `84.9` | **`85.9`** | `84.7` | `-0.2` | `88.6` |
| Noise hallucination / Auto ID | `0/18` | `0/18` | **`0/18` · `948/948` (100%)** | — | `0/18` |

## Updated Direction A Leaderboard (28-job FLEURS dev & 390 Real Desktop Screenshots at 2×)

| Model | Size / Type | FLEURS `mean24` | Shots Translate | `en→ko` | `ko→en` | `ja→ko` | `zh→ko` | Shots OCR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-9B` (Vision OCR → text) | 9B teacher (text) | — | **57.1** | 56.5 | **63.9** | 42.2 | **42.8** | — |
| Apple Vision + Apple Translate | macOS system | — | 56.7 | 55.3 | 61.1 | **50.7** | 42.0 | — |
| `Qwen3-14B` NF4 (Vision OCR → text) | 14B teacher (text) | **44.1** | 55.5 | 53.6 | 62.5 | 43.1 | 39.0 | — |
| `Qwen3.5-9B` (image-in 2×) | 9B teacher (VLM) | 42.4 | 54.9 | **59.6** | 57.4 | 44.4 | 40.2 | **96.0** |
| `v014-1.7B` text-LoRA (Vision OCR) | 1.7B text-in | — | 53.1 | 50.8 | 59.9 | 41.1 | 38.1 | — |
| **`a-v8-17b-q14kd` (1.7B + 14B prob KD)** | **1.7B + 0.8B eyes** | **39.9** | **42.3** | **49.3** | **43.8** | 30.4 | 33.0 | 88.7 |
| `a-v6-17b-9bkd` (1.7B + 9B KD) | 1.7B + 0.8B eyes | 39.5 *(39.6)* | 41.3 | 46.3 | 42.8 | 30.4 | **34.3** | 89.8 |
| `a-v5-17b-cot` (1.7B Vision-CoT) | 1.7B + 0.8B eyes | 39.4 | 40.7 | 42.7 | 41.6 | **37.7** | 33.1 | **90.8** |
| **`a-v8-06b-q14kd` (0.6B + 14B prob KD)** | **0.6B + 0.8B eyes** | 37.7 | **39.8** | **47.6** | 42.9 | **23.7** | 27.6 | 85.7 |
| `a-v6-06b-9bkd` (0.6B multi + 9B) | 0.6B + 0.8B eyes | **38.0** | 37.8 | 42.4 | **43.0** | 20.6 | **27.9** | 86.7 |
| `v014-0.6b-kd` zero-shot (Vision OCR) | 0.6B text-in | — | 37.7 | 38.0 | 43.1 | 25.2 | 26.3 | — |
| `a-v7-06b-straight-9bkd` (9B→0.6B) | 0.6B + 0.8B eyes | 37.3 | 37.1 | 44.1 | 41.5 | 19.0 | 27.4 | 86.6 |
| `a-v4-cot` (0.6B Vision-CoT CE) | 0.6B + 0.8B eyes | 37.4 | 35.5 | 36.7 | 42.8 | 19.9 | 22.4 | 87.6 |
| `a-v5-06b-cot-kd` (1.7B logit KD) | 0.6B + 0.8B eyes | 36.9 | 35.1 | 38.1 | 39.4 | 22.1 | 23.1 | 89.1 |
| `a-v3` (single-pass, `7→6`) | 0.6B + 0.8B eyes | 32.7 | 26.8 | 31.1 | 28.7 | 16.3 | 22.3 | 85.4 |
| `Qwen3.5-0.8B` (native crop 2×) | 0.8B native VLM | 27.4 | 28.0 | 35.6 | 25.3 | 25.4 | 20.7 | — |

## Qwen3.5-0.8B Ceiling Audit: Parameter Breakdown, Length/Reordering Split & Full-FT Oracle (`2026-12-11`)

Follow-up tests checking why `Qwen3.5-0.8B` capped at `35.9` (`en→ko 22.3`) in `q35-text-oracle` — specifically testing three rival hypotheses: (1) shrunk "thinking" decoder params, (2) GatedDeltaNet (GDN) length/reordering degradation, and (3) LoRA / frozen `248k` `lm_head` underfitting.

### 1. Exact Safetensors Parameter Breakdown (Falsifies "Shrunk Thinking Params")
Computed directly from cached `.safetensors` on `grimoire` (excluding unused `20.45M` MTP head in `Qwen3.5-0.8B`):

| Component | `Qwen3-ASR-0.6B` (`Qwen3-0.6B` LM) | `Qwen3.5-0.8B` (VLM) | Delta |
|---|---:|---:|---:|
| Total weights | `782.43M` | `873.44M` | `+91.01M` |
| Token embeddings (tied) | `155.58M` (`152k` vocab) | `254.28M` (`248k` vocab) | `+98.70M` |
| Audio / Vision tower | `184.65M` (audio) | `100.59M` (vision) | `-84.06M` |
| Unused MTP head | `0` | `20.45M` | `+20.45M` |
| LM MLP / FFN | **`264.24M`** (`28 × 3072`) | **`264.24M`** (`24 × 3584`) | `0.00M` (identical) |
| LM Attention / Mixing | `176.17M` (`28` full attn) | `233.82M` (`18` GDN `189.78M` + `6` full `44.04M`) | `+57.65M` |
| **Pure LM decoder ("thinking")** | **`440.47M`** | **`498.11M`** | **`+57.64M` (+13.1%)** |

### 2. Sentence-Length & Reordering Split (Falsifies Length-Driven GDN State Overflow)
Stratified all `40` aligned FLEURS dev sentences (`dev_texts.json`) into tertiles (`Short` 8–15 words, `Med` 15–18 words, `Long` 19–29 words) comparing `q35-text-oracle` (`Qwen3.5-0.8B` gold text) vs `a-v4-cot` (`Qwen3-0.6B` pure CE):
- **All 24 pairs mean (`Q35 − Q3`):** `Short: -1.51` (`36.79` vs `38.30`) · `Med: -1.66` (`35.16` vs `36.82`) · `Long: -1.50` (`35.82` vs `37.33`) — **completely flat across sentence lengths**.
- **Asymmetry by target direction:** `Q35` ties/beats `Q3` going *into* English (`ko→en +0.9`, `ja→en +0.8`, `zh→en +0.9`), and suffers its **worst loss (`-10.22` chrF)** on the **shortest** 8–15 word `en→ko/ja` sentences (`three centuries` → `세 세cent`, `Orthodox Christian` → `오스트로텍시안교`).

### 3. Full Fine-Tune Text Oracle (`q35-text-fullft-v2`, Rules Out LoRA / Frozen `lm_head`)
Trained **all `752.39M` LM parameters** of `Qwen3.5-0.8B` (`498.11M` decoder at `lr=1e-5` + `254.28M` tied `embed_tokens`/`lm_head` at `lr=3e-6`, `fp32` master weights + `AdamW8bit`, cosine decay, `1,500` steps on the exact `v014+xl` gold-text mix; script `grimoire:~/steer-all/vision/text35_fullft.py`, outputs `runs/q35-text-fullft-v2/`). *(An initial `lr=3e-5` attempt suffered catastrophic forgetting at `step500 = 27.0` and was discarded.)*

| Gold-text oracle (24-pair FLEURS dev) | Trainable | `mean24` | `en→ko` | `en→ja` | `en→zh` | `en→de` | `ko→en` | `zh→en` | `ja→ko` | `zh→ko` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-0.8B` LoRA (`q35-text-oracle`, step3000) | `21.65M` | `35.9` | `22.3` | `24.1` | `29.0` | `50.0` | `48.9` | `52.1` | `21.2` | `19.2` |
| `Qwen3.5-0.8B` Full-FT (`step500`) | `752.39M` | `34.4` | `20.9` | `21.9` | `28.8` | `45.5` | `49.1` | `49.8` | `19.9` | `18.0` |
| **`Qwen3.5-0.8B` Full-FT (`step1000`, peak)** | **`752.39M`** | **`36.1`** | **`23.5`** | `23.7` | **`31.0`** | `47.9` | **`50.1`** | **`52.5`** | **`22.8`** | **`19.6`** |
| `Qwen3.5-0.8B` Full-FT (`step1500`, final) | `752.39M` | `35.8` | `21.6` | **`25.5`** | **`31.0`** | `49.3` | `49.0` | `50.6` | `22.7` | `19.4` |
| *Ref:* `Qwen3-0.6B` (`a-v4-cot`, pure CE) | `15.86M` | **`37.4`** | **`28.9`** | **`30.1`** | **`32.0`** | **`54.9`** | `48.0` | `51.2` | **`25.8`** | **`23.7`** |
| *Ref:* `v014-0.6b` (**raw audio**, pure CE) | `15.86M` | `35.3` | **`27.9`** | **`28.6`** | `29.5` | **`53.8`** | `45.5` | `49.2` | `21.6` | **`20.4`** |

### 4. Exact-Vocab `Qwen3.5-9B` Logit KL Oracle (`q35-text-9bkd`, Rules Out CE Label Noise)
Warm-started from `q35-text-oracle/step-003000/lora.pt` (`21.65M` LoRA params) and distilled with `Qwen/Qwen3.5-9B` (4-bit NF4, bit-for-bit identical `248,320` vocab, `T=2.0`, `70% KL + 30% CE` on `75%` translation buckets + pure CE on `25%` copy anchor, `lr=1e-4`, `1,500` steps on GPU 0; script `grimoire:~/steer-all/vision/text35_9bkd.py`, outputs `runs/q35-text-9bkd/`):

| Checkpoint (`24`-pair FLEURS dev) | `mean24` | `en→ko` | `en→ja` | `en→zh` | `en→de` | `ko→en` | `zh→en` | `ja→ko` | `zh→ko` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q35-text-oracle` (CE baseline) | `35.9` | `22.3` | `24.1` | `29.0` | `50.0` | `48.9` | `52.1` | `21.2` | `19.2` |
| `q35-text-9bkd` (`step500`) | `36.5` | **`24.3`** | `22.7` | `28.8` | `48.9` | `50.4` | `51.9` | `22.0` | `20.5` |
| `q35-text-9bkd` (`step1000`) | `36.4` | `21.9` | **`24.6`** | `29.4` | `49.6` | `49.8` | `53.0` | `21.7` | `20.3` |
| **`q35-text-9bkd` (`step1500`, final)** | **`36.7`** | `23.6` | `24.0` | **`29.5`** | **`50.1`** | **`51.0`** | **`53.5`** | **`22.3`** | **`20.7`** |
| *Ref:* `Qwen3-0.6B` (`a-v4-cot`, pure CE) | **`37.4`** | **`28.9`** | **`30.1`** | **`32.0`** | **`54.9`** | `48.0` | `51.2` | **`25.8`** | **`23.7`** |

**Final Audit Verdict:** All four levers are now tested and closed. Neither shrunk thinking params (`498M > 440M`), nor length-driven GDN state overflow (flat `-1.5` across short/med/long), nor LoRA/frozen-`lm_head` (`36.1` full-FT), nor hard CE label noise (`36.7` with exact-vocab `Qwen3.5-9B` logit KL) unlocks `Qwen3.5-0.8B` on non-English output (`en→ko 23.6`, `en→ja 24.0` stay `4-6` chrF below `Qwen3-0.6B` pure CE, while `9B` KL gains went mostly into `*→en`: `ko→en 51.0`, `zh→en 53.5`, `fr→en 60.7`, `de→en 60.4`). This definitively closes `Qwen3.5-0.8B` as a Direction B host.



