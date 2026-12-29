# Parakeet Status

## Snapshot

- Last updated: 2026-12-29
- Overall posture: `active`
- Current focus: Completed `v015d-step-001500` (`0.6B` single-pass dual `{src}\n{tgt}` with `28%` word-aligned mid-sentence truncation augmentation; `Core-4 = 32.28`, `src_chrf = 88.58`, `0/40` fake mid-sentence periods vs `31/40` on `v015c`) and live M4 Pro 1× audition `qwen3-asr-0.6b-v015d-live` (`188.2 ms` avg, `0/248` partial fake periods, `6` EN / `0` KO flickers, `572 ms` max; `RSH-20261228-001`) alongside multimodal vision grafting (`RSH-20261208-001`).
- Highest-priority blocker: None.
- Next operator decision needed: Whether to integrate `v015d-step-001500` (`0.5s` cadence + `Lock5/Disp1` + 2-tier sliding reset + comma KO flush) into `Parakeet.app`, run a scaled KL-MTP drafter on `gpu01`, or clean up `gpu01`.
- Related decisions: None yet.

## Current State Summary

Parakeet `v2.0.8` is shipped on `main` using Nemotron 3.5 ASR (Core ML) + Apple Vision + Apple Translation. Offline ML exploration on `grimoire` has produced strong single-pass `Qwen3-ASR-0.6B` speech translation (`v014-0.6b-q14kd`: `35.93` dev `mean24`, `+1.0` to `+2.6` chrF over CE across all 4 frozen `test-full` pairs, `0/18` noise halluc, `100%` auto language-ID) and grafted Vision-CoT prototypes (`a-v8-17b-q14kd`: `42.3` real Desktop / `39.9` FLEURS; `a-v8-06b-q14kd`: `39.8` real Desktop). No new models are shipped to production yet.

## Active Tracks

### Single-Pass Speech Translation & Multimodal Grafting Research

- Goal: Measure whether a single tiny model can replace or augment Nemotron + Apple Translation for speech and screenshot translation.
- Status: `in progress`
- Current work: Completed `Qwen3-14B` privileged-text probability distillation on `0.6B` audio (`v014-0.6b-q14kd`), `0.6B`/`1.7B` grafted Vision-CoT (`a-v8-*`), and single-pass dual-output (`{src}\n{tgt}`) `v015a-step-000500` (`32.30` FLEURS core-4, `0` KO flickers, `272.1 ms` avg on M4 Pro, Latin proper nouns preserved); experimental Swift single-pass app branch preserved on `pt/qwen-steer-only`.
- Related ids: `RSH-20261208-001`, `RSH-20261228-001`

## Recent Changes To Project Reality

- 2026-12-29:
  - Change: Trained `v015d-step-001500` (`0.6B` DDP on `gpu01`) with `26,075` `MMS_FA+uroman` word-aligned mid-sentence truncations (`28%` mix), cutting held-out 45%-cut fake periods from `31/40 (77.5%) -> 0/40 (0.0%)` while raising FLEURS `Core-4` to `32.28` (`+0.90`) and `src_chrf` to `88.58` (`+0.58`), and shipped `qwen3-asr-0.6b-v015d-live` (`0.5s` cadence, `unfixed=5` lock + `display_unfixed=1` live tail, `0/248` partial fake periods, `188.2 ms` avg, `6` EN / `0` KO flickers) to `parakeet-lab.lost.plus`.
  - Why it matters: Solves the rolling-buffer responsiveness vs flicker/hallucination tradeoff in a single `0.6B` model without regex hacks or doubling VRAM.
  - Related ids: `RSH-20261228-001`
- 2026-12-28:
  - Change: Built and deployed admin-only STT audition timeline at `parakeet-lab.lost.plus` (`lab/`, `ParakeetAudition`, `StdioEngine`, `scripts/audition/audition_worker.py`) with 1× real-time captures on `yeowoolmac` (M4 Pro 24GB) + Apple Translation (`en→ko`) across 9 models (Nemotron 3.5 prod, stock Qwen3-ASR 0.6B/1.7B, single-pass `v014-0.6b-q14kd` & `v014-1.7B`, Cohere Transcribe 2 Nano/2B, OpenRouter MAI-Transcribe 2/2.5).
  - Why it matters: Lets the operator directly audition streaming vs rolling word flicker, real-time latency, and single-pass vs Apple Translation Korean side by side before picking what ships next.
- 2026-12-11:
  - Change: Adopted `LPFchan/repo-template` (`v2.0.11`), seeded `RSH-20261208-001`, and pushed experimental Swift single-pass branch `pt/qwen-steer-only`.
  - Why it matters: Gives Parakeet a durable home for research findings, decisions, and commit provenance before starting the next thread.
  - Related ids: `RSH-20261208-001`
