# Parakeet Status

## Snapshot

- Last updated: 2026-12-28
- Overall posture: `active`
- Current focus: Evaluating single-pass speech translation (`v014` `Qwen3-ASR` + `Qwen3-14B` probability distillation) and multimodal vision grafting (`RSH-20261208-001`) before deciding what ships next.
- Highest-priority blocker: None.
- Next operator decision needed: Whether/when to ship `v014-0.6b-q14kd` into the macOS app or run further model experiments in the next thread.
- Related decisions: None yet.

## Current State Summary

Parakeet `v2.0.8` is shipped on `main` using Nemotron 3.5 ASR (Core ML) + Apple Vision + Apple Translation. Offline ML exploration on `grimoire` has produced strong single-pass `Qwen3-ASR-0.6B` speech translation (`v014-0.6b-q14kd`: `35.93` dev `mean24`, `+1.0` to `+2.6` chrF over CE across all 4 frozen `test-full` pairs, `0/18` noise halluc, `100%` auto language-ID) and grafted Vision-CoT prototypes (`a-v8-17b-q14kd`: `42.3` real Desktop / `39.9` FLEURS; `a-v8-06b-q14kd`: `39.8` real Desktop). No new models are shipped to production yet.

## Active Tracks

### Single-Pass Speech Translation & Multimodal Grafting Research

- Goal: Measure whether a single tiny model can replace or augment Nemotron + Apple Translation for speech and screenshot translation.
- Status: `in progress`
- Current work: Completed `Qwen3-14B` privileged-text probability distillation on both `0.6B` audio (`v014-0.6b-q14kd`) and `0.6B`/`1.7B` grafted Vision-CoT (`a-v8-*`); experimental Swift single-pass app branch preserved on `pt/qwen-steer-only`.
- Related ids: `RSH-20261208-001`

## Recent Changes To Project Reality

- 2026-12-28:
  - Change: Built and deployed admin-only STT audition timeline at `parakeet-lab.lost.plus` (`lab/`, `ParakeetAudition`, `StdioEngine`, `scripts/audition/audition_worker.py`) with 1× real-time captures on `yeowoolmac` (M4 Pro 24GB) + Apple Translation (`en→ko`) across 9 models (Nemotron 3.5 prod, stock Qwen3-ASR 0.6B/1.7B, single-pass `v014-0.6b-q14kd` & `v014-1.7B`, Cohere Transcribe 2 Nano/2B, OpenRouter MAI-Transcribe 2/2.5).
  - Why it matters: Lets the operator directly audition streaming vs rolling word flicker, real-time latency, and single-pass vs Apple Translation Korean side by side before picking what ships next.
- 2026-12-11:
  - Change: Adopted `LPFchan/repo-template` (`v2.0.11`), seeded `RSH-20261208-001`, and pushed experimental Swift single-pass branch `pt/qwen-steer-only`.
  - Why it matters: Gives Parakeet a durable home for research findings, decisions, and commit provenance before starting the next thread.
  - Related ids: `RSH-20261208-001`
