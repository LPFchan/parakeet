# Parakeet Spec

- Project: Parakeet
- Canonical repo: `LPFchan/parakeet`
- Project id: `parakeet`
- Operator: yeowool (`LPFchan`)
- Last updated: 2026-12-28

## Project Thesis

On-device live captions and screen translation for macOS (Apple silicon, macOS 15+). Captures all system audio via Core Audio process taps and transcribes/translates locally without sending audio or text off-device.

## Core Capabilities

- **Live system-audio captions (`⌘L`):** Floating, draggable overlay with streaming speech recognition (currently NVIDIA Nemotron 3.5 ASR 0.6B via FluidAudio Core ML) across ~30 languages with automatic language detection.
- **On-device caption translation:** Translates captions into ~20 target languages using Apple's Translation framework (hiding the box when audio matches the user's chosen language).
- **Screen translation (`⇧⌘1`):** Captures the current screen, detects paragraphs with Apple Vision, and overlays on-device translations in place with hover, drag-region, and zoom/pan support.
- **Menu bar + CLI + Sparkle updates:** Menu bar controls, terminal switch (`parakeet status|captions on|off`), and Sparkle appcast auto-updates (`docs/appcast.xml`).

## Invariants

- All audio, OCR, and translation stay strictly on-device.
- Low-overhead background operation: does not keep the Mac awake when idle, rebuilds audio taps cleanly across device changes.
- Keep UX self-explanatory with minimal chrome.

## Main Surfaces

- `app/` — macOS SwiftUI / AppKit application (`Parakeet`).
- `scripts/` — build/release helpers (`build-app.sh`) and repo-template contract scripts.
- `docs/` — GitHub Pages landing site (`parakeet.lost.plus`) and Sparkle `appcast.xml`.
- `lab/` — Admin-only real-time STT audition timeline Cloudflare Worker (`parakeet-lab.lost.plus`, behind Common Auth, media & traces in R2 `parakeet-lab-media`).
- `records/` — canonical project truth, research memos, and decisions.
