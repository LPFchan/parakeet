# Parakeet Plans

## Planning Rules

- Only accepted future direction belongs here.
- When a plan becomes current truth, reflect it into `records/SPEC.md` or `records/STATUS.md` and update this file.

## Approved Directions

### Next-Generation On-Device Speech & Screen Translation Evaluation

- Outcome: Decide whether to integrate single-pass `Qwen3-ASR` (`v014-0.6b-q14kd`) and/or grafted Vision-CoT into Parakeet, or keep Apple Translation as default for screenshots while upgrading audio.
- Why this is accepted: Research in `RSH-20261208-001` showed substantial quality gains at the same `836 MB` `0.6B` audio footprint (`+1.0` to `+2.6` chrF across all 4 core pairs on frozen `test-full`), while Apple Vision + Translation (`56.7`) still leads grafted vision (`42.3`) on general macOS UI screenshots.
- Preconditions: Operator decision on target architecture and packaging; no models shipped until explicitly approved.
- Related ids: `RSH-20261208-001`
