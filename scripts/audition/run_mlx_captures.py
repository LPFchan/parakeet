#!/usr/bin/env python3
"""Replay the six MLX audition presets with local models and ParakeetAudition.

Run with the Python environment used by audition_worker.py. For example,

    python scripts/audition/run_mlx_captures.py --bin app/.build/release/ParakeetAudition \
        --wav speech.wav --models models --out traces --only qwen3-asr-0.6b-v014-q14kd

Omit --only for the full sweep. Stock models require a running local Apple
Translation bridge (POST transcript text to /translate, receive JSON with
a translated string). v014 runs EN and KO separately against the same clip.
"""

import argparse
import http.client
import json
import subprocess
import sys
import tempfile
from pathlib import Path

# Lab ID -> display name, local model directory, worker backend
PRESETS = {
    "qwen3-asr-0.6b-stock": ("Qwen3-ASR 0.6B (Stock)", "Qwen3-ASR-0.6B-8bit", "qwen"),
    "cohere-transcribe-2.0-nano": ("Cohere Transcribe 2 Nano", "cohere-transcribe-2.0-nano-8bit", "cohere"),
    "cohere-transcribe-2.0": ("Cohere Transcribe 2 (2B)", "cohere-transcribe-2.0-8bit", "cohere"),
    "qwen3-asr-1.7b-stock": ("Qwen3-ASR 1.7B (Stock)", "mlx-community_Qwen3-ASR-1.7B-8bit", "qwen"),
    "qwen3-asr-0.6b-v014-q14kd": (
        "Qwen3-ASR 0.6B v014-q14kd (Single-Pass)",
        "Qwen3-ASR-0.6B-v014-q14kd-8bit",
        "qwen",
    ),
    "qwen3-asr-1.7b-v014": (
        "Qwen3-ASR 1.7B v014 (Single-Pass)",
        "local_Qwen3-ASR-1.7B-translate-v014-8bit",
        "qwen",
    ),
}


def merge_tracks(en, ko):
    """Combine playback timelines while accounting for two sequential runs."""
    if any(en[k] != ko[k] for k in ("model_id", "duration_ms", "hardware")):
        raise ValueError("Incompatible English and Korean captures")
    runs = (en, ko)
    count = sum(r["pass_count"] for r in runs)
    wall = sum(r["wall_ms"] for r in runs)
    total = sum(r["avg_pass_ms"] * r["pass_count"] for r in runs if r["pass_count"])
    return {
        **en,
        "mode": "en+ko-single-pass",
        "events": sorted(en["events"] + ko["events"], key=lambda e: e["t_ms"]),
        "final_ko_transcript": ko["final_ko_transcript"],
        "pass_count": count,
        "avg_pass_ms": total / count if count else None,
        "en_avg_pass_ms": en.get("avg_pass_ms"),
        "ko_avg_pass_ms": ko.get("avg_pass_ms"),
        "max_pass_ms": max((r["max_pass_ms"] for r in runs if r["pass_count"]), default=None),
        "wall_ms": wall,
        "cpu_percent_core": sum(r["cpu_percent_core"] * r["wall_ms"] for r in runs) / wall if wall else 0,
    }


def capture(args, model_id, track, output):
    label, directory, backend = PRESETS[model_id]
    worker = [
        "-u",
        str(Path(__file__).with_name("audition_worker.py")),
        "--backend",
        backend,
        "--model",
        str(args.models / directory),
    ]
    cmd = [
        str(args.bin.absolute()),
        "--wav",
        str(args.wav),
        "--out",
        str(output),
        "--model-id",
        model_id,
        "--model-label",
        label,
        "--engine",
        "stdio",
        "--worker",
        sys.executable,
    ]
    if track:
        mode = "en-only" if track == "en" else "ko-single-pass"
        cmd += ["--category", "single-pass", "--mode", mode, "--track", track]
        if track == "ko":
            worker += ["--language", "Korean", "--single-pass-ko"]
    else:
        cmd += [
            "--category",
            "rolling-local",
            "--mode",
            "en+ko-apple",
            "--translate-url",
            f"http://127.0.0.1:{args.bridge_port}/translate",
        ]
    for arg in worker:
        cmd += ["--worker-arg", arg]
    subprocess.run(cmd, check=True)


def check_bridge(port):
    # The Swift bridge falls back to the source text on a failed translation.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        conn.request("POST", "/translate", body=b"Hello.")
        response = conn.getresponse()
        data = json.load(response) if response.status == 200 else None
        translated = data.get("translated") if isinstance(data, dict) else None
        if not isinstance(translated, str) or not translated.strip():
            raise ValueError("expected translated text")
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for option in ("bin", "wav", "models", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--bridge-port", type=int, default=18742)
    parser.add_argument("--only", choices=PRESETS, action="append", help="Repeat to select multiple models")
    args = parser.parse_args()
    selection = dict.fromkeys(args.only) if args.only else PRESETS
    if not 1 <= args.bridge_port <= 65535:
        parser.error("Bridge port must be between 1 and 65535")
    for path in (args.bin, args.wav):
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    for key in selection:
        model = args.models / PRESETS[key][1]
        if not model.is_dir():
            parser.error(f"Missing model: {model}")
    if any("v014" not in key for key in selection):
        try:
            check_bridge(args.bridge_port)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            parser.error(f"Translation bridge unavailable: {exc}")

    args.out.mkdir(parents=True, exist_ok=True)
    for key in selection:
        with tempfile.TemporaryDirectory(dir=args.out) as tmp:
            result = Path(tmp) / f"{key}.json"
            if "v014" in key:
                en, ko = (Path(tmp) / f"{key}-{lang}.json" for lang in ("en", "ko"))
                capture(args, key, "en", en)
                capture(args, key, "ko", ko)
                merged = merge_tracks(json.loads(en.read_text()), json.loads(ko.read_text()))
                result.write_text(json.dumps(merged, ensure_ascii=False, indent=2))
                for part in (en, ko):
                    part.replace(args.out / part.name)
            else:
                capture(args, key, None, result)
            result.replace(args.out / result.name)


if __name__ == "__main__":
    main()
