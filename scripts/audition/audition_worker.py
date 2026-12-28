#!/usr/bin/env python3
"""Faithful real-time rolling-buffer STT worker for ParakeetAudition.

Reads length-prefixed 16 kHz mono float32 PCM frames from stdin (0-length = EOF)
and emits NDJSON EngineEvents (`ready`, `partial`, `fragment`, `final`, `done`, `exited`)
to stdout. Replicates Parakeet's non-streaming rolling-window behavior (1s pass cadence,
catch-up batching when passes lag, sentence-end locking on stabilized prefix, 2-pass pause
finalization, and 30s max utterance cap) so mid-generation word flicker is faithfully recorded.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Optional

import numpy as np

SR = 16_000
CHUNK_SAMPLES = 16_000        # 1.0 s minimum new audio per pass
LONGEST_SAMPLES = 30 * 16_000 # 30 s max utterance cap
NEAR_LIMIT_SAMPLES = 25 * 16_000
FRESH_PASSES = 2              # passes before locking sentences in EN
SETTLE_SAMPLES = 3 * 16_000   # 3 s before locking anything in single-pass KO
ROLLBACK_WORDS = 3            # ~5 BPE tokens kept volatile at tail in EN
SENTENCE_END_RE = re.compile(r"[.?!。？！]")


def emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def log(msg: str) -> None:
    sys.stderr.write(f"[worker] {msg}\n")
    sys.stderr.flush()


def openrouter_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY")
    if k:
        return k.strip()
    p = Path.home() / ".config/providers/credentials.json"
    if p.exists():
        v = json.loads(p.read_text()).get("openrouter")
        if isinstance(v, str) and v.strip():
            return v.strip()
    raise RuntimeError("OpenRouter API key not found")


def last_sentence_end_idx(text: str) -> Optional[int]:
    """Return char index right after the last sentence-ending punctuation that ends a word."""
    for i in range(len(text) - 1, -1, -1):
        c = text[i]
        if c in ".?!。？！":
            after = i + 1
            nxt = text[after] if after < len(text) else None
            # Avoid splitting decimals like "3.5"
            if not c.isascii() or nxt == " " or (nxt is None and i > 0 and text[i - 1].isalpha()):
                return after
    return None


def locked_kind(text: str) -> str:
    return "final" if (text and text[-1] in ".?!。？！") else "fragment"


def common_word_prefix(a: list[str], b: list[str]) -> list[str]:
    n = 0
    limit = min(len(a), len(b))
    while n < limit and a[n] == b[n]:
        n += 1
    return a[:n]


def strip_qwen_prefix(text: str) -> str:
    if "<asr_text>" in text:
        text = text.split("<asr_text>", 1)[1]
    return re.sub(r"\s+", " ", text).strip()


class AudioBufferReader:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._total = 0
        self._eof = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        stdin = sys.stdin.buffer
        while True:
            hdr = stdin.read(4)
            if len(hdr) < 4:
                with self._lock:
                    self._eof = True
                return
            (nbytes,) = struct.unpack("<I", hdr)
            if nbytes == 0:
                with self._lock:
                    self._eof = True
                return
            buf = bytearray()
            while len(buf) < nbytes:
                part = stdin.read(nbytes - len(buf))
                if not part:
                    with self._lock:
                        self._eof = True
                    return
                buf.extend(part)
            arr = np.frombuffer(buf, dtype=np.float32).copy()
            arr = np.where(np.isfinite(arr), np.clip(arr, -1.0, 1.0), 0.0)
            with self._lock:
                self._chunks.append(arr)
                self._total += len(arr)

    def drain(self) -> tuple[np.ndarray, bool]:
        with self._lock:
            if self._chunks:
                out = np.concatenate(self._chunks) if len(self._chunks) > 1 else self._chunks[0]
                self._chunks.clear()
                self._total = 0
            else:
                out = np.empty(0, dtype=np.float32)
            return out, self._eof


class Backend:
    def load(self) -> None:
        raise NotImplementedError

    def transcribe(self, audio: np.ndarray, max_tokens: int) -> str:
        raise NotImplementedError


class QwenMLXBackend(Backend):
    def __init__(self, model_path: str, language: Optional[str], speculative: bool = False) -> None:
        self.model_path = model_path
        self.language = language
        self.speculative = speculative
        self.model = None
        self._eos_ids: set[int] = set()

    def load(self) -> None:
        import mlx.core as mx
        from mlx_audio.stt.utils import load_model

        log(f"loading Qwen MLX: {self.model_path} (language={self.language}, spec={self.speculative})")
        self.model = load_model(self.model_path)
        self._eos_ids = set(self.model._eos_token_ids())
        # Warmup pass so Metal shaders compile before real-time clock starts
        _ = self.transcribe_tokens(np.zeros(SR, dtype=np.float32), max_tokens=16)
        mx.clear_cache()

    def decode_tokens(self, tokens: list[int]) -> str:
        if not tokens:
            return ""
        return strip_qwen_prefix(self.model._tokenizer.decode(tokens, skip_special_tokens=True))

    def transcribe_tokens(
        self,
        audio: np.ndarray,
        max_tokens: int,
        forced_prefix: Optional[list[int]] = None,
        draft_tokens: Optional[list[int]] = None,
    ) -> tuple[str, list[int]]:
        """Greedy decode with optional forced prefix tokens and rolling speculative verification."""
        if not self.speculative and not forced_prefix:
            res = self.model.generate(
                audio,
                language=self.language,
                temperature=0.0,
                max_tokens=max_tokens,
                verbose=False,
            )
            txt = strip_qwen_prefix(getattr(res, "text", str(res)))
            return txt, []

        import mlx.core as mx

        forced = [t for t in (forced_prefix or []) if t not in self._eos_ids]
        budget = max(1, max_tokens)
        draft = []
        if self.speculative and draft_tokens:
            draft = [t for t in draft_tokens if t not in self._eos_ids][: max(0, budget - 1)]

        feats, fmask, n_aud = self.model._preprocess_audio(audio)
        input_ids = self.model._build_prompt(n_aud, self.language, None)
        aud_feat = self.model.get_audio_features(feats, fmask)
        prompt_embeds = self.model._build_inputs_embeds(input_ids, aud_feat)
        prompt_len = prompt_embeds.shape[1]

        cache = self.model.make_cache()
        prefix_all = forced + draft
        if prefix_all:
            pref_arr = mx.array([prefix_all], dtype=mx.int32)
            pref_embeds = self.model.model.embed_tokens(pref_arr)
            full_embeds = mx.concatenate([prompt_embeds, pref_embeds], axis=1)
            logits = self.model(None, input_embeddings=full_embeds, cache=cache)
            check_start = prompt_len + len(forced) - 1
            preds = mx.argmax(logits[0, check_start:, :], axis=-1).tolist()

            accepted: list[int] = []
            next_tok: Optional[int] = None
            for i, d_tok in enumerate(draft):
                p_tok = preds[i]
                if p_tok == d_tok:
                    accepted.append(p_tok)
                    if p_tok in self._eos_ids:
                        next_tok = None
                        break
                else:
                    next_tok = p_tok
                    break
            else:
                next_tok = preds[len(draft)]

            trim_n = len(draft) - len(accepted)
            if trim_n > 0:
                for c in cache:
                    c.trim(trim_n)
            tail = accepted
        else:
            logits = self.model(None, input_embeddings=prompt_embeds, cache=cache)
            next_tok = int(mx.argmax(logits[0, -1, :]).item())
            tail = []

        if next_tok is not None and next_tok not in self._eos_ids:
            tail.append(next_tok)
            cur = next_tok
            while len(tail) < budget:
                logits = self.model(mx.array([[cur]], dtype=mx.int32), cache=cache)
                cur = int(mx.argmax(logits[0, -1, :]).item())
                if cur in self._eos_ids:
                    break
                tail.append(cur)

        mx.clear_cache()
        return self.decode_tokens(tail), tail

    def transcribe(self, audio: np.ndarray, max_tokens: int) -> str:
        txt, _ = self.transcribe_tokens(audio, max_tokens=max_tokens)
        return txt


class CohereMLXBackend(Backend):
    def __init__(self, model_path: str, language: str = "en") -> None:
        self.model_path = model_path
        self.language = language
        self.model = None

    def load(self) -> None:
        import mlx.core as mx
        from mlx_audio.stt.utils import load_model

        log(f"loading Cohere MLX: {self.model_path}")
        self.model = load_model(self.model_path)
        _ = self.transcribe(np.zeros(SR, dtype=np.float32), max_tokens=16)
        mx.clear_cache()

    def transcribe(self, audio: np.ndarray, max_tokens: int) -> str:
        res = self.model.generate(
            audio,
            sample_rate=SR,
            language=self.language,
            punctuation=True,
            max_tokens=max_tokens,
            verbose=False,
            vad=False,
        )
        return re.sub(r"\s+", " ", getattr(res, "text", str(res))).strip()


class OpenRouterMAIBackend(Backend):
    def __init__(self, model_id: str, language: str = "en") -> None:
        self.model_id = model_id
        self.language = language
        self.api_key = ""

    def load(self) -> None:
        self.api_key = openrouter_key()
        log(f"OpenRouter MAI backend ready: {self.model_id}")

    def transcribe(self, audio: np.ndarray, max_tokens: int) -> str:
        pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
        wav_io = io.BytesIO()
        with wave.open(wav_io, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SR)
            wf.writeframes(pcm16.tobytes())
        wav_bytes = wav_io.getvalue()

        boundary = "----ParakeetAuditionBoundary7e3f"
        parts = [
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{self.model_id}\r\n".encode(),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n{self.language}\r\n".encode(),
            (
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n"
                f"Content-Type: audio/wav\r\n\r\n"
            ).encode()
            + wav_bytes
            + b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
        body = b"".join(parts)
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/audio/transcriptions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "User-Agent": "ParakeetAudition/1.0",
            },
            method="POST",
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return re.sub(r"\s+", " ", data.get("text", "")).strip()
            except Exception as exc:
                log(f"OpenRouter attempt {attempt + 1} error: {exc}")
                if attempt == 2:
                    return ""
                time.sleep(0.4)
        return ""


def strip_committed_prefix(full_text: str, committed_words: list[str]) -> str:
    """Drop the already-committed word prefix from `full_text` tolerating minor punctuation/case drift."""
    if not committed_words:
        return full_text.strip()
    words = full_text.split()
    if len(words) <= len(committed_words):
        return ""

    def norm(w: str) -> str:
        return re.sub(r"[^\w가-힣]", "", w.lower())

    # Exact or near-aligned word count consumption (never re-emit committed words)
    n_c = len(committed_words)
    # Check if words around n_c match the tail of committed_words (handles +-2 word insertion/deletion)
    tail_ref = [norm(w) for w in committed_words[-3:]]
    best_pos = n_c
    best_score = -1
    for pos in range(max(0, n_c - 3), min(len(words), n_c + 4)):
        cand = [norm(w) for w in words[max(0, pos - len(tail_ref)):pos]]
        score = sum(1 for x, y in zip(cand, tail_ref[-len(cand):]) if x == y and x)
        if score > best_score or (score == best_score and abs(pos - n_c) < abs(best_pos - n_c)):
            best_score = score
            best_pos = pos
    return " ".join(words[best_pos:]).strip()


def split_sentences(text: str) -> list[str]:
    """Split text into sentences at .?!。？！ (preserving trailing unfinished clause, ignoring decimals)."""
    out: list[str] = []
    start = 0
    n = len(text)
    for i, c in enumerate(text):
        if c in ".?!。？！":
            nxt = text[i + 1] if i + 1 < n else None
            if not c.isascii() or nxt == " " or (nxt is None and i > 0 and text[i - 1].isalpha()):
                seg = text[start : i + 1].strip()
                if seg:
                    out.append(seg)
                start = i + 1
    rem = text[start:].strip()
    if rem:
        out.append(rem)
    return out


def token_prefix_for_text(backend: QwenMLXBackend, tokens: list[int], target_prefix: str) -> int:
    """Return number of leading tokens whose decoded text covers target_prefix."""
    want = re.sub(r"\s+", " ", target_prefix).strip()
    if not want:
        return 0
    for k in range(1, len(tokens) + 1):
        dec = backend.decode_tokens(tokens[:k])
        if dec == want or (len(dec) >= len(want) and dec.startswith(want)):
            return k
    return len(tokens)


def run_rolling(
    backend: Backend,
    is_single_pass_ko: bool,
    pass_interval_s: float,
    sentence_gate: bool = False,
) -> None:
    reader = AudioBufferReader()
    backend.load()
    emit({"type": "ready"})

    chunk_samples = max(SR // 2, int(round(pass_interval_s * SR)))
    pending = np.empty(0, dtype=np.float32)
    audio = np.empty(0, dtype=np.float32)

    prev_text = ""
    prev_words: list[str] = []
    agreed_words: list[str] = []
    committed_words: list[str] = []
    committed_tokens: list[int] = []
    prev_tail_tokens: list[int] = []
    prev_sents: list[str] = []
    shown = ""
    passes = 0
    stale_passes = 0
    total_audio_ms = 0

    def reset_utterance() -> None:
        nonlocal audio, prev_text, prev_words, agreed_words, committed_words
        nonlocal committed_tokens, prev_tail_tokens, prev_sents, shown, passes, stale_passes
        audio = np.empty(0, dtype=np.float32)
        prev_text = ""
        prev_words = []
        agreed_words = []
        committed_words = []
        committed_tokens = []
        prev_tail_tokens = []
        prev_sents = []
        shown = ""
        passes = 0
        stale_passes = 0

    def run_pass(buf: np.ndarray, limit: int) -> tuple[str, list[int]]:
        if isinstance(backend, QwenMLXBackend) and (backend.speculative or sentence_gate):
            return backend.transcribe_tokens(
                buf,
                max_tokens=limit,
                forced_prefix=committed_tokens if sentence_gate else None,
                draft_tokens=prev_tail_tokens if backend.speculative else None,
            )
        return backend.transcribe(buf, max_tokens=limit), []

    while True:
        incoming, eof = reader.drain()
        if len(incoming) > 0:
            pending = np.concatenate([pending, incoming]) if len(pending) > 0 else incoming
            total_audio_ms += int(round(len(incoming) / 16.0))

        if len(pending) < chunk_samples:
            if eof:
                if len(pending) > 0:
                    audio = np.concatenate([audio, pending]) if len(audio) > 0 else pending
                    pending = np.empty(0, dtype=np.float32)
                if len(audio) >= SR // 4:
                    t0 = time.perf_counter()
                    sec = len(audio) / SR
                    limit = min(192, max(32, int(sec * 7) + 24))
                    full, _ = run_pass(audio, limit)
                    pass_ms = int(round((time.perf_counter() - t0) * 1000))
                    rest = full.strip() if sentence_gate else strip_committed_prefix(full, committed_words)
                    if rest:
                        emit({
                            "type": locked_kind(rest),
                            "text": rest,
                            "pass_ms": pass_ms,
                            "audio_ms": int(round(len(audio) / 16.0)),
                        })
                        time.sleep(0.05)
                elif shown:
                    emit({
                        "type": locked_kind(shown),
                        "text": shown,
                        "pass_ms": 0,
                        "audio_ms": int(round(len(audio) / 16.0)),
                    })
                    time.sleep(0.05)
                emit({"type": "done"})
                return
            time.sleep(0.02)
            continue

        # Faithful catch-up: take every whole chunk waiting
        taken = (len(pending) // chunk_samples) * chunk_samples
        chunk = pending[:taken]
        pending = pending[taken:]

        if len(audio) == 0 and float(np.max(np.abs(chunk))) <= 1e-4:
            continue

        audio = np.concatenate([audio, chunk]) if len(audio) > 0 else chunk
        sec = len(audio) / SR
        limit = min(192, max(32, int(sec * 7) + 24))

        t0 = time.perf_counter()
        full, tail_tokens = run_pass(audio, limit)
        pass_ms = int(round((time.perf_counter() - t0) * 1000))
        audio_ms = int(round(len(audio) / 16.0))

        # Sentence-end gated mode (for single-pass KO): lock completed `.?!` sentences
        # with forced-prefix decoding and never display volatile half-finished partials.
        if sentence_gate and isinstance(backend, QwenMLXBackend):
            passes += 1
            if passes > 1 and full == prev_text:
                stale_passes += 1
            else:
                stale_passes = 0

            sents = split_sentences(full)
            commit_n = 0
            # Commit every leading complete sentence that stayed stable across 2 consecutive passes,
            # or that has >= 2 complete sentences behind it.
            for idx, s in enumerate(sents):
                if not s or s[-1] not in ".?!。？！":
                    break
                stable = idx < len(prev_sents) and prev_sents[idx] == s
                buried = len(sents) - idx >= 3
                if stable or buried:
                    commit_n = idx + 1
                else:
                    break

            if commit_n > 0:
                committed_str = " ".join(sents[:commit_n])
                emit({
                    "type": locked_kind(committed_str),
                    "text": committed_str,
                    "pass_ms": pass_ms,
                    "audio_ms": audio_ms,
                })
                k_tok = token_prefix_for_text(backend, tail_tokens, committed_str)
                committed_tokens.extend(tail_tokens[:k_tok])
                prev_tail_tokens = tail_tokens[k_tok:]
                rem_sents = sents[commit_n:]
                prev_sents = rem_sents
                prev_text = " ".join(rem_sents)
                stale_passes = 0
                if not rem_sents and len(audio) >= NEAR_LIMIT_SAMPLES:
                    reset_utterance()
                continue

            if passes > 1 and (stale_passes >= 2 or len(audio) >= LONGEST_SAMPLES):
                if full.strip():
                    emit({
                        "type": locked_kind(full.strip()),
                        "text": full.strip(),
                        "pass_ms": pass_ms,
                        "audio_ms": audio_ms,
                    })
                reset_utterance()
                continue

            if not full and not committed_tokens and len(audio) >= 5 * SR:
                reset_utterance()
                continue

            prev_text = full
            prev_sents = sents
            prev_tail_tokens = tail_tokens
            continue

        prev_tail_tokens = tail_tokens
        cur_words = full.split()

        # Determine stable prefix
        if is_single_pass_ko:
            # Word order shifts in Korean translation: only lock words agreed across 2 consecutive passes after settle (3s)
            if len(audio) >= SETTLE_SAMPLES and prev_words:
                lcp = common_word_prefix(cur_words, prev_words)
                if len(lcp) > len(agreed_words):
                    agreed_words = lcp
            stable_words = agreed_words
        else:
            # EN transcription: after fresh_passes, keep last ROLLBACK_WORDS volatile, require agreement for stability
            if passes >= FRESH_PASSES and prev_words:
                lcp = common_word_prefix(cur_words, prev_words)
                safe_len = max(0, min(len(lcp), len(cur_words) - ROLLBACK_WORDS))
                if safe_len > len(agreed_words):
                    agreed_words = cur_words[:safe_len]
            stable_words = agreed_words

        passes += 1

        # Lock finished sentences inside the stable prefix
        if len(stable_words) > len(committed_words):
            uncommitted_stable = " ".join(stable_words[len(committed_words):])
            end_idx = last_sentence_end_idx(uncommitted_stable)
            if end_idx is not None:
                sentence = uncommitted_stable[:end_idx].strip()
                if sentence:
                    emit({
                        "type": locked_kind(sentence),
                        "text": sentence,
                        "pass_ms": pass_ms,
                        "audio_ms": audio_ms,
                    })
                    committed_words = committed_words + sentence.split()

        if passes > 1 and full and full == prev_text:
            stale_passes += 1
        else:
            stale_passes = 0

        near_limit_end = (
            len(audio) >= NEAR_LIMIT_SAMPLES
            and stale_passes >= 1
            and bool(full)
            and full[-1] in ".?!。？！"
        )
        if passes > 1 and (stale_passes >= 2 or near_limit_end or len(audio) >= LONGEST_SAMPLES):
            rest = strip_committed_prefix(full, committed_words)
            if rest:
                emit({
                    "type": locked_kind(rest),
                    "text": rest,
                    "pass_ms": pass_ms,
                    "audio_ms": audio_ms,
                })
            reset_utterance()
            continue

        if not full and len(audio) >= 5 * SR:
            reset_utterance()
            continue

        now = strip_committed_prefix(full, committed_words)
        if now != shown:
            shown = now
            emit({
                "type": "partial",
                "text": now,
                "pass_ms": pass_ms,
                "audio_ms": audio_ms,
            })

        prev_text = full
        prev_words = cur_words


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=["qwen", "cohere", "mai"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--language", default=None)
    ap.add_argument("--single-pass-ko", action="store_true")
    ap.add_argument("--sentence-gate", action="store_true")
    ap.add_argument("--speculative", action="store_true")
    ap.add_argument("--pass-interval", type=float, default=1.0)
    args = ap.parse_args()

    try:
        if args.backend == "qwen":
            backend: Backend = QwenMLXBackend(args.model, args.language, speculative=args.speculative)
        elif args.backend == "cohere":
            backend = CohereMLXBackend(args.model, args.language or "en")
        else:
            backend = OpenRouterMAIBackend(args.model, args.language or "en")
        run_rolling(
            backend,
            is_single_pass_ko=args.single_pass_ko,
            pass_interval_s=args.pass_interval,
            sentence_gate=args.sentence_gate,
        )
    except Exception as exc:
        emit({"type": "exited", "reason": str(exc)})
        sys.exit(1)


if __name__ == "__main__":
    main()
