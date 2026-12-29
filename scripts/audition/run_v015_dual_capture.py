#!/usr/bin/env python3
"""Genuine 1x real-time single-pass dual (EN + KO) audition capture for Parakeet v015-0.6B on MLX.

Supports:
  - --prefix-lock (Qwen3-ASR official rollback): hard-locks `en_tokens[:-unfixed_tokens]` on word
    boundaries after `unfixed_chunks` warm-up chunks -> 0 EN flickers AND 0 KO flickers.
  - --flush-comma: flushes Korean translation on clause-ending commas (with >= min_comma_words words)
    in addition to sentence-end `.?!`, reusing already-computed audio embeddings and cleanly encoding
    `committed_en + "\n" + committed_ko` so long run-on speech gets responsive Korean without waiting
    10+ seconds for a period.
"""
import argparse, json, re, time
from pathlib import Path
import mlx.core as mx
import numpy as np
import soundfile as sf
from mlx_audio.stt.utils import load_model

SR = 16_000
CHUNK_S = 1.0
LONGEST_S = 28.0
SLIDE_SENT_S = 18.0
SLIDE_COMMA_S = 23.0


def find_quiet_cut(audio: np.ndarray, est_sample: int, half_win_s: float = 0.45, frame_ms: int = 40) -> int:
    """Snap a boundary cut to the quietest 40ms frame near est_sample."""
    n = len(audio)
    frame = max(1, int(SR * frame_ms / 1000))
    hop = max(1, frame // 2)
    if n <= frame:
        return max(0, min(n, est_sample))
    half_win = int(SR * half_win_s)
    lo = max(0, est_sample - half_win)
    hi = min(n - frame, est_sample + half_win)
    if hi <= lo:
        return max(0, min(n, est_sample))
    best_pos, best_rms = est_sample, float("inf")
    for pos in range(lo, hi + 1, hop):
        seg = audio[pos : pos + frame]
        rms = float(np.mean(seg * seg))
        if rms < best_rms:
            best_rms = rms
            best_pos = pos + frame
    return max(0, min(n, best_pos))


def split_clauses(text: str, flush_comma: bool = False, min_comma_words: int = 5) -> list[str]:
    out, start, n = [], 0, len(text)
    for i, c in enumerate(text):
        nxt = text[i + 1] if i + 1 < n else None
        is_sent = c in ".?!。？！" and (
            not c.isascii() or nxt == " " or (nxt is None and i > 0 and text[i - 1].isalpha())
        )
        is_comma = flush_comma and c in ",;:" and (nxt == " " or nxt is None)
        if is_sent:
            seg = text[start : i + 1].strip()
            if seg:
                out.append(seg)
            start = i + 1
        elif is_comma:
            seg = text[start : i + 1].strip()
            if len(seg.split()) >= min_comma_words:
                out.append(seg)
                start = i + 1
    rem = text[start:].strip()
    if rem:
        out.append(rem)
    return out


def is_clause_end(seg: str, flush_comma: bool = False) -> bool:
    if not seg:
        return False
    if seg[-1] in ".?!。？！":
        return True
    return flush_comma and seg[-1] in ",;:"


def locked_kind(text: str) -> str:
    return "final" if (text and text[-1] in ".?!。？！,") else "fragment"


def trim_repeat_loop(toks: list[int], min_base: int = 0) -> tuple[list[int], bool]:
    n = len(toks)
    for p in range(4, min(37, n // 2 + 1)):
        if n - p >= min_base and toks[n - p :] == toks[n - 2 * p : n - p]:
            return toks[: n - p], True
    win = 8
    if n >= max(min_base + win, win * 2):
        tail = toks[n - win :]
        for i in range(0, n - win * 2 + 1):
            if toks[i : i + win] == tail:
                return toks[: max(min_base, n - win)], True
    return toks, False


class CaptionsState:
    def __init__(self):
        self.locked = ""
        self.partial = ""

    def set_partial(self, text: str):
        self.partial = text.strip()

    def lock(self, text: str):
        t = text.strip()
        if not t:
            return
        self.locked = f"{self.locked} {t}".strip() if self.locked else t
        self.partial = ""


class DualV015Engine:
    def __init__(self, model_path: str, target_lang: str = "Korean"):
        self.model = load_model(model_path)
        self.tok = self.model._tokenizer
        self.eos_ids = set(self.model._eos_token_ids())
        self.nl_id = self.tok.encode("\n", add_special_tokens=False)[0]
        self.nl_tok_ids = {i for i in range(self.tok.vocab_size) if "\n" in self.tok.decode([i])}
        self.prompt_suffix = mx.array(
            [self.tok.encode(f"language Auto->{target_lang}<asr_text>", add_special_tokens=False)],
            dtype=mx.int32,
        )
        _ = self.encode_and_decode_en(np.zeros(SR, dtype=np.float32), [])
        mx.clear_cache()

    def decode_tokens(self, toks: list[int]) -> str:
        return re.sub(r"\s+", " ", self.tok.decode(toks, skip_special_tokens=True)).strip()

    def strip_nl_from_en_tokens(self, en_toks: list[int]) -> list[int]:
        out = []
        for t in en_toks:
            if t in self.eos_ids:
                break
            if t in self.nl_tok_ids:
                before = self.tok.decode([t], skip_special_tokens=True).split("\n", 1)[0]
                if before:
                    out.extend(self.tok.encode(before, add_special_tokens=False))
                break
            out.append(t)
        return out

    def word_boundary_cut(self, body_toks: list[int], min_len: int, max_cut: int) -> int:
        if max_cut <= min_len:
            return min_len
        cut = max_cut
        while cut > min_len and cut < len(body_toks):
            nxt_piece = self.tok.decode([body_toks[cut]], skip_special_tokens=True)
            if nxt_piece.startswith((" ", "\t")):
                break
            cut -= 1
        return max(min_len, cut)

    def token_prefix_for_text(self, tokens: list[int], target_prefix: str) -> int:
        want = re.sub(r"\s+", " ", target_prefix).strip()
        if not want:
            return 0
        for k in range(1, len(tokens) + 1):
            dec = self.decode_tokens(tokens[:k])
            if dec == want or (len(dec) >= len(want) and dec.startswith(want)):
                return k
        return len(tokens)

    def encode_audio_prompt(self, audio: np.ndarray) -> mx.array:
        feats, fmask, n_aud = self.model._preprocess_audio(audio)
        base_ids = self.model._build_prompt(n_aud, None, None)
        input_ids = mx.concatenate([base_ids, self.prompt_suffix], axis=1)
        aud_feat = self.model.get_audio_features(feats, fmask)
        return self.model._build_inputs_embeds(input_ids, aud_feat)

    def encode_and_decode_en(
        self,
        audio: np.ndarray,
        draft_en_tokens: list[int],
        forced_en_prefix: list[int] | None = None,
        max_en_tokens: int = 160,
    ):
        """Encode audio once and decode EN up to newline; returns prompt_embeds so KO reuses it when no tail audio exists."""
        t0 = time.perf_counter()
        prompt_embeds = self.encode_audio_prompt(audio)
        prompt_len = prompt_embeds.shape[1]

        cache = self.model.make_cache()
        forced = [t for t in (forced_en_prefix or []) if t not in self.eos_ids and t not in self.nl_tok_ids][: max_en_tokens - 1]
        clean_draft = [t for t in draft_en_tokens if t not in self.eos_ids and t not in self.nl_tok_ids][: max_en_tokens - 1]
        if forced and clean_draft[: len(forced)] == forced:
            tail_draft = clean_draft[len(forced) :]
        elif forced:
            tail_draft = []
        else:
            tail_draft = clean_draft

        prefill_toks = forced + tail_draft
        if prefill_toks:
            pref_arr = mx.array([prefill_toks], dtype=mx.int32)
            pref_embeds = self.model.model.embed_tokens(pref_arr)
            full_embeds = mx.concatenate([prompt_embeds, pref_embeds], axis=1)
            logits = self.model(None, input_embeddings=full_embeds, cache=cache)

            n_f = len(forced)
            if tail_draft:
                preds = mx.argmax(logits[0, prompt_len + n_f - 1 :, :], axis=-1).tolist()
                accepted_tail = []
                next_tok = None
                for i, d_tok in enumerate(tail_draft):
                    p_tok = preds[i]
                    if p_tok == d_tok:
                        accepted_tail.append(p_tok)
                    else:
                        next_tok = p_tok
                        break
                else:
                    next_tok = preds[len(tail_draft)]
                trim_n = len(tail_draft) - len(accepted_tail)
                if trim_n > 0:
                    for c in cache:
                        c.trim(trim_n)
                en_toks = forced + accepted_tail
            else:
                next_tok = int(mx.argmax(logits[0, -1, :]).item())
                en_toks = list(forced)
        else:
            logits = self.model(None, input_embeddings=prompt_embeds, cache=cache)
            next_tok = int(mx.argmax(logits[0, -1, :]).item())
            en_toks = []

        dur_cap = min(max_en_tokens, max(24, int(len(audio) / SR * 6.5) + 18))
        cur = next_tok
        while cur is not None and len(en_toks) < dur_cap:
            if cur in self.eos_ids:
                break
            if cur in self.nl_tok_ids:
                en_toks.append(cur)
                break
            en_toks.append(cur)
            trimmed, looped = trim_repeat_loop(en_toks, min_base=len(forced))
            if looped:
                en_toks = trimmed
                break
            logits = self.model(mx.array([[cur]], dtype=mx.int32), cache=cache)
            cur = int(mx.argmax(logits[0, -1, :]).item())

        en_ms = int(round((time.perf_counter() - t0) * 1000))
        en_raw = self.tok.decode(en_toks, skip_special_tokens=True)
        en_text = re.sub(r"\s+", " ", en_raw.split("\n", 1)[0]).strip()
        return en_text, en_toks, prompt_embeds, en_ms, t0

    def decode_ko_for_prefix(
        self,
        prompt_embeds: mx.array,
        en_prefix_str: str,
        forced_ko_tokens: list[int] | None = None,
        t0: float | None = None,
        max_ko_new_tokens: int = 100,
    ):
        """Translate exact committed EN prefix (reusing prompt_embeds, BPE-clean `en_prefix + \\n + committed_ko`)."""
        if t0 is None:
            t0 = time.perf_counter()
        en_nl_toks = self.tok.encode(en_prefix_str.strip() + "\n", add_special_tokens=False)
        pref_toks = en_nl_toks + [t for t in (forced_ko_tokens or []) if t not in self.eos_ids]
        pref_embeds = self.model.model.embed_tokens(mx.array([pref_toks], dtype=mx.int32))
        cache = self.model.make_cache()
        logits = self.model(None, input_embeddings=mx.concatenate([prompt_embeds, pref_embeds], axis=1), cache=cache)
        cur = int(mx.argmax(logits[0, -1, :]).item())
        ko_new_toks = []
        while cur not in self.eos_ids and len(ko_new_toks) < max_ko_new_tokens:
            ko_new_toks.append(cur)
            trimmed_ko, looped_ko = trim_repeat_loop(ko_new_toks, min_base=0)
            if looped_ko:
                ko_new_toks = trimmed_ko
                break
            logits = self.model(mx.array([[cur]], dtype=mx.int32), cache=cache)
            cur = int(mx.argmax(logits[0, -1, :]).item())
        ko_new_text = self.decode_tokens(ko_new_toks)
        total_ms = int(round((time.perf_counter() - t0) * 1000))
        return ko_new_text, ko_new_toks, total_ms


def clean_mid_clause_ko(ko_text: str, is_comma_clause: bool) -> str:
    """When flushing mid-sentence at a comma, trim any dangling `이건...` fragment after the clause comma."""
    t = ko_text.strip()
    if not is_comma_clause or not t:
        return t
    if t.endswith(("...", "…")) and "," in t:
        return t[: t.rfind(",") + 1].strip()
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-id", default="qwen3-asr-0.6b-v015a-dual-locked")
    ap.add_argument("--model-label", default="Qwen3-ASR 0.6B v015a (Dual+PrefixLock)")
    ap.add_argument("--chunk-s", type=float, default=CHUNK_S, help="Audio cadence in seconds (e.g. 0.5 or 1.0)")
    ap.add_argument("--prefix-lock", action="store_true")
    ap.add_argument("--unfixed-chunks", type=int, default=2)
    ap.add_argument("--unfixed-tokens", type=int, default=5)
    ap.add_argument("--display-unfixed-tokens", type=int, default=None, help="If set, display live partial up to en_body[:-N] while keeping model prefix-lock at --unfixed-tokens")
    ap.add_argument("--strip-partial-period", action="store_true", help="Strip unconfirmed trailing periods from partials and avoid locking trailing periods near the tail")
    ap.add_argument("--flush-comma", action="store_true", help="Flush KO on locked comma clauses (>= min-comma-words)")
    ap.add_argument("--min-comma-words", type=int, default=5)
    args = ap.parse_args()

    wav, sr = sf.read(args.wav, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    assert sr == SR
    dur_ms = int(round(len(wav) / SR * 1000))

    eng = DualV015Engine(args.model)
    mode_tag = "en+ko-dual-prefix-lock-comma" if (args.prefix_lock and args.flush_comma) else (
        "en+ko-single-pass-dual-prefix-lock" if args.prefix_lock else "en+ko-single-pass-dual-spec"
    )
    print(f"[{args.model_id}] ready ({mode_tag}) -> starting 1x real-time playback ({dur_ms/1000:.1f}s)", flush=True)

    en_cap, ko_cap = CaptionsState(), CaptionsState()
    events = []
    pass_ms_list = []

    t_wall0 = time.perf_counter()
    now_ms = lambda: max(0, int(round((time.perf_counter() - t_wall0) * 1000)))

    def record(track: str, kind: str, text: str, pass_ms: int, audio_ms: int):
        cap = en_cap if track == "en" else ko_cap
        if kind == "partial":
            cap.set_partial(text)
        else:
            cap.lock(text)
        events.append({
            "t_ms": now_ms(),
            "track": track,
            "kind": kind,
            "text": text,
            "locked": cap.locked,
            "partial": cap.partial,
            "pass_ms": pass_ms,
            "audio_ms": audio_ms,
        })
        if pass_ms is not None:
            pass_ms_list.append(pass_ms)

    audio = np.empty(0, dtype=np.float32)
    prev_en_toks: list[int] = []
    locked_en_toks: list[int] = []
    prev_en_clauses: list[str] = []
    committed_en_clauses: list[str] = []
    committed_ko_toks: list[int] = []
    last_ko_emitted = ""
    shown_en = ""
    stale = 0
    passes = 0
    last_commit_audio_samples = 0

    def reset_utt(keep_audio: np.ndarray | None = None):
        nonlocal audio, prev_en_toks, locked_en_toks, prev_en_clauses, committed_en_clauses, committed_ko_toks, last_ko_emitted, shown_en, stale, passes, last_commit_audio_samples
        audio = keep_audio if (keep_audio is not None and len(keep_audio) > 0) else np.empty(0, dtype=np.float32)
        prev_en_toks = []
        locked_en_toks = []
        prev_en_clauses = []
        committed_en_clauses = []
        committed_ko_toks = []
        last_ko_emitted = ""
        shown_en = ""
        stale = 0
        passes = 0
        last_commit_audio_samples = 0

    def emit_ko_dedup(text: str, ko_toks: list[int], pass_ms: int, audio_ms: int, is_comma: bool):
        nonlocal last_ko_emitted
        t = clean_mid_clause_ko(text, is_comma)
        if not t:
            return
        if last_ko_emitted and t.startswith(last_ko_emitted):
            t = t[len(last_ko_emitted) :].strip()
        if not t:
            return
        record("ko", locked_kind(t), t, pass_ms, audio_ms)
        last_ko_emitted = t
        k_tok = eng.token_prefix_for_text(ko_toks, t)
        committed_ko_toks.extend(ko_toks[:k_tok])

    cursor = 0
    chunk_n = int(SR * args.chunk_s)
    stale_limit = max(2, int(round(2.0 / args.chunk_s)))

    while cursor < len(wav):
        next_cursor = min(len(wav), cursor + chunk_n)
        target_t = next_cursor / SR
        sleep_s = target_t - (time.perf_counter() - t_wall0)
        if sleep_s > 0:
            time.sleep(sleep_s)
        elapsed_samples = min(len(wav), int((time.perf_counter() - t_wall0) * SR))
        take_end = max(next_cursor, cursor + ((elapsed_samples - cursor) // chunk_n) * chunk_n)
        chunk = wav[cursor:take_end]
        cursor = take_end

        if len(audio) == 0 and float(np.max(np.abs(chunk))) <= 1e-4:
            continue

        audio = np.concatenate([audio, chunk]) if len(audio) > 0 else chunk
        audio_ms = int(round(len(audio) / SR * 1000))

        en_text, en_toks, prompt_embeds, en_ms, t0 = eng.encode_and_decode_en(
            audio,
            prev_en_toks,
            forced_en_prefix=locked_en_toks if args.prefix_lock else None,
        )
        passes += 1
        en_clauses = split_clauses(en_text, flush_comma=args.flush_comma, min_comma_words=args.min_comma_words)

        # Silence-echo guard: during a pause after a committed sentence, a forced prefix ending in `.?!`
        # can echo the last committed clause verbatim or as a prefix; suppress the echo so stale_limit resets cleanly.
        if committed_en_clauses and len(en_clauses) > len(committed_en_clauses):
            norm_cl = lambda c: re.sub(r"[^a-z0-9가-힣\s]", "", c.lower()).strip()
            last_c = norm_cl(committed_en_clauses[-1])
            nxt_c = norm_cl(en_clauses[len(committed_en_clauses)])
            if last_c and nxt_c and (nxt_c == last_c or (len(nxt_c.split()) >= 2 and last_c.startswith(nxt_c))):
                en_clauses = list(committed_en_clauses)
                en_text = " ".join(en_clauses).strip()
                en_toks = list(locked_en_toks)

        if args.prefix_lock:
            en_body = eng.strip_nl_from_en_tokens(en_toks)
            if passes >= args.unfixed_chunks and len(en_body) > len(locked_en_toks) + args.unfixed_tokens:
                raw_cut = min(len(en_body) - args.unfixed_tokens, len(locked_en_toks) + 14)
                clean_cut = eng.word_boundary_cut(en_body, len(locked_en_toks), raw_cut)
                if args.strip_partial_period:
                    while clean_cut > len(locked_en_toks) and eng.tok.decode([en_body[clean_cut - 1]], skip_special_tokens=True).strip().endswith((".", "…", "。")):
                        clean_cut -= 1
                if clean_cut > len(locked_en_toks):
                    locked_en_toks = en_body[:clean_cut]

        # Check how many new EN clauses (sentence-end `.?!` or comma `,;:`) are ready to commit + translate
        locked_text_now = eng.decode_tokens(locked_en_toks) if args.prefix_lock else ""
        new_commit = 0
        start_i = len(committed_en_clauses)
        for idx in range(start_i, len(en_clauses)):
            s = en_clauses[idx]
            if not is_clause_end(s, flush_comma=args.flush_comma):
                break
            prefix_up_to = " ".join(en_clauses[: idx + 1]).strip()
            in_locked = args.prefix_lock and locked_text_now.startswith(prefix_up_to)
            stable = idx < len(prev_en_clauses) and prev_en_clauses[idx] == s
            buried = len(en_clauses) - idx >= 2
            if in_locked or stable or buried:
                new_commit = idx - start_i + 1
            else:
                break

        if new_commit > 0:
            commit_en = " ".join(en_clauses[start_i : start_i + new_commit])
            record("en", locked_kind(commit_en), commit_en, en_ms, audio_ms)
            committed_en_clauses.extend(en_clauses[start_i : start_i + new_commit])
            if args.prefix_lock:
                en_body = eng.strip_nl_from_en_tokens(en_toks)
                k_en = eng.token_prefix_for_text(en_body, " ".join(committed_en_clauses))
                if k_en > len(locked_en_toks):
                    locked_en_toks = en_body[:k_en]
            shown_en = ""

            # Compute uncommitted-tail boundary BEFORE KO decode so KO cannot peek ahead into
            # uncommitted speech still sitting at the tail of the audio buffer (e.g. "and I can start it").
            rem_clauses = en_clauses[len(committed_en_clauses) :]
            rem_words = len(" ".join(rem_clauses).split())
            commit_words = max(1, len(commit_en.split()))
            span = max(1, len(audio) - last_commit_audio_samples)
            cut = len(audio)
            if rem_words > 0:
                prop_tail = span * (rem_words / (commit_words + rem_words))
                rate_tail = (rem_words / 3.0 + 0.15) * SR
                est_tail = int(np.clip(min(prop_tail, rate_tail), 0.30 * SR, min(4.5 * SR, span * 0.85)))
                cut = find_quiet_cut(audio, len(audio) - est_tail)

            en_prefix_str = " ".join(committed_en_clauses).strip()
            is_comma = commit_en[-1] in ",;:"
            ko_embeds = eng.encode_audio_prompt(audio[:cut]) if (rem_words > 0 and cut >= SR // 2 and cut < len(audio) - SR // 5) else prompt_embeds
            ko_new_text, ko_new_toks, total_ms = eng.decode_ko_for_prefix(
                ko_embeds, en_prefix_str, forced_ko_tokens=committed_ko_toks, t0=t0
            )
            emit_ko_dedup(ko_new_text, ko_new_toks, total_ms, audio_ms, is_comma=is_comma)
            stale = 0
            mx.clear_cache()
            # 2-tier sliding window reset: prefer sentence boundaries (>=18s), fall back to commas (>=23s),
            # carrying forward only the quiet-snapped audio tail of any uncommitted next clause.
            should_slide = (
                ((not is_comma) and len(audio) >= int(SLIDE_SENT_S * SR))
                or (is_comma and len(audio) >= int(SLIDE_COMMA_S * SR))
            )
            if should_slide:
                if rem_words == 0:
                    reset_utt()
                else:
                    reset_utt(keep_audio=audio[cut:].copy())
                continue
            last_commit_audio_samples = max(last_commit_audio_samples, cut if rem_words > 0 else len(audio))
        else:
            if passes > 1 and en_text == " ".join(prev_en_clauses):
                stale += 1
            else:
                stale = 0

        if passes > 1 and (stale >= stale_limit or len(audio) >= int(LONGEST_S * SR)):
            rem_en = " ".join(en_clauses[len(committed_en_clauses):]).strip()
            if rem_en or (not committed_ko_toks and en_text):
                if rem_en:
                    record("en", locked_kind(rem_en), rem_en, en_ms, audio_ms)
                    committed_en_clauses.append(rem_en)
                en_prefix_str = " ".join(committed_en_clauses).strip() or en_text
                ko_new_text, ko_new_toks, total_ms = eng.decode_ko_for_prefix(
                    prompt_embeds, en_prefix_str, forced_ko_tokens=committed_ko_toks, t0=t0
                )
                emit_ko_dedup(ko_new_text, ko_new_toks, total_ms, audio_ms, is_comma=False)
            mx.clear_cache()
            reset_utt()
            continue

        if args.prefix_lock and args.display_unfixed_tokens is None:
            locked_text = eng.decode_tokens(locked_en_toks)
            comm_prefix = " ".join(committed_en_clauses).strip()
            if comm_prefix and locked_text.startswith(comm_prefix):
                rem_en_partial = locked_text[len(comm_prefix) :].strip()
            elif not comm_prefix:
                rem_en_partial = locked_text
            else:
                rem_en_partial = ""
            if args.strip_partial_period and rem_en_partial:
                rem_en_partial = re.sub(r"[.。…]+$", "", rem_en_partial).strip()
            if rem_en_partial and (not shown_en or (len(rem_en_partial) > len(shown_en) and rem_en_partial.startswith(shown_en))):
                shown_en = rem_en_partial
                record("en", "partial", rem_en_partial, en_ms, audio_ms)
        elif args.prefix_lock:
            en_body = eng.strip_nl_from_en_tokens(en_toks)
            if args.display_unfixed_tokens <= 0:
                disp_cut = len(en_body)
            else:
                raw_d = max(len(locked_en_toks), len(en_body) - args.display_unfixed_tokens)
                disp_cut = eng.word_boundary_cut(en_body, len(locked_en_toks), raw_d)
            disp_text = eng.decode_tokens(en_body[:disp_cut])
            comm_prefix = " ".join(committed_en_clauses).strip()
            if comm_prefix and disp_text.startswith(comm_prefix):
                rem_en_partial = disp_text[len(comm_prefix) :].strip()
            elif not comm_prefix:
                rem_en_partial = disp_text
            else:
                rem_en_partial = ""
            if args.strip_partial_period and rem_en_partial:
                rem_en_partial = re.sub(r"[.。…]+$", "", rem_en_partial).strip()
            if rem_en_partial and rem_en_partial != shown_en:
                shown_en = rem_en_partial
                record("en", "partial", rem_en_partial, en_ms, audio_ms)
        else:
            rem_en_partial = " ".join(en_clauses[len(committed_en_clauses):]).strip()
            if rem_en_partial != shown_en:
                shown_en = rem_en_partial
                if rem_en_partial:
                    record("en", "partial", rem_en_partial, en_ms, audio_ms)

        mx.clear_cache()
        prev_en_toks = en_toks
        prev_en_clauses = en_clauses

    if len(audio) >= SR // 4:
        en_text, _, prompt_embeds, en_ms, t0 = eng.encode_and_decode_en(
            audio, prev_en_toks, forced_en_prefix=locked_en_toks if args.prefix_lock else None
        )
        en_clauses = split_clauses(en_text, flush_comma=args.flush_comma, min_comma_words=args.min_comma_words)
        rem_en = " ".join(en_clauses[len(committed_en_clauses):]).strip()
        audio_ms = int(round(len(audio) / SR * 1000))
        if rem_en:
            record("en", locked_kind(rem_en), rem_en, en_ms, audio_ms)
            committed_en_clauses.append(rem_en)
        en_prefix_str = " ".join(committed_en_clauses).strip() or en_text
        if en_prefix_str:
            ko_new_text, ko_new_toks, total_ms = eng.decode_ko_for_prefix(
                prompt_embeds, en_prefix_str, forced_ko_tokens=committed_ko_toks, t0=t0
            )
            emit_ko_dedup(ko_new_text, ko_new_toks, total_ms, audio_ms, is_comma=False)
        mx.clear_cache()

    out = {
        "model_id": args.model_id,
        "model_label": args.model_label,
        "category": "rolling",
        "mode": mode_tag,
        "hardware": "yeowoolmac M4 Pro",
        "duration_ms": dur_ms,
        "wall_ms": now_ms(),
        "pass_count": len(pass_ms_list),
        "avg_pass_ms": sum(pass_ms_list) / len(pass_ms_list) if pass_ms_list else None,
        "max_pass_ms": max(pass_ms_list) if pass_ms_list else None,
        "events": events,
        "final_en_transcript": [e["text"] for e in events if e["track"] == "en" and e["kind"] in ("final", "fragment")],
        "final_ko_transcript": [e["text"] for e in events if e["track"] == "ko" and e["kind"] in ("final", "fragment")],
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False))
    en_p = [e["pass_ms"] for e in events if e["track"] == "en" and e.get("pass_ms")]
    ko_p = [e["pass_ms"] for e in events if e["track"] == "ko" and e.get("pass_ms")]
    print(
        f"[{args.model_id}] WROTE {args.out} events={len(events)} (en={len(en_p)}, ko={len(ko_p)}) "
        f"avg={out['avg_pass_ms']:.1f}ms (en={sum(en_p)/max(1,len(en_p)):.1f}ms, ko={sum(ko_p)/max(1,len(ko_p)):.1f}ms) max={out['max_pass_ms']}ms",
        flush=True,
    )


if __name__ == "__main__":
    main()
