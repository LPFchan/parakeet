#!/usr/bin/env python3
"""Genuine 1x real-time single-pass dual (EN + KO) audition capture for Parakeet v015-0.6B on MLX.

Supports two EN modes on the exact same single 0.6B model:
  - Default (speculative rolling): verifies previous EN tokens softly & displays raw live partials.
  - --prefix-lock (Qwen3-ASR official rollback): hard-locks `en_tokens[:-unfixed_tokens]` as a forced
    prompt prefix after `unfixed_chunks` warm-up chunks and displays only the strictly-monotonic locked
    prefix -> 0 EN flickers AND 0 KO flickers without any retraining!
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
NEAR_LIMIT_S = 22.0


def split_sentences(text: str) -> list[str]:
    out, start, n = [], 0, len(text)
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


def locked_kind(text: str) -> str:
    return "final" if (text and text[-1] in ".?!。？！") else "fragment"


def trim_repeat_loop(toks: list[int], min_base: int = 0) -> tuple[list[int], bool]:
    """Detect if the newly appended tail (past min_base) repeated an earlier 6..32-token span."""
    n = len(toks)
    # Check immediate adjacent repeat of period p (4..36 tokens)
    for p in range(4, min(37, n // 2 + 1)):
        if n - p >= min_base and toks[n - p :] == toks[n - 2 * p : n - p]:
            return toks[: n - p], True
    # Check if the last 8 tokens appeared anywhere earlier in toks
    win = 8
    if n >= max(min_base + win, win * 2):
        tail = toks[n - win :]
        for i in range(0, n - win * 2 + 1):
            if toks[i : i + win] == tail:
                cut = max(min_base, n - win)
                return toks[:cut], True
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
        _ = self.decode_pass(np.zeros(SR, dtype=np.float32), [], decode_ko=True)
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

    def decode_pass(
        self,
        audio: np.ndarray,
        draft_en_tokens: list[int],
        forced_en_prefix: list[int] | None = None,
        decode_ko: bool = False,
        forced_ko_tokens: list[int] | None = None,
        max_en_tokens: int = 160,
        max_ko_new_tokens: int = 120,
    ):
        """One pass: hard-force `forced_en_prefix`, speculatively verify remaining EN draft, then optionally decode new KO."""
        t0 = time.perf_counter()
        feats, fmask, n_aud = self.model._preprocess_audio(audio)
        base_ids = self.model._build_prompt(n_aud, None, None)
        input_ids = mx.concatenate([base_ids, self.prompt_suffix], axis=1)
        aud_feat = self.model.get_audio_features(feats, fmask)
        prompt_embeds = self.model._build_inputs_embeds(input_ids, aud_feat)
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
        nl_tok_seen = None
        hit_eos = False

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

        # Cap EN tokens proportionally to audio duration (~6 tok/sec + 16 slack) to stop silence hallucination loops
        dur_cap = min(max_en_tokens, max(24, int(len(audio) / SR * 6.5) + 18))
        cur = next_tok
        while cur is not None and len(en_toks) < dur_cap:
            if cur in self.eos_ids:
                hit_eos = True
                break
            if cur in self.nl_tok_ids:
                nl_tok_seen = cur
                en_toks.append(cur)
                break
            en_toks.append(cur)
            trimmed, looped = trim_repeat_loop(en_toks, min_base=len(forced))
            if looped:
                drop_n = len(en_toks) - len(trimmed)
                en_toks = trimmed
                if drop_n > 0:
                    for c in cache:
                        c.trim(drop_n)
                break
            logits = self.model(mx.array([[cur]], dtype=mx.int32), cache=cache)
            cur = int(mx.argmax(logits[0, -1, :]).item())

        en_ms = int(round((time.perf_counter() - t0) * 1000))
        en_raw = self.tok.decode(en_toks, skip_special_tokens=True)
        en_text = re.sub(r"\s+", " ", en_raw.split("\n", 1)[0]).strip()

        ko_new_text = ""
        ko_new_toks = []
        if decode_ko and not hit_eos and en_toks:
            sep_tok = nl_tok_seen if nl_tok_seen is not None else self.nl_id
            ko_pref = [sep_tok] + [t for t in (forced_ko_tokens or []) if t not in self.eos_ids]
            logits = self.model(mx.array([ko_pref], dtype=mx.int32), cache=cache)
            cur = int(mx.argmax(logits[0, -1, :]).item())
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
        mx.clear_cache()
        return en_text, en_toks, ko_new_text, ko_new_toks, en_ms, total_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-id", default="qwen3-asr-0.6b-v015a-dual")
    ap.add_argument("--model-label", default="Qwen3-ASR 0.6B v015a (Dual+Spec)")
    ap.add_argument("--prefix-lock", action="store_true", help="Enable Qwen3-ASR official hard-locked EN prefix rollback + held tail")
    ap.add_argument("--unfixed-chunks", type=int, default=2, help="Warm-up chunks before locking EN prefix (Qwen default: 2)")
    ap.add_argument("--unfixed-tokens", type=int, default=5, help="Trailing EN tokens left unlocked for rollback (Qwen default: 5)")
    args = ap.parse_args()

    wav, sr = sf.read(args.wav, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    assert sr == SR
    dur_ms = int(round(len(wav) / SR * 1000))

    eng = DualV015Engine(args.model)
    mode_tag = "en+ko-single-pass-dual-prefix-lock" if args.prefix_lock else "en+ko-single-pass-dual-spec"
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
    prev_en_sents: list[str] = []
    committed_en_sents: list[str] = []
    committed_ko_toks: list[int] = []
    last_ko_emitted = ""
    shown_en = ""
    stale = 0
    passes = 0

    def reset_utt():
        nonlocal audio, prev_en_toks, locked_en_toks, prev_en_sents, committed_en_sents, committed_ko_toks, last_ko_emitted, shown_en, stale, passes
        audio = np.empty(0, dtype=np.float32)
        prev_en_toks = []
        locked_en_toks = []
        prev_en_sents = []
        committed_en_sents = []
        committed_ko_toks = []
        last_ko_emitted = ""
        shown_en = ""
        stale = 0
        passes = 0

    def emit_ko_dedup(text: str, pass_ms: int, audio_ms: int):
        nonlocal last_ko_emitted
        t = text.strip()
        if not t:
            return False
        if last_ko_emitted and t.startswith(last_ko_emitted):
            t = t[len(last_ko_emitted) :].strip()
        if not t:
            return False
        record("ko", locked_kind(t), t, pass_ms, audio_ms)
        last_ko_emitted = t
        return True

    cursor = 0
    chunk_n = int(SR * CHUNK_S)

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

        want_ko_now = (
            (len(prev_en_sents) > len(committed_en_sents) and prev_en_sents[len(committed_en_sents)].endswith((".", "?", "!")))
            or len(audio) >= int(NEAR_LIMIT_S * SR)
            or stale >= 1
        )
        en_text, en_toks, ko_new_text, ko_new_toks, en_ms, total_ms = eng.decode_pass(
            audio,
            prev_en_toks,
            forced_en_prefix=locked_en_toks if args.prefix_lock else None,
            decode_ko=want_ko_now,
            forced_ko_tokens=committed_ko_toks,
        )
        passes += 1
        en_sents = split_sentences(en_text)

        # Qwen3-ASR official rollback: advance hard-locked EN prefix after warm-up chunks
        if args.prefix_lock:
            en_body = eng.strip_nl_from_en_tokens(en_toks)
            if passes >= args.unfixed_chunks and len(en_body) > len(locked_en_toks) + args.unfixed_tokens:
                # Cap per-step lock advance to avoid ever locking a burst hallucination
                raw_cut = min(len(en_body) - args.unfixed_tokens, len(locked_en_toks) + 14)
                clean_cut = eng.word_boundary_cut(en_body, len(locked_en_toks), raw_cut)
                if clean_cut > len(locked_en_toks):
                    locked_en_toks = en_body[:clean_cut]

        # Check how many new EN sentences are finished and stable across 2 consecutive passes
        new_commit = 0
        start_i = len(committed_en_sents)
        for idx in range(start_i, len(en_sents)):
            s = en_sents[idx]
            if not s or s[-1] not in ".?!":
                break
            stable = idx < len(prev_en_sents) and prev_en_sents[idx] == s
            buried = len(en_sents) - idx >= 2
            if stable or buried:
                new_commit = idx - start_i + 1
            else:
                break

        if new_commit > 0:
            if not want_ko_now:
                en_text, en_toks, ko_new_text, ko_new_toks, en_ms, total_ms = eng.decode_pass(
                    audio,
                    en_toks,
                    forced_en_prefix=locked_en_toks if args.prefix_lock else None,
                    decode_ko=True,
                    forced_ko_tokens=committed_ko_toks,
                )
            commit_en = " ".join(en_sents[start_i : start_i + new_commit])
            record("en", locked_kind(commit_en), commit_en, en_ms, audio_ms)
            committed_en_sents.extend(en_sents[start_i : start_i + new_commit])
            if args.prefix_lock:
                en_body = eng.strip_nl_from_en_tokens(en_toks)
                k_en = eng.token_prefix_for_text(en_body, " ".join(committed_en_sents))
                if k_en > len(locked_en_toks):
                    locked_en_toks = en_body[:k_en]
            shown_en = ""

            ko_sents = split_sentences(ko_new_text)
            done_ko = [s for s in ko_sents[:new_commit] if s and s[-1] in ".?!。？！"]
            if not done_ko and ko_sents:
                if len(committed_en_sents) == len(en_sents):
                    done_ko = [ko_sents[0]]
                elif ko_sents[0][-1] in ".?!。？！":
                    done_ko = [ko_sents[0]]
            if done_ko:
                ko_emit = " ".join(done_ko)
                if emit_ko_dedup(ko_emit, total_ms, audio_ms):
                    k_tok = eng.token_prefix_for_text(ko_new_toks, ko_emit)
                    committed_ko_toks.extend(ko_new_toks[:k_tok])
            stale = 0
            if len(audio) >= int(NEAR_LIMIT_S * SR) and len(committed_en_sents) == len(en_sents):
                reset_utt()
                continue
        else:
            if passes > 1 and en_text == " ".join(prev_en_sents):
                stale += 1
            else:
                stale = 0

        if passes > 1 and (stale >= 2 or len(audio) >= int(LONGEST_S * SR)):
            rem_en = " ".join(en_sents[len(committed_en_sents):]).strip()
            if rem_en or (not committed_ko_toks and en_text):
                if not want_ko_now:
                    _, _, ko_new_text, _, en_ms, total_ms = eng.decode_pass(
                        audio,
                        en_toks,
                        forced_en_prefix=locked_en_toks if args.prefix_lock else None,
                        decode_ko=True,
                        forced_ko_tokens=committed_ko_toks,
                    )
                if rem_en:
                    record("en", locked_kind(rem_en), rem_en, en_ms, audio_ms)
                if ko_new_text.strip():
                    emit_ko_dedup(ko_new_text.strip(), total_ms, audio_ms)
            reset_utt()
            continue

        if args.prefix_lock:
            locked_text = eng.decode_tokens(locked_en_toks)
            comm_prefix = " ".join(committed_en_sents).strip()
            if comm_prefix and locked_text.startswith(comm_prefix):
                rem_en_partial = locked_text[len(comm_prefix) :].strip()
            elif not comm_prefix:
                rem_en_partial = locked_text
            else:
                rem_en_partial = ""
            if rem_en_partial and (not shown_en or (len(rem_en_partial) > len(shown_en) and rem_en_partial.startswith(shown_en))):
                shown_en = rem_en_partial
                record("en", "partial", rem_en_partial, en_ms, audio_ms)
        else:
            rem_en_partial = " ".join(en_sents[len(committed_en_sents):]).strip()
            if rem_en_partial != shown_en:
                shown_en = rem_en_partial
                if rem_en_partial:
                    record("en", "partial", rem_en_partial, en_ms, audio_ms)

        prev_en_toks = en_toks
        prev_en_sents = en_sents

    if len(audio) >= SR // 4:
        en_text, _, ko_new_text, _, en_ms, total_ms = eng.decode_pass(
            audio,
            prev_en_toks,
            forced_en_prefix=locked_en_toks if args.prefix_lock else None,
            decode_ko=True,
            forced_ko_tokens=committed_ko_toks,
        )
        en_sents = split_sentences(en_text)
        rem_en = " ".join(en_sents[len(committed_en_sents):]).strip()
        audio_ms = int(round(len(audio) / SR * 1000))
        if rem_en:
            record("en", locked_kind(rem_en), rem_en, en_ms, audio_ms)
        if ko_new_text.strip():
            emit_ko_dedup(ko_new_text.strip(), total_ms, audio_ms)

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
