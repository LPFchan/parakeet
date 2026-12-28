(() => {
  const $ = (id) => document.getElementById(id);
  const all = (sel, root = document) => [...root.querySelectorAll(sel)];

  const ZOOM_MIN = 4, ZOOM_MAX = 240; // px per second
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const css = getComputedStyle(document.documentElement);
  const spring = css.getPropertyValue("--spring");
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

  const state = {
    manifest: null,
    waveform: null,
    traces: new Map(), // model_id -> processed trace
    model: { a: null, b: null },
    extra: [], // further models on the timeline while comparing
    focus: "a", // which slot the inspector, flicker jumps and track picks act on
    lang: "both", // both | en | ko
    compare: "single", // single | ab
    tab: "events", // events | transcript
    pxPerSec: 44,
    durationMs: 180000,
    currentMs: 0,
    scrubbing: false,
    follow: true,
  };

  const els = {
    shell: $("shell"), video: $("video"), summary: $("summary"), readout: $("readout"),
    events: $("insp-events"), transcript: $("insp-transcript"),
    timecode: $("timecode"), flkCount: $("flk-count"), zoom: $("zoom-slider"),
    menu: $("menu"), headers: $("tl-header-list"), scroll: $("tl-scroll"), content: $("tl-content"),
    ruler: $("ruler-canvas"), wave: $("wave-canvas"), tracks: $("tl-tracks"), playhead: $("playhead"),
  };

  const focusedTrace = () => state.traces.get(state.model[state.focus]);
  const modelInfo = (id) => state.manifest.models.find((m) => m.id === id);
  const slotsShown = () => (state.compare === "ab" ? ["a", "b"] : ["a"]);
  const slotOf = (id) => slotsShown().find((s) => state.model[s] === id);
  const tracksShown = () => [...slotsShown().map((s) => state.model[s]), ...(state.compare === "ab" ? state.extra : [])];
  const fmtMs = (ms) => (ms == null ? "–" : `${Math.round(ms)} ms`);

  // Languages to show for a trace, falling back to whatever it has.
  function langsFor(trace) {
    const has = ["en", "ko"].filter((tr) => trace.eventsByTrack[tr].length);
    const want = has.filter((tr) => state.lang === "both" || state.lang === tr);
    return want.length ? want : has;
  }

  function flickersFor(trace) {
    return langsFor(trace).flatMap((tr) => trace.flickersByTrack[tr]).sort((a, b) => a.t_ms - b.t_ms);
  }

  function fmtTime(ms) {
    const t = Math.max(0, Math.round(ms));
    const pad = (v, n) => String(v).padStart(n, "0");
    return `${pad(Math.floor(t / 60000), 2)}:${pad(Math.floor(t / 1000) % 60, 2)}.${pad(t % 1000, 3)}`;
  }

  function fmtShort(ms) {
    const tenths = Math.floor(Math.max(0, ms) / 100);
    return `${Math.floor(tenths / 600)}:${((tenths % 600) / 10).toFixed(1).padStart(4, "0")}`;
  }

  // "Qwen3-ASR 1.7B (Stock)" -> name plus a quiet qualifier; the host isn't worth the width.
  function nameHtml(id) {
    const [, name, q] = /^(.*?)(?:\s*\((.*)\))?$/.exec(modelInfo(id).label);
    return esc(name) + (q && q !== "OpenRouter" ? ` <span class="q">${esc(q)}</span>` : "");
  }

  function esc(str) {
    return String(str || "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;");
  }

  function normWord(w) {
    return w.toLowerCase().replace(/^[^\w가-힣]+|[^\w가-힣]+$/g, "");
  }

  // Word diff between two passes: "=" kept, "-" removed, "+" revised, ">" newly heard speech at the end.
  function diffWords(a, b) {
    const n = a.length, m = b.length;
    const same = (i, j) => normWord(a[i]) === normWord(b[j]);
    const L = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
    for (let i = n - 1; i >= 0; i--)
      for (let j = m - 1; j >= 0; j--)
        L[i][j] = same(i, j) ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
    const ops = [];
    let i = 0, j = 0;
    while (i < n || j < m) {
      if (i < n && j < m && same(i, j)) { ops.push(["=", b[j]]); i++; j++; }
      else if (i < n && (j >= m || L[i + 1][j] >= L[i][j + 1])) ops.push(["-", a[i++]]);
      else ops.push(["+", b[j++]]);
    }
    let k = ops.length;
    while (k > 0 && ops[k - 1][0] === "+") k--;
    if (k > 0 && ops[k - 1][0] === "=") for (; k < ops.length; k++) ops[k][0] = ">";
    return ops;
  }

  // Compute true mid-generation flicker (a previously displayed word in the active partial changed or vanished)
  function computeFlicker(prevPartial, curPartial) {
    if (!prevPartial || !curPartial) return null;
    const a = prevPartial.trim().split(/\s+/).filter(Boolean);
    const b = curPartial.trim().split(/\s+/).filter(Boolean);
    if (!a.length || !b.length) return null;
    let i = 0;
    while (i < a.length && i < b.length && normWord(a[i]) === normWord(b[i])) i++;
    // Pure append (all previous words intact, only adding new words or completing the very last word prefix)
    if (i === a.length) return null;
    if (i === a.length - 1 && b[i] && normWord(b[i]).startsWith(normWord(a[i]))) return null;
    const removed = a.slice(i);
    const added = b.slice(i);
    return {
      index: i,
      removed: removed.join(" "),
      added: added.join(" "),
      ops: diffWords(a, b),
    };
  }

  function processTrace(raw) {
    const eventsByTrack = { en: [], ko: [] };
    const segmentsByTrack = { en: [], ko: [] };
    const flickersByTrack = { en: [], ko: [] };

    const lastPartial = { en: "", ko: "" };
    const volStart = { en: null, ko: null };
    const lastLockEnd = { en: 0, ko: 0 };

    const sorted = [...(raw.events || [])].sort((a, b) => a.t_ms - b.t_ms);
    for (const ev of sorted) {
      const tr = ev.track === "ko" ? "ko" : "en";
      const item = { ...ev, flicker: null };

      if (ev.kind === "partial") {
        const flk = computeFlicker(lastPartial[tr], ev.partial);
        if (flk) {
          item.flicker = flk;
          flickersByTrack[tr].push({ t_ms: ev.t_ms, track: tr, ...flk, full: ev.partial });
        }
        if (volStart[tr] === null && ev.partial) volStart[tr] = ev.t_ms;
        lastPartial[tr] = ev.partial;
      } else if (ev.kind === "final" || ev.kind === "fragment") {
        // A translation arrives whole, so it spans the speech it translates.
        const source = ev.translate_ms != null
          ? segmentsByTrack.en.findLast((s) => s.lock_ms <= ev.t_ms - ev.translate_ms + 60)
          : null;
        const startMs = source?.start_ms ?? volStart[tr] ?? Math.max(lastLockEnd[tr], ev.t_ms - 900);
        const segStart = Math.max(lastLockEnd[tr], Math.min(startMs, ev.t_ms - 180));
        segmentsByTrack[tr].push({
          start_ms: segStart,
          end_ms: Math.max(segStart + 220, ev.t_ms),
          lock_ms: ev.t_ms,
          kind: ev.kind,
          text: ev.text,
          pass_ms: ev.pass_ms,
          translate_ms: ev.translate_ms,
          source,
        });
        lastLockEnd[tr] = Math.max(segStart + 220, ev.t_ms);
        volStart[tr] = null;
        lastPartial[tr] = "";
      } else if (ev.kind === "clear") {
        volStart[tr] = null;
        lastPartial[tr] = "";
      }

      eventsByTrack[tr].push(item);
    }

    return {
      raw,
      eventsByTrack,
      segmentsByTrack,
      flickersByTrack,
      flickerCountEn: flickersByTrack.en.length,
      flickerCountKo: flickersByTrack.ko.length,
    };
  }

  function stateAt(trace, track, tMs) {
    const arr = trace.eventsByTrack[track];
    if (!arr || !arr.length) return { locked: "", partial: "", event: null, recentFlicker: null };
    let lo = 0, hi = arr.length - 1, ans = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (arr[mid].t_ms <= tMs) { ans = mid; lo = mid + 1; }
      else hi = mid - 1;
    }
    if (ans < 0) return { locked: "", partial: "", event: null, recentFlicker: null };
    const ev = arr[ans];
    const recentFlicker = ev.flicker && (tMs - ev.t_ms) <= 650 ? ev.flicker : null;
    return { locked: ev.locked || "", partial: ev.partial || "", event: ev, recentFlicker };
  }

  // ---------- captions ----------

  // Rewrites the line only when its text changes; a newly wrapped line glides up from below.
  function renderLine(line, s) {
    const inner = line.firstElementChild;
    const key = `${s.locked}\n${s.partial}\n${s.recentFlicker ? 1 : 0}`;
    if (inner.dataset.key === key) return;
    inner.dataset.key = key;
    const partial = s.recentFlicker
      ? s.recentFlicker.ops.filter(([op]) => op !== "-")
          .map(([op, w]) => (op === "+" ? `<span class="cap-revised">${esc(w)}</span>` : esc(w))).join(" ")
      : esc(s.partial);
    const before = inner.offsetHeight;
    inner.innerHTML = `${esc(s.locked)}${s.locked && s.partial ? " " : ""}<span class="cap-partial">${partial}</span>`;
    const grown = inner.offsetHeight - before;
    if (grown > 0 && before > 0 && !els.video.paused && !reducedMotion.matches) {
      inner.animate([{ transform: `translateY(${grown}px)` }, { transform: "none" }], { duration: 400, easing: spring });
    }
  }

  const BLANK = { locked: "", partial: "", recentFlicker: null };

  function renderCaption(box, trace) {
    const langs = trace ? langsFor(trace) : [];
    const at = { en: BLANK, ko: BLANK };
    for (const tr of langs) at[tr] = stateAt(trace, tr, state.currentMs);
    box.classList.toggle("solo", langs.length === 1);
    for (const tr of ["ko", "en"]) {
      const line = box.querySelector(`.${tr}`);
      line.hidden = !langs.includes(tr);
      renderLine(line, at[tr]);
    }
    return Object.values(at).some((s) => s.locked || s.partial);
  }

  // Latest pass and translation times at the playhead.
  function telemetry(trace) {
    const evs = ["en", "ko"].map((tr) => stateAt(trace, tr, state.currentMs).event).filter(Boolean);
    const pass = evs.filter((e) => e.pass_ms != null).sort((a, b) => b.t_ms - a.t_ms)[0];
    return { pass: pass?.pass_ms, translate: evs.find((e) => e.translate_ms != null)?.translate_ms };
  }

  function setText(el, text) {
    if (el.textContent !== text) el.textContent = text;
  }

  function updateStage() {
    if (!state.manifest) return;
    if (state.compare === "ab") {
      $("cap-single").hidden = true;
      for (const slot of ["a", "b"]) {
        const trace = state.traces.get(state.model[slot]);
        renderCaption($(`cap-${slot}`), trace);
        const pass = telemetry(trace).pass;
        setText(document.querySelector(`.cmp[data-slot=${slot}] .cmp-pass`), pass == null ? "" : fmtMs(pass));
      }
    } else {
      const box = $("cap-single");
      box.hidden = false; // measurable while its text is written
      box.hidden = !renderCaption(box, state.traces.get(state.model.a));
    }

    setText(els.timecode, fmtTime(state.currentMs));
    const x = (state.currentMs / 1000) * state.pxPerSec;
    els.playhead.style.transform = `translateX(${x}px)`;
    if (!els.video.paused && !state.scrubbing && state.follow) {
      const { clientWidth: w, scrollLeft: left } = els.scroll;
      if (x > left + w * 0.86 || x < left) els.scroll.scrollLeft = x - w * 0.14;
    }

    const trace = focusedTrace();
    const now = telemetry(trace);
    const max = modelInfo(state.model[state.focus]).max_pass_ms;
    const readout = [["Pass", now.pass], ["Longest", max], ["Translation", now.translate]]
      .filter(([, ms]) => ms != null).map(([k, ms]) => `<span>${k} <b>${fmtMs(ms)}</b></span>`).join("") || "<span>Streaming</span>";
    if (els.readout.dataset.html !== readout) {
      els.readout.dataset.html = readout;
      els.readout.innerHTML = readout;
    }

    const pool = trace.pool;
    const passed = pool.findLastIndex((f) => f.t_ms <= state.currentMs) + 1;
    setText(els.flkCount, `${passed} of ${pool.length}`);
    highlightCurrent();
  }

  // ---------- inspector ----------

  // Revised words in place, with only a few unchanged words around them.
  function diffHtml(ops) {
    const near = ops.map((_, i) => ops.slice(Math.max(0, i - 3), i + 4).some(([op]) => op === "-" || op === "+"));
    const out = [];
    let run = null;
    ops.forEach(([op, w], i) => {
      const kind = near[i] ? (op === "-" ? "del" : op === "+" ? "ins" : "span") : "gap";
      if (run?.kind !== kind) out.push((run = { kind, words: [] }));
      run.words.push(esc(w));
    });
    return out.map(({ kind, words }) => (kind === "gap" ? "…" : kind === "span" ? words.join(" ") : `<${kind}>${words.join(" ")}</${kind}>`)).join(" ");
  }

  function renderInspector() {
    els.summary.innerHTML = slotsShown().map((slot) => {
      const name = `<span>${nameHtml(state.model[slot])}</span>`;
      if (state.compare === "single") return `<div class="sum-name">${name}</div>`;
      return `<button class="sum-name" data-slot="${slot}" aria-pressed="${slot === state.focus}"><i class="slot ${slot}">${slot.toUpperCase()}</i>${name}</button>`;
    }).join("");

    const trace = focusedTrace();
    const langs = langsFor(trace);

    const events = langs.flatMap((tr) => trace.eventsByTrack[tr])
      .filter((ev) => ev.flicker || ev.kind === "final" || ev.kind === "fragment")
      .sort((a, b) => a.t_ms - b.t_ms);
    els.events.innerHTML = events.map((ev) => `<button class="ev" data-t="${ev.t_ms}">
        <time>${fmtShort(ev.t_ms)}</time>
        <span lang="${ev.track === "ko" ? "ko" : "en"}">${ev.flicker ? diffHtml(ev.flicker.ops) : esc(ev.text)}</span>
        <span class="ms">${ev.flicker ? `<i class="dot" title="Flicker"></i>` : ""}${ev.pass_ms ?? ev.translate_ms ?? ""}</span>
      </button>`).join("") || `<div class="empty">No events</div>`;

    // Each Korean segment sits under the English it translates (or overlaps most).
    const { en, ko } = trace.segmentsByTrack;
    let blocks;
    if (langs.length === 2) {
      const overlap = (s, k) => Math.min(s.end_ms, k.end_ms) - Math.max(s.start_ms, k.start_ms);
      blocks = en.map((s) => ({ ...s, ko: [] }));
      for (const k of ko) {
        const i = k.source ? en.indexOf(k.source) : en.reduce((best, s, j) => (overlap(s, k) > overlap(en[best], k) ? j : best), 0);
        blocks[i]?.ko.push(k.text);
      }
    } else {
      blocks = trace.segmentsByTrack[langs[0]].map((s) => ({ ...s, ko: [] }));
    }
    els.transcript.innerHTML = blocks.map((s) => `<button class="ev" data-t="${s.start_ms}">
        <time>${fmtShort(s.start_ms)}</time>
        <span><p lang="${langs[0]}">${esc(s.text)}</p>${s.ko.length ? `<p lang="ko">${esc(s.ko.join(" "))}</p>` : ""}</span>
      </button>`).join("");

    current = null;
  }

  let current = null;
  function highlightCurrent() {
    const body = els[state.tab];
    let best = null;
    for (const row of body.children) {
      if (Number(row.dataset.t) > state.currentMs) break;
      best = row;
    }
    if (best === current) return;
    const jump = !current; // a fresh list lands in place, playback glides
    current?.classList.remove("current");
    current = best;
    if (!best) { body.scrollTop = 0; return; }
    best.classList.add("current");
    body.scrollTo({
      top: best.offsetTop - (body.clientHeight - best.offsetHeight) * 0.4,
      behavior: jump || reducedMotion.matches ? "auto" : "smooth",
    });
  }

  // ---------- timeline ----------

  // Ruler and waveform are viewport-sized and redrawn on scroll: a full-length
  // canvas passes the browser's size limit when zoomed in.
  function canvasFor(el, height) {
    const w = els.scroll.clientWidth, dpr = window.devicePixelRatio || 1;
    el.width = Math.round(w * dpr);
    el.height = Math.round(height * dpr);
    el.style.width = `${w}px`;
    const ctx = el.getContext("2d");
    ctx.scale(dpr, dpr);
    return { ctx, w };
  }

  function drawCanvases() {
    if (!state.waveform) return;
    const pps = state.pxPerSec, left = els.scroll.scrollLeft;

    const rh = els.ruler.clientHeight;
    const { ctx, w } = canvasFor(els.ruler, rh);
    const major = [1, 2, 5, 10, 15, 30].find((s) => s * pps >= 120) || 30;
    ctx.font = `500 11px ${css.getPropertyValue("--sans")}`;
    ctx.fillStyle = "#828282";
    for (let s = Math.max(0, Math.floor(left / pps / major) * major); s <= state.durationMs / 1000; s += major) {
      const x = s * pps - left;
      if (x > w) break;
      ctx.fillText(`${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`, x, rh - 9);
    }

    const wh = els.wave.clientHeight;
    const { ctx: wctx } = canvasFor(els.wave, wh);
    const { peaks, bins_per_sec: bps } = state.waveform;
    const top = Math.max(...peaks), mid = wh / 2;
    wctx.fillStyle = "#484848";
    for (let x = 0; x < w; x += 3) {
      const from = Math.floor(((x + left) / pps) * bps);
      const to = Math.max(from + 1, Math.floor(((x + 3 + left) / pps) * bps));
      if (from >= peaks.length) break;
      let peak = 0;
      for (let i = from; i < to && i < peaks.length; i++) peak = Math.max(peak, peaks[i]);
      const h = Math.max(1, (peak / top) ** 0.8 * (wh - 8));
      wctx.fillRect(x, mid - h / 2, 2, h);
    }
  }

  let items = []; // every positioned element: { el, x, w } in seconds (w null for flicker marks)
  let lanes = []; // text clips per track, for keeping labels in view

  function renderTracks() {
    const shown = tracksShown();
    els.shell.dataset.tracks = shown.length > 2 ? "many" : shown.length;
    els.shell.style.setProperty("--n", shown.length);
    els.headers.innerHTML = shown.map((id) => {
      const slot = slotOf(id), m = modelInfo(id), n = state.traces.get(id).pool.length;
      return `<div class="th" data-model="${id}">
        <button class="th-main" aria-haspopup="menu" title="${esc(m.notes)}">
          ${state.compare === "ab" ? `<i class="slot ${slot || ""}">${(slot || "").toUpperCase()}</i>` : ""}
          <span class="th-text"><span class="th-name">${nameHtml(id)}</span>
          <span class="th-sub">${n} flicker${n === 1 ? "" : "s"}, ${m.avg_pass_ms == null ? "streaming" : `${fmtMs(m.avg_pass_ms)} avg`}</span></span>
          <svg viewBox="0 0 24 24"><path d="m7 15 5 5 5-5M7 9l5-5 5 5"/></svg>
        </button>
        ${slot ? "" : `<button class="ibtn remove" data-remove aria-label="Remove track" title="Remove track"><svg viewBox="0 0 24 24"><path d="M18 6 6 18M6 6l12 12"/></svg></button>`}
      </div>`;
    }).join("");

    items = [];
    lanes = [];
    els.tracks.replaceChildren(...shown.map((id) => {
      const lane = document.createElement("div");
      lane.className = `lane ${slotOf(id) || ""}`;
      lane.dataset.model = id;
      const trace = state.traces.get(id);
      const [primary, secondary] = langsFor(trace);
      const add = (cls, x, w, text) => {
        const el = document.createElement("div");
        el.className = cls;
        if (text) el.title = text;
        lane.append(el);
        const item = { el, x: x / 1000, w: w == null ? null : w / 1000 };
        items.push(item);
        return item;
      };
      lanes.push(trace.segmentsByTrack[primary].map((s) => {
        const item = add("clip", s.start_ms, s.end_ms - s.start_ms, s.text);
        item.el.lang = primary;
        item.el.textContent = s.text;
        return item;
      }));
      for (const s of trace.segmentsByTrack[secondary] || []) add("cadence", s.start_ms, s.end_ms - s.start_ms, s.text);
      for (const f of trace.pool) add("mark", f.t_ms);
      return lane;
    }));
    layoutTracks();

    for (const cmp of all(".cmp")) {
      cmp.classList.toggle("focus", cmp.dataset.slot === state.focus);
      cmp.querySelector(".cmp-name").innerHTML = nameHtml(state.model[cmp.dataset.slot]);
    }
  }

  // Zoom only moves what is already there.
  function layoutTracks() {
    const pps = state.pxPerSec;
    els.content.style.width = `${Math.ceil((state.durationMs / 1000) * pps)}px`;
    for (const { el, x, w } of items) {
      el.style.left = `${(x * pps).toFixed(1)}px`;
      if (w == null) continue;
      const px = Math.max(2, w * pps - 2);
      el.style.width = `${px.toFixed(1)}px`;
      el.classList.toggle("tiny", px < 56);
    }
    els.zoom.value = String((Math.log(pps / ZOOM_MIN) / Math.log(ZOOM_MAX / ZOOM_MIN)) * 100);
    onScroll();
  }

  // A clip running off the left edge keeps its text readable from the edge.
  function onScroll() {
    const left = els.scroll.scrollLeft, pps = state.pxPerSec;
    els.headers.scrollTop = els.scroll.scrollTop;
    for (const lane of lanes) {
      for (const c of lane) {
        const cut = left - c.x * pps;
        const inset = cut > 0 && cut < c.w * pps - 36 ? cut : 0;
        if (c.inset !== inset) {
          c.inset = inset;
          c.el.style.paddingLeft = inset ? `${inset + 8}px` : "";
        }
      }
    }
    drawCanvases();
  }

  function refreshSelection() {
    renderTracks();
    renderInspector();
    updateStage();
  }

  // Puts a model on a track (slot "a"/"b", or an added track's model id); one already on another track trades places.
  function setModel(key, id) {
    const old = state.model[key] ?? key;
    if (id === old) return;
    const other = slotsShown().find((s) => state.model[s] === id);
    const at = state.extra.indexOf(id);
    if (other) state.model[other] = old;
    else if (at >= 0 && state.compare === "ab") state.extra[at] = old;
    if (key in state.model) state.model[key] = id;
    else state.extra = state.extra.map((x, i) => (x === old && i !== at ? id : x));
    refreshSelection();
  }

  function toggleTrack(id) {
    state.extra = state.extra.includes(id) ? state.extra.filter((x) => x !== id) : [...state.extra, id];
    refreshSelection();
  }

  function applyTrackOrder(order, movedId) {
    if (!order.length) return;
    if (state.compare === "ab" && order.length >= 2) {
      state.model.a = order[0];
      state.model.b = order[1];
      state.extra = order.slice(2);
      if (movedId === state.model.a) state.focus = "a";
      else if (movedId === state.model.b) state.focus = "b";
    } else {
      state.model.a = order[0];
    }
    refreshSelection();
  }

  // ---------- slot-machine wheel picker & vertical track reorder ----------

  let suppressClickUntil = 0;

  // Slot-machine drum overlaid directly on top of a caption panel (Single or Compare A/B).
  // Triggered by vertical mouse/trackpad scroll OR vertical click-and-drag; commits on release/settle.
  function attachSlotWheel(panelEl, { slot, overlayHost, enabled = () => true }) {
    const host = overlayHost || panelEl;
    const overlay = document.createElement("div");
    overlay.className = "wheel-overlay";
    overlay.innerHTML = `<div class="wheel-drum"></div>`;
    host.append(overlay);
    const drum = overlay.querySelector(".wheel-drum");

    let open = false;
    let dragging = false;
    let pos = 0;         // current rendered wheel position (fractional model index)
    let target = 0;      // target wheel position
    let vel = 0;         // spring velocity for smooth settle
    let rafId = 0;
    let settleTimer = 0;
    let closeTimer = 0;
    let items = [];      // [{ el, id }]
    const ROW_STEP = 34; // vertical px between adjacent models on the drum

    function buildItems() {
      const models = state.manifest.models;
      drum.innerHTML = models.map((m, i) => {
        const otherSlot = state.compare === "ab" && slotOf(m.id) && slotOf(m.id) !== slot ? slotOf(m.id) : null;
        return `<div class="wheel-item" data-idx="${i}" data-id="${m.id}">
          <span>${nameHtml(m.id)}</span>${otherSlot ? `<i class="slot ${otherSlot}">${otherSlot.toUpperCase()}</i>` : ""}
        </div>`;
      }).join("");
      items = all(".wheel-item", drum).map((el) => ({ el, id: el.dataset.id }));
    }

    function renderDrum() {
      const nearest = clamp(Math.round(pos), 0, items.length - 1);
      for (let i = 0; i < items.length; i++) {
        const diff = i - pos;
        const abs = Math.abs(diff);
        // Compact perspective spacing so center is prominent and neighbors curve cleanly inward
        const y = diff * ROW_STEP * (1 - Math.min(abs, 3) * 0.06);
        const scale = abs < 1 ? 1 - 0.24 * abs : Math.max(0.64, 0.76 - 0.055 * (abs - 1));
        const opacity = abs < 1 ? 1 - 0.56 * abs : Math.max(0.08, 0.44 - 0.16 * (abs - 1));
        const el = items[i].el;
        el.style.transform = `translate3d(0, ${y.toFixed(1)}px, 0) scale(${scale.toFixed(3)})`;
        el.style.opacity = opacity.toFixed(3);
        el.classList.toggle("center", i === nearest);
      }
    }

    function stopAnim() {
      if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    }

    function openWheel() {
      if (!state.manifest) return;
      clearTimeout(settleTimer);
      clearTimeout(closeTimer);
      if (!open) {
        open = true;
        buildItems();
        const curIdx = Math.max(0, state.manifest.models.findIndex((m) => m.id === state.model[slot]));
        pos = curIdx;
        target = curIdx;
        vel = 0;
        renderDrum();
        host.classList.add("picking");
        overlay.classList.add("open");
      }
    }

    function commitAndClose() {
      if (!open) return;
      clearTimeout(settleTimer);
      clearTimeout(closeTimer);
      const maxIdx = Math.max(0, items.length - 1);
      const snapped = clamp(Math.round(target), 0, maxIdx);
      target = snapped;

      // Spring-animate cleanly to the exact integer detent, then select and fade out.
      stopAnim();
      let lastT = performance.now();
      const stepSpring = (now) => {
        const dt = Math.min(0.032, (now - lastT) / 1000);
        lastT = now;
        const force = (target - pos) * 420;
        const damp = -vel * 38;
        vel += (force + damp) * dt;
        pos += vel * dt;
        renderDrum();
        if (Math.abs(target - pos) < 0.012 && Math.abs(vel) < 0.08) {
          pos = target;
          vel = 0;
          renderDrum();
          rafId = 0;
          const picked = items[snapped]?.id;
          if (picked) {
            if (state.compare === "ab" && state.focus !== slot) state.focus = slot;
            setModel(slot, picked);
          }
          closeTimer = setTimeout(() => {
            open = false;
            host.classList.remove("picking");
            overlay.classList.remove("open");
          }, 60);
          return;
        }
        rafId = requestAnimationFrame(stepSpring);
      };
      rafId = requestAnimationFrame(stepSpring);
    }

    function animateFollow() {
      stopAnim();
      let lastT = performance.now();
      const loop = (now) => {
        const dt = Math.min(0.032, (now - lastT) / 1000);
        lastT = now;
        const k = dragging ? 380 : 220;
        const c = dragging ? 34 : 24;
        vel += ((target - pos) * k - vel * c) * dt;
        pos += vel * dt;
        renderDrum();
        if (Math.abs(target - pos) < 0.002 && Math.abs(vel) < 0.01) {
          pos = target;
          vel = 0;
          renderDrum();
          rafId = 0;
          return;
        }
        rafId = requestAnimationFrame(loop);
      };
      rafId = requestAnimationFrame(loop);
    }

    // 1) Trackpad / mouse wheel scrolling up and down on the panel
    panelEl.addEventListener("wheel", (e) => {
      if (!state.manifest || !enabled() || e.ctrlKey || e.metaKey) return;
      if (Math.abs(e.deltaY) < Math.abs(e.deltaX)) return;
      e.preventDefault();
      openWheel();
      const maxIdx = items.length - 1;
      const stepDelta = e.deltaMode === 1 ? e.deltaY * 0.45 : e.deltaY / 46;
      const raw = target + stepDelta;
      // Soft rubber-band resistance beyond first/last model
      if (raw < 0) target = raw * 0.35;
      else if (raw > maxIdx) target = maxIdx + (raw - maxIdx) * 0.35;
      else target = raw;
      animateFollow();

      clearTimeout(settleTimer);
      settleTimer = setTimeout(() => {
        if (!dragging) commitAndClose();
      }, 340);
    }, { passive: false });

    // 2) Vertical click-and-drag up/down on the panel (release to select)
    panelEl.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || !state.manifest || !enabled()) return;
      if (e.target.closest(".wheel-item")) return; // handled by direct click
      const startX = e.clientX, startY = e.clientY;
      let startPos = 0;
      let started = false;

      const onMove = (ev) => {
        const dx = ev.clientX - startX, dy = ev.clientY - startY;
        if (!started) {
          if (Math.hypot(dx, dy) < 6) return;
          if (Math.abs(dx) > Math.abs(dy)) { cleanup(); return; }
          started = true;
          dragging = true;
          openWheel();
          startPos = pos;
        }
        ev.preventDefault();
        const maxIdx = items.length - 1;
        const raw = startPos - dy / 36;
        if (raw < 0) target = raw * 0.3;
        else if (raw > maxIdx) target = maxIdx + (raw - maxIdx) * 0.3;
        else target = raw;
        pos = target;
        vel = 0;
        renderDrum();
      };

      const cleanup = () => {
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
        window.removeEventListener("pointercancel", onUp);
      };

      const onUp = () => {
        cleanup();
        if (started) {
          dragging = false;
          suppressClickUntil = performance.now() + 260;
          commitAndClose();
        }
      };

      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
      window.addEventListener("pointercancel", onUp);
    });

    // Clicking an item directly while the wheel is open snaps and selects it.
    overlay.addEventListener("click", (e) => {
      const item = e.target.closest(".wheel-item");
      if (!item || !open) return;
      e.stopPropagation();
      target = Number(item.dataset.idx);
      suppressClickUntil = performance.now() + 260;
      commitAndClose();
    });
  }

  function startTrackHeaderDrag(e, rowEl) {
    if (e.button !== 0 || e.target.closest("[data-remove]") || !state.manifest) return;
    const id = rowEl.dataset.model;
    if (!id) return;
    const shown = tracksShown();
    if (shown.length <= 1) return;
    const fromIdx = shown.indexOf(id);
    if (fromIdx < 0) return;

    const startX = e.clientX, startY = e.clientY;
    let active = false;
    const headerRows = all(".th", els.headers);
    const laneRows = all(".lane", els.tracks);
    const rowH = rowEl.getBoundingClientRect().height || 60;
    let targetIdx = fromIdx;

    const updateSlotBadges = (tgt) => {
      if (state.compare !== "ab") return;
      for (let i = 0; i < headerRows.length; i++) {
        let vIdx = i;
        if (i === fromIdx) vIdx = tgt;
        else if (fromIdx < tgt && i > fromIdx && i <= tgt) vIdx = i - 1;
        else if (fromIdx > tgt && i >= tgt && i < fromIdx) vIdx = i + 1;
        const badge = headerRows[i].querySelector(".slot");
        if (!badge) continue;
        const s = vIdx === 0 ? "a" : vIdx === 1 ? "b" : "";
        badge.className = `slot ${s}`;
        badge.textContent = s.toUpperCase();
      }
    };

    const onMove = (ev) => {
      const dx = ev.clientX - startX, dy = ev.clientY - startY;
      if (!active) {
        if (Math.hypot(dx, dy) < 6) return;
        if (Math.abs(dx) > Math.abs(dy)) { cleanup(); return; }
        active = true;
        rowEl.classList.add("dragging-y");
        laneRows[fromIdx]?.classList.add("dragging-y");
      }
      ev.preventDefault();

      const clampedDy = clamp(dy, -fromIdx * rowH, (shown.length - 1 - fromIdx) * rowH);
      rowEl.style.setProperty("--shift-y", `${clampedDy.toFixed(1)}px`);
      laneRows[fromIdx]?.style.setProperty("--shift-y", `${clampedDy.toFixed(1)}px`);
      const nextTarget = clamp(Math.round(fromIdx + clampedDy / rowH), 0, shown.length - 1);
      if (nextTarget !== targetIdx) {
        targetIdx = nextTarget;
        updateSlotBadges(targetIdx);
      }
      for (let i = 0; i < headerRows.length; i++) {
        if (i === fromIdx) continue;
        let shift = 0;
        if (fromIdx < targetIdx && i > fromIdx && i <= targetIdx) shift = -rowH;
        else if (fromIdx > targetIdx && i >= targetIdx && i < fromIdx) shift = rowH;
        headerRows[i].style.setProperty("--shift-y", shift ? `${shift}px` : "0px");
        laneRows[i]?.style.setProperty("--shift-y", shift ? `${shift}px` : "0px");
      }
    };

    const cleanup = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onEnd);
      window.removeEventListener("pointercancel", onEnd);
      for (const el of headerRows) {
        el.classList.remove("dragging-y");
        el.style.removeProperty("--shift-y");
      }
      for (const el of laneRows) {
        el.classList.remove("dragging-y");
        el.style.removeProperty("--shift-y");
      }
    };

    const onEnd = () => {
      if (active) suppressClickUntil = performance.now() + 260;
      const didReorder = active && targetIdx !== fromIdx;
      const movedOrder = didReorder ? [...shown] : null;
      if (movedOrder) {
        const [moved] = movedOrder.splice(fromIdx, 1);
        movedOrder.splice(targetIdx, 0, moved);
      }
      cleanup();
      if (movedOrder) applyTrackOrder(movedOrder, id);
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onEnd);
    window.addEventListener("pointercancel", onEnd);
  }

  // ---------- model menu ----------

  let menuKey = null, menuClosedAt = 0;

  // key: the track whose model is being chosen, or "tracks" to add and remove tracks.
  function openMenu(key, anchor) {
    if (menuKey === key && performance.now() - menuClosedAt < 250) return; // this click just dismissed it
    menuKey = key;
    fillMenu();
    const r = anchor.getBoundingClientRect();
    els.menu.showPopover();
    els.menu.style.left = `${r.left}px`;
    els.menu.style.top = `${Math.max(8, r.top - els.menu.offsetHeight - 6)}px`;
    (els.menu.querySelector("[aria-checked=true]:enabled") || els.menu.querySelector("button:enabled")).focus();
  }

  function fillMenu() {
    const adding = menuKey === "tracks";
    const chosen = adding ? tracksShown() : [state.model[menuKey] ?? menuKey];
    els.menu.innerHTML = state.manifest.models.map((m, i) => {
      const slot = adding && slotOf(m.id), on = chosen.includes(m.id);
      return `<button role="menuitem${adding ? "checkbox" : "radio"}" data-pick="${m.id}" aria-checked="${on}" ${slot ? "disabled" : ""}>
        <svg viewBox="0 0 24 24"><path d="m5 12 5 5L20 7"/></svg><span>${nameHtml(m.id)}</span>${adding ? "" : `<kbd>${i + 1}</kbd>`}
      </button>`;
    }).join("");
  }

  function press(attr, value) {
    for (const b of all(`button[data-${attr}]`)) b.setAttribute("aria-pressed", String(b.dataset[attr] === value));
  }

  function setCompare(mode) {
    state.compare = mode;
    state.focus = "a";
    state.extra = state.extra.filter((id) => id !== state.model.a && id !== state.model.b);
    if (state.model.b === state.model.a) state.model.b = state.manifest.models.find((m) => m.id !== state.model.a).id;
    els.shell.dataset.compare = mode;
    press("compare", mode);
    refreshSelection();
  }

  function setLang(lang) {
    state.lang = lang;
    press("lang", lang);
    for (const trace of state.traces.values()) trace.pool = flickersFor(trace);
    renderTracks();
    renderInspector();
    updateStage();
  }

  // ---------- transport ----------

  function seekTo(ms) {
    state.currentMs = clamp(ms, 0, state.durationMs);
    if (Math.abs(els.video.currentTime * 1000 - state.currentMs) > 15) els.video.currentTime = state.currentMs / 1000;
    updateStage();
  }

  function reveal(ms) {
    const x = (ms / 1000) * state.pxPerSec, { clientWidth: w, scrollLeft: left } = els.scroll;
    if (x < left || x > left + w) els.scroll.scrollLeft = x - w * 0.3;
  }

  function jumpTo(ms) {
    seekTo(ms);
    reveal(state.currentMs);
  }

  function togglePlay() {
    if (els.video.paused) els.video.play().catch(() => {});
    else els.video.pause();
  }

  function startScrub(e) {
    if (e.button) return;
    state.scrubbing = true;
    const seek = (ev) => seekTo(((ev.clientX - els.content.getBoundingClientRect().left) / state.pxPerSec) * 1000);
    seek(e);
    const stop = () => {
      state.scrubbing = false;
      window.removeEventListener("pointermove", seek);
      window.removeEventListener("pointerup", stop);
      window.removeEventListener("pointercancel", stop);
    };
    window.addEventListener("pointermove", seek);
    window.addEventListener("pointerup", stop);
    window.addEventListener("pointercancel", stop);
  }

  function jumpFlicker(dir) {
    const pool = focusedTrace()?.pool;
    if (!pool?.length) return;
    const hit = dir > 0
      ? pool.find((f) => f.t_ms > state.currentMs + 40) || pool[0]
      : pool.findLast((f) => f.t_ms < state.currentMs - 40) || pool[pool.length - 1];
    jumpTo(hit.t_ms);
  }

  // Zooms around a fixed point: the pointer, or the playhead.
  function setZoom(pps, anchorX) {
    const x = anchorX ?? clamp((state.currentMs / 1000) * state.pxPerSec - els.scroll.scrollLeft, 0, els.scroll.clientWidth);
    const sec = (els.scroll.scrollLeft + x) / state.pxPerSec;
    state.pxPerSec = clamp(pps, ZOOM_MIN, ZOOM_MAX);
    layoutTracks();
    els.scroll.scrollLeft = sec * state.pxPerSec - x;
    updateStage();
  }

  function fitZoom() {
    setZoom(els.scroll.clientWidth / (state.durationMs / 1000));
    els.scroll.scrollLeft = 0;
  }

  function tick() {
    if (!els.video.paused && !state.scrubbing) {
      state.currentMs = Math.round(els.video.currentTime * 1000);
      updateStage();
    }
    requestAnimationFrame(tick);
  }

  function toggleDetails() {
    const open = els.shell.classList.toggle("details");
    $("btn-details").setAttribute("aria-expanded", String(open));
  }

  function wireControls() {
    const click = (id, fn) => $(id).addEventListener("click", fn);
    click("btn-play", togglePlay);
    click("btn-back5", () => jumpTo(state.currentMs - 5000));
    click("btn-fwd5", () => jumpTo(state.currentMs + 5000));
    click("btn-prev-flicker", () => jumpFlicker(-1));
    click("btn-next-flicker", () => jumpFlicker(1));
    click("btn-fit", fitZoom);
    click("btn-follow", (e) => {
      state.follow = !state.follow;
      e.currentTarget.setAttribute("aria-pressed", String(state.follow));
    });
    click("btn-details", toggleDetails);

    $("speed-select").addEventListener("change", (e) => {
      els.video.playbackRate = Number(e.target.value);
      e.target.blur();
    });
    els.zoom.addEventListener("input", () => setZoom(ZOOM_MIN * (ZOOM_MAX / ZOOM_MIN) ** (els.zoom.value / 100)));

    els.scroll.addEventListener("scroll", onScroll, { passive: true });
    els.scroll.addEventListener("wheel", (e) => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      const step = clamp(e.deltaY, -40, 40);
      setZoom(state.pxPerSec * Math.exp(-step * 0.008), e.clientX - els.scroll.getBoundingClientRect().left);
    }, { passive: false });
    els.headers.addEventListener("wheel", (e) => { els.scroll.scrollTop += e.deltaY; }, { passive: true });

    els.content.addEventListener("pointerdown", (e) => {
      const slot = slotOf(e.target.closest(".lane")?.dataset.model);
      if (slot && slot !== state.focus) { state.focus = slot; refreshSelection(); }
      startScrub(e);
    });
    els.headers.addEventListener("pointerdown", (e) => {
      const row = e.target.closest(".th");
      if (row) startTrackHeaderDrag(e, row);
    });
    els.headers.addEventListener("click", (e) => {
      if (performance.now() < suppressClickUntil) return;
      const id = e.target.closest("[data-model]")?.dataset.model;
      if (!id) return;
      if (e.target.closest("[data-remove]")) toggleTrack(id);
      else openMenu(slotOf(id) || id, e.target.closest(".th").querySelector(".th-main"));
    });

    // Slot-machine wheel morphs the single caption panel itself in Single mode, and each A/B card in Compare mode.
    const frameEl = document.querySelector(".frame");
    attachSlotWheel(frameEl, {
      slot: "a",
      overlayHost: $("cap-single"),
      enabled: () => state.compare === "single",
    });
    for (const cmp of all(".cmp")) {
      attachSlotWheel(cmp, { slot: cmp.dataset.slot });
    }
    click("btn-tracks", (e) => openMenu("tracks", e.currentTarget));
    els.menu.addEventListener("beforetoggle", (e) => {
      if (e.newState !== "closed") return;
      menuClosedAt = performance.now();
      document.activeElement.blur(); // hand the keyboard back to the transport
    });
    els.menu.addEventListener("click", (e) => {
      const id = e.target.closest("[data-pick]")?.dataset.pick;
      if (!id) return;
      if (menuKey !== "tracks") {
        els.menu.hidePopover();
        if (menuKey in state.model) state.focus = menuKey;
        return setModel(menuKey, id);
      }
      toggleTrack(id); // stays open, to add several
      fillMenu();
      els.menu.querySelector(`[data-pick="${id}"]`).focus();
    });
    els.menu.addEventListener("keydown", (e) => {
      const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
      if (e.key !== "Escape" && e.key !== "Tab") e.stopPropagation();
      if (!step) return;
      e.preventDefault();
      const rows = all("button:enabled", els.menu);
      rows[(rows.indexOf(document.activeElement) + step + rows.length) % rows.length].focus();
    });

    for (const root of [els.summary, $("strip")]) {
      root.addEventListener("click", (e) => {
        if (performance.now() < suppressClickUntil) return;
        const slot = e.target.closest("[data-slot]")?.dataset.slot;
        if (slot && slot !== state.focus) { state.focus = slot; refreshSelection(); }
      });
    }
    for (const body of [els.events, els.transcript]) {
      body.addEventListener("click", (e) => {
        const row = e.target.closest("[data-t]");
        if (row) jumpTo(Number(row.dataset.t));
      });
    }

    const playState = () => {
      const paused = els.video.paused;
      $("icon-play").toggleAttribute("hidden", !paused);
      $("icon-pause").toggleAttribute("hidden", paused);
      $("btn-play").title = paused ? "Play (Space)" : "Pause (Space)";
      $("btn-play").setAttribute("aria-label", paused ? "Play" : "Pause");
    };
    els.video.addEventListener("play", playState);
    els.video.addEventListener("pause", playState);
    els.video.addEventListener("click", () => {
      if (performance.now() < suppressClickUntil) return;
      togglePlay();
    });

    for (const b of all("button[data-lang]")) b.addEventListener("click", () => setLang(b.dataset.lang));
    for (const b of all("button[data-compare]")) b.addEventListener("click", () => setCompare(b.dataset.compare));
    for (const b of all("button[data-tab]")) b.addEventListener("click", () => {
      state.tab = b.dataset.tab;
      for (const t of all("button[data-tab]")) t.setAttribute("aria-selected", String(t === b));
      els.events.hidden = state.tab !== "events";
      els.transcript.hidden = state.tab !== "transcript";
      current?.classList.remove("current");
      current = null;
      highlightCurrent();
    });

    // Clicking a button leaves the keyboard with the transport shortcuts.
    document.addEventListener("mousedown", (e) => { if (e.target.closest("button")) e.preventDefault(); });

    window.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey || e.target.tagName === "SELECT") return;
      const key = e.key.toLowerCase();
      if (e.target.tagName === "INPUT" && key.startsWith("arrow")) return;
      const step = e.shiftKey ? 1000 : 100;
      const run = {
        " ": togglePlay, k: togglePlay,
        j: () => jumpTo(state.currentMs - 5000), l: () => jumpTo(state.currentMs + 5000),
        arrowleft: () => jumpTo(state.currentMs - step), arrowright: () => jumpTo(state.currentMs + step),
        "[": () => jumpFlicker(-1), "]": () => jumpFlicker(1), z: fitZoom, i: toggleDetails,
      }[key];
      if (!run) {
        const m = /^[1-9]$/.test(key) && state.manifest.models[key - 1];
        if (m) setModel(state.focus, m.id);
        return;
      }
      e.preventDefault();
      run();
    });

    new ResizeObserver(drawCanvases).observe(els.scroll);
    document.fonts.addEventListener("loadingdone", drawCanvases);
  }

  async function getJson(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url} returned ${r.status}`);
    return r.json();
  }

  async function init() {
    getJson("/api/me").then((me) => {
      if (me?.name) $("sign-out").title = `Sign out ${me.name}`;
    }).catch(() => {});

    const [manifest, waveform] = await Promise.all([getJson("/api/manifest"), getJson("/api/waveform")]);
    state.durationMs = manifest.duration_ms || 180000;
    const traces = await Promise.all(manifest.models.map((m) => getJson(`/api/trace/${encodeURIComponent(m.id)}`)));
    manifest.models.forEach((m, i) => state.traces.set(m.id, processTrace(traces[i])));
    state.manifest = manifest;
    state.waveform = waveform;
    $("clip-meta").textContent = manifest.clip_title;
    $("duration").textContent = fmtTime(state.durationMs);

    const q = new URLSearchParams(location.search);
    const known = (id) => (state.traces.has(id) ? id : null);
    state.model.a = known(q.get("a")) || manifest.models[0].id;
    state.model.b = known(q.get("b")) || (manifest.models[4] || manifest.models[1]).id;
    state.pxPerSec = clamp(Number(q.get("zoom")) || 44, ZOOM_MIN, ZOOM_MAX);
    wireControls();
    if (window.innerWidth <= 960) {
      els.shell.classList.remove("details");
      $("btn-details").setAttribute("aria-expanded", "false");
    }
    setLang(["both", "en", "ko"].includes(q.get("lang")) ? q.get("lang") : "both");
    setCompare(q.get("compare") === "ab" ? "ab" : "single");

    const t = Number(q.get("t"));
    if (t > 0) {
      seekTo(t);
      els.scroll.scrollLeft = (t / 1000) * state.pxPerSec - els.scroll.clientWidth * 0.25;
    }
    requestAnimationFrame(tick);
  }

  init().catch((err) => {
    $("clip-meta").textContent = `Could not load: ${err.message}`;
  });
})();
