import Foundation
import MLX
import MLXAudioCore
import MLXAudioSTT

/// Loads pre-scaled float16 activation steering vectors (552 per-pair tuned
/// directions + 19 pooled per-target fallbacks) packed into `manifest.json` +
/// `vectors.f16`.
final class SteerBank {
    private struct Manifest: Decodable {
        struct Entry: Decodable {
            let layers: [Int]
            let offset: Int
        }
        let count: Int
        let dim: Int
        let entries: [String: Entry]
    }

    private let data: MLXArray
    private let entries: [String: Manifest.Entry]

    init(directory: URL) throws {
        let manifestData = try Data(contentsOf: directory.appendingPathComponent("manifest.json"))
        let manifest = try JSONDecoder().decode(Manifest.self, from: manifestData)
        let raw = try Data(contentsOf: directory.appendingPathComponent("vectors.f16"))
        let values = raw.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
        self.data = MLXArray(values, [manifest.count, manifest.dim])
        self.entries = manifest.entries
    }

    /// Exact `(source, target)` steering vectors if available, else the pooled
    /// per-target fallback `"*-\(target)"`.
    func vectors(source: String?, target: String) -> [Int: MLXArray]? {
        let entry = source.flatMap { entries["\($0)-\(target)"] } ?? entries["*-\(target)"]
        guard let entry else { return nil }
        var out: [Int: MLXArray] = [:]
        out.reserveCapacity(entry.layers.count)
        for (idx, layer) in entry.layers.enumerated() {
            out[layer] = data[entry.offset + idx]
        }
        return out
    }
}

/// Two-level streaming cache for Qwen3-ASR's audio encoder:
/// 1. Completed 8-second (800 mel-frame) transformer windows — Qwen3-ASR has zero
///    cross-window attention, so completed windows never change.
/// 2. Completed 1-second (100 mel-frame) Conv2d chunks inside the current partial
///    window — Conv2d chunks are strictly independent, so each 1-second pass only
///    runs Conv2d on the newest ~1s chunk rather than re-running 0..8s.
final class AudioEncoderCache {
    private(set) var cachedWindows: [MLXArray] = []
    private var tailConvChunks: [MLXArray] = []

    func reset() {
        cachedWindows.removeAll(keepingCapacity: false)
        tailConvChunks.removeAll(keepingCapacity: false)
    }

    /// Encodes `audio` and returns `(completedWindows, tailFeatures)` so the decoder
    /// can also freeze KV-cache state for every completed 8-second window.
    func encodeSplit(_ model: Qwen3ASRModel, audio: [Float]) -> (completed: [MLXArray], tail: MLXArray?) {
        let mel = model.computeMelFrames(MLXArray(audio))
        let numFrames = mel.dim(0)
        let chunkSize = model.config.audioConfig.nWindow * 2      // 100 frames = 1.0 s
        let winFrames = model.config.audioConfig.nWindowInfer     // 800 frames = 8.0 s
        let chunksPerWin = max(1, winFrames / chunkSize)          // 8 chunks per window

        // 1. Promote completed 1s Conv2d chunks (with +2 frame centered-STFT safety margin).
        //    Whenever 8 Conv2d chunks accumulate, promote them into a frozen 8s window.
        while true {
            let baseFrames = cachedWindows.count * winFrames + tailConvChunks.count * chunkSize
            guard baseFrames + chunkSize + 2 <= numFrames else { break }
            let conv = model.encodeConvChunk(mel[baseFrames..<(baseFrames + chunkSize)])
            eval(conv)
            tailConvChunks.append(conv)
            if tailConvChunks.count == chunksPerWin {
                let winConv = concatenated(tailConvChunks, axis: 0)
                let winFeat = model.encodeTransformerWindow(winConv)
                eval(winFeat)
                cachedWindows.append(winFeat)
                tailConvChunks.removeAll(keepingCapacity: true)
            }
        }

        // 2. Encode only the uncached tail frames (typically <= 101 frames = 1-2 conv chunks).
        let convStart = cachedWindows.count * winFrames + tailConvChunks.count * chunkSize
        var allTailChunks = tailConvChunks
        var pos = convStart
        while pos < numFrames {
            let end = min(pos + chunkSize, numFrames)
            allTailChunks.append(model.encodeConvChunk(mel[pos..<end]))
            pos = end
        }
        guard !allTailChunks.isEmpty else {
            return (cachedWindows, nil)
        }

        // Group tail conv chunks by window boundary (8 chunks per window) for exact parity.
        var tailWindowFeats: [MLXArray] = []
        var idx = 0
        while idx < allTailChunks.count {
            let end = min(idx + chunksPerWin, allTailChunks.count)
            let winConv = (end - idx == 1) ? allTailChunks[idx] : concatenated(Array(allTailChunks[idx..<end]), axis: 0)
            tailWindowFeats.append(model.encodeTransformerWindow(winConv))
            idx = end
        }
        let tail = tailWindowFeats.count == 1 ? tailWindowFeats[0] : concatenated(tailWindowFeats, axis: 0)
        eval(tail)
        return (cachedWindows, tail)
    }

    func encode(_ model: Qwen3ASRModel, audio: [Float]) -> MLXArray {
        let (completed, tail) = encodeSplit(model, audio: audio)
        var parts = completed
        if let tail { parts.append(tail) }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
    }
}

/// Persistent decoder KV cache for the active utterance. Freezes `[promptPrefix, window_0, ...]`
/// so passes past 8s skip re-prefilling completed audio windows, and O(1)-trims back to the
/// frozen prefix between passes without reallocating KV buffers.
final class UtteranceKVCache {
    private var cache: [KVCache] = []
    private var frozenWindows = 0
    private var frozenLen = 0

    func reset() {
        cache.removeAll(keepingCapacity: false)
        frozenWindows = 0
        frozenLen = 0
    }

    /// Ensures `[prefixEmbeds, completedWindows...]` are populated in `cache` and rewinds
    /// the cache offset to `frozenLen` so the caller only prefills the uncached tail.
    func prepare(_ model: Qwen3ASRModel, prefixEmbeds: MLXArray,
                 completedWindows: [MLXArray]) -> [KVCache] {
        if cache.isEmpty {
            cache = model.makeCache()
            model.prefillPrefix(embeddings: prefixEmbeds, cache: cache)
            frozenLen = cache.first?.offset ?? 0
            frozenWindows = 0
            eval(cache.flatMap { $0.innerState() })
        } else {
            rewind(to: frozenLen)
        }
        if completedWindows.count > frozenWindows {
            let newSlices = Array(completedWindows[frozenWindows...])
            let newAudio = newSlices.count == 1 ? newSlices[0] : concatenated(newSlices, axis: 0)
            let audioEmbeds = newAudio.asType(prefixEmbeds.dtype).expandedDimensions(axis: 0)
            model.prefillPrefix(embeddings: audioEmbeds, cache: cache)
            frozenWindows = completedWindows.count
            frozenLen = cache.first?.offset ?? frozenLen
            eval(cache.flatMap { $0.innerState() })
        }
        return cache
    }

    func rewind(to targetOffset: Int) {
        for layerCache in cache {
            let excess = layerCache.offset - targetOffset
            if excess > 0 {
                _ = layerCache.trim(excess)
            }
        }
    }
}

/// Qwen3-ASR 1.7B (MLX on the GPU), streamed the way Qwen's own
/// toolkit does it: every second the whole utterance so far is transcribed
/// again, with the previous answer minus its last few tokens forced as the
/// start. Those forced tokens never change again, so sentences inside them
/// are locked as finals; the last few tokens show as a partial. A second
/// that adds no words ends the utterance.
///
/// Modes:
/// - `.transcribe` (`--engine qwen`): stock Qwen3-ASR 1.7B transcription.
/// - `.translateLoRA` (`--engine qwen-translate`): Qwen3-ASR with LoRA v014
///   merged in (4-bit text decoder, bf16 audio encoder), forced to start with
///   `language <Target><asr_text>`.
/// - `.steer` (`--engine qwen-steer`): stock base Qwen3-ASR 1.7B with
///   activation steering vectors added to text-decoder layers after
///   `<|audio_end|>` so it translates straight from audio with zero training.
final class QwenEngine: Engine {
    enum Mode {
        case transcribe
        case translateLoRA
        case steer
    }

    static let repo = "mlx-community/Qwen3-ASR-1.7B-8bit"
    /// The single-pass LoRA translation model: Qwen3-ASR 0.6B with LoRA v014 merged in
    /// (6-bit text decoder, 8-bit audio encoder, float16 elsewhere; 4-bit lost too much quality).
    static var translateModel: URL {
        if let env = ProcessInfo.processInfo.environment["PARAKEET_MODEL_DIR"], !env.isEmpty {
            return URL(fileURLWithPath: env)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/huggingface/hub/mlx-audio/local_Qwen3-ASR-0.6B-translate-v014-6bit-fp16-enc8")
    }
    /// Qwen3-ASR's own names for the 19 target languages.
    static let targets = ["ar": "Arabic", "zh": "Chinese", "nl": "Dutch", "en": "English", "fr": "French",
                          "de": "German", "hi": "Hindi", "id": "Indonesian", "it": "Italian", "ja": "Japanese",
                          "ko": "Korean", "pl": "Polish", "pt": "Portuguese", "ru": "Russian", "es": "Spanish",
                          "th": "Thai", "tr": "Turkish", "vi": "Vietnamese", "uk": "Ukrainian"]
    /// Maps Qwen3-ASR's detected language name (lowercased) to its 2-3 letter code.
    private static let sourceCodes: [String: String] = [
        "arabic": "ar", "cantonese": "yue", "chinese": "zh", "mandarin": "zh", "czech": "cs",
        "danish": "da", "dutch": "nl", "english": "en", "filipino": "fil", "finnish": "fi",
        "french": "fr", "german": "de", "greek": "el", "hindi": "hi", "hungarian": "hu",
        "indonesian": "id", "italian": "it", "japanese": "ja", "korean": "ko", "macedonian": "mk",
        "malay": "ms", "persian": "fa", "polish": "pl", "portuguese": "pt", "romanian": "ro",
        "russian": "ru", "spanish": "es", "swedish": "sv", "thai": "th", "turkish": "tr",
        "vietnamese": "vi",
    ]
    private static let chunk = 16_000             // 1 s of new audio per pass, at least
    private static let rollback = 5               // tokens re-decoded each pass (Qwen's unfixed_token_num)
    private static let freshPasses = 2            // passes before the answer is reused (unfixed_chunk_num)
    private static let longest = 30 * 16_000      // an utterance is cut here regardless
    private static let settle = 3 * 16_000        // translating: nothing is kept before this much audio
    private static let eos: Set<Int> = [151645, 151643]
    private static let profile = ProcessInfo.processInfo.environment["PARAKEET_PROFILE"] == "1"

    private let lock = NSLock()
    private let mode: Mode
    private var incoming: [Float] = []
    private var task: Task<Void, Never>?
    private var _targetCode: String?

    /// ISO language code to translate into ("ko", "en", ...), or nil to transcribe.
    /// A change starts a fresh utterance.
    var targetCode: String? {
        get { lock.withLock { _targetCode } }
        set {
            lock.withLock {
                guard _targetCode != newValue else { return }
                _targetCode = newValue
                incoming.removeAll(keepingCapacity: true)
            }
        }
    }

    private static func steerDirectory() -> URL? {
        if let env = ProcessInfo.processInfo.environment["PARAKEET_STEER_DIR"], !env.isEmpty {
            return URL(fileURLWithPath: env)
        }
        return Bundle.main.resourceURL?.appendingPathComponent("steer")
    }

    /// `rehearseFirstLaunch` plays a fake model download and the first-time
    /// preparation pause before loading the real (cached) model.
    init(rehearseFirstLaunch: Bool = false, mode: Mode = .transcribe, targetCode: String? = nil,
         onEvent: @escaping (EngineEvent) -> Void) {
        self.mode = mode
        self._targetCode = targetCode
        let emit = { (event: EngineEvent) in DispatchQueue.main.async { onEvent(event) } }
        task = Task.detached(priority: .userInitiated) { [weak self] in
            do {
                if rehearseFirstLaunch {
                    for percent in 0...100 {
                        emit(.downloading(Double(percent) / 100))
                        try await Task.sleep(for: .milliseconds(100))
                    }
                }
                // mlx-audio-swift reports no download progress; the first
                // load shows "preparing" through the ~2 GB download.
                emit(.preparing)
                let steerBank: SteerBank?
                if mode == .steer {
                    guard let dir = Self.steerDirectory() else {
                        throw CocoaError(.fileNoSuchFile)
                    }
                    steerBank = try SteerBank(directory: dir)
                } else {
                    steerBank = nil
                }
                let model = mode == .translateLoRA
                    ? try await Qwen3ASRModel.fromModelDirectory(Self.translateModel)
                    : try await Qwen3ASRModel.fromPretrained(Self.repo)
                emit(.ready)
                try await self?.run(model, steerBank: steerBank, emit: emit)
            } catch is CancellationError {
            } catch {
                emit(.exited(error.localizedDescription))
            }
        }
    }

    func send(_ pcm: Data) {
        let samples = pcm.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        lock.withLock { incoming.append(contentsOf: samples.map { $0.isFinite ? min(1, max(-1, $0)) : 0 }) }
    }

    func stop() { task?.cancel() }

    private func run(_ model: Qwen3ASRModel, steerBank: SteerBank?,
                     emit: @escaping (EngineEvent) -> Void) async throws {
        guard let tokenizer = model.tokenizer else { throw CocoaError(.fileReadCorruptFile) }
        // Pre-encode constant prompt framing once so passes never call BPE encode or scan audio_pad.
        let prefixIdsArr = tokenizer.encode(text: "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>").map(Int32.init)
        let suffixIdsArr = tokenizer.encode(text: "<|audio_end|><|im_end|>\n<|im_start|>assistant\n").map(Int32.init)
        let promptPrefix = MLXArray(prefixIdsArr).expandedDimensions(axis: 0)
        let promptPrefixEmbeds = model.embedTextTokens(promptPrefix)
        eval(promptPrefixEmbeds)
        let text = { (tokens: ArraySlice<Int>) in Self.transcript(tokenizer.decode(tokens: Array(tokens))) }
        let audioCache = AudioEncoderCache()
        let kvCache = UtteranceKVCache()

        // Warm up Metal shader pipelines once on a tiny dummy pass so the first real utterance
        // doesn't pay the ~1.5s first-pass JIT compile stall.
        do {
            let warmAudio = [Float](repeating: 0, count: 3200)
            _ = Self.decode(model, audio: warmAudio, audioCache: audioCache, kvCache: kvCache,
                            promptPrefixEmbeds: promptPrefixEmbeds, suffixBase: suffixIdsArr,
                            after: [], contentPrefix: [], draft: [], limit: 1, steering: nil, suppressProfile: true)
            audioCache.reset()
            kvCache.reset()
            Memory.clearCache()
        }

        let asrTextId = tokenizer.encode(text: "<asr_text>").first
        let langPrefix: ([Int]) -> [Int] = { toks in
            guard let id = asrTextId, let idx = toks.firstIndex(of: id) else { return [] }
            return Array(toks[...idx])
        }
        var pending: [Float] = []
        var audio: [Float] = []   // the utterance so far
        var tokens: [Int] = []    // its answer, language tag included
        var passes = 0
        var stalePasses = 0       // consecutive unchanged passes (prevents 1s breath-pause cuts)
        var committed = 0         // characters of the answer already locked in
        var shown = ""
        var translatingCode: String? = nil
        var tag: [Int] = []       // `language <Target><asr_text>`, forced at the start of every answer
        var agreed: [Int] = []    // translating: answer tokens two passes in a row agreed on
        var prevAutoLang: [Int] = [] // transcribing: last pass's `language <X><asr_text>` prefix
        var autoLangLocked = false   // transcribing: only lock `forced` once 2 passes agree on language tag
        var detectedSource: String? = nil  // steer mode: detected spoken language code for this utterance

        func resetUtterance() {
            audio = []; tokens = []; passes = 0; stalePasses = 0; committed = 0; shown = ""; agreed = []
            prevAutoLang = []; autoLangLocked = false
            detectedSource = nil
            audioCache.reset()
            kvCache.reset()
            Memory.clearCache()
        }

        while !Task.isCancelled {
            let (samples, requestedCode) = lock.withLock { () -> ([Float], String?) in
                defer { incoming.removeAll(keepingCapacity: true) }
                return (incoming, _targetCode)
            }
            if requestedCode != translatingCode {
                resetUtterance()
                pending.removeAll(keepingCapacity: true)
                translatingCode = requestedCode
                tag = translatingCode
                    .flatMap { Self.targets[$0] }
                    .map { tokenizer.encode(text: "language \($0)<asr_text>") } ?? []
            }
            pending += samples
            guard pending.count >= Self.chunk else {
                try await Task.sleep(for: .milliseconds(20))
                continue
            }
            // A pass that fell behind takes every whole second waiting.
            let taken = pending.count / Self.chunk * Self.chunk
            let chunk = pending.prefix(taken)
            pending.removeFirst(taken)
            // Digital silence between utterances: skip the model.
            if audio.isEmpty, !chunk.contains(where: { abs($0) > 1e-4 }) { continue }
            audio += chunk

            let before = text(tokens[...])
            let stable: [Int]  // the part of the answer fixed for the rest of the utterance
            let limit = min(96, max(28, (audio.count / 16_000) * 6 + 20))
            if tag.isEmpty {
                // In translate-capable models, forcing a wrong `language <X><asr_text>` tag
                // guessed on 1-2s of audio turns Translate=Off into accidental translation!
                // Only lock `forced` once >= 3s of audio has arrived AND two consecutive
                // passes agreed on the same language tag.
                let canForce = mode == .translateLoRA
                    ? (autoLangLocked && passes >= Self.freshPasses && audio.count >= Self.settle)
                    : (passes >= Self.freshPasses)
                let forced = canForce ? Array(tokens.dropLast(Self.rollback)) : []
                let draft = tokens.count > forced.count ? Array(tokens[forced.count...]) : []
                tokens = forced + Self.decode(model, audio: audio, audioCache: audioCache, kvCache: kvCache,
                                              promptPrefixEmbeds: promptPrefixEmbeds, suffixBase: suffixIdsArr,
                                              after: forced, contentPrefix: forced, draft: draft,
                                              limit: min(64, limit), steering: nil)
                let curLang = langPrefix(tokens)
                if !curLang.isEmpty, curLang == prevAutoLang, audio.count >= Self.settle {
                    autoLangLocked = true
                }
                prevAutoLang = curLang
                passes += 1
                let canLock = mode == .translateLoRA ? autoLangLocked : (passes > Self.freshPasses)
                stable = canLock ? Array(tokens.dropLast(Self.rollback)) : []
            } else {
                var activeSteering: [Int: MLXArray]? = nil
                if mode == .steer, let tgt = translatingCode {
                    // Detect spoken source language on pass 0 and confirm on pass 1 (2s of audio),
                    // before any translated words are committed at settle (3s).
                    if passes < 2 || detectedSource == nil {
                        if let src = Self.detectSourceLanguage(model, audio: audio, audioCache: audioCache,
                                                               promptPrefix: promptPrefix, suffixBase: suffixIdsArr) {
                            detectedSource = src
                        }
                    }
                    // Speaking the target language already → clean unsteered transcription.
                    if detectedSource != tgt {
                        activeSteering = steerBank?.vectors(source: detectedSource, target: tgt)
                    }
                }
                // Translating: the word order shifts as more audio comes in, so a token is
                // kept only once two passes in a row agree on it (and not in the first few
                // seconds); everything after it is translated afresh each pass.
                // Pass the previous un-agreed tail as an exact-verification speculative draft:
                // matching tokens are accepted in the single prefill pass with zero quality change.
                let forced = tag + agreed
                let draft = tokens.count > forced.count ? Array(tokens[forced.count...]) : []
                let hypothesis = forced + Self.decode(model, audio: audio, audioCache: audioCache, kvCache: kvCache,
                                                      promptPrefixEmbeds: promptPrefixEmbeds, suffixBase: suffixIdsArr,
                                                      after: forced, contentPrefix: agreed, draft: draft,
                                                      limit: limit, steering: activeSteering)
                if audio.count >= Self.settle {
                    var n = forced.count
                    while n < min(hypothesis.count, tokens.count), hypothesis[n] == tokens[n] { n += 1 }
                    agreed = Array(hypothesis[tag.count..<n])
                }
                tokens = hypothesis
                passes += 1
                stable = agreed.isEmpty ? [] : tag + agreed
            }
            guard targetCode == translatingCode else { continue }
            let all = text(tokens[...])

            // Lock the finished sentences of the fixed part.
            if !stable.isEmpty {
                let fixed = text(stable[...]).dropFirst(committed)
                if let end = Self.lastSentenceEnd(in: fixed) {
                    emit(Self.locked(fixed[..<end].trimmingCharacters(in: .whitespaces)))
                    committed += fixed.distance(from: fixed.startIndex, to: end)
                }
            }

            if passes > 1, !all.isEmpty, all == before {
                stalePasses += 1
            } else {
                stalePasses = 0
            }
            // Wait for 2 consecutive unchanged passes (~2s real pause) before cutting an utterance,
            // so a 0.5-1s mid-sentence breath pause ("...is simultaneously [beat] saying that...")
            // doesn't prematurely lock a tentative period and capitalize the next clause.
            // Near the 30s cap (>=25s), cut cleanly on a 1s pause if we're at sentence punctuation.
            let nearLimitSentenceEnd = audio.count >= 25 * 16_000 && stalePasses >= 1
                && (all.last.map { ".?!。？！".contains($0) } == true)
            if passes > 1, stalePasses >= 2 || nearLimitSentenceEnd || audio.count >= Self.longest {
                let rest = String(all.dropFirst(committed)).trimmingCharacters(in: .whitespaces)
                if !rest.isEmpty { emit(Self.locked(rest)) }
                resetUtterance()
            } else if all.isEmpty, audio.count >= 5 * 16_000 {
                resetUtterance()  // sound but no speech
            } else {
                let now = String(all.dropFirst(committed)).trimmingCharacters(in: .whitespaces)
                if now != shown {
                    shown = now
                    emit(.partial(now))
                }
            }
        }
    }

    /// Runs a tiny unsteered 6-token decode to read `language <Name>` from Qwen3-ASR.
    private static func detectSourceLanguage(_ model: Qwen3ASRModel, audio: [Float],
                                             audioCache: AudioEncoderCache,
                                             promptPrefix: MLXArray, suffixBase: [Int32]) -> String? {
        guard let tokenizer = model.tokenizer else { return nil }
        model.setSteering(nil)
        let audioFeatures = audioCache.encode(model, audio: audio)
        let suffixIds = MLXArray(suffixBase).expandedDimensions(axis: 0)
        let cache = model.makeCache()
        var logits = model.prefillWithAudioFeatures(prefixIds: promptPrefix, audioFeatures: audioFeatures,
                                                    suffixIds: suffixIds, cache: cache)
        var out: [Int] = []
        for _ in 0..<6 {
            let next = logits[0..., -1, 0...].argMax(axis: -1).item(Int.self)
            if eos.contains(next) { break }
            out.append(next)
            let decoded = tokenizer.decode(tokens: out)
            if decoded.contains("<asr_text>") { break }
            logits = model(inputIds: MLXArray([Int32(next)]).expandedDimensions(axis: 0), cache: cache)
        }
        let decoded = tokenizer.decode(tokens: out)
        guard let range = decoded.range(of: #"language\s+([A-Za-z]+)"#, options: .regularExpression) else {
            return nil
        }
        let name = decoded[range].split(whereSeparator: \.isWhitespace).last.map(String.init)?.lowercased() ?? ""
        return sourceCodes[name]
    }

    /// Exact greedy decode for `audio`, continuing from `forced`, using:
    /// 1. 1s Conv2d + 8s transformer window caching (`AudioEncoderCache`).
    /// 2. Persistent utterance prefix KV caching (`UtteranceKVCache`).
    /// 3. Lossless previous-pass self-speculative verification (`draft`): verifies all
    ///    previous-pass tail tokens in the single prefill pass and rewinds KV cache to the
    ///    first mismatch, producing bit-identical greedy output with far fewer decode steps.
    /// 4. True 1-step `asyncEval` pipelining for any remaining new tokens.
    private static func decode(_ model: Qwen3ASRModel, audio: [Float],
                               audioCache: AudioEncoderCache, kvCache: UtteranceKVCache,
                               promptPrefixEmbeds: MLXArray, suffixBase: [Int32],
                               after forced: [Int], contentPrefix: [Int], draft rawDraft: [Int], limit: Int = 64,
                               steering: [Int: MLXArray]? = nil,
                               suppressProfile: Bool = false) -> [Int] {
        defer { model.setSteering(nil) }
        let doProfile = profile && !suppressProfile
        let t0 = doProfile ? CFAbsoluteTimeGetCurrent() : 0
        let (completedWindows, tailFeatures) = audioCache.encodeSplit(model, audio: audio)
        let tEnc = doProfile ? CFAbsoluteTimeGetCurrent() : 0

        let cache = kvCache.prepare(model, prefixEmbeds: promptPrefixEmbeds, completedWindows: completedWindows)
        if let steering, !steering.isEmpty {
            let totalAudioTokens = completedWindows.reduce(0) { $0 + $1.dim(0) } + (tailFeatures?.dim(0) ?? 0)
            let audioEndPos = promptPrefixEmbeds.dim(1) + totalAudioTokens
            model.setSteering(steering, startIndex: audioEndPos + 1)
        } else {
            model.setSteering(nil)
        }

        // Cap draft length to `limit` and verify `[forced, draft]` in one prefill pass.
        let draft = rawDraft.count > limit ? Array(rawDraft.prefix(limit)) : rawDraft
        var suffixTokens = suffixBase
        if !forced.isEmpty { suffixTokens.append(contentsOf: forced.map(Int32.init)) }
        if !draft.isEmpty { suffixTokens.append(contentsOf: draft.map(Int32.init)) }
        let suffixIds = MLXArray(suffixTokens).expandedDimensions(axis: 0)

        let logits = model.prefillTailLogits(audioTail: tailFeatures, suffixIds: suffixIds,
                                             cache: cache, tailLogitCount: draft.count + 1)
        let predArr = logits[0, 0..., 0...].argMax(axis: -1).asType(.int32)
        let predIds = predArr.asArray(Int32.self)
        let tPrefill = doProfile ? CFAbsoluteTimeGetCurrent() : 0

        var out: [Int] = []
        out.reserveCapacity(limit)

        // Verify draft tokens sequentially against exact greedy predictions.
        var matched = 0
        var firstNewToken: Int? = nil
        var stoppedEarly = false
        for i in 0..<draft.count {
            let pred = Int(predIds[i])
            if pred == draft[i] {
                if eos.contains(pred) {
                    stoppedEarly = true
                    break
                }
                out.append(pred)
                matched += 1
                if out.count >= 24 && Set(out.suffix(24)).count <= 3 {
                    stoppedEarly = true
                    break
                }
                if let trimmed = trimRepeatingCycle(prefix: contentPrefix, out: out) {
                    out = trimmed
                    stoppedEarly = true
                    break
                }
            } else {
                // Rewind KV cache to drop the unaccepted suffix `draft[i..<draft.count]`.
                let excess = draft.count - i
                for c in cache { _ = c.trim(excess) }
                firstNewToken = pred
                break
            }
        }
        if !stoppedEarly && firstNewToken == nil {
            // Every draft token matched! `predIds[draft.count]` is the next greedy token.
            firstNewToken = Int(predIds[draft.count])
        }

        var arSteps = 0
        if !stoppedEarly, let firstTok = firstNewToken, !eos.contains(firstTok), out.count < limit {
            out.append(firstTok)
            var hitStop = (out.count >= 24 && Set(out.suffix(24)).count <= 3)
            if !hitStop, let trimmed = trimRepeatingCycle(prefix: contentPrefix, out: out) {
                out = trimmed
                hitStop = true
            }
            if !hitStop && out.count < limit {
                // Feed `firstTok` into KV cache and start 1-step pipelined autoregressive decode.
                let seedLogits = model(inputIds: MLXArray([Int32(firstTok)]).reshaped(1, 1), cache: cache)
                var currentToken = seedLogits[0..., -1, 0...].argMax(axis: -1).asType(.int32)
                asyncEval(currentToken)
                arSteps += 1

                while out.count < limit {
                    let nextToken: MLXArray?
                    if out.count + 1 < limit {
                        let nextLogits = model(inputIds: currentToken.reshaped(1, 1), cache: cache)
                        let nt = nextLogits[0..., -1, 0...].argMax(axis: -1).asType(.int32)
                        asyncEval(nt)
                        nextToken = nt
                    } else {
                        nextToken = nil
                    }

                    let next = Int(currentToken.item(Int32.self))
                    if eos.contains(next) { break }
                    out.append(next)
                    if out.count >= 24 && Set(out.suffix(24)).count <= 3 { break }
                    if let trimmed = trimRepeatingCycle(prefix: contentPrefix, out: out) {
                        out = trimmed
                        break
                    }
                    guard let nt = nextToken else { break }
                    currentToken = nt
                    arSteps += 1
                }
            }
        }

        if doProfile {
            let tEnd = CFAbsoluteTimeGetCurrent()
            let encMs = (tEnc - t0) * 1000
            let preMs = (tPrefill - tEnc) * 1000
            let decMs = (tEnd - tPrefill) * 1000
            let totMs = (tEnd - t0) * 1000
            let tps = (decMs > 0 && arSteps > 0) ? Double(arSteps) / (decMs / 1000.0) : 0
            print(String(format: "  [prof %.1fs aud] total=%.0fms (enc=%.0fms pre=%.0fms dec=%.0fms) toks=%d (draft=%d/%d ar=%d %.1f tok/s)",
                         Double(audio.count) / 16000.0, totMs, encMs, preMs, decMs, out.count, matched, draft.count, arSteps, tps))
        }
        return out
    }

    /// Detects a short (2–4 token, 4x), medium (5–7 token, 3x), or long clause
    /// (8–48 token, 2x) repeating consecutively at the end of `prefix + out`,
    /// including repeats that straddle the `agreed`/`out` boundary, and trims
    /// the extra copies from `out`.
    private static func trimRepeatingCycle(prefix: [Int], out: [Int]) -> [Int]? {
        let full = prefix.isEmpty ? out : (prefix.suffix(96) + out)
        let n = full.count
        let maxK = min(48, n / 2)
        guard maxK >= 2 else { return nil }
        for k in 2...maxK {
            let reps = k <= 4 ? 4 : (k <= 7 ? 3 : 2)
            guard n >= reps * k else { continue }
            let a = full[(n - k)..<n]
            var matched = true
            for r in 2...reps {
                if full[(n - r * k)..<(n - (r - 1) * k)] != a {
                    matched = false
                    break
                }
            }
            if matched {
                let drop = min(out.count, (reps - 1) * k)
                return Array(out.dropLast(drop))
            }
        }
        return nil
    }

    /// The answer without its leading "language <Name><asr_text>" (also
    /// while that is still being generated) and without a character whose
    /// bytes are split across tokens (U+FFFD until its last byte).
    private static func transcript(_ decoded: String) -> String {
        var text = decoded
        if let tag = text.range(of: #"^\s*language\s+[^<\s]*\s*<asr_text>"#, options: .regularExpression) {
            text = String(text[tag.upperBound...])
        } else if text.range(of: #"^\s*language(\s+[^<\s]*)?\s*(<[a-z_]*)?$"#, options: .regularExpression) != nil {
            text = ""
        }
        return text.replacingOccurrences(of: "\u{FFFD}", with: "").trimmingCharacters(in: .whitespaces)
    }

    private static func locked(_ text: String) -> EngineEvent {
        text.last.map { ".?!。？！".contains($0) } == true ? .final(text) : .fragment(text)
    }

    /// Just past the last sentence end followed by more text ("fast. The",
    /// not "3.5"), or a CJK sentence end anywhere.
    private static func lastSentenceEnd(in text: Substring) -> String.Index? {
        for mark in text.indices.reversed() where ".?!。？！".contains(text[mark]) {
            let after = text.index(after: mark)
            if "。？！".contains(text[mark]) { return after }
            if after < text.endIndex, text[after] == " " { return after }
        }
        return nil
    }
}
