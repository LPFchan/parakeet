import Foundation
import os
import ParakeetCore

struct TraceEvent: Encodable, Sendable {
    let t_ms: Int
    let track: String
    let kind: String
    let text: String
    let locked: String
    let partial: String
    let pass_ms: Int?
    let audio_ms: Int?
    let translate_ms: Int?
}

struct TraceDocument: Encodable, Sendable {
    let model_id: String
    let model_label: String
    let category: String
    let mode: String
    let hardware: String
    let duration_ms: Int
    let wall_ms: Int
    let cpu_percent_core: Double
    let pass_count: Int
    let avg_pass_ms: Double?
    let max_pass_ms: Int?
    let events: [TraceEvent]
    let final_en_transcript: [String]
    let final_ko_transcript: [String]
}

/// Replicates Parakeet's `Translator` queue/draft/settle state machine faithfully,
/// delegating each `translate()` call to Apple's `TranslationSession` over the local bridge.
@MainActor
final class BridgeTranslator {
    let output = Captions()
    private let endpoint: URL
    private let onUpdate: (String, String, Int) -> Void
    private var queue: [(text: String, ends: Bool)] = []
    private var draft = ""
    private var lastPiece = Date()
    private var running = false
    private var idleContinuations: [CheckedContinuation<Void, Never>] = []

    init(endpoint: URL, onUpdate: @escaping (String, String, Int) -> Void) {
        self.endpoint = endpoint
        self.onUpdate = onUpdate
    }

    func translate(_ text: String, ends: Bool) {
        queue.append((text, ends))
        if !running {
            running = true
            Task { @MainActor in await self.drain() }
        }
    }

    func settle(after seconds: TimeInterval) {
        guard !draft.isEmpty, queue.isEmpty, !running, Date().timeIntervalSince(lastPiece) > seconds else { return }
        draft = ""
        let text = output.partial
        output.lock(text)
        onUpdate("final", text, 0)
    }

    func waitUntilIdle() async {
        if queue.isEmpty && !running { return }
        await withCheckedContinuation { cont in
            idleContinuations.append(cont)
        }
    }

    private func drain() async {
        while !queue.isEmpty {
            let (piece, ends) = queue.removeFirst()
            let combined = draft.isEmpty ? piece : draft + " " + piece
            let (translated, ms) = await Self.callBridge(endpoint: endpoint, text: combined)
            lastPiece = Date()
            if ends || combined.count > 400 {
                draft = ""
                output.lock(translated)
                onUpdate("final", translated, ms)
            } else {
                draft = combined
                output.update(translated)
                onUpdate("partial", translated, ms)
            }
        }
        running = false
        let waiting = idleContinuations
        idleContinuations.removeAll()
        for c in waiting { c.resume() }
    }

    nonisolated private static func callBridge(endpoint: URL, text: String) async -> (String, Int) {
        var req = URLRequest(url: endpoint)
        req.httpMethod = "POST"
        req.httpBody = Data(text.utf8)
        req.timeoutInterval = 15
        let t0 = CFAbsoluteTimeGetCurrent()
        do {
            let (data, _) = try await URLSession.shared.data(for: req)
            if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let translated = obj["translated"] as? String {
                let ms = (obj["ms"] as? Int) ?? Int((CFAbsoluteTimeGetCurrent() - t0) * 1000)
                return (translated, ms)
            }
        } catch {
            fputs("bridge translate error: \(error)\n", stderr)
        }
        return (text, Int((CFAbsoluteTimeGetCurrent() - t0) * 1000))
    }
}

struct Config {
    var wavPath = ""
    var outPath = ""
    var modelId = ""
    var modelLabel = ""
    var category = "streaming"
    var mode = "en+ko-apple"
    var hardware = "yeowoolmac (M4 Pro 24GB)"
    var engine = "nemotron"
    var workerExec = ""
    var workerArgs: [String] = []
    var primaryTrack = "en"
    var translateURL: URL? = nil
    var trailingSilenceSeconds = 3.5

    static func parse(_ args: [String]) -> Config {
        var c = Config()
        var i = 0
        while i < args.count {
            let a = args[i]
            func next() -> String {
                i += 1
                return i < args.count ? args[i] : ""
            }
            switch a {
            case "--wav": c.wavPath = next()
            case "--out": c.outPath = next()
            case "--model-id": c.modelId = next()
            case "--model-label": c.modelLabel = next()
            case "--category": c.category = next()
            case "--mode": c.mode = next()
            case "--hardware": c.hardware = next()
            case "--engine": c.engine = next()
            case "--worker": c.workerExec = next()
            case "--worker-arg": c.workerArgs.append(next())
            case "--track": c.primaryTrack = next()
            case "--translate-url":
                let s = next()
                if !s.isEmpty { c.translateURL = URL(string: s) }
            case "--trailing-silence":
                c.trailingSilenceSeconds = Double(next()) ?? 3.5
            default: break
            }
            i += 1
        }
        return c
    }
}

func cpuSeconds() -> Double {
    var usage = rusage()
    getrusage(RUSAGE_SELF, &usage)
    return Double(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec)
        + Double(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1e6
}

@MainActor
final class Runner {
    let config: Config
    let pcm: Data
    let primaryCaptions = Captions()
    let translator: BridgeTranslator?
    var events: [TraceEvent] = []
    var tStart = CFAbsoluteTimeGetCurrent()
    var started = false
    var engine: (any Engine)?
    var passMsList: [Int] = []
    let latestMeta = OSAllocatedUnfairLock<ExternalEventMeta?>(initialState: nil)
    var idleTimer: Timer?

    init(config: Config, pcm: Data) {
        self.config = config
        self.pcm = pcm
        if let url = config.translateURL, config.primaryTrack == "en" {
            var ref: Runner?
            let tr = BridgeTranslator(endpoint: url) { kind, text, ms in
                ref?.recordKo(kind: kind, text: text, translateMs: ms)
            }
            self.translator = tr
            ref = self
        } else {
            self.translator = nil
        }
    }

    private func nowMs() -> Int {
        guard started else { return 0 }
        return max(0, Int(((CFAbsoluteTimeGetCurrent() - tStart) * 1000.0).rounded()))
    }

    private func recordPrimary(kind: String, text: String, passMs: Int?, audioMs: Int?) {
        events.append(TraceEvent(
            t_ms: nowMs(),
            track: config.primaryTrack,
            kind: kind,
            text: text,
            locked: primaryCaptions.locked,
            partial: primaryCaptions.partial,
            pass_ms: passMs,
            audio_ms: audioMs,
            translate_ms: nil
        ))
    }

    private func recordKo(kind: String, text: String, translateMs: Int) {
        guard let translator else { return }
        events.append(TraceEvent(
            t_ms: nowMs(),
            track: "ko",
            kind: kind,
            text: text,
            locked: translator.output.locked,
            partial: translator.output.partial,
            pass_ms: nil,
            audio_ms: nil,
            translate_ms: translateMs
        ))
    }

    func start() {
        let metaLock = latestMeta
        let onEvent: @MainActor @Sendable (EngineEvent) -> Void = { [weak self] event in
            self?.handle(event)
        }
        switch config.engine {
        case "nemotron":
            engine = NemotronEngine(rehearseFirstLaunch: false, onEvent: onEvent)
        case "stdio":
            engine = StdioEngine(
                executable: config.workerExec,
                arguments: config.workerArgs,
                onMeta: { meta in metaLock.withLock { $0 = meta } },
                onEvent: onEvent
            )
        default:
            fputs("unknown engine: \(config.engine)\n", stderr)
            exit(2)
        }
    }

    private func handle(_ event: EngineEvent) {
        let meta = latestMeta.withLock { m -> ExternalEventMeta? in
            defer { m = nil }
            return m
        }
        if let pm = meta?.passMs { passMsList.append(pm) }

        switch event {
        case .downloading(let f):
            fputs(String(format: "[%@] downloading %.0f%%\n", config.modelId, f * 100), stderr)
        case .preparing:
            fputs("[\(config.modelId)] preparing...\n", stderr)
        case .ready:
            fputs("[\(config.modelId)] ready -> starting real-time playback (\(pcm.count / 4 / 16000)s)\n", stderr)
            tStart = CFAbsoluteTimeGetCurrent()
            started = true
            startIdleTimer()
            startFeed()
        case .partial(let text):
            primaryCaptions.update(text)
            recordPrimary(kind: "partial", text: text, passMs: meta?.passMs, audioMs: meta?.audioMs)
        case .fragment(let text):
            primaryCaptions.lock(text)
            recordPrimary(kind: "fragment", text: text, passMs: meta?.passMs, audioMs: meta?.audioMs)
            translator?.translate(text, ends: false)
        case .final(let text):
            primaryCaptions.lock(text)
            recordPrimary(kind: "final", text: text, passMs: meta?.passMs, audioMs: meta?.audioMs)
            translator?.translate(text, ends: true)
        case .exited(let reason):
            fputs("[\(config.modelId)] EXITED: \(reason)\n", stderr)
            exit(1)
        }
    }

    private func startIdleTimer() {
        idleTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self else { return }
                if self.primaryCaptions.partial.isEmpty {
                    self.translator?.settle(after: 2.0)
                }
                let shown: [Captions] = self.translator.map { [self.primaryCaptions, $0.output] } ?? [self.primaryCaptions]
                if shown.allSatisfy({ $0.idle > 6.0 }) && !shown.allSatisfy(\.isEmpty) {
                    if !self.primaryCaptions.isEmpty {
                        self.primaryCaptions.clear()
                        self.recordPrimary(kind: "clear", text: "", passMs: nil, audioMs: nil)
                    }
                    if let tr = self.translator, !tr.output.isEmpty {
                        tr.output.clear()
                        self.recordKo(kind: "clear", text: "", translateMs: 0)
                    }
                }
            }
        }
    }

    private func startFeed() {
        let pcm = self.pcm
        let engine = self.engine
        let trailingTicks = Int((config.trailingSilenceSeconds * 10.0).rounded())
        let cpu0 = cpuSeconds()
        let wall0 = CFAbsoluteTimeGetCurrent()

        Task.detached(priority: .userInitiated) { [weak self] in
            let stepBytes = 1600 * 4  // 100 ms of 16 kHz float32
            let totalChunks = (pcm.count + stepBytes - 1) / stepBytes
            let clock = ContinuousClock()
            let origin = clock.now

            for idx in 0..<totalChunks {
                let start = idx * stepBytes
                let end = min(start + stepBytes, pcm.count)
                engine?.send(pcm[start..<end])
                let nextTarget = origin.advanced(by: .milliseconds((idx + 1) * 100))
                let rem = clock.now.duration(to: nextTarget)
                if rem > .zero {
                    try? await clock.sleep(until: nextTarget)
                }
            }
            for t in 0..<trailingTicks {
                engine?.send(Data(count: stepBytes))
                let nextTarget = origin.advanced(by: .milliseconds((totalChunks + t + 1) * 100))
                let rem = clock.now.duration(to: nextTarget)
                if rem > .zero {
                    try? await clock.sleep(until: nextTarget)
                }
            }
            await engine?.finish()
            try? await Task.sleep(for: .milliseconds(300))
            let cpuDelta = cpuSeconds() - cpu0
            let wallDelta = CFAbsoluteTimeGetCurrent() - wall0
            await MainActor.run {
                Task { @MainActor in
                    await self?.finishAndWrite(cpuDelta: cpuDelta, wallDelta: wallDelta)
                }
            }
        }
    }

    private func finishAndWrite(cpuDelta: Double, wallDelta: Double) async {
        idleTimer?.invalidate()
        translator?.settle(after: 0)
        await translator?.waitUntilIdle()
        // Settle any remaining draft after queue drained
        translator?.settle(after: 0)

        let durationMs = Int((Double(pcm.count / 4) / 16.0).rounded())
        let avgPass: Double? = passMsList.isEmpty ? nil : Double(passMsList.reduce(0, +)) / Double(passMsList.count)
        let maxPass: Int? = passMsList.max()

        let doc = TraceDocument(
            model_id: config.modelId,
            model_label: config.modelLabel,
            category: config.category,
            mode: config.mode,
            hardware: config.hardware,
            duration_ms: durationMs,
            wall_ms: Int((wallDelta * 1000.0).rounded()),
            cpu_percent_core: (cpuDelta / max(wallDelta, 0.001)) * 100.0,
            pass_count: passMsList.count,
            avg_pass_ms: avgPass,
            max_pass_ms: maxPass,
            events: events,
            final_en_transcript: config.primaryTrack == "en" ? primaryCaptions.transcript : [],
            final_ko_transcript: config.primaryTrack == "ko" ? primaryCaptions.transcript : (translator?.output.transcript ?? [])
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        do {
            let data = try encoder.encode(doc)
            try data.write(to: URL(fileURLWithPath: config.outPath))
            fputs("[\(config.modelId)] WROTE \(config.outPath) (\(events.count) events, wall \(String(format: "%.1fs", wallDelta)))\n", stderr)
            exit(0)
        } catch {
            fputs("[\(config.modelId)] write error: \(error)\n", stderr)
            exit(1)
        }
    }
}

@main
struct ParakeetAuditionMain {
    static func main() {
        setvbuf(stderr, nil, _IOLBF, 0)
        let config = Config.parse(Array(CommandLine.arguments.dropFirst()))
        guard !config.wavPath.isEmpty, !config.outPath.isEmpty, !config.modelId.isEmpty else {
            fputs("usage: ParakeetAudition --wav <wav> --out <json> --model-id <id> --model-label <label> --engine <nemotron|stdio> ...\n", stderr)
            exit(2)
        }
        let pcm: Data
        do {
            pcm = try SystemAudioTap.readPCM16kFloat32(from: URL(fileURLWithPath: config.wavPath))
        } catch {
            fputs("can't read wav: \(error.localizedDescription)\n", stderr)
            exit(2)
        }
        MainActor.assumeIsolated {
            let runner = Runner(config: config, pcm: pcm)
            runner.start()
            withExtendedLifetime(runner) {
                RunLoop.main.run()
            }
        }
    }
}
