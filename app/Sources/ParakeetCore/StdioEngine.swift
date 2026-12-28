import Foundation
import os

public struct ExternalEventMeta: Sendable {
    public let passMs: Int?
    public let audioMs: Int?
    public let kind: String
    public let text: String
}

/// Bridges an external real-time STT worker process into Parakeet's `Engine` protocol.
/// Sends length-prefixed 16 kHz mono float32 PCM frames over stdin (0-byte frame = EOF)
/// and reads NDJSON events from stdout.
public final class StdioEngine: Engine {
    private struct State: Sendable {
        var process: Process?
        var stdinHandle: FileHandle?
        var finished = false
        var stopped = false
    }

    private let state = OSAllocatedUnfairLock(initialState: State())
    private let finishSem = DispatchSemaphore(value: 0)
    private let doneFlag = OSAllocatedUnfairLock(initialState: false)

    public init(
        executable: String,
        arguments: [String],
        environment: [String: String] = [:],
        onMeta: (@Sendable (ExternalEventMeta) -> Void)? = nil,
        onEvent: @escaping @MainActor @Sendable (EngineEvent) -> Void
    ) {
        let emit: @Sendable (EngineEvent) -> Void = { event in
            DispatchQueue.main.async { MainActor.assumeIsolated { onEvent(event) } }
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable)
        proc.arguments = arguments
        var env = ProcessInfo.processInfo.environment
        for (k, v) in environment { env[k] = v }
        proc.environment = env

        let inPipe = Pipe()
        let outPipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = FileHandle.standardError

        state.withLock {
            $0.process = proc
            $0.stdinHandle = inPipe.fileHandleForWriting
        }

        let signalDone: @Sendable () -> Void = { [doneFlag, finishSem] in
            let shouldSignal = doneFlag.withLock { flag -> Bool in
                if flag { return false }
                flag = true
                return true
            }
            if shouldSignal { finishSem.signal() }
        }

        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                try proc.run()
            } catch {
                emit(.exited("failed to launch worker: \(error.localizedDescription)"))
                signalDone()
                return
            }

            let outHandle = outPipe.fileHandleForReading
            var buf = Data()
            while true {
                let chunk = outHandle.availableData
                if chunk.isEmpty { break }
                buf.append(chunk)
                while let nl = buf.firstIndex(of: 0x0A) {
                    let lineData = buf[..<nl]
                    buf.removeSubrange(...nl)
                    guard !lineData.isEmpty,
                          let obj = try? JSONSerialization.jsonObject(with: lineData) as? [String: Any],
                          let type = obj["type"] as? String else { continue }
                    let text = obj["text"] as? String ?? ""
                    let passMs = obj["pass_ms"] as? Int
                    let audioMs = obj["audio_ms"] as? Int
                    onMeta?(ExternalEventMeta(passMs: passMs, audioMs: audioMs, kind: type, text: text))
                    switch type {
                    case "ready": emit(.ready)
                    case "partial": emit(.partial(text))
                    case "fragment": emit(.fragment(text))
                    case "final": emit(.final(text))
                    case "done":
                        signalDone()
                    case "exited":
                        emit(.exited(obj["reason"] as? String ?? text))
                        signalDone()
                    default:
                        break
                    }
                }
            }
            proc.waitUntilExit()
            let stopped = self?.state.withLock { $0.stopped } ?? true
            if !stopped && proc.terminationStatus != 0 {
                emit(.exited("worker exited with status \(proc.terminationStatus)"))
            }
            signalDone()
        }
    }

    public func send(_ pcm: Data) {
        guard !pcm.isEmpty else { return }
        let handle = state.withLock { $0.finished || $0.stopped ? nil : $0.stdinHandle }
        guard let handle else { return }
        var len = UInt32(pcm.count).littleEndian
        var frame = Data(bytes: &len, count: 4)
        frame.append(pcm)
        try? handle.write(contentsOf: frame)
    }

    public func stop() {
        let (proc, handle) = state.withLock { s -> (Process?, FileHandle?) in
            s.stopped = true
            defer { s.stdinHandle = nil }
            return (s.process, s.stdinHandle)
        }
        try? handle?.close()
        if let proc, proc.isRunning { proc.terminate() }
    }

    public func finish() async {
        let handle = state.withLock { s -> FileHandle? in
            if s.finished || s.stopped { return nil }
            s.finished = true
            defer { s.stdinHandle = nil }
            return s.stdinHandle
        }
        if let handle {
            var zero: UInt32 = 0
            try? handle.write(contentsOf: Data(bytes: &zero, count: 4))
            try? handle.close()
        }
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            DispatchQueue.global(qos: .userInitiated).async { [finishSem] in
                _ = finishSem.wait(timeout: .now() + .seconds(30))
                cont.resume()
            }
        }
    }
}
