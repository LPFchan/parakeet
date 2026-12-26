import AVFoundation
import FluidAudio
import Foundation
import os

/// Parakeet Ultra (AsrModelVersion.ultra) through FluidAudio's
/// SlidingWindowAsrManager: overlapping 15 s windows of the offline TDT
/// model instead of Nemotron's cache-aware streaming. Confirmed window text
/// arrives whole, so this shows window text so far as a partial and locks
/// each confirmed window as one final/fragment. Used by the "--engine ultra"
/// debug build.
public final class UltraEngine: Engine {
    private let task = OSAllocatedUnfairLock<Task<Void, Never>?>(initialState: nil)
    private let feed = Feed()

    /// rehearsesFirstLaunch plays a fake model download and the first-time
    /// preparation pause before loading the real (cached) model.
    public init(rehearseFirstLaunch: Bool = false, onEvent: @escaping @MainActor @Sendable (EngineEvent) -> Void) {
        let emit: @Sendable (EngineEvent) -> Void = { event in
            DispatchQueue.main.async { MainActor.assumeIsolated { onEvent(event) } }
        }
        let work = Task.detached(priority: .userInitiated) { [feed] in
            do {
                if rehearseFirstLaunch {
                    for percent in 0...100 {
                        emit(.downloading(Double(percent) / 100))
                        try await Task.sleep(for: .milliseconds(100))
                    }
                }
                let models = try await AsrModels.downloadAndLoad(
                    version: .ultra,
                    progressHandler: { emit(.downloading($0.fractionCompleted)) })
                emit(.preparing)
                if rehearseFirstLaunch { try await Task.sleep(for: .seconds(10)) }
                // 2+6+2 s windows: chunks confirm twice as often as the 11 s
                // default while each decode still sees 10 s of audio.
                let asr = SlidingWindowAsrManager(config: SlidingWindowAsrConfig(chunkSeconds: 6.0))
                try await asr.loadModels(models)
                try await asr.startStreaming(source: .system)
                try Task.checkCancellation()
                feed.attach(asr)
                emit(.ready)

                var shown = ""
                for await update in await asr.transcriptionUpdates {
                    if Task.isCancelled { return }
                    if update.isConfirmed {
                        let text = update.text.trimmingCharacters(in: .whitespaces)
                        shown = ""
                        guard !text.isEmpty else { continue }
                        emit(Self.locked(text))
                    } else {
                        // A window's text is only its own few seconds; the running
                        // unconfirmed tail reads as one continuous partial.
                        let tail = await asr.volatileTranscript.trimmingCharacters(in: .whitespaces)
                        if tail != shown {
                            shown = tail
                            emit(.partial(tail))
                        }
                    }
                }
            } catch is CancellationError {
            } catch {
                emit(.exited(error.localizedDescription))
            }
        }
        task.withLock { $0 = work }
    }

    public func send(_ pcm: Data) {
        feed.send(pcm)
    }

    public func stop() {
        task.withLock { $0 }?.cancel()
        feed.stop()
    }

    /// Flushes audio still buffered by the sliding window (up to a full chunk,
    /// 11 s) so the bench hears the end of the clip.
    public func finish() async {
        await feed.finish()
    }

    private static func locked(_ text: String) -> EngineEvent {
        text.last.map { ".?!。？！".contains($0) } == true ? .final(text) : .fragment(text)
    }

    /// Hands audio chunks to the sliding-window manager in strict FIFO order
    /// via an AsyncStream consumer task; chunks arriving before the model is
    /// ready are dropped.
    private final class Feed: Sendable {
        private struct State: Sendable {
            var asr: SlidingWindowAsrManager?
            var continuation: AsyncStream<Data>.Continuation?
            var consumer: Task<Void, Never>?
            var stopped = false
        }

        private let state = OSAllocatedUnfairLock(initialState: State())

        func attach(_ asr: SlidingWindowAsrManager) {
            let (stream, continuation) = AsyncStream<Data>.makeStream()
            let consumer = Task.detached(priority: .userInitiated) {
                guard let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000, channels: 1, interleaved: false) else {
                    return
                }
                for await pcm in stream {
                    if Task.isCancelled { break }
                    let count = pcm.count / MemoryLayout<Float>.size
                    guard count > 0,
                          let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)) else { continue }
                    buffer.frameLength = AVAudioFrameCount(count)
                    pcm.withUnsafeBytes { raw in
                        guard let base = raw.bindMemory(to: Float.self).baseAddress else { return }
                        buffer.floatChannelData?[0].update(from: base, count: count)
                    }
                    await asr.streamAudio(buffer)
                }
            }
            let alreadyStopped = state.withLock { s -> Bool in
                if s.stopped { return true }
                s.asr = asr
                s.continuation = continuation
                s.consumer = consumer
                return false
            }
            if alreadyStopped {
                continuation.finish()
                consumer.cancel()
            }
        }

        func send(_ pcm: Data) {
            let continuation = state.withLock { $0.continuation }
            continuation?.yield(pcm)
        }

        func stop() {
            let (continuation, consumer) = state.withLock { s -> (AsyncStream<Data>.Continuation?, Task<Void, Never>?) in
                s.stopped = true
                defer { s.continuation = nil; s.consumer = nil }
                return (s.continuation, s.consumer)
            }
            continuation?.finish()
            consumer?.cancel()
        }

        func finish() async {
            let (asr, continuation, consumer) = state.withLock { s -> (SlidingWindowAsrManager?, AsyncStream<Data>.Continuation?, Task<Void, Never>?) in
                defer { s.continuation = nil; s.consumer = nil }
                return (s.asr, s.continuation, s.consumer)
            }
            continuation?.finish()
            await consumer?.value
            if let asr { _ = try? await asr.finish() }
        }
    }
}
