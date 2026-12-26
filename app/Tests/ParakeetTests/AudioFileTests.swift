import AVFoundation
import Foundation
import Testing
@testable import ParakeetCore

@Suite("SystemAudioTap WAV reader")
struct AudioFileTests {
    @Test("Reads 16 kHz mono float32 WAV cleanly via AVAudioFile")
    func reads16kFloat32WAV() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("parakeet-test-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: url) }

        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000, channels: 1, interleaved: false)!
        let expected: [Float] = [0.0, 0.25, -0.5, 0.75, -1.0, 0.5]
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(expected.count))!
        buffer.frameLength = AVAudioFrameCount(expected.count)
        for (i, sample) in expected.enumerated() {
            buffer.floatChannelData![0][i] = sample
        }
        do {
            let file = try AVAudioFile(forWriting: url, settings: format.settings, commonFormat: .pcmFormatFloat32, interleaved: false)
            try file.write(from: buffer)
        }

        let pcm = try SystemAudioTap.readPCM16kFloat32(from: url)
        #expect(pcm.count == expected.count * MemoryLayout<Float>.size)
        let decoded = pcm.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        for (actual, exp) in zip(decoded, expected) {
            #expect(abs(actual - exp) < 1e-5)
        }
    }

    @Test("Resamples 44.1 kHz stereo WAV to 16 kHz mono float32")
    func resamplesStereoWAV() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("parakeet-test-44k-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: url) }

        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 44_100, channels: 2, interleaved: false)!
        let frameCount: AVAudioFrameCount = 4_410  // 0.1 s
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount)!
        buffer.frameLength = frameCount
        for i in 0..<Int(frameCount) {
            let v = sinf(2 * .pi * 440 * Float(i) / 44_100) * 0.5
            buffer.floatChannelData![0][i] = v
            buffer.floatChannelData![1][i] = v
        }
        do {
            let file = try AVAudioFile(forWriting: url, settings: [
                AVFormatIDKey: kAudioFormatLinearPCM,
                AVSampleRateKey: 44_100,
                AVNumberOfChannelsKey: 2,
                AVLinearPCMBitDepthKey: 16,
                AVLinearPCMIsFloatKey: false,
                AVLinearPCMIsBigEndianKey: false,
            ])
            try file.write(from: buffer)
        }

        let pcm = try SystemAudioTap.readPCM16kFloat32(from: url)
        let sampleCount = pcm.count / MemoryLayout<Float>.size
        // ~1600 samples for 0.1 s at 16 kHz (allow small resampler filter tail variance).
        #expect(sampleCount >= 1_550 && sampleCount <= 1_650)
    }

    @Test("Throws on missing file instead of crashing")
    func throwsOnMissingFile() {
        let missing = FileManager.default.temporaryDirectory.appendingPathComponent("nonexistent-\(UUID().uuidString).wav")
        #expect(throws: Error.self) {
            _ = try SystemAudioTap.readPCM16kFloat32(from: missing)
        }
    }
}
