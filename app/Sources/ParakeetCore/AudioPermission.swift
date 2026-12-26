import AppKit

/// The "system audio recording" permission. macOS has no public API to check
/// or request it, so this uses the TCC functions other audio apps use too
/// (after FineTune's AudioRecordingPermission).
public enum AudioPermission {
    public enum Status: Sendable { case unknown, allowed, denied }

    private nonisolated(unsafe) static let service = "kTCCServiceAudioCapture" as CFString
    private nonisolated(unsafe) static let tcc = dlopen("/System/Library/PrivateFrameworks/TCC.framework/Versions/A/TCC", RTLD_NOW)

    public static var status: Status {
        typealias Preflight = @convention(c) (CFString, CFDictionary?) -> Int
        guard let sym = dlsym(tcc, "TCCAccessPreflight") else { return .unknown }
        switch unsafeBitCast(sym, to: Preflight.self)(service, nil) {
        case 0: return .allowed
        case 1: return .denied
        default: return .unknown
        }
    }

    /// Shows the system prompt (only the first time; afterwards it just reports).
    public static func request(_ done: @escaping @MainActor @Sendable (Bool) -> Void) {
        typealias Request = @convention(c) (CFString, CFDictionary?, @escaping @Sendable (Bool) -> Void) -> Void
        guard let sym = dlsym(tcc, "TCCAccessRequest") else {
            DispatchQueue.main.async { MainActor.assumeIsolated { done(false) } }
            return
        }
        unsafeBitCast(sym, to: Request.self)(service, nil) { granted in
            DispatchQueue.main.async { MainActor.assumeIsolated { done(granted) } }
        }
    }

    public static func openSettings() {
        guard let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_AudioCapture") else { return }
        NSWorkspace.shared.open(url)
    }
}
