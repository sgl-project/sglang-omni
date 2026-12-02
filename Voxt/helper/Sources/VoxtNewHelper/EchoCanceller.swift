import CWebRTCAEC
import VoxtNewHelperKit

/// WebRTC's echo canceller (AEC3) for one microphone recording, fed in
/// pairs: a block of the system's sound, then the microphone's block,
/// which it cancels in place (EchoFeed). Used from one queue only.
final class EchoCanceller {
    private let aec: OpaquePointer
    /// How late its output is, in samples (EchoFeed.latency).
    let latency: Int

    /// nil at a rate AEC3 does not take.
    init?(sampleRate: Int) {
        guard let aec = voxt_aec_new(Int32(sampleRate)) else { return nil }
        self.aec = aec
        latency = Int(voxt_aec_latency(aec))
    }

    deinit { voxt_aec_free(aec) }

    func process(reference: UnsafePointer<Float>, capture: UnsafeMutablePointer<Float>) {
        _ = voxt_aec_process(aec, reference, capture) // fails only for a stream config it was not built with
    }

    /// The echo's delay behind the reference it found, nil before it found one.
    var delayMs: Int? {
        let ms = voxt_aec_delay_ms(aec)
        return ms >= 0 ? Int(ms) : nil
    }
}
