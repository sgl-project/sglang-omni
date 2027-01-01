import Foundation

/// Fail-open pre-send dead-mic / digital-silence gate (model-agnostic).
///
/// Hard-drops only buffers that are digitally silent across the entire capture
/// (e.g., muted microphone or Bluetooth handoff zero-filled frames: peak < -55 dBFS
/// AND RMS < -65 dBFS). Soft whispers (~-50 dBFS) and noisy environments (KTV,
/// subway) always pass through without false drops.
public enum AudioSilenceGate {
    /// -55 dBFS linear peak amplitude (~0.00178).
    public static let deadMicPeakThreshold: Float = 0.00178
    /// -65 dBFS linear RMS amplitude (~0.00056).
    public static let deadMicRMSThreshold: Float = 0.00056

    public static func isDigitalSilence(samples: [Float]) -> Bool {
        guard !samples.isEmpty else { return true }
        var peak: Float = 0
        var sumSq: Double = 0
        for s in samples {
            let a = abs(s)
            if a > peak { peak = a }
            sumSq += Double(s) * Double(s)
        }
        let rms = Float(sqrt(sumSq / Double(samples.count)))
        return peak < deadMicPeakThreshold && rms < deadMicRMSThreshold
    }
}
