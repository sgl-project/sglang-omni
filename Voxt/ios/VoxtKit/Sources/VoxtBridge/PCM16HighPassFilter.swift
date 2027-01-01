import Foundation

/// Lightweight, unconditionally stable 1st-order RC high-pass filter for 16 kHz mono PCM16.
///
/// Strips DC offset and low-frequency vehicle/AC/wind rumble (0–100 Hz, e.g. bus/subway cabin
/// noise) while preserving >95% of speech energy (300–8000 Hz) with zero ringing or latency.
/// Can be used both statefully across consecutive streaming chunks (zero boundary clicks)
/// and one-shot across a complete PCM16 buffer.
public struct PCM16HighPassFilter: Sendable {
    private let alpha: Double
    private var prevX: Double = 0
    private var prevY: Double = 0
    private var hasState: Bool = false

    public init(sampleRate: Double = 16_000, cutoffHz: Double = 100) {
        let sr = max(sampleRate, 1)
        let fc = max(cutoffHz, 1)
        let rc = 1.0 / (2.0 * Double.pi * fc)
        let dt = 1.0 / sr
        self.alpha = rc / (rc + dt)
    }

    public mutating func reset() {
        prevX = 0
        prevY = 0
        hasState = false
    }

    /// Filters little-endian signed 16-bit mono PCM samples in place while carrying filter
    /// state forward so chunked streaming produces bit-identical output to single-pass filtering.
    public mutating func process(_ pcm16: Data) -> Data {
        let sampleCount = pcm16.count / 2
        guard sampleCount > 0 else { return pcm16 }
        var out = Data(count: sampleCount * 2)
        let a = alpha
        var px = prevX
        var py = prevY
        var initialized = hasState

        pcm16.withUnsafeBytes { rawIn in
            out.withUnsafeMutableBytes { rawOut in
                let src = rawIn.bindMemory(to: Int16.self)
                let dst = rawOut.bindMemory(to: Int16.self)
                for i in 0..<sampleCount {
                    let x = Double(Int16(littleEndian: src[i]))
                    let y: Double
                    if !initialized {
                        y = 0
                        initialized = true
                    } else {
                        y = a * (py + x - px)
                    }
                    px = x
                    py = y
                    let clamped = max(-32768.0, min(32767.0, y.rounded()))
                    dst[i] = Int16(clamped).littleEndian
                }
            }
        }

        prevX = px
        prevY = py
        hasState = initialized
        return out
    }

    /// One-shot convenience helper for filtering a complete 16 kHz mono PCM16 buffer.
    public static func filter(_ pcm16: Data, sampleRate: Double = 16_000, cutoffHz: Double = 100) -> Data {
        var f = PCM16HighPassFilter(sampleRate: sampleRate, cutoffHz: cutoffHz)
        return f.process(pcm16)
    }
}
