import Foundation

/// Adaptive 20 ms RMS silence detector and trimmer for 16 kHz mono recordings.
/// Uses a 20th-percentile ambient noise floor (+10 dB, clamped to [-48, -30] dBFS)
/// so dead silence before and after speech is never uploaded, while plosives and
/// quiet endings are preserved with explicit onset/offset padding.
public enum AudioTrimmer {
    private static let frameSeconds = 0.02

    /// Reports whether `samples` likely contain speech rather than an empty tap or silence.
    public static func containsSpeech(_ samples: [Float], sampleRate: Int = Recording.sampleRate) -> Bool {
        let frameLength = max(1, Int(Double(sampleRate) * frameSeconds))
        guard Double(samples.count) / Double(sampleRate) >= 0.25, samples.count >= frameLength else {
            return false
        }
        let analysis = analyze(samples, frameLength: frameLength)
        guard analysis.peak >= -48 else { return false }
        let speechMs = analysis.speechFrameCount * 20
        let ratio = Float(analysis.speechFrameCount) / Float(max(1, analysis.frameDBs.count))
        return !(speechMs < 160 && ratio < 0.08 && analysis.peak < -34 && analysis.average < -45)
    }

    /// Trims leading and trailing dead silence, retaining `padSeconds` around the first
    /// and last active frames. Returns `recording` unchanged if no active frames exist
    /// or if trimming would remove less than 200 ms total.
    public static func trimSilence(
        _ recording: Recording,
        padSeconds: Double = 0.25,
        sampleRate: Int = Recording.sampleRate
    ) -> Recording {
        let samples = recording.samples
        let frameLength = max(1, Int(Double(sampleRate) * frameSeconds))
        guard samples.count >= frameLength * 10 else { return recording }

        let analysis = analyze(samples, frameLength: frameLength)
        // When ambient noise/music is elevated (>= -40 dBFS, e.g. shopping mall BGM
        // or cafe) OR speech headroom above the floor is narrow (< 20 dB, e.g. soft
        // speech in ambient sound), do not trim so trailing syllables are never clipped.
        guard analysis.floor < -40,
              (analysis.peak - analysis.floor) >= 20,
              let first = analysis.firstActiveFrame,
              let last = analysis.lastActiveFrame else {
            return recording
        }

        let padSamples = max(0, Int(padSeconds * Double(sampleRate)))
        let start = max(0, first * frameLength - padSamples)
        let end = min(samples.count, (last + 1) * frameLength + padSamples)
        let savedSamples = samples.count - (end - start)
        // Skip copying if there is less than 200 ms of dead silence to remove.
        guard end > start, savedSamples >= Int(0.2 * Double(sampleRate)) else {
            return recording
        }
        return Recording(samples: Array(samples[start..<end]))
    }

    private struct Analysis {
        let peak: Float
        let average: Float
        let floor: Float
        let frameDBs: [Float]
        let speechFrameCount: Int
        let firstActiveFrame: Int?
        let lastActiveFrame: Int?
    }

    private static func decibels(_ value: Float) -> Float {
        20 * log10(max(value, 1e-9))
    }

    private static func analyze(_ samples: [Float], frameLength: Int) -> Analysis {
        var peakLinear: Float = 0
        var sumSqTotal: Double = 0
        let frameCount = samples.count / frameLength
        var frameDBs: [Float] = []
        frameDBs.reserveCapacity(frameCount)

        samples.withUnsafeBufferPointer { buf in
            for i in 0..<buf.count {
                let s = buf[i]
                let a = abs(s)
                if a > peakLinear { peakLinear = a }
                sumSqTotal += Double(s) * Double(s)
            }
            for f in 0..<frameCount {
                let base = f * frameLength
                var sumSq: Float = 0
                for j in 0..<frameLength {
                    let s = buf[base + j]
                    sumSq += s * s
                }
                frameDBs.append(decibels(sqrt(sumSq / Float(frameLength))))
            }
        }

        let peak = decibels(peakLinear)
        let average = decibels(Float(sqrt(sumSqTotal / Double(max(1, samples.count)))))
        guard !frameDBs.isEmpty else {
            return Analysis(peak: peak, average: average, floor: -120, frameDBs: [], speechFrameCount: 0, firstActiveFrame: nil, lastActiveFrame: nil)
        }
        let sorted = frameDBs.sorted()
        let floor = sorted[sorted.count / 5]
        let threshold = max(-52, min(-38, floor + 6))

        var speechCount = 0
        var firstActive: Int?
        var lastActive: Int?
        for (idx, db) in frameDBs.enumerated() where db >= threshold {
            speechCount += 1
            if firstActive == nil { firstActive = idx }
            lastActive = idx
        }
        return Analysis(
            peak: peak,
            average: average,
            floor: floor,
            frameDBs: frameDBs,
            speechFrameCount: speechCount,
            firstActiveFrame: firstActive,
            lastActiveFrame: lastActive
        )
    }
}
