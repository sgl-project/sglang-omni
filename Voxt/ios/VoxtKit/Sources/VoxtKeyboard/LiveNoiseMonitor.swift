import Foundation

/// Dataset-validated rolling stationary-noise detector for 16 kHz mono PCM16 streams
/// (after 100 Hz high-pass filtering).
///
/// Uses 20 ms sub-frames (320 samples) over a 1.2 s rolling window (60 frames, evaluated
/// starting at 1.0 s = 50 frames). Human speech — even fast continuous speech with zero
/// pauses — exhibits strong syllable modulation across 20 ms frames (`p90 - p10 >= 6.7 dB`
/// on real recordings, `>= 13.7 dB` on clean eval clips), whereas stationary loud roar
/// (subway, airplane, vacuum, rain, street wind) stays flat (`p10 > -32 dBFS` and
/// `p90 - p10 < 5.0 dB`).
///
/// Validated 2026-12-16 before implementation:
/// - Clean eval speech (29 clips, normal & -15 dB whisper): 0/58 FP
/// - Real clear speech + running water (`case-20261216-005317`): 0/1 FP (`dyn=6.7 dB`)
/// - Real subway AirPods where ASR succeeded (`diag-20261216-005845`): 0/1 FP (`p10=-35.0 dB`)
/// - Real subway WebKit drowned (`diag-20261216-011839`): TP at 1.00 s (`p10=-26.7, dyn=1.8 dB`)
/// - Pure physical stationary noise @ -28/-22 dBFS: 8/8 TP (1.00-1.90 s)
/// - Speech + physical noise at -5 dB SNR: 20/20 TP; at +10 dB SNR: 0/20 FP
public struct LiveNoiseMonitor: Sendable {
    private let frameSamples: Int
    private let minFrames: Int
    private let windowFrames: Int
    private let triggerFloorDB: Double
    private let triggerMaxDynamicRangeDB: Double
    private var remainderSumSq: Double = 0
    private var remainderCount: Int = 0
    private var frameDBs: [Double] = []
    public private(set) var isNoisy = false

    public init(
        sampleRate: Int = 16_000,
        frameMs: Int = 20,
        minFrames: Int = 50,
        windowFrames: Int = 60,
        triggerFloorDB: Double = -32.0,
        triggerMaxDynamicRangeDB: Double = 5.0
    ) {
        self.frameSamples = max(1, sampleRate * frameMs / 1000)
        self.minFrames = max(10, minFrames)
        self.windowFrames = max(self.minFrames, windowFrames)
        self.triggerFloorDB = triggerFloorDB
        self.triggerMaxDynamicRangeDB = triggerMaxDynamicRangeDB
    }

    public mutating func reset() {
        remainderSumSq = 0
        remainderCount = 0
        frameDBs.removeAll(keepingCapacity: true)
        isNoisy = false
    }

    /// Feeds one 16 kHz mono PCM16 chunk (any size) and returns `true` only on the
    /// single transition from `false` to `true`.
    @discardableResult
    public mutating func ingest(pcm16: Data) -> Bool {
        guard !isNoisy else { return false }
        let totalSamples = pcm16.count / 2
        guard totalSamples > 0 else { return false }

        var triggeredNow = false
        pcm16.withUnsafeBytes { raw in
            let ptr = raw.bindMemory(to: Int16.self)
            for i in 0..<totalSamples {
                let v = Double(Int16(littleEndian: ptr[i])) / 32768.0
                remainderSumSq += v * v
                remainderCount += 1
                if remainderCount == frameSamples {
                    let rms = sqrt(remainderSumSq / Double(frameSamples))
                    let db = rms > 0 ? max(20.0 * log10(rms), -120.0) : -120.0
                    remainderSumSq = 0
                    remainderCount = 0
                    if recordFrame(db: db) {
                        triggeredNow = true
                    }
                }
            }
        }
        return triggeredNow
    }

    private mutating func recordFrame(db: Double) -> Bool {
        guard !isNoisy else { return false }
        frameDBs.append(db)
        if frameDBs.count > windowFrames {
            frameDBs.removeFirst(frameDBs.count - windowFrames)
        }
        guard frameDBs.count >= minFrames else { return false }
        let sorted = frameDBs.sorted()
        let last = sorted.count - 1
        let p10 = sorted[min(max(Int((Double(last) * 0.10).rounded()), 0), last)]
        let p90 = sorted[min(max(Int((Double(last) * 0.90).rounded()), 0), last)]
        let dynamicRange = max(0.0, p90 - p10)
        if p10 > triggerFloorDB && dynamicRange < triggerMaxDynamicRangeDB {
            isNoisy = true
            return true
        }
        return false
    }
}
