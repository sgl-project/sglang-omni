import Foundation

/// The audio of one stream so far, and which frames are speech.
/// With Silero (32 ms frames): speech starts at a probability of 0.5 and ends below 0.35.
/// Without Silero (20 ms frames): a frame is speech above three times the noise floor (and above minLevel).
/// The floor drops at once and rises at most 2x per 5 s, so a quiet system track is not mistaken for silence.
/// drop(before:) removes audio before the open sentence; times are always seconds of the whole stream.
public struct SpeechTrack: @unchecked Sendable {
    public static let sampleRate = 16000
    static let minLevel: Float = 3e-4
    static let onProb: Float = 0.5, offProb: Float = 0.35

    let frame: Int
    let silero: Silero?
    var vad = Silero.State()
    var inSpeech = false
    /// Frames marked rather than detected since the detector last ran: it starts afresh after them.
    private var resting = false

    /// How append marks the new frames: run the detector, mark them silence (a channel the meeting does not
    /// record), or copy another track's marks (a channel equal to it, with the same frames).
    public enum Marks { case detect, silence, copy(SpeechTrack) }

    /// The audio and its frames from frame `dropped` of the stream on.
    private var pcm: [Float] = []
    private var speech: [Bool] = []
    private var rms: [Float] = []
    private var dropped = 0
    private var floor: Float = 1

    public init(silero: Silero? = nil) {
        self.silero = silero
        frame = silero == nil ? 320 : Silero.chunk
    }

    public var seconds: Double { seconds(ofFrames: dropped) + Double(pcm.count) / Double(Self.sampleRate) }

    /// Forgets the whole frames before sec.
    public mutating func drop(before sec: Double) {
        let n = min(speech.count, index(sec) - dropped)
        guard n > 0 else { return }
        pcm.removeFirst(n * frame)
        speech.removeFirst(n)
        rms.removeFirst(n)
        dropped += n
    }

    public mutating func append(pcm16 data: Data) {
        data.withUnsafeBytes { raw in
            for s in raw.bindMemory(to: Int16.self) { pcm.append(Float(Int16(littleEndian: s)) / 32768) }
        }
        flag()
    }

    public mutating func append(_ samples: [Float], marks: Marks = .detect) {
        pcm += samples
        flag(marks)
    }

    /// Whether frame n of the stream is speech; false once dropped or before it arrives.
    func isSpeech(frame n: Int) -> Bool {
        let i = n - dropped
        return i >= 0 && i < speech.count && speech[i]
    }

    private mutating func flag(_ marks: Marks = .detect) {
        while (speech.count + 1) * frame <= pcm.count {
            let o = speech.count * frame
            if case .detect = marks {
                resting = false
            } else if !resting {
                vad = Silero.State()
                inSpeech = false
                resting = true
            }
            switch marks {
            case .detect: break
            case .silence:
                rms.append(0)
                speech.append(false)
                continue
            case .copy(let other):
                rms.append(0)
                speech.append(other.isSpeech(frame: dropped + speech.count))
                continue
            }
            var s: Float = 0
            for j in 0..<frame { s += pcm[o + j] * pcm[o + j] }
            let r = (s / Float(frame)).squareRoot()
            rms.append(r)
            if let silero {
                let p = silero.probability(pcm[o..<(o + frame)], &vad)
                inSpeech = p >= (inSpeech ? Self.offProb : Self.onProb)
                speech.append(inSpeech)
                continue
            }
            floor = r < floor ? r : min(1, floor * 1.00278)
            speech.append(r > max(Self.minLevel, 3 * floor))
        }
    }

    /// The frame at sec of the stream.
    func index(_ sec: Double) -> Int { Int(sec * Double(Self.sampleRate)) / frame }
    func seconds(ofFrames n: Int) -> Double { Double(n * frame) / Double(Self.sampleRate) }

    public func samples(_ from: Double, _ to: Double) -> [Float] {
        let base = dropped * frame
        let a = max(0, min(pcm.count, Int(from * Double(Self.sampleRate)) - base))
        let b = max(a, min(pcm.count, Int(to * Double(Self.sampleRate)) - base))
        return Array(pcm[a..<b])
    }

    public func hasSpeech(_ from: Double, _ to: Double) -> Bool {
        let lo = max(0, index(from) - dropped), hi = min(speech.count, index(to) - dropped)
        return lo < hi && speech[lo..<hi].contains(true)
    }

    /// The fraction of frames in [from, to) that are speech, counting only frames still kept.
    public func speechFraction(_ from: Double, _ to: Double) -> Double {
        let lo = max(0, index(from) - dropped), hi = min(speech.count, index(to) - dropped)
        guard lo < hi else { return 0 }
        return Double(speech[lo..<hi].reduce(0) { $0 + ($1 ? 1 : 0) }) / Double(hi - lo)
    }

    /// The silence at the end of [from, to).
    public func trailingSilence(_ from: Double, _ to: Double) -> Double {
        var i = min(speech.count, index(to) - dropped) - 1, n = 0
        while i >= max(0, index(from) - dropped) && !speech[i] { n += 1; i -= 1 }
        return seconds(ofFrames: n)
    }

    /// The middle of the longest pause of at least minPause in [from, to), else its quietest frame.
    public func cut(_ from: Double, _ to: Double, minPause: Double) -> Double {
        let lo = max(0, index(from) - dropped), hi = min(speech.count, index(to) - dropped)
        guard lo < hi else { return to }
        var best = -1, bestLen = 0, run = 0
        for i in lo..<hi {
            if speech[i] { run = 0; continue }
            run += 1
            if run > bestLen { bestLen = run; best = i - run / 2 }
        }
        if best >= 0 && seconds(ofFrames: bestLen) >= minPause { return seconds(ofFrames: dropped + best) }
        var q = lo
        for i in lo..<hi where rms[i] < rms[q] { q = i }
        return seconds(ofFrames: dropped + q)
    }
}
