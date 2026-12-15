import Foundation

/// A merged meeting stream. Input is stereo, aligned by the host: left is the microphone, right is the system audio.
/// The two channels are mixed for recognition and diarization. Each piece carries the speaker (numbered by arrival)
/// and whether it is the local user. The system audio never contains the local user, so a speaker heard on the
/// microphone while the system audio is quiet is the local user.
extension LiveStream {
    /// Adds stereo PCM16LE.
    func append(stereo16 data: Data) throws {
        if mic == nil {
            mic = ChannelSpeech(silero: track.silero)
            system = ChannelSpeech(silero: track.silero)
            diar = makeDiar?()
            if let e = earlier, let d = diar {
                d.cache = e.cache
                votes = e.votes
            }
        }
        var l = [Float](), r = [Float](), mixed = [Float]()
        let n = data.count / 4
        l.reserveCapacity(n); r.reserveCapacity(n); mixed.reserveCapacity(n)
        data.withUnsafeBytes { raw in
            let s = raw.bindMemory(to: Int16.self)
            for i in 0..<n {
                let a = Float(Int16(littleEndian: s[2 * i])) / 32768, b = Float(Int16(littleEndian: s[2 * i + 1])) / 32768
                l.append(a); r.append(b); mixed.append(max(-1, min(1, a + b)))
            }
        }
        track.append(mixed)
        // A channel the meeting does not record is not analysed; without the microphone, the system audio is the mix.
        mic?.append(l, marks: channels.mic ? .detect : .silence)
        system?.append(r, marks: !channels.system ? .silence : channels.mic ? .detect : .copy(track))
        try diar?.append(mixed)
    }

    /// Commits the open sentence up to the point where another speaker takes over (see speakerChange).
    /// Looks at most maxSentence + 0.5 s past the sentence start. Returns true if it cut.
    func cutAtSpeakerChange(_ now: Double) throws -> Bool {
        guard let d = diar, let t = speakerChange(d, min(now, d.seconds, start + Self.maxSentence + 0.5)),
              t > start + 0.5 else { return false }
        if track.hasSpeech(start, t) {
            commit(engine.text(try decode(start, t, guess)), start, t)
        }
        begin(at: t)
        return true
    }

    /// The first time in [start, to) where the speaker changes. The main speaker so far must have spoken
    /// at least 0.5 s, and a different speaker must hold 80% of the next 0.5 s.
    func speakerChange(_ d: Diarization, _ to: Double) -> Double? {
        let a = max(Int(start * 100), d.probsBase), b = Int(to * 100) - 50
        guard b > a + 50 else { return nil }
        let label: (Int) -> Int? = { f in
            let p = d.prob(f)
            guard let k = p.indices.max(by: { p[$0] < p[$1] }), p[k] > 0.5 else { return nil }
            return k
        }
        var count = [Int: Int]()
        for f in a..<b {
            if let k = label(f) { count[k, default: 0] += 1 }
            guard f >= a + 50, let held = count.max(by: { $0.value < $1.value }), held.value >= 50,
                  let next = label(f + 1), next != held.key else { continue }
            let run = (f + 1..<f + 51).reduce(0) { $0 + (label($1) == next ? 1 : 0) }
            if run >= 40 { return Double(f + 1) / 100 }
        }
        return nil
    }

    /// The speaker of [from, to) (numbered by arrival) and whether it is the local user; (nil, nil) on a mono stream.
    /// vote: true for a piece, whose span adds to the speaker's votes; false for a partial, which only reads them.
    func attribute(_ from: Double, _ to: Double, vote: Bool = true) -> (Int?, Bool?) {
        guard let d = diar, let k = d.speaker(from, to), let m = mic, let s = system else { return (nil, nil) }
        let mf = m.fraction(from, to), sf = s.fraction(from, to), dur = to - from
        var v = votes[k] ?? (0, 0)
        if sf > 0.3 { v.system += dur * sf } else if mf > 0.5 { v.mic += dur * mf }
        if vote { votes[k] = v }
        return (k, v.mic > v.system)
    }
}

/// What Nemotron 3 knows of a meeting's speakers when a stream ends (its speaker cache), and their votes for
/// the local user. A pause or a restart opens a new stream; it goes on from these, so the speakers keep their numbers.
struct MeetingSpeakers {
    var cache: SpeakerCache
    var votes: [Int: (mic: Double, system: Double)]
}

/// Which frames of one channel are speech: 32 ms frames with Silero, 20 ms frames with the energy gate.
struct ChannelSpeech {
    var track: SpeechTrack
    init(silero: Silero?) { track = SpeechTrack(silero: silero) }
    mutating func append(_ samples: [Float], marks: SpeechTrack.Marks) { track.append(samples, marks: marks) }
    /// The share of [from, to) that is speech.
    func fraction(_ from: Double, _ to: Double) -> Double { track.speechFraction(from, to) }
}
