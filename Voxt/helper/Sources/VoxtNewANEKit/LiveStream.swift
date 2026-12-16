import Foundation

/// A speech model for voxtnew-ane. transcribe decodes at most `window` seconds of audio
/// to greedy tokens. It checks `guess` (the tokens of the previous refresh) instead of decoding them again.
public protocol ANEEngine: AnyObject {
    var window: Double { get }
    func transcribe(_ audio: [Float], lang: String, guess: [Int], budget: Int) throws -> [Int]
    func text(_ ids: [Int]) -> String
}

/// Live recognition for one stream. Every second, the open sentence is recognised again and sent as a partial.
/// A pause of pauseCommit makes the sentence final (a piece). A sentence longer than maxSentence is cut
/// at a pause in its second half, or else at its quietest frame.
public final class LiveStream {
    public static let tick = 1.0
    public static let maxSentence = 10.0
    public static let pauseCommit = 0.5
    static let minPause = 0.3
    /// Audio kept before the speech starts, so the first sound is not clipped.
    static let lead = 0.3
    static let tokensPerSecond = 8.0
    static let tokenSlack = 12.0

    public let id: Int
    public let lang: String
    let engine: ANEEngine
    let emit: (ANEEvent) -> Void
    var track: SpeechTrack
    /// Where the open sentence starts, and the tokens of its last refresh.
    var start = 0.0
    var guess: [Int] = []
    /// The final sentences so far.
    var committed = ""
    public private(set) var refreshed = 0.0
    var busy = 0.0
    var latencies: [Double] = []
    /// Merged meeting streams only (stereo input, LiveStream+Meeting.swift): diarization and per-channel speech.
    let makeDiar: (() -> Diarization)?
    var diar: Diarization?
    /// diar runs (the system channel is on); else it is the last one, finished at diarEnd.
    var diarOn = false
    var diarEnd = 0.0
    var mic: ChannelSpeech?, system: ChannelSpeech?
    var votes: [Int: (mic: Double, system: Double)] = [:]
    /// Which channels of a merged stream carry audio (ANECommand.channels); the others are not analysed.
    var channels = (mic: true, system: true)
    /// The meeting's key (ANECommand.open) and the speakers its last stream ended with, to go on from.
    var speakersKey = ""
    var earlier: MeetingSpeakers?

    public init(id: Int, lang: String, engine: ANEEngine, silero: Silero? = nil, makeDiar: (() -> Diarization)? = nil,
                emit: @escaping (ANEEvent) -> Void) {
        self.id = id
        self.makeDiar = makeDiar
        track = SpeechTrack(silero: silero)
        self.lang = lang.isEmpty ? "zh" : lang
        self.engine = engine
        self.emit = emit
    }

    public var seconds: Double { track.seconds }
    /// How far the audio is past the last refresh.
    public var lag: Double { seconds - refreshed }

    public func append(pcm16 data: Data) { track.append(pcm16: data) }
    public func append(_ samples: [Float]) { track.append(samples) }

    func decode(_ from: Double, _ to: Double, _ guess: [Int]) throws -> [Int] {
        let to = min(to, from + engine.window - 0.02)
        let budget = Int(((to - from) * Self.tokensPerSecond + Self.tokenSlack).rounded(.up))
        let t0 = Date()
        defer { busy += Date().timeIntervalSince(t0) }
        return try autoreleasepool { try engine.transcribe(track.samples(from, to), lang: lang, guess: guess, budget: budget) }
    }

    /// Appends the sentence over [from, to) to the final text and emits a piece.
    func commit(_ text: String, _ from: Double, _ to: Double) {
        let t = text.trimmingCharacters(in: .whitespaces)
        guard !t.isEmpty else { return }
        committed = joinSentences(committed, t)
        let (speaker, me) = attribute(from, to)
        emit(.piece(stream: id, text: committed, start: from, end: to, speaker: speaker, me: me))
    }

    /// Commits the open sentence in pieces where another speaker takes over
    /// (merged tracks, LiveStream+Meeting.swift) and while it is longer than maxSentence.
    func cutLong(_ now: Double) throws {
        while true {
            if try cutAtSpeakerChange(now) { continue }
            guard now - start > Self.maxSentence else { return }
            let cut = track.cut(start + Self.maxSentence / 2, start + Self.maxSentence, minPause: Self.minPause)
            // Audio that arrives in bulk (a file or a backlog) can contain silence a refresh would have skipped.
            if !track.hasSpeech(start, cut) {
                begin(at: cut - Self.lead)
                continue
            }
            commit(engine.text(try decode(start, cut, guess)), start, cut)
            begin(at: cut)
        }
    }

    func begin(at t: Double) {
        start = t
        guess = []
        track.drop(before: t)
        mic?.track.drop(before: t)
        system?.track.drop(before: t)
        diar?.drop(before: t)
    }

    /// Recognises the open sentence up to the audio so far.
    public func refresh() throws {
        let now = seconds
        refreshed = now
        if !track.hasSpeech(start, now) {
            begin(at: max(start, now - Self.lead))
            return
        }
        try cutLong(now)
        let t0 = Date()
        let tokens = try decode(start, now, guess)
        latencies.append(Date().timeIntervalSince(t0))
        let text = engine.text(tokens)
        let silence = track.trailingSilence(start, now)
        if silence >= Self.pauseCommit {
            commit(text, start, now - silence)
            begin(at: now - Self.lead)
            emit(.partial(stream: id, text: committed))
        } else {
            guess = tokens
            let (speaker, me) = attribute(start, now, vote: false)
            emit(.partial(stream: id, text: joinSentences(committed, text.trimmingCharacters(in: .whitespaces)), speaker: speaker, me: me))
        }
    }

    /// Commits the rest and ends the stream with its final event.
    public func finish() throws {
        if diarOn { try diar?.finish() } // the speakers of the last second, for cuts and the next stream (keepSpeakers)
        let now = seconds
        if track.hasSpeech(start, now) {
            try cutLong(now)
            commit(engine.text(try decode(start, now, guess)), start, now)
        }
        emit(.final(stream: id, text: committed, lang: lang))
    }

    /// One log line: audio, refreshes, the model's busy time and the refreshes' p50/p90.
    public var summary: String {
        let l = latencies.sorted()
        let p50 = l.isEmpty ? 0 : l[l.count / 2], p90 = l.isEmpty ? 0 : l[l.count * 9 / 10]
        return String(format: "stream %d: audio=%.0fs refreshes=%d busy=%.1fs duty=%.1f%% p50=%.0fms p90=%.0fms",
                      id, seconds, l.count, busy, seconds > 0 ? busy / seconds * 100 : 0, p50 * 1000, p90 * 1000)
    }
}

/// All streams of one voxtnew-ane process: commands in, events out.
/// The streams share one model, so only one is recognised at a time: the one furthest behind.
public final class ANEServer {
    let engine: ANEEngine
    let silero: Silero?
    let makeDiar: (() -> Diarization)?
    let emit: (ANEEvent) -> Void
    let log: (String) -> Void
    public private(set) var streams: [Int: LiveStream] = [:]
    /// The speakers of the last ended stream of each meeting key, the latest keys last.
    var speakers: [(key: String, speakers: MeetingSpeakers)] = []
    static let keptMeetings = 4

    public init(engine: ANEEngine, silero: Silero? = nil, makeDiar: (() -> Diarization)? = nil,
                emit: @escaping (ANEEvent) -> Void, log: @escaping (String) -> Void = { _ in }) {
        self.engine = engine
        self.silero = silero
        self.makeDiar = makeDiar
        self.emit = emit
        self.log = log
    }

    public func apply(_ command: ANECommand) {
        switch command {
        case .open(let id, let lang, let key):
            let s = LiveStream(id: id, lang: lang, engine: engine, silero: silero, makeDiar: makeDiar, emit: emit)
            s.speakersKey = key
            s.earlier = key.isEmpty ? nil : speakers.last { $0.key == key }?.speakers
            streams[id] = s
        case .audio(let id, let pcm):
            streams[id]?.append(pcm16: pcm)
        case .stereo(let id, let pcm):
            if let s = streams[id] { guarded(s) { try s.append(stereo16: pcm) } }
        case .channels(let id, let mic, let system):
            streams[id]?.channels = (mic, system)
        case .finish(let id):
            guard let s = streams.removeValue(forKey: id) else { return }
            guarded(s) { try s.finish() }
            keepSpeakers(s)
            log(s.summary)
        case .abandon(let id):
            if let s = streams.removeValue(forKey: id) { keepSpeakers(s) }
        }
    }

    /// Keeps the speakers of an ended merged stream for its meeting's next stream.
    func keepSpeakers(_ s: LiveStream) {
        guard !s.speakersKey.isEmpty, let d = s.diar else { return }
        speakers.removeAll { $0.key == s.speakersKey }
        speakers.append((s.speakersKey, MeetingSpeakers(cache: d.cache, votes: s.votes)))
        if speakers.count > Self.keptMeetings { speakers.removeFirst() }
    }

    /// Refreshes the stream furthest behind if it is at least a tick behind. Returns false if no stream is.
    @discardableResult
    public func step() -> Bool {
        guard let s = streams.values.filter({ $0.lag >= LiveStream.tick }).max(by: { $0.lag < $1.lag }) else { return false }
        guarded(s) { try s.refresh() }
        return true
    }

    func guarded(_ s: LiveStream, _ body: () throws -> Void) {
        do {
            try body()
        } catch {
            streams[s.id] = nil
            keepSpeakers(s)
            emit(.error(stream: s.id, message: "\(error)"))
        }
    }
}
