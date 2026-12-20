import Foundation
import VoxtKit
import llama

// Experimental, off by default (built only with VOXT_LOCAL=1, see
// Package.swift): Qwen3-ASR and the Qwen3-4B clean-up on this device, in
// the main app. Runtime/ is the research runtime, unchanged.

/// The loaded models. One serial queue runs all model work: the models
/// have a single writer, and no model call runs on the audio callback or
/// the main thread.
public final class LocalModels: @unchecked Sendable {
    let asr: QwenASR
    /// nil when loaded for recognition only (D6): the 4B is neither required nor in memory. APP-02: or not yet, while
    /// it loads after recognition (`attach`).
    var clean: CoreMLClean? { cleanLock.withLock { _clean } }
    private var _clean: CoreMLClean?
    private let cleanLock = NSLock()
    private var lastUseAt = Date()
    /// MEM-01: a recording's start, each piece of audio and its finish count as use; the idle release waits on the last one.
    func touch() { cleanLock.withLock { lastUseAt = Date() } }
    /// Waits for the model call in flight: a final clean-up longer than the idle time is use, not idleness (`run` touches
    /// when each call ends). Never read it on `queue`.
    var idleSeconds: TimeInterval { queue.sync { cleanLock.withLock { Date().timeIntervalSince(lastUseAt) } } }
    let queue = DispatchQueue(label: "voxt.local.model")
    /// Model calls so far (read on the queue): early transcripts, final transcripts, clean-ups, early clean-ups.
    public private(set) var calls = (early: 0, final: 0, clean: 0, earlyClean: 0)

    /// J4, all off by default. earlyPass: clean each early transcript while recording, with the prompt the final
    /// clean-up will send. reuseKV: the final clean-up keeps that pass's KV up to the first token that differs.
    /// draft: the early answer's tokens are tried as drafts. Drafts and the KV are checked, so the answer is the same.
    public struct Relay: Sendable {
        public var earlyPass = false, reuseKV = false, draft = false
        /// parts: when the request has several parts, clean every part but the last while recording and keep each answer
        /// that ended on its own; the final clean-up of a part with exactly the same messages takes the kept answer.
        public var parts = false
        public init(earlyPass: Bool = false, reuseKV: Bool = false, draft: Bool = false, parts: Bool = false) {
            (self.earlyPass, self.reuseKV, self.draft, self.parts) = (earlyPass, reuseKV, draft, parts)
        }
    }
    public var relay = Relay()
    /// J1.3: what the last stream's live transcript was asked to run and what it runs (LiveConfig.record of each).
    /// ASR drafts from an earlier pass of the same segment (asrSpec). Off makes the transcript independent of when the
    /// early passes ran; on is the shipped choice.
    public var asrDrafts = true
    /// Off by default (M2). On: once the stream's finish is asked for, an early ASR pass still waiting on the queue is
    /// skipped, so the final pass does not queue behind work nobody will read.
    public var finalFirst = false
    /// Off by default (M2 item 4, switch releaseEncoder). On: the ASR encoder goes after each take's final transcript
    /// (all its audio is encoded then); the decoder and the 4B stay. The next take's first encode loads it again.
    public var releaseEncoder = false
    /// On the queue, after a take's final transcript.
    fileprivate func takeEncoded() { if releaseEncoder { asr.releaseEncoder() } }
    /// H4 (switch saveEnergy, on by default): no early clean-ups in Low Power Mode or while the phone is hot.
    public var saveEnergy = true
    /// M4 experiments only, nil (the default) sends the system prompt the core built. Otherwise the clean-ups send what
    /// this returns for it, such as a shorter prompt; `promptTokens` records each clean-up's prompt length.
    public var systemPrompt: (@Sendable (String) -> String)?
    public internal(set) var promptTokens: [Int] = []
    /// Seconds of new audio between early transcripts while recording (M5 early-pass frequency; the product runs 4).
    public var earlyEverySeconds = 4.0
    /// ENG-018: from `earlyAfterSeconds` of audio on, early transcripts every `earlyLaterSeconds` instead (0: off).
    public var earlyLaterSeconds = 0.0, earlyAfterSeconds = 0.0
    /// Draft tokens verified and accepted over all clean-ups (M5: compares draft sources).
    public internal(set) var drafts = (drafted: 0, accepted: 0)
    /// Early ASR passes that started after their stream's finish was asked for, and those skipped by finalFirst.
    public internal(set) var lateEarly = (ran: 0, skipped: 0)
    /// D: with a gate, an early transcript is cleaned only when the speaker has paused (the last `quietSeconds` of audio
    /// below `quietRMS`) and it holds at least `minNewChars` more characters than the last one cleaned, so a tail still
    /// being spoken is not cleaned again and again. nil (default): every early transcript, as before.
    /// ENG-008: `maxBacklog` > 0 cleans without a pause once that many characters wait uncleaned, so a long take spoken
    /// without pauses does not leave all of its text to the final clean-up. 0: off.
    public var earlyGate: (minNewChars: Int, quietSeconds: Double, quietRMS: Float, maxBacklog: Int)?
    /// The gate from a switches.json list [minNewChars, quietSeconds, quietRMS, maxBacklog]; anything else: no gate.
    static func gate(_ g: [Double]) -> (minNewChars: Int, quietSeconds: Double, quietRMS: Float, maxBacklog: Int)? {
        g.count == 4 ? (Int(g[0]), g[1], Float(g[2]), Int(g[3])) : nil
    }
    /// ENG-015 D2: an early pass also when the speaker pauses (`seconds` below `quietRMS` after speech), cleaned only if
    /// its transcript holds at least `minNewChars` more characters than the last one cleaned; the early interval stays
    /// as a ceiling from the last pass, so short sentences keep their pass. nil (default): the fixed interval only.
    public var earlyPause: (seconds: Double, quietRMS: Float, minNewChars: Int)?
    /// The trigger from a switches.json list [pauseSeconds, quietRMS, minNewChars]; anything else: off.
    static func pause(_ p: [Double]) -> (seconds: Double, quietRMS: Float, minNewChars: Int)? {
        p.count == 3 && p[0] > 0 ? (p[0], Float(p[1]), Int(p[2])) : nil
    }
    /// D: early transcripts the gate passed ("ran") or dropped, by reason ("no_pause", "little_new").
    public internal(set) var earlyGateCounts: [String: Int] = [:]

    /// D: why an early transcript of `chars` characters is not cleaned now, or nil to clean it. `tail` is the newest audio.
    static func gateDrop(chars: Int, lastCleaned: Int, tail: ArraySlice<Float>, minNewChars: Int, quietRMS: Float,
                         maxBacklog: Int = 0) -> String? {
        if chars - lastCleaned < minNewChars { return "little_new" }
        if maxBacklog > 0, chars - lastCleaned >= maxBacklog { return nil }
        if tail.isEmpty { return "no_pause" }
        let rms = (tail.reduce(Float(0)) { $0 + $1 * $1 } / Float(tail.count)).squareRoot()
        return rms < quietRMS ? nil : "no_pause"
    }
    /// What the last final transcript was made of: sample count and segment cuts (diagnostics).
    public internal(set) var lastFinal: [String: Any] = [:]

    /// FNV-1a over the samples' bits: equal counts and cuts do not prove equal audio, this does (up to collisions).
    static func fingerprint(_ x: [Float]) -> String {
        var h: UInt64 = 0xcbf29ce484222325
        for v in x { h = (h ^ UInt64(v.bitPattern)) &* 0x100000001b3 }
        return String(h, radix: 16)
    }
    public internal(set) var liveConfig: (requested: [String: Any], effective: [String: Any]) = ([:], [:])
    /// The messages the final clean-up would send for this transcript, or nil (no model call, or more than one part).
    /// Set by whoever builds the app's request: the prompt lives in the Go core.
    public var earlyMessages: (@Sendable (String) async -> [CoreMessage]?)?
    /// Every part the final clean-up would send for this transcript (for relay.parts), or nil.
    public var earlyParts: (@Sendable (String) async -> [[CoreMessage]]?)?
    // On the queue: the recording now, the recording the KV was last filled for, the newest early answer.
    private var recording = 0, cleanedFor = -1, earlyTokens: [llama_token] = []
    // relay.parts: answers kept for this recording, by exact messages; how many final clean-ups took one.
    private var kept: [String: LlamaClean.Result] = [:], reused = 0, used: Set<String> = []
    /// C1: parts cleaned while recording that the final could not take, by app-side cause (see missCause; "unused":
    /// kept but the final asked other messages; "recording_cancelled": kept, then the recording was cancelled).
    /// A model reload starts a new LocalModels, so every kept part is lost with it and is not counted here.
    public internal(set) var partMisses: [String: Int] = [:]

    static func missCause(_ error: Error?, eos: Bool) -> String? {
        switch error {
        case is LlamaClean.Cancelled: return "cancelled"
        case is LlamaClean.TooLong: return "too_long"
        case nil: return eos ? nil : "no_eos"
        default: return "error"
        }
    }

    /// asr: the Core ML ASR folder; clean: the Core ML 4B folder; vocab: the 4B's GGUF (its tokenizer and template).
    /// cleanDecode: also load the 4B's one-row decode function (D1, Mac only: on the phone both functions do not fit).
    public init(asr: URL, clean: URL?, vocab: String, draftTokens: Int = 16, tailDraft: Int = 2, cleanDecode: Bool = false, verifySizes: [Int] = [], fitOutputToKV: Bool = false, asrPrefillOnly: Bool = false) throws {
        self.asr = try QwenASR(models: asr, assets: asr, mode: asrPrefillOnly ? .prefillOnly : .both)
        if let clean {
            _clean = try Self.cleanup(clean, vocab: vocab, draftTokens: draftTokens, tailDraft: tailDraft, cleanDecode: cleanDecode, verifySizes: verifySizes, fitOutputToKV: fitOutputToKV)
        }
    }

    /// The Core ML 4B as the clean-up, set up as `init` does.
    static func cleanup(_ clean: URL, vocab: String, draftTokens: Int = 16, tailDraft: Int = 2, cleanDecode: Bool = false, verifySizes: [Int] = [], fitOutputToKV: Bool = false) throws -> CoreMLClean {
        let c = try CoreMLClean(models: clean, gguf: vocab, reusePrefix: true, mode: cleanDecode ? .both : .prefillOnly, draftK: draftTokens, verifySizes: verifySizes)
        c.fitOutputToKV = fitOutputToKV
        c.tailDraft = tailDraft
        return c
    }

    /// APP-02: the clean-up loaded after recognition; recordings from then on are cleaned. Set on the queue, between
    /// model calls, so a recording in progress keeps what it started with.
    func attach(_ c: CoreMLClean) { queue.sync { cleanLock.withLock { _clean = c } } }
    /// MEM-01: lets the clean-up go (idle), between model calls; recognition stays loaded.
    func detach() { queue.sync { cleanLock.withLock { _clean = nil } } }

    func run<T>(_ body: @escaping () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { done in
            queue.async { done.resume(with: Result { defer { self.touch() }; return try body() }) }
        }
    }

    /// Final clean-ups answered from a part cleaned while recording (relay.parts).
    public func reusedCount() async -> Int { (try? await run { self.reused }) ?? 0 }

    public func callCounts() async -> (early: Int, final: Int, clean: Int, earlyClean: Int) {
        (try? await run { self.calls }) ?? (0, 0, 0, 0)
    }

    fileprivate func count(_ kind: WritableKeyPath<(early: Int, final: Int, clean: Int, earlyClean: Int), Int>) { calls[keyPath: kind] += 1 }

    // The rest runs on the queue.
    fileprivate func begin() -> Int {
        partMisses["unused", default: 0] += kept.keys.filter { !used.contains($0) }.count
        touch(); recording += 1; earlyTokens = []; kept = [:]; used = []; return recording
    }
    /// A cancelled recording leaves nothing for the next one: it reuses only the fixed prompt.
    fileprivate func drop(_ id: Int) {
        guard id == recording else { return }
        partMisses["recording_cancelled", default: 0] += kept.count
        earlyTokens = []; cleanedFor = -1; kept = [:]; used = []
    }

    static func key(_ m: [CoreMessage]) -> String { m.map { $0.role + "\u{0}" + $0.content }.joined(separator: "\u{1}") }

    /// relay.parts, on the queue: clean a settled part now and keep its answer if it ended on its own (so a larger
    /// output budget later would give the same answer).
    fileprivate func keep(_ m: [CoreMessage], maxTokens: Int, cancelled: @escaping () -> Bool) throws {
        let k = Self.key(m)
        guard kept[k] == nil else { return }
        guard let clean else { throw LocalEngineError.unavailable("loaded for recognition only") }
        count(\.earlyClean)
        let r: LlamaClean.Result
        do { r = try clean.clean(system: systemPrompt?(m[0].content) ?? m[0].content, user: m[1].content, maxTokens: maxTokens, cancelled: cancelled) }
        catch { partMisses[Self.missCause(error, eos: false)!, default: 0] += 1; throw error }
        cleanedFor = recording
        if let miss = Self.missCause(nil, eos: r.stop == .eos) { partMisses[miss, default: 0] += 1 } else { kept[k] = r }
    }

    /// One clean-up; for the recording now, it relays what the early passes left.
    fileprivate func clean(_ m: [CoreMessage], maxTokens: Int, early: Bool, cancelled: @escaping () -> Bool) throws -> LlamaClean.Result {
        if !early, let r = kept[Self.key(m)] { reused += 1; used.insert(Self.key(m)); return r }
        guard let clean else { throw LocalEngineError.unavailable("loaded for recognition only") }
        clean.sameRecording = relay.reuseKV && cleanedFor == recording
        clean.earlyDraft = relay.draft ? earlyTokens : []
        defer { clean.sameRecording = false; clean.earlyDraft = [] }
        count(early ? \.earlyClean : \.clean)
        let r = try clean.clean(system: systemPrompt?(m[0].content) ?? m[0].content, user: m[1].content, maxTokens: maxTokens, cancelled: cancelled)
        promptTokens.append(r.promptTokens)
        drafts.drafted += r.drafted; drafts.accepted += r.accepted
        cleanedFor = recording
        if early { earlyTokens = LlamaClean.tokenize(clean.vocab, r.text, special: false) }
        return r
    }
}

public enum LocalSpeechError: Error, Equatable {
    /// The transcript stopped before the model's end of speech: it may be a half sentence, so it is never returned.
    case cutBeforeEnd
}

/// The ASR as the product's speech engine.
public struct LocalSpeechEngine: StreamingSpeechEngine {
    public let models: LocalModels

    public init(models: LocalModels) { self.models = models }

    public func transcribe(_ input: SpeechInput) async throws -> String {
        let models = self.models
        let r = try await models.run { () -> QwenASR.Result in
            models.count(\.final)
            let x = input.recording.samples
            defer { models.lastFinal = ["path": "whole", "samples": x.count, "fingerprint": LocalModels.fingerprint(x)]; models.takeEncoded() }
            return try models.asr.transcribeLong(x)
        }
        guard r.hitEOS else { throw LocalSpeechError.cutBeforeEnd }
        return r.text
    }

    public func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)? {
        LocalStream(models: models)
    }
}

/// One recording. append hands its samples to the model queue and returns
/// at once; an early transcript of the newest whole 4 s runs there when
/// due, at most one waiting at a time (only the newest snapshot matters,
/// no audio is dropped). No partial text is shown: a partial must never
/// stand in for the transcript (shortcut: no live text in the keyboard,
/// add it once partials are marked incomplete end to end).
final class LocalStream: StreamingSpeechSession, @unchecked Sendable {
    let models: LocalModels
    private let live: LiveASRSession
    private let lock = NSLock()
    private var seq = 0, earlyQueued = false, cancelled = false, finishing = false, cleaning = false, keeping = false
    private var lastCleanedChars = 0  // D: characters of the last early transcript the gate passed
    private var lastRelayedChars = 0  // D2: characters of the last early transcript handed to the clean-up
    private var id = 0  // the models' recording number, set on the queue before any other work of this stream

    init(models: LocalModels) {
        self.models = models
        live = LiveASRSession(asr: models.asr, everySeconds: models.earlyEverySeconds, asrSpec: models.asrDrafts,
                              laterSeconds: models.earlyLaterSeconds, afterSeconds: models.earlyAfterSeconds,
                              pauseSeconds: models.earlyPause?.seconds ?? 0, pauseRMS: models.earlyPause?.quietRMS ?? 0)
        models.liveConfig = (live.requested.record, live.effective.record)
        models.queue.async { [self] in id = models.begin() }
    }

    private var isCancelled: Bool { lock.withLock { cancelled } }
    private var stopEarly: Bool { lock.withLock { cancelled || finishing } }

    /// relay.parts: while recording, cleans every settled part (all but the last) of the request the final clean-up
    /// would send, one pass at a time; the final takes those answers when its part's messages are exactly the same.
    private func relayParts(_ text: String) {
        guard let parts = models.earlyParts,
              lock.withLock({ () -> Bool in defer { keeping = true }; return !keeping && !cancelled && !finishing }) else { return }
        let models = self.models
        Task {
            defer { lock.withLock { keeping = false } }
            guard let ps = await parts(text), ps.count > 1, !stopEarly else { return }
            for m in ps.dropLast() where m.count == 2 {
                _ = try? await models.run { [self] in
                    guard !stopEarly else { return }
                    try models.keep(m, maxTokens: 512, cancelled: { self.stopEarly })
                }
            }
        }
    }

    /// J4: cleans an early transcript off the queue's critical path, one at a time; a newer one waits for the next
    /// early transcript. It stops between model calls once the recording finishes.
    private func relay(_ text: String, upto: Int = 0) {
        guard models.relay.parts || models.relay.earlyPass else { return }
        if let strain = LocalEngines.strain(saveEnergy: models.saveEnergy) {
            CoreMLDecoder.trace?("stream skip:\(strain.rawValue) upto=\(upto)")
            return
        }
        if models.relay.parts { relayParts(text) }
        guard models.relay.earlyPass, let messages = models.earlyMessages,
              lock.withLock({ () -> Bool in defer { cleaning = true }; return !cleaning && !cancelled && !finishing }) else { return }
        let models = self.models
        Task {
            defer { lock.withLock { cleaning = false } }
            guard let m = await messages(text), m.count == 2, !stopEarly else { return }
            _ = try? await models.run { [self] in
                guard !stopEarly else { return }
                let kind: String  // ENG-015: each early clean-up, done or why not, against the audio so far
                do { _ = try models.clean(m, maxTokens: 512, early: true, cancelled: { self.stopEarly }); kind = "clean" }
                catch { kind = "fail:" + "\(error)".prefix(60).replacingOccurrences(of: " ", with: "_") }
                CoreMLDecoder.trace?("stream \(kind) upto=\(upto) fed=\(self.lock.withLock { self.appended })")
            }
        }
    }

    private var appended = 0  // samples handed to this stream, to tell a short feed from a wrong one
    func append(_ samples: ArraySlice<Float>) async throws {
        let chunk = Array(samples)
        let (s, early) = lock.withLock { () -> (Int, Bool) in
            defer { seq += 1 }
            let early = !earlyQueued
            earlyQueued = true
            return (seq, early)
        }
        models.touch()
        models.queue.async { [live] in try? live.append(chunk, seq: s) }
        lock.withLock { appended += chunk.count }
        guard early else { return }
        models.queue.async { [self] in
            lock.withLock { earlyQueued = false }
            guard !isCancelled else { return }
            let ending = lock.withLock { finishing }  // the take's final was asked for
            if ending {
                if models.finalFirst { models.lateEarly.skipped += 1; return }
                models.lateEarly.ran += 1
            }
            if let r = try? live.earlyIfDue(pauses: !ending, cancelled: { self.isCancelled }) {
                models.count(\.early)
                let upto = live.lastEarly  // ENG-015: how far recognition has got against what has arrived
                CoreMLDecoder.trace?("stream asr upto=\(upto) fed=\(lock.withLock { appended })" + (live.lastByPause ? " by=pause" : ""))
                if live.lastByPause, let p = models.earlyPause {
                    let ok = r.text.count - lastRelayedChars >= p.minNewChars
                    models.earlyGateCounts[ok ? "pause" : "pause_little_new", default: 0] += 1
                    guard ok else { return }
                }
                if let g = models.earlyGate {
                    let tail = live.samples.suffix(Int(g.quietSeconds * 16_000))
                    let why = LocalModels.gateDrop(chars: r.text.count, lastCleaned: lastCleanedChars, tail: tail[...],
                                                   minNewChars: g.minNewChars, quietRMS: g.quietRMS, maxBacklog: g.maxBacklog)
                    models.earlyGateCounts[why ?? "ran", default: 0] += 1
                    guard why == nil else { return }
                    lastCleanedChars = r.text.count
                }
                lastRelayedChars = r.text.count
                relay(r.text, upto: upto)
            }
        }
    }

    func finish() async throws -> String {
        lock.withLock { finishing = true }
        let live = self.live, models = self.models, fed = lock.withLock { appended }
        models.touch()
        let r = try await models.run { [self] () -> QwenASR.Result in
            models.count(\.final)
            defer {
                models.lastFinal = ["path": "stream", "samples": live.samples.count, "cuts": live.tc.cuts, "fingerprint": LocalModels.fingerprint(live.samples), "stream": self.id, "appended": fed]
                models.takeEncoded()
            }
            return try live.finish()
        }
        guard r.hitEOS else { throw LocalSpeechError.cutBeforeEnd }
        return r.text
    }

    func cancel() async {
        lock.withLock { cancelled = true }
        models.queue.async { [self] in live.cancel(); models.drop(id) }
    }
}

/// The 4B as the product's local language model: one system and one user
/// message, greedy, at most maxTokens. Each answer goes through the
/// research path's release rules (Dictation.insertText: empty, digits
/// changed, a number nobody said; with keepMeaning also a dropped question
/// or "not sure"); a refused answer is a failed part, which the Go core
/// keeps as recognised.
public struct LocalCleanupModel: LocalLanguageModel {
    public let models: LocalModels
    public var maxTokens = 512
    public var keepMeaning = false

    public init(models: LocalModels) { self.models = models }

    public func answer(_ messages: [CoreMessage]) async throws -> LocalAnswer {
        guard messages.count == 2, messages[0].role == "system", messages[1].role == "user" else {
            return .failed("the local model takes one system and one user message, got \(messages.map(\.role))")
        }
        let models = self.models, maxTokens = self.maxTokens, keepMeaning = self.keepMeaning
        do {
            let answer = try await models.run { () -> LocalAnswer in
                let r = try models.clean(messages, maxTokens: maxTokens, early: false, cancelled: { false })
                let a = LocalAnswer(text: r.text, finishReason: r.stop == .eos ? "stop" : "length",
                                    promptTokens: r.promptTokens, completionTokens: r.outTokens)
                let out = Self.release(a, user: messages[1].content, keepMeaning: keepMeaning, system: messages[0].content)
                CoreMLDecoder.trace?(Self.outcome(out, user: messages[1].content))
                return out
            }
            try Task.checkCancellation()
            return answer
        } catch let e as CancellationError {
            throw e
        } catch {
            return .failed("\(error)")
        }
    }

    /// The answer, or a failed part when the release rules refuse it. A cut answer goes on as it is: the Go core keeps
    /// its part as recognised.
    /// `system` and the user message outside the speech are the prompt's rules and glossary (Dictation.insertText's `known`).
    public static func release(_ a: LocalAnswer, user: String, keepMeaning: Bool, system: String = "") -> LocalAnswer {
        guard a.error == nil, a.finishReason == "stop" else { return a }
        let speech = input(user)
        let (kept, why) = Dictation.insertText(a.text, input: speech, keepMeaning: keepMeaning,
                                               known: system + "\n" + user.replacingOccurrences(of: speech, with: ""))
        return kept == nil ? .failed("refused: \(why ?? "")") : a
    }

    /// APP-01: one trace line per final clean-up: typed as cleaned, or which rule sent the part back to the transcript.
    /// Lengths and the rule's name only, no text or numbers from it.
    static func outcome(_ a: LocalAnswer, user: String) -> String {
        guard let e = a.error else { return "final clean in=\(input(user).count) out=\(a.text.count) stop=\(a.finishReason)" }
        let rule = e.hasPrefix("refused: ") ? String(e.dropFirst(9).prefix { $0 != ":" }) : "error"
        return "final plain:" + rule.replacingOccurrences(of: " ", with: "_") + " in=\(input(user).count)"
    }

    /// The part's speech: the user message's <input> block (the Go core's
    /// template), or the whole message.
    static func input(_ user: String) -> String {
        guard let a = user.range(of: "<input>"), let b = user.range(of: "</input>", options: .backwards), a.upperBound <= b.lowerBound
        else { return user }
        return user[a.upperBound..<b.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
