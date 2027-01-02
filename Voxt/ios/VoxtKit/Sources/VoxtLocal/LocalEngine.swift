import Foundation
import VoxtKit

// Experimental, off by default (built only with VOXT_LOCAL=1, see
// Package.swift): Qwen3-ASR and the Qwen3-4B clean-up on this device, in
// the main app. Runtime/ runs the Core ML models and holds the release rules.

/// The loaded models. One serial queue runs all model work: the models
/// have a single writer, and no model call runs on the audio callback or
/// the main thread.
public final class LocalModels: @unchecked Sendable {
    private(set) var asr: QwenASR?  // on the queue; nil only while the 4B has its turn
    private let asrFolder: URL?, vocab: String
    /// The recognition when another engine runs it (the 1.7B); `asr` is then never loaded.
    let outside: OutsideRecognition?
    /// On the queue: `outside` was loaded and not let go since. Under cleanLock: `letGo` was called.
    private var outsideIn = false, gone = false
    /// Recordings `outside` works on now. Under cleanLock.
    private var outsideUses = 0
    /// nil when loaded for recognition only (D6): the 4B is neither required nor in memory. APP-02: or not yet, while
    /// it loads after recognition (`attach`).
    var clean: CoreMLClean? { cleanLock.withLock { _clean } }
    private var _clean: CoreMLClean?
    private let cleanLock = NSLock()
    // drained after each call, so nothing keeps a model that was let go
    let queue = DispatchQueue(label: "voxt.local.model", autoreleaseFrequency: .workItem)

    /// LocalMemoryMode.turns: the recognition and the 4B never share the memory. The 4B loads for a take's
    /// final clean-up and goes when the recognition is asked for again, so nothing is cleaned while recording.
    let takesTurns: Bool
    /// LocalMemoryMode.onDemand: do not reload recognition after cleanup finishes; let takeEnded() unload all models.
    let unloadsAfterUse: Bool
    /// Taking turns: the 4B's folder once `prepare` ran it, nil before. Under cleanLock.
    private var turnFolder: URL?
    /// Taking turns: why the 4B's last load in a take failed, and the free storage then. Under cleanLock.
    private var _turnFailure: (error: Error, free: Int64?)?
    var turnFailure: (error: Error, free: Int64?)? { cleanLock.withLock { _turnFailure } }
    /// Taking turns: the recognition ran out of storage coming back, with this much free then. These models do not try
    /// again: a take asks for the recognition many times. The loader replaces them (LocalInstall.Cache). Under cleanLock.
    private var _asrFull: (error: Error, free: Int64?)?
    var asrFull: (error: Error, free: Int64?)? { cleanLock.withLock { _asrFull } }
    /// Whether a take may use the 4B: in memory, or taking turns and prepared.
    var cleans: Bool { cleanLock.withLock { _clean != nil || turnFolder != nil } }
    /// Taking turns: holds LocalInstall's load mark while the 4B is in memory, for a launch after iOS ended the app.
    private let mark: URL?
    /// True after `turn(_:)` successfully attached a cleanup model whose load mark has not yet been cleared. Guarded by `cleanLock`.
    private var hasActiveTurnMark = false
    /// On the queue: the stream that records now.
    fileprivate weak var open: LocalStream?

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
    /// The messages the final clean-up would send for this transcript, or nil (no model call, or more than one part).
    /// Set by whoever builds the app's request: the prompt lives in the Go core.
    public var earlyMessages: (@Sendable (String) async -> [CoreMessage]?)?
    /// Every part the final clean-up would send for this transcript (for relay.parts), or nil.
    public var earlyParts: (@Sendable (String) async -> [[CoreMessage]]?)?
    // On the queue: the recording now, the recording the KV was last filled for, the newest early answer.
    private var recording = 0, cleanedFor = -1, earlyTokens: [Int32] = []
    // relay.parts: answers kept for this recording, by exact messages.
    private var kept: [String: LlamaClean.Result] = [:]
    /// asr: the Core ML ASR folder; clean: the Core ML 4B folder; vocab: the 4B's GGUF (its tokenizer and template).
    /// takesTurns, mark: see there.
    public init(asr: URL, clean: URL?, vocab: String, takesTurns: Bool = false, unloadsAfterUse: Bool = false, mark: URL? = nil) throws {
        (asrFolder, outside, self.vocab, self.takesTurns, self.unloadsAfterUse, self.mark) = (asr, nil, vocab, takesTurns, unloadsAfterUse, mark)
        self.asr = try Self.recognizer(asr)
        if let clean { _clean = try Self.cleanup(clean, vocab: vocab) }
    }

    /// With the recognition in another engine, loaded before this returns.
    public init(outside: OutsideRecognition, vocab: String, takesTurns: Bool = false, unloadsAfterUse: Bool = false, mark: URL? = nil) throws {
        (asrFolder, self.outside, self.vocab, self.takesTurns, self.unloadsAfterUse, self.mark) = (nil, outside, vocab, takesTurns, unloadsAfterUse, mark)
        try queue.sync { try recognition() }
    }

    /// Another recognition or mode replaces these models: the other engine keeps its model until told.
    func letGo() {
        guard let outside else { return }
        cleanLock.withLock { gone = true }
        try? OutsideRecognition.wait { await outside.unload() }
    }

    /// `outside` works on a recording: the clean-up is not prepared under it.
    func outsideUse(_ n: Int) { cleanLock.withLock { outsideUses += n } }

    /// On the queue: the recognition is in memory, whichever engine runs it.
    func recognition() throws {
        guard let outside else { _ = try recognizer(); return }
        guard !outsideIn, !cleanLock.withLock({ gone }) else { return }
        if clean != nil { LocalEngines.release { drop4B() } } else { clearCompletedTurnMark() }
        let started = Date()
        try OutsideRecognition.wait { try await outside.load() }
        outsideIn = true
        TakeLog.shared?.event("recognition.load", ["ms": Int(Date().timeIntervalSince(started) * 1000)])
    }

    private static func recognizer(_ folder: URL) throws -> QwenASR {
        try ModelLoad.run(LocalRecognitionChoice.qwen3_06B) { try QwenASR(models: folder, assets: folder) }
    }

    /// The Core ML 4B as the clean-up: prefill function only (on the phone the decode function does not fit beside it),
    /// a tail draft of 2. Core ML always computes 64 rows, so 63 drafts cost no more than one; Core AI takes as many as its largest call holds.
    static func cleanup(_ clean: URL, vocab: String) throws -> CoreMLClean {
        try ModelLoad.run(LocalCleanupChoice.allCases.first { $0.folder == clean.lastPathComponent } ?? .qwen3_4B) { try load(clean, vocab: vocab) }
    }

    private static func load(_ clean: URL, vocab: String) throws -> CoreMLClean {
        let c = try CoreMLClean(models: clean, gguf: vocab, reusePrefix: true, mode: .prefillOnly, draftK: 63) { share in
            LocalEngines.update { $0.cleanupLoaded = share }
        }
        try c.selfCheck(once: clean)
        c.tailDraft = 2
        c.prompts = PromptStore(models: clean)
        return c
    }

    /// APP-02: the clean-up loaded after recognition; recordings from then on are cleaned. Set on the queue, between
    /// model calls, so a recording in progress keeps what it started with.
    func attach(_ c: CoreMLClean) { queue.sync { cleanLock.withLock { _clean = c } } }
    /// M2: lets the clean-up go (low memory), between model calls; recognition stays loaded.
    func detach() { queue.sync { cleanLock.withLock { turnFolder = nil }; drop4B() } }

    /// On the queue: the recognition, loaded back first when the 4B had its turn.
    func recognizer() throws -> QwenASR {
        if let asr { return asr }
        if let asrFull { throw asrFull.error }
        guard let asrFolder else { throw LocalEngineError.unavailable("another engine recognises") }
        if clean != nil { LocalEngines.release { drop4B() } } else { clearCompletedTurnMark() }
        do {
            let started = Date()
            let back = try Self.recognizer(asrFolder)
            asr = back
            TakeLog.shared?.event("recognition.load", ["ms": Int(Date().timeIntervalSince(started) * 1000)])
            return back
        } catch {
            let error = LocalEngines.loadFailure(error)
            if let free = LocalEngines.freeWhenFull(error) { cleanLock.withLock { _asrFull = (error, free) } }
            throw error
        }
    }

    private func drop4B() {
        cleanLock.withLock {
            _clean = nil
            hasActiveTurnMark = false
        }
        if let mark { try? FileManager.default.removeItem(at: mark) }
    }

    /// Clears the on-disk load mark only if this `LocalModels` instance actually attached a cleanup model in a turn.
    /// Pre-existing crash marks from prior processes are preserved when no turn completed.
    @discardableResult
    func clearCompletedTurnMark() -> Bool {
        let shouldClear = cleanLock.withLock { () -> Bool in
            guard hasActiveTurnMark || _clean != nil else { return false }
            hasActiveTurnMark = false
            return true
        }
        if shouldClear, let mark {
            try? FileManager.default.removeItem(at: mark)
        }
        return shouldClear
    }

    /// Marks an already-compiled cleanup model folder as ready for on-demand turn switching without swapping ASR out.
    func armTurnFolder(_ folder: URL) {
        cleanLock.withLock { (turnFolder, _turnFailure) = (folder, nil) }
    }

    func recordTurnCleanupAttachedForTesting() {
        cleanLock.withLock { hasActiveTurnMark = (mark != nil) }
    }

    /// On the queue: the 4B, taking its turn when it is prepared.
    fileprivate func cleaner() throws -> CoreMLClean {
        if let clean { return clean }
        guard let folder = cleanLock.withLock({ turnFolder }) else { throw LocalEngineError.unavailable("loaded for recognition only") }
        do { return try turn(folder) } catch {
            let error = LocalEngines.loadFailure(error), failure = (error: error as Error, free: LocalEngines.freeWhenFull(error))
            cleanLock.withLock { (turnFolder, _turnFailure) = (nil, failure) }  // the loader checks it again and backs off (LocalInstall.Cache)
            throw error
        }
    }

    private func turn(_ folder: URL) throws -> CoreMLClean {
        let started = Date(), before = Qwen3ASRANEMemory.residentFootprintMB()
        if asr != nil { LocalEngines.release { asr = nil } }
        if let outside, outsideIn {
            LocalEngines.release { try? OutsideRecognition.wait { await outside.unload() } }
            outsideIn = false
        }
        let released = Date(), after = Qwen3ASRANEMemory.residentFootprintMB()
        if let mark { try? "\(LocalInstall.unfinishedLoads(mark: mark) + 1)".write(to: mark, atomically: true, encoding: .utf8) }
        let c = try Self.cleanup(folder, vocab: vocab)
        cleanLock.withLock {
            _clean = c
            hasActiveTurnMark = (mark != nil)
        }
        TakeLog.shared?.event("cleanup.turn", ["releaseMs": Int(released.timeIntervalSince(started) * 1000), "loadMs": Int(Date().timeIntervalSince(released) * 1000),
                                               "beforeReleaseMB": Int(before), "afterReleaseMB": Int(after)])
        return c
    }

    /// Taking turns: loads the 4B (minutes on a first launch, which compiles it), runs one short clean-up and brings
    /// the recognition back, so a 4B this iPhone cannot hold ends the app here and not in a take. Waits while a take
    /// records; one that starts during it is recorded and recognised after it. False when `cancelled` came first.
    func prepare(_ folder: URL, cancelled: () -> Bool) throws -> Bool {
        while !cancelled() {
            let ran = try queue.sync { () throws -> Bool in
                guard open == nil, cleanLock.withLock({ outsideUses == 0 }) else { return false }
                LocalEngines.update { if $0.asr == .ready { $0.asr = .loading } }
                defer { LocalEngines.update { if $0.asr == .loading { $0.asr = .ready } } }
                let ended = mark.map { LocalInstall.unfinishedLoads(mark: $0) } ?? 0
                let result = Result { try autoreleasepool { _ = try turn(folder).clean(system: "Repeat the input.", user: "<input>one</input>", maxTokens: 4) } }
                try recognition()
                // only a take that ends clears the count: a 4B that survives this but not a take would never reach two
                if let mark, ended > 0 { try? "\(ended)".write(to: mark, atomically: true, encoding: .utf8) }
                try result.get()
                cleanLock.withLock { (turnFolder, _turnFailure) = (folder, nil) }
                return true
            }
            if ran { return true }
            Thread.sleep(forTimeInterval: 0.2)
        }
        return false
    }

    /// Taking turns: a take's processing ended, so the recognition is back before the next press
    /// unless `unloadsAfterUse` (`.onDemand`) is active, in which case models stay unloaded until needed.
    func takeEnded() {
        guard takesTurns else { return }
        if unloadsAfterUse {
            if clearCompletedTurnMark() {
                queue.async { [self] in drop4B() }
            }
            return
        }
        queue.async { [self] in try? recognition() }
    }

    func run<T>(_ body: @escaping () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { done in
            queue.async { done.resume(with: Result { try body() }) }
        }
    }

    // The rest runs on the queue.
    fileprivate func begin(_ stream: LocalStream) -> Int {
        open = stream
        recording += 1; earlyTokens = []; kept = [:]; return recording
    }
    fileprivate func close(_ stream: LocalStream) { if open === stream { open = nil } }
    /// A cancelled recording leaves nothing for the next one: it reuses only the fixed prompt.
    fileprivate func drop(_ id: Int) {
        guard id == recording else { return }
        earlyTokens = []; cleanedFor = -1; kept = [:]
    }

    static func key(_ m: [CoreMessage]) -> String { m.map { $0.role + "\u{0}" + $0.content }.joined(separator: "\u{1}") }

    /// relay.parts, on the queue: clean a settled part now and keep its answer if it ended on its own (so a larger
    /// output budget later would give the same answer).
    fileprivate func keep(_ m: [CoreMessage], maxTokens: Int, cancelled: @escaping () -> Bool) throws {
        let k = Self.key(m)
        guard kept[k] == nil else { return }
        guard let clean else { throw LocalEngineError.unavailable("loaded for recognition only") }
        let r = try clean.clean(system: m[0].content, user: m[1].content, maxTokens: maxTokens, cancelled: cancelled)
        cleanedFor = recording
        if r.stop == .eos { kept[k] = r }
    }

    /// A refused answer is the better draft, and also there when the models take turns and nothing is relayed.
    static func drafts(_ again: [Int32]?, early: [Int32], relay: Relay) -> [Int32] { again ?? (relay.draft ? early : []) }

    /// One clean-up; for the recording now, it relays what the early passes left. `again`: the refused answer to these
    /// messages without their reminder, most of which the new answer repeats.
    fileprivate func clean(_ m: [CoreMessage], maxTokens: Int, early: Bool, again: String? = nil, cancelled: @escaping () -> Bool) throws -> LlamaClean.Result {
        if !early, let r = kept[Self.key(m)] { return r }
        let clean = try cleaner()
        clean.sameRecording = relay.reuseKV && cleanedFor == recording
        clean.earlyDraft = Self.drafts(again.map { clean.tokenizer.encode($0, special: false) }, early: earlyTokens, relay: relay)
        defer { clean.sameRecording = false; clean.earlyDraft = [] }
        let started = Date()
        let r = try clean.clean(system: m[0].content, user: m[1].content, maxTokens: maxTokens, cancelled: cancelled)
        cleanedFor = recording
        if !early {  // ms less the two others: reading the stored prompt back
            TakeLog.shared?.event(again == nil ? "cleanup.run" : "cleanup.again", ["ms": Int(Date().timeIntervalSince(started) * 1000), "prefillMs": Int(r.prefillS * 1000),
                                  "decodeMs": Int(r.decodeS * 1000), "steps": r.steps, "tokens": r.outTokens, "reused": r.reusedTokens])
        }
        if early { earlyTokens = clean.tokenizer.encode(r.text, special: false) }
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
    /// The take's choice at the press: with recognition only its streams run no early clean-up, though a 4B stays attached.
    public let cleanup: Bool

    public init(models: LocalModels, cleanup: Bool) {
        self.models = models
        self.cleanup = cleanup
    }

    public func transcribe(_ input: SpeechInput) async throws -> String {
        let models = self.models
        let prompt = Qwen3ASRANESpeechEngine.buildSystemPrompt(context: input.prompt, terms: input.terms)
        let r = try await models.run { try models.recognizer().transcribeLong(input.recording.samples, prompt: prompt) }
        guard r.hitEOS else { throw LocalSpeechError.cutBeforeEnd }
        return r.text
    }

    public func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)? {
        try await startStreaming(language: language, languageHints: nil, terms: terms, prompt: nil)
    }

    public func startStreaming(language: String?, languageHints: [String]?, terms: [Term], prompt: String?) async throws -> (any StreamingSpeechSession)? {
        LocalStream(models: models, cleanup: cleanup, prompt: Qwen3ASRANESpeechEngine.buildSystemPrompt(context: prompt, terms: terms))
    }
}

/// One recording. append hands its samples to the model queue and returns
/// at once; an early transcript of the newest whole 4 s runs there when
/// due, at most one waiting at a time (only the newest snapshot matters,
/// no audio is dropped), and forwards display-only preview partials via
/// `setPartialHandler` without ever replacing `finish()`.
final class LocalStream: StreamingSpeechSession, @unchecked Sendable {
    private static let dspBatchSamples = 32_000  // 2.0 s @ 16 kHz for Go adaptive DSP
    let models: LocalModels
    /// The take may use the clean-up: off, no early draft or part clean-up runs.
    let cleanup: Bool
    let live: LiveASRSession
    private let lock = NSLock()
    private var seq = 0, earlyQueued = false, cancelled = false, finishing = false, cleaning = false, keeping = false
    private var onPartial: (@Sendable (String) -> Void)?
    private var lastPartial = ""
    private var audioReport: AudioCleanReport?
    private var totalDSPProcessMs: Double = 0
    private var dspPending: [Float] = []
    private var dspChain: Task<Void, Never>?
    /// A chunk the live session refused (out of order, or after the end): the take's transcript is not whole.
    private var lost: Error?
    private var id = 0  // the models' recording number, set on the queue before any other work of this stream

    var latestAudioReport: AudioCleanReport? {
        lock.withLock { audioReport }
    }

    func setPartialHandler(_ onPartial: @escaping @Sendable (String) -> Void) {
        lock.withLock { self.onPartial = onPartial }
    }

    init(models: LocalModels, cleanup: Bool, prompt: String? = nil) {
        self.models = models
        self.cleanup = cleanup
        live = LiveASRSession(asr: try models.recognizer(), prompt: prompt)  // an early transcript every 4 s
        models.queue.async { [self] in id = models.begin(self) }
        warm()
    }

    /// The first recording after a load runs the fixed prompt while the user speaks; an early pass does it only from 4 s on.
    private func warm() {
        guard cleanup, models.relay.earlyPass, models.clean != nil, LocalEngines.strain() == nil, let first = LocalEngines.firstParts else { return }
        let models = self.models
        Task {
            guard let system = await first()?.first?.first?.content, !stopEarly else { return }
            _ = try? await models.run { [self] in try models.clean?.warm(system: system, cancelled: { self.stopEarly }) }
        }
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
        guard cleanup, models.relay.parts || models.relay.earlyPass else { return }
        if let strain = LocalEngines.strain() {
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
                CoreMLDecoder.trace?("stream \(kind) upto=\(upto)")
            }
        }
    }

    private func enqueueForASR(_ samples: [Float]) {
        guard !samples.isEmpty else { return }
        let early = lock.withLock { () -> Bool in
            // queued under the lock, so the queue gets the chunks in seq order
            let s = seq
            seq += 1
            models.queue.async { [self] in
                do { try live.append(samples, seq: s) } catch { lock.withLock { lost = lost ?? error } }
            }
            defer { earlyQueued = true }
            return !earlyQueued
        }
        guard early else { return }
        models.queue.async { [self] in
            lock.withLock { earlyQueued = false }
            guard !isCancelled else { return }
            if let r = try? live.earlyIfDue(cancelled: { self.isCancelled }) {
                let upto = live.lastEarly  // ENG-015: how far recognition has got against what has arrived
                CoreMLDecoder.trace?("stream asr upto=\(upto)")
                let trimmed = r.text.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty {
                    let handler = lock.withLock { () -> (@Sendable (String) -> Void)? in
                        guard !cancelled, !finishing, trimmed != lastPartial else { return nil }
                        lastPartial = trimmed
                        return onPartial
                    }
                    handler?(trimmed)
                }
                relay(r.text, upto: upto)
            }
        }
    }

    private func enqueueCleaned(_ raw: [Float], flush: Bool) {
        guard let cleaner = LocalEngines.currentChunkCleaner() else {
            if !raw.isEmpty { enqueueForASR(raw) }
            return
        }
        var batches: [[Float]] = []
        lock.withLock {
            if !raw.isEmpty { dspPending.append(contentsOf: raw) }
            while dspPending.count >= Self.dspBatchSamples {
                batches.append(Array(dspPending.prefix(Self.dspBatchSamples)))
                dspPending.removeFirst(Self.dspBatchSamples)
            }
            if flush && !dspPending.isEmpty {
                batches.append(dspPending)
                dspPending.removeAll(keepingCapacity: false)
            }
        }
        guard !batches.isEmpty else { return }
        lock.withLock {
            let previous = dspChain
            let task = Task<Void, Never>(priority: .userInitiated) { [weak self] in
                if let previous { await previous.value }
                guard let self, !self.isCancelled else { return }
                for batch in batches {
                    guard !self.isCancelled else { return }
                    let (cleaned, rep) = await cleaner(batch)
                    if let rep {
                        self.lock.withLock {
                            self.totalDSPProcessMs += rep.processMs ?? 0
                            var merged = rep
                            merged.processMs = self.totalDSPProcessMs
                            self.audioReport = merged
                        }
                    }
                    guard !self.isCancelled else { return }
                    self.enqueueForASR(cleaned.isEmpty ? batch : cleaned)
                }
            }
            dspChain = task
        }
    }

    func append(_ samples: ArraySlice<Float>) async throws {
        enqueueCleaned(Array(samples), flush: false)
    }

    func finish() async throws -> String {
        lock.withLock { finishing = true }
        enqueueCleaned([], flush: true)
        let chain = lock.withLock { dspChain }
        await chain?.value
        let live = self.live
        let r = try await models.run { [self] in
            defer { models.close(self) }
            if let lost = lock.withLock({ lost }), !isCancelled { throw lost }
            return try live.finish()
        }
        guard r.hitEOS else { throw LocalSpeechError.cutBeforeEnd }
        return r.text
    }

    func cancel() async {
        let chain = lock.withLock { () -> Task<Void, Never>? in
            cancelled = true
            dspPending.removeAll(keepingCapacity: false)
            defer { dspChain = nil }
            return dspChain
        }
        chain?.cancel()
        models.queue.async { [self] in live.cancel(); models.close(self); models.drop(id) }
    }
}

/// The 4B as the product's local language model: one system and one user
/// message, greedy, at most maxTokens. Each answer goes through the
/// research path's release rules (Dictation.insertText: empty, digits
/// changed, a number nobody said, a dropped question
/// or "not sure"); a refused answer is a failed part, which the Go core
/// keeps as recognised.
public struct LocalCleanupModel: LocalLanguageModel {
    public let models: LocalModels
    public var maxTokens = 512

    public init(models: LocalModels) { self.models = models }

    public func answer(_ messages: [CoreMessage]) async throws -> LocalAnswer {
        guard messages.count == 2, messages[0].role == "system", messages[1].role == "user" else {
            return .failed("the local model takes one system and one user message, got \(messages.map(\.role))")
        }
        let models = self.models, maxTokens = self.maxTokens
        do {
            let answer = try await models.run { () -> LocalAnswer in
                try Self.answer(messages, reminds: models.cleaner().takesReminders) { m, again in
                    let r = try models.clean(m, maxTokens: maxTokens, early: false, again: again, cancelled: { false })
                    return LocalAnswer(text: r.text, finishReason: r.stop == .eos ? "stop" : "length",
                                       promptTokens: r.promptTokens, completionTokens: r.outTokens)
                }
            }
            try Task.checkCancellation()
            return answer
        } catch let e as CancellationError {
            throw e
        } catch {
            return .failed("\(error)")
        }
    }

    /// The model's answer through the release rules. One they refuse for something a reminder can bring back is asked
    /// for once more with it; when that is refused too, the first refusal stands.
    static func answer(_ messages: [CoreMessage], reminds: Bool, run: ([CoreMessage], String?) throws -> LocalAnswer) rethrows -> LocalAnswer {
        let system = messages[0].content, user = messages[1].content
        let first = try run(messages, nil)
        var out = release(first, user: user, keepMeaning: true, system: system)
        CoreMLDecoder.trace?(outcome(out, user: user))
        guard reminds, let e = out.error, let reminder = reminder(e, chinese: input(user).unicodeScalars.contains { (0x4E00...0x9FFF).contains($0.value) }) else { return out }
        var m = messages
        m[1].content += "\n\n" + reminder
        // Checked against the plain message: the reminder is not something the user said.
        let second = release(try run(m, first.text), user: user, keepMeaning: true, system: system)
        CoreMLDecoder.trace?("again " + outcome(second, user: user))
        if second.error == nil, second.finishReason == "stop" { out = second }
        return out
    }

    /// What to add to the user message after this refusal; nil when asking again has not helped.
    static func reminder(_ error: String, chinese: Bool) -> String? {
        let all = [
            "hedge dropped": ("注意：要保留“可能”“大概”这类说法。", "Note: keep words such as \"might\" and \"maybe\"."),
            "uncertainty dropped": ("注意：要保留“不太确定”这类说法。", "Note: keep phrases such as \"I'm not totally sure, but\"."),
            "exclusion dropped": ("注意：说话人排除的选项（“不是 X”）也要写出来，不能省。", "Note: keep what the speaker rules out (\"not X\")."),
            "question dropped": ("注意：问句要保持问句，保留问号。", "Note: keep questions as questions."),
            "digits changed": ("注意：数字照原话写，一个都不要漏。", "Note: write the numbers exactly as spoken."),
        ]
        guard error.hasPrefix("refused: ") else { return nil }
        return all[String(error.dropFirst(9).prefix { $0 != ":" })].map { chinese ? $0.0 : $0.1 }
    }

    /// The answer as the release rules pass it (a lost question mark put back), or a failed part when they refuse it. A cut answer goes on as it is: the Go core keeps
    /// its part as recognised.
    /// `system` and the user message outside the speech are the prompt's rules and glossary (Dictation.insertText's `known`).
    public static func release(_ a: LocalAnswer, user: String, keepMeaning: Bool, system: String = "") -> LocalAnswer {
        guard a.error == nil, a.finishReason == "stop" else { return a }
        let speech = input(user)
        let (kept, why) = Dictation.insertText(a.text, input: speech, keepMeaning: keepMeaning,
                                               known: system + "\n" + user.replacingOccurrences(of: speech, with: ""))
        guard let kept else { return .failed("refused: \(why ?? "")") }
        var out = a
        // The checked text goes on, in the tags the Go core reads; an answer without them stays without.
        out.text = a.text.contains("<output>") ? "<output>\(kept)</output>" : kept
        return out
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
