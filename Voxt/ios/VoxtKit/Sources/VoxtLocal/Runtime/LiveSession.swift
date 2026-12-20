import Foundation

/// K2/K5: one recording's ASR driven by session input (append / finish / cancel) instead of a whole WAV, so the product's
/// ~200 ms audio callbacks can feed it. Holds every sample (the final transcript needs them all) and, for this recording only,
/// the transcripts of finished pieces (A1 reuse) and their token ids (A4 drafts). `earlyIfDue` transcribes the newest
/// multiple of `every` seconds heard; the caller runs it off the audio thread and only ever with the newest snapshot.
/// Cleanup is not here yet: K2 first proves the transcript path.
/// J1.3: the options a live transcript can take. Replay, probe and session each log what was asked and what ran.
struct LiveConfig: Equatable {
    var every = 4.0, asrSpec = true, segmented = true, prune = true, pauseGate = false
    var record: [String: Any] {
        ["every_s": every, "asr_spec": asrSpec, "segmented": segmented, "prune": prune, "pause_gate": pauseGate]
    }
}

final class LiveASRSession {
    enum Failure: Error, Equatable { case outOfOrder(expected: Int, got: Int), closed, unsupported(String) }
    enum State: Equatable { case recording, finished, cancelled }

    let asr: QwenASR
    let every: Int  // samples between early transcripts
    let asrSpec: Bool
    private(set) var samples: [Float] = []
    private(set) var state = State.recording
    private(set) var earlyRuns = 0
    private var nextSeq = 0
    private(set) var lastEarly = 0
    let tc: TranscriptCache

    let requested: LiveConfig
    /// What this session runs, read back from the parts that run it.
    var effective: LiveConfig {
        LiveConfig(every: Double(every) / 16000, asrSpec: tc.asrSpec, segmented: tc.segmented, prune: tc.prune, pauseGate: false)
    }

    convenience init(asr: QwenASR, everySeconds: Double = 4, asrSpec: Bool = true) {
        try! self.init(asr: asr, config: LiveConfig(every: everySeconds, asrSpec: asrSpec))  // the L2/M6 choice: segmented, pruned
    }

    /// Throws for an option the session does not have (the pause gate exists only in the replay), instead of ignoring it.
    init(asr: QwenASR, config: LiveConfig) throws {
        if config.pauseGate { throw Failure.unsupported("pause_gate") }
        self.asr = asr; self.every = Int(config.every * 16000); self.asrSpec = config.asrSpec; requested = config
        tc = TranscriptCache(asr: asr, asrSpec: config.asrSpec, segmented: config.segmented, prune: config.prune)
    }

    /// 16 kHz mono Float PCM. `seq` must be 0, 1, 2, ... with no gap or repeat; nothing is accepted after finish or cancel.
    func append(_ chunk: [Float], seq: Int) throws {
        guard state == .recording else { throw Failure.closed }
        guard seq == nextSeq else { throw Failure.outOfOrder(expected: nextSeq, got: seq) }
        nextSeq += 1
        samples += chunk
    }

    /// The transcript of the newest whole multiple of `every` heard, if one is due; nil if none is due or `cancelled()` says stop.
    func earlyIfDue(cancelled: () -> Bool = { false }) throws -> QwenASR.Result? {
        guard state == .recording else { throw Failure.closed }
        let n = samples.count / every * every
        guard n > lastEarly else { return nil }
        lastEarly = n; earlyRuns += 1
        return try transcript(n, stop: { cancelled() || self.state != .recording })
    }

    /// Everything heard, including a tail shorter than one chunk or one interval. Ends the session.
    func finish() throws -> QwenASR.Result {
        guard state == .recording else { throw Failure.closed }
        state = .finished
        return try transcript(samples.count, stop: { false })!
    }

    /// Drops the transcripts kept for this recording; a running early transcript stops at its next check.
    func cancel() { state = .cancelled; tc.reset() }

    private func transcript(_ n: Int, stop: () -> Bool) throws -> QwenASR.Result? { try tc.transcript(samples, n, stop: stop) }
}

/// K3: which recording owns the model and the text field. One serial queue runs all model work (a single writer); each
/// recording gets a version, and a result is handed on only if its version is still the current one, so a cancelled
/// recording's late early-transcript or final can never reach the next recording, the history or the text field.
/// The final outcome says whether the text may be inserted: only a complete transcript is.
final class DictationCoordinator {
    enum Outcome: Equatable { case complete(String), incomplete(String), cancelled, failed(String) }
    let asr: QwenASR
    let model = DispatchQueue(label: "voxt.model")  // the only queue that touches asr
    private let lock = NSLock()
    private var version = 0
    private var session: LiveASRSession?
    private(set) var delivered: [(version: Int, text: String)] = []  // what reached the "text field", in order

    init(asr: QwenASR) { self.asr = asr }

    // J2.3: a session is touched only on the model queue (as LocalStream does); the lock guards version and session alone.
    func start() -> Int {
        lock.lock(); defer { lock.unlock() }
        if let old = session { model.async { old.cancel() } }
        version += 1; session = LiveASRSession(asr: asr)
        return version
    }
    func cancel(_ v: Int) {
        lock.lock(); defer { lock.unlock() }
        if v == version, let old = session { model.async { old.cancel() }; session = nil }
    }
    private func current(_ v: Int) -> LiveASRSession? { lock.lock(); defer { lock.unlock() }; return v == version ? session : nil }

    func append(_ v: Int, _ chunk: [Float], seq: Int) throws {
        guard let s = current(v) else { return }
        model.async { try? s.append(chunk, seq: seq) }  // out of order or after finish: dropped, as LocalStream does
    }

    /// Early transcript on the model queue; the result is dropped if the recording changed meanwhile.
    func early(_ v: Int, done: @escaping (String?) -> Void) {
        model.async { [self] in
            guard let s = current(v), let r = try? s.earlyIfDue(cancelled: { self.current(v) == nil }) else { return done(nil) }
            done(current(v) == nil ? nil : r.text)
        }
    }

    /// Final transcript on the model queue. Only `.complete` is written to `delivered`.
    func finish(_ v: Int) -> Outcome {
        model.sync { [self] in
            guard let s = current(v) else { return .cancelled }
            do {
                let r = try s.finish()
                lock.lock(); defer { lock.unlock() }
                guard v == version else { return .cancelled }
                if !r.hitEOS { return .incomplete(r.text) }
                delivered.append((v, r.text)); return .complete(r.text)
            } catch { return .failed("\(error)") }
        }
    }
}

/// K5: the same session with cleanup wired in. Each early transcript is also cleaned (prefilling the recording's prompt into the
/// KV and keeping the draft ids); the final cleanup reuses both, exactly as LiveReplay does, but fed by append/finish.
final class LiveDictationSession {
    let asr: LiveASRSession
    let c: CoreMLClean
    let system: String, userTemplate: String
    private(set) var dc: DictationCleanup!
    var earlyCleans: Int { dc.done }
    init(asr: QwenASR, cleaner: CoreMLClean, system: String, userTemplate: String) {
        self.asr = LiveASRSession(asr: asr); c = cleaner; self.system = system; self.userTemplate = userTemplate
        dc = DictationCleanup(tc: self.asr.tc) { [unowned self] t, same, early, cancelled in
            c.sameRecording = same; c.earlyDraft = early
            defer { c.sameRecording = false; c.earlyDraft = [] }
            return try c.clean(system: system, user: userTemplate.replacingOccurrences(of: Dictation.slot, with: t), maxTokens: 512, cancelled: cancelled)
        }
    }
    func append(_ chunk: [Float], seq: Int) throws { try asr.append(chunk, seq: seq) }
    func earlyIfDue(cancelled: @escaping () -> Bool = { false }) throws {
        guard let r = try asr.earlyIfDue(cancelled: cancelled) else { return }
        do { try dc.earlyPass(asr.samples, asr.lastEarly, wholeText: r.text, cancelled: { cancelled() || self.asr.state != .recording }) } catch is LlamaClean.Cancelled {}
    }
    /// `segments` is 0 when the whole transcript was cleaned (see DictationCleanup). `insert` goes through the same checks
    /// as Dictation.run: a refused answer inserts Dictation.fallbackText, a transcript cut before EOS inserts nothing, and
    /// `fallback` says why.
    func finish() throws -> Dictation.Out {
        let a = try asr.finish()
        return try Dictation.finalize(a, user: userTemplate.replacingOccurrences(of: Dictation.slot, with: a.text)) {
            try dc.finish(asr.samples, fullText: a.text)
        }
    }
    func cancel() { asr.cancel(); dc.reset() }
}
