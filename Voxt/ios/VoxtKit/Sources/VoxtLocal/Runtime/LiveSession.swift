import Foundation

/// K2/K5: one recording's ASR driven by session input (append / finish / cancel) instead of a whole WAV, so the product's
/// ~200 ms audio callbacks can feed it. Holds every sample (the final transcript needs them all) and, for this recording only,
/// the transcripts of finished pieces (A1 reuse) and their token ids (A4 drafts). `earlyIfDue` transcribes the newest
/// multiple of `every` seconds heard; the caller runs it off the audio thread and only ever with the newest snapshot.
final class LiveASRSession {
    enum Failure: Error, Equatable { case outOfOrder(expected: Int, got: Int), closed }
    enum State: Equatable { case recording, finished, cancelled }

    let every: Int  // samples between early transcripts
    private(set) var samples: [Float] = []
    private(set) var state = State.recording
    private var nextSeq = 0
    private(set) var lastEarly = 0
    let tc: TranscriptCache

    /// `asr` is asked for at each transcript, not held: it may leave memory between two (LocalModels.recognizer).
    init(asr: @autoclosure @escaping () throws -> QwenASR, prompt: String? = nil, everySeconds: Double = 4) {
        every = Int(everySeconds * 16000)
        tc = TranscriptCache(asr: asr, prompt: prompt)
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
        lastEarly = n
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
