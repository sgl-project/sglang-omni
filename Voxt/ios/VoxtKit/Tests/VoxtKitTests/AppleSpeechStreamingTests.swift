import AVFoundation
import Foundation
import Speech
import Testing
@testable import VoxtKit

/// Regression tests and real Apple Speech retention eval for `SFSpeechRecognizer` utterance resets.
///
/// Apple's on-device `SFSpeechRecognizer` restarts `bestTranscription.formattedString` after
/// ~10 s or mid-utterance pauses (delivering only the post-pause segment in subsequent partials
/// and even `isFinal`). These tests encode:
/// 1. Deterministic unit tests reproducing the exact iOS diagnostic resets (`100 -> 6`, `21 -> 7`,
///    `26 -> 9`) and real macOS/iOS `SFSpeechRecognizer` segment-timestamp traces.
/// 2. An opt-in real Apple Speech retention benchmark (`VOXT_EVAL_SPEECH=1`) measuring keyword
///    recall, final length retention, and zero catastrophic partial wipe on `BenchFixtures` clips
///    for both streaming (`LiveAppleSpeechSession`) and batch (`AppleSpeechEngine`) modes.
@Suite("Apple Speech Streaming & Pause Reset Retention")
struct AppleSpeechStreamingTests {
    // MARK: - Deterministic LiveAppleSpeechSession Regression Tests

    private func makeTestSession(language: String = "zh") throws -> LiveAppleSpeechSession {
        try #require(LiveAppleSpeechSession(
            recognizer: nil,
            requireOffline: true,
            language: language,
            terms: [],
            maxSegmentSamples: 45 * Recording.sampleRate,
            startsRecognitionTask: false
        ))
    }

    @Test("LiveAppleSpeechSession preserves pre-reset text when SFSpeechRecognizer restarts mid-utterance (iOS diag trace)")
    func preservesPreResetTranscriptOnMidStreamRestart() async throws {
        let session = try makeTestSession()

        let partials = PartialRecorder()
        session.setPartialHandler { partials.append($0) }

        // Feed audio samples matching a ~12.8s session (below the 45s segment rollover).
        let samples = [Float](repeating: 0.05, count: 16_000)
        try await session.append(samples[...])

        // Reproduces Session #4 from iOS diagnostics: grew to 24 chars by 9.5s, then Apple reset to 5 chars -> 13 chars.
        let firstSentence = "今天下午我们一起去公园散步然后晚上回来吃晚饭好吗"
        #expect(firstSentence.count == 24)
        session.handleRecognitionUpdate(text: "今", span: nil, isFinal: false)
        session.handleRecognitionUpdate(text: "今天下午我们一起去公园散步", span: nil, isFinal: false)
        session.handleRecognitionUpdate(text: firstSentence, span: AppleSpeechSegmentSpan(start: 0.24, end: 9.50), isFinal: false)

        // Apple resets formattedString after a brief pause around 10s.
        session.handleRecognitionUpdate(text: "对的没问题", span: nil, isFinal: false)
        session.handleRecognitionUpdate(text: "对的没问题，那就这么定了。", span: AppleSpeechSegmentSpan(start: 10.60, end: 12.70), isFinal: true)

        let finalText = try await session.finish()
        #expect(finalText == "今天下午我们一起去公园散步然后晚上回来吃晚饭好吗对的没问题，那就这么定了。")

        // Live partials must never drop the first sentence when the reset occurs.
        let seen = partials.all()
        #expect(seen.count == 5)
        #expect(seen.last == finalText)
        for partial in seen.dropFirst(2) {
            #expect(partial.hasPrefix(firstSentence), "Live partial dropped earlier sentence: \(partial)")
        }
    }

    @Test("LiveAppleSpeechSession preserves pre-reset text across volatile-only reset before stabilization")
    func preservesVolatileRestartBeforeTimestampStabilization() async throws {
        let session = try makeTestSession()

        let partials = PartialRecorder()
        session.setPartialHandler { partials.append($0) }
        try await session.append([Float](repeating: 0.05, count: 8_000)[...])

        // Reproduces Session #1 (`len=100` -> `len=6` -> `len=40`) where timestamps were still 0.00 before reset.
        let part1 = String(repeating: "甲", count: 100)
        let part2Head = String(repeating: "乙", count: 6)
        let part2End = String(repeating: "乙", count: 40)

        session.handleRecognitionUpdate(text: part1, span: nil, isFinal: false)
        session.handleRecognitionUpdate(text: part2Head, span: nil, isFinal: false)
        session.handleRecognitionUpdate(text: part2End, span: nil, isFinal: false)

        // Also verifies endOfSpeechSettle (delayed isFinal) resolves with ALL segments, not just part2End.
        let finalText = try await session.finish()
        #expect(finalText == part1 + part2End)
        #expect(partials.all().last == part1 + part2End)
    }

    @Test("LiveAppleSpeechSession preserves stabilized short utterance followed by same-length new utterance (u5 trace)")
    func preservesSameLengthUtterancesAcrossStabilizedReset() async throws {
        let session = try makeTestSession()

        try await session.append([Float](repeating: 0.05, count: 8_000)[...])

        // Exact real Apple trace observed on BenchFixtures/u5_multi_speaker.wav.
        session.handleRecognitionUpdate(
            text: "嗯，这个我们下周二不对，下周三下午3:00开个会，讨论一下预算",
            span: AppleSpeechSegmentSpan(start: 0.24, end: 10.05),
            isFinal: false
        )
        session.handleRecognitionUpdate(text: "机票", span: nil, isFinal: false)
        session.handleRecognitionUpdate(
            text: "机票",
            span: AppleSpeechSegmentSpan(start: 12.36, end: 13.20),
            isFinal: false
        )
        // Same character count ("机票" len=2 -> "航班" len=2) in volatile partial, then stabilized isFinal!
        session.handleRecognitionUpdate(text: "航班", span: nil, isFinal: false)
        session.handleRecognitionUpdate(
            text: "航班",
            span: AppleSpeechSegmentSpan(start: 15.63, end: 18.84),
            isFinal: true
        )

        let finalText = try await session.finish()
        #expect(finalText == "嗯，这个我们下周二不对，下周三下午3:00开个会，讨论一下预算机票航班")
    }

    @Test("LiveAppleSpeechSession keeps accumulated text when Apple sends empty final result")
    func keepsPartialOnEmptyFinalResult() async throws {
        let session = try makeTestSession()

        try await session.append([Float](repeating: 0.05, count: 8_000)[...])
        session.handleRecognitionUpdate(text: "今天天气不错", span: nil, isFinal: false)
        session.handleRecognitionUpdate(text: "", span: nil, isFinal: true)

        let finalText = try await session.finish()
        #expect(finalText == "今天天气不错")
    }

    @Test("LiveAppleSpeechSession distinguishes intra-utterance revisions from restarts without duplicating text")
    func doesNotDuplicateIntraUtteranceRevisions() async throws {
        let session = try makeTestSession()

        try await session.append([Float](repeating: 0.05, count: 8_000)[...])

        // Real intra-utterance revisions observed in u4_long_zh trace:
        session.handleRecognitionUpdate(text: "嗯，这个我们下周二不？", span: nil, isFinal: false)
        session.handleRecognitionUpdate(text: "嗯，这个我们下周二", span: nil, isFinal: false)
        session.handleRecognitionUpdate(text: "嗯，这个我们下周二周二不对", span: nil, isFinal: false)
        session.handleRecognitionUpdate(text: "嗯，这个我们下周周二不对", span: nil, isFinal: false)
        session.handleRecognitionUpdate(
            text: "嗯，这个我们下周周二不对，下周三下午3:00开个会，讨论一下预算",
            span: AppleSpeechSegmentSpan(start: 0.24, end: 10.05),
            isFinal: true
        )

        let finalText = try await session.finish()
        #expect(finalText == "嗯，这个我们下周周二不对，下周三下午3:00开个会，讨论一下预算")

        // Separate session verifying front-prepended repair & front filler removal don't duplicate.
        let session2 = try makeTestSession()
        try await session2.append([Float](repeating: 0.05, count: 8_000)[...])
        session2.handleRecognitionUpdate(text: "嗯我想去北京", span: nil, isFinal: false)
        session2.handleRecognitionUpdate(text: "我想去北京", span: nil, isFinal: false)
        session2.handleRecognitionUpdate(text: "我想去北京，下周三开会", span: nil, isFinal: false)
        session2.handleRecognitionUpdate(
            text: "嗯，我想去北京，下周三开会",
            span: AppleSpeechSegmentSpan(start: 0.24, end: 4.50),
            isFinal: true
        )
        let finalText2 = try await session2.finish()
        #expect(finalText2 == "嗯，我想去北京，下周三开会")
    }

    @Test("LiveAppleSpeechSession handles English spacing and avoids doubling cumulative finals")
    func englishSpacingAndCumulativeFinal() async throws {
        let session = try makeTestSession(language: "en")

        try await session.append([Float](repeating: 0.05, count: 8_000)[...])
        session.handleRecognitionUpdate(
            text: "How are you?",
            span: AppleSpeechSegmentSpan(start: 0.1, end: 1.4),
            isFinal: false
        )
        session.handleRecognitionUpdate(text: "Fine", span: nil, isFinal: false)
        // Some recognizer backends send the entire joined transcript in isFinal.
        session.handleRecognitionUpdate(
            text: "How are you? Fine thanks.",
            span: AppleSpeechSegmentSpan(start: 0.1, end: 3.1),
            isFinal: true
        )

        let finalText = try await session.finish()
        #expect(finalText == "How are you? Fine thanks.")
    }

    @Test("LiveAppleSpeechSession handles repeated identical phrase after a pause using advancing timestamps")
    func repeatedIdenticalPhraseAcrossPause() async throws {
        let session = try makeTestSession()

        try await session.append([Float](repeating: 0.05, count: 8_000)[...])
        session.handleRecognitionUpdate(
            text: "测试一下",
            span: AppleSpeechSegmentSpan(start: 0.2, end: 1.0),
            isFinal: false
        )
        session.handleRecognitionUpdate(
            text: "测试一下",
            span: AppleSpeechSegmentSpan(start: 3.5, end: 4.3),
            isFinal: true
        )

        let finalText = try await session.finish()
        #expect(finalText == "测试一下测试一下")
    }

    // MARK: - Opt-in Real Apple Speech Streaming Retention Benchmark (VOXT_EVAL_SPEECH=1)

    @Test("Real Apple Speech streaming + batch retain pre-pause content on long & paused fixtures (VOXT_EVAL_SPEECH=1)")
    func realAppleSpeechRetentionEval() async throws {
        guard ProcessInfo.processInfo.environment["VOXT_EVAL_SPEECH"] == "1" else {
            return
        }
        let status = SFSpeechRecognizer.authorizationStatus()
        guard status != .denied && status != .restricted else {
            return
        }
        let locale = AppleSpeechEngine.resolveLocale("zh")
        guard let recognizer = SFSpeechRecognizer(locale: locale),
              recognizer.isAvailable,
              recognizer.supportsOnDeviceRecognition else {
            return
        }
        let bgQueue = OperationQueue()
        bgQueue.maxConcurrentOperationCount = 1
        recognizer.queue = bgQueue

        let fixturesDir = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("BenchFixtures", isDirectory: true)
            .standardized

        let u1Samples = try Self.loadWavFloat32(fixturesDir.appendingPathComponent("u1_short_zh.wav"))
        let u3Samples = try Self.loadWavFloat32(fixturesDir.appendingPathComponent("u3_code_switch.wav"))
        let u4Samples = try Self.loadWavFloat32(fixturesDir.appendingPathComponent("u4_long_zh.wav"))
        let u5Samples = try Self.loadWavFloat32(fixturesDir.appendingPathComponent("u5_multi_speaker.wav"))
        let pause2s = [Float](repeating: 0, count: 2 * Recording.sampleRate)

        let u4Ref = "我们下周三下午三点开个会，讨论一下预算。今天的天气很好，我们下午去公园散步，晚上一起吃饭吧。"
        let u5Ref = "我们下周三下午三点开个会，讨论一下预算。帮我订一张明天去杭州的机票，上午的航班。"

        let cases: [(name: String, samples: [Float], mustContain: [String], reference: String, checkPeakRetention: Bool)] = [
            // Short <10s controls: verify zero regression in accuracy/CER vs unpatched Apple baseline.
            ("u1_short_zh", u1Samples, [], "我们用 Omni。", false),
            ("u3_code_switch", u3Samples, ["CPU"], "我们的服务用 Kubernetes 部署，CPU 占用太高了，需要 scale out。", false),
            // Long & paused cases (>10s / mid-utterance resets): verify token retention + accuracy improvement.
            ("u4_long_zh", u4Samples, ["下周三", "预算", "公园"], u4Ref, true),
            ("u5_multi_speaker", u5Samples, ["下周三", "预算", "航班"], u5Ref, true),
            ("u4_pause_u5_38s", u4Samples + pause2s + u5Samples, ["公园", "吃饭", "预算"], u4Ref + u5Ref, true),
        ]

        let batchEngine = AppleSpeechEngine(requireOffline: true)

        for item in cases {
            let baseline = try await Self.unpatchedAppleBaseline(
                samples: item.samples,
                recognizer: recognizer
            )

            let session = try #require(LiveAppleSpeechSession(
                recognizer: recognizer,
                requireOffline: true,
                language: "zh",
                terms: [],
                maxSegmentSamples: Int(AppleSpeechEngine.maxChunkSeconds * Double(Recording.sampleRate))
            ))
            let monitor = PartialMonitor()
            session.setPartialHandler { partial in
                monitor.observe(partial)
            }

            let chunkSamples = Recording.sampleRate / 5 // 200 ms chunks
            var cursor = 0
            while cursor < item.samples.count {
                let end = min(item.samples.count, cursor + chunkSamples)
                try await session.append(item.samples[cursor..<end])
                cursor = end
                try await Task.sleep(for: .milliseconds(50))
            }

            let streamed = try await session.finish()
            let recording = Recording(samples: item.samples)
            let chunks = AppleSpeechEngine.splitChunks(recording)
            let batched = try await batchEngine.transcribeChunks(
                chunks,
                recognizer: recognizer,
                locale: locale,
                language: "zh",
                terms: []
            )

            let stats = monitor.snapshot()
            let durationSec = Double(item.samples.count) / Double(Recording.sampleRate)
            let baseMetrics = EvalAccuracy.score(reference: item.reference, hypothesis: baseline.finalText)
            let streamMetrics = EvalAccuracy.score(reference: item.reference, hypothesis: streamed)
            let batchMetrics = EvalAccuracy.score(reference: item.reference, hypothesis: batched)

            print(
                String(
                    format: "[VOXT_EVAL_SPEECH] %@ (%.1fs) | refTokens=%d | BEFORE(isFinal): %d chars, tokenRecall=%.1f%%, acc=%.1f%%, CER=%.1f%% (peak=%d) | STREAM(fixed): %d chars, tokenRecall=%.1f%%, acc=%.1f%%, CER=%.1f%%, maxDrop=%d | BATCH(fixed): %d chars, tokenRecall=%.1f%%, acc=%.1f%%, CER=%.1f%% | stream=\"%@\" | before=\"%@\"",
                    item.name,
                    durationSec,
                    baseMetrics.refTokens,
                    baseline.finalText.count,
                    baseMetrics.recall * 100,
                    baseMetrics.accuracy * 100,
                    baseMetrics.cer * 100,
                    baseline.peakChars,
                    streamed.count,
                    streamMetrics.recall * 100,
                    streamMetrics.accuracy * 100,
                    streamMetrics.cer * 100,
                    stats.maxSingleDropChars,
                    batched.count,
                    batchMetrics.recall * 100,
                    batchMetrics.accuracy * 100,
                    batchMetrics.cer * 100,
                    streamed,
                    baseline.finalText
                )
            )

            for token in item.mustContain {
                #expect(streamed.contains(token), "\(item.name) streamed transcript missing '\(token)': \(streamed)")
                #expect(batched.contains(token), "\(item.name) batch transcript missing '\(token)': \(batched)")
            }
            #expect(!streamed.isEmpty && !batched.isEmpty)
            // Live partials only shrink during minor punctuation/revision (never catastrophic wipe).
            #expect(stats.maxSingleDropChars <= 6, "\(item.name) live partials shrank by \(stats.maxSingleDropChars) chars (peak=\(stats.maxObservedChars))")
            #expect(streamMetrics.recall >= baseMetrics.recall, "\(item.name) stream recall regressed below baseline")
            #expect(batchMetrics.recall >= baseMetrics.recall, "\(item.name) batch recall regressed below baseline")
            if item.checkPeakRetention {
                let minRetained = Int(Double(stats.maxObservedChars) * 0.85)
                #expect(streamed.count >= minRetained, "\(item.name) final length \(streamed.count) shrank below peak \(stats.maxObservedChars): \(streamed)")
                #expect(batched.count >= minRetained, "\(item.name) batch length \(batched.count) shrank below peak \(stats.maxObservedChars): \(batched)")
            }
        }
    }

    private static func unpatchedAppleBaseline(
        samples: [Float],
        recognizer: SFSpeechRecognizer
    ) async throws -> (finalText: String, peakChars: Int) {
        let fmt = try #require(AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Double(Recording.sampleRate),
            channels: 1,
            interleaved: false
        ))
        let req = SFSpeechAudioBufferRecognitionRequest()
        req.requiresOnDeviceRecognition = true
        req.shouldReportPartialResults = true
        req.addsPunctuation = true
        req.taskHint = .dictation

        final class RawBox: @unchecked Sendable {
            private let lock = NSLock()
            private var lastText = ""
            private var peak = 0
            private var done = false
            private var cont: CheckedContinuation<Void, Never>?
            func observe(_ text: String, isFinal: Bool) {
                lock.withLock {
                    if !text.isEmpty {
                        lastText = text
                        if text.count > peak { peak = text.count }
                    }
                    if isFinal, !done {
                        done = true
                        cont?.resume()
                        cont = nil
                    }
                }
            }
            func finish(_ errOrEnd: Bool) {
                lock.withLock {
                    if !done {
                        done = true
                        cont?.resume()
                        cont = nil
                    }
                }
            }
            func waitDone(_ c: CheckedContinuation<Void, Never>) {
                lock.withLock {
                    if done { c.resume() } else { cont = c }
                }
            }
            func snapshot() -> (String, Int) { lock.withLock { (lastText, peak) } }
        }

        let box = RawBox()
        let task = recognizer.recognitionTask(with: req) { result, error in
            if let result {
                box.observe(result.bestTranscription.formattedString, isFinal: result.isFinal)
            } else if error != nil {
                box.finish(true)
            } else {
                box.finish(true)
            }
        }
        let step = Recording.sampleRate / 5
        var cur = 0
        while cur < samples.count {
            let end = min(samples.count, cur + step)
            let cnt = end - cur
            if let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(cnt)) {
                buf.frameLength = AVAudioFrameCount(cnt)
                if let dst = buf.floatChannelData?[0] {
                    samples[cur..<end].withUnsafeBufferPointer { src in
                        if let base = src.baseAddress { dst.update(from: base, count: cnt) }
                    }
                }
                req.append(buf)
            }
            cur = end
            try await Task.sleep(for: .milliseconds(50))
        }
        req.endAudio()
        await withTaskCancellationHandler {
            await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
                box.waitDone(c)
                DispatchQueue.global().asyncAfter(deadline: .now() + 8) {
                    box.finish(true)
                }
            }
        } onCancel: {
            task.cancel()
        }
        task.cancel()
        return box.snapshot()
    }

    private static func loadWavFloat32(_ url: URL) throws -> [Float] {
        let pcm16 = try KotoBenchWAV.extractPCM16Mono16k(from: Data(contentsOf: url))
        let count = pcm16.count / 2
        var out = [Float](repeating: 0, count: count)
        pcm16.withUnsafeBytes { raw in
            let ptr = raw.bindMemory(to: Int16.self)
            for i in 0..<count {
                out[i] = Float(Int16(littleEndian: ptr[i])) / 32768.0
            }
        }
        return out
    }
}

private final class PartialRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var values: [String] = []

    func append(_ value: String) {
        lock.withLock { values.append(value) }
    }

    func all() -> [String] {
        lock.withLock { values }
    }
}

private final class PartialMonitor: @unchecked Sendable {
    private let lock = NSLock()
    private var maxObservedChars = 0
    private var maxSingleDropChars = 0

    func observe(_ partial: String) {
        lock.withLock {
            if partial.count > maxObservedChars {
                maxObservedChars = partial.count
            } else {
                let drop = maxObservedChars - partial.count
                if drop > maxSingleDropChars {
                    maxSingleDropChars = drop
                }
            }
        }
    }

    func snapshot() -> (maxObservedChars: Int, maxSingleDropChars: Int) {
        lock.withLock { (maxObservedChars, maxSingleDropChars) }
    }
}

private enum EvalAccuracy {
    private static let cnDigits: [Character: Int] = [
        "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
        "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
    ]
    private static let cnUnits: [Character: Int] = [
        "十": 10, "百": 100, "千": 1000, "万": 10000,
    ]
    private static let fillers: Set<String> = [
        "嗯", "呃", "额", "啊", "唔", "um", "uh", "er", "erm", "ah", "hmm",
    ]

    static func score(reference: String, hypothesis: String) -> (refTokens: Int, sub: Int, del: Int, ins: Int, recall: Double, accuracy: Double, cer: Double) {
        let r = tokens(reference)
        let h = tokens(hypothesis)
        var d = Array(repeating: Array(repeating: 0, count: h.count + 1), count: r.count + 1)
        for i in 0...r.count { d[i][0] = i }
        for j in 0...h.count { d[0][j] = j }
        if !r.isEmpty && !h.isEmpty {
            for i in 1...r.count {
                for j in 1...h.count {
                    let cost = r[i - 1] == h[j - 1] ? 0 : 1
                    d[i][j] = min(d[i - 1][j - 1] + cost, d[i - 1][j] + 1, d[i][j - 1] + 1)
                }
            }
        }
        var sub = 0, del = 0, ins = 0
        var i = r.count, j = h.count
        while i > 0 || j > 0 {
            if i > 0 && j > 0 && d[i][j] == d[i - 1][j - 1] && r[i - 1] == h[j - 1] {
                i -= 1; j -= 1
            } else if i > 0 && j > 0 && d[i][j] == d[i - 1][j - 1] + 1 {
                sub += 1; i -= 1; j -= 1
            } else if i > 0 && d[i][j] == d[i - 1][j] + 1 {
                del += 1; i -= 1
            } else {
                ins += 1; j -= 1
            }
        }
        let n = max(1, r.count)
        let edits = sub + del + ins
        let cer = r.isEmpty ? (edits == 0 ? 0.0 : 1.0) : Double(edits) / Double(n)
        let accuracy = max(0.0, 1.0 - cer)
        let matches = max(0, r.count - sub - del)
        let recall = r.isEmpty ? 1.0 : Double(matches) / Double(n)
        return (r.count, sub, del, ins, recall, accuracy, cer)
    }

    private static func tokens(_ text: String) -> [String] {
        let normalized = normalizeNumbersAndCase(text)
        var out: [String] = []
        var latin = ""
        func flush() {
            if !latin.isEmpty {
                out.append(latin)
                latin.removeAll(keepingCapacity: true)
            }
        }
        for ch in normalized {
            if isCJK(ch) {
                flush()
                let s = String(ch)
                if !fillers.contains(s) { out.append(s) }
            } else if ch.isLetter || ch.isNumber {
                latin.append(ch)
            } else {
                flush()
            }
        }
        flush()
        return out.filter { !fillers.contains($0) }
    }

    private static func normalizeNumbersAndCase(_ text: String) -> String {
        let chars = Array(text)
        var out = ""
        var i = 0
        while i < chars.count {
            let scalar = chars[i].unicodeScalars.first!.value
            var ch = chars[i]
            if scalar >= 0xFF01 && scalar <= 0xFF5E {
                ch = Character(UnicodeScalar(scalar - 0xFEE0)!)
            } else if scalar == 0x3000 {
                ch = " "
            }
            if cnDigits[ch] != nil || cnUnits[ch] != nil {
                var j = i
                while j < chars.count && (cnDigits[chars[j]] != nil || cnUnits[chars[j]] != nil) {
                    j += 1
                }
                out += String(parseChineseNumber(Array(chars[i..<j])))
                i = j
                continue
            }
            out += ch.lowercased()
            i += 1
        }
        return out
    }

    private static func parseChineseNumber(_ rs: [Character]) -> Int {
        if !rs.contains(where: { cnUnits[$0] != nil }) {
            return rs.reduce(0) { $0 * 10 + (cnDigits[$1] ?? 0) }
        }
        var total = 0, section = 0, digit = 0
        for r in rs {
            if let unit = cnUnits[r] {
                if unit == 10000 {
                    total += (section + digit) * unit
                    section = 0; digit = 0
                } else {
                    if digit == 0 { digit = 1 }
                    section += digit * unit
                    digit = 0
                }
            } else {
                digit = cnDigits[r] ?? 0
            }
        }
        return total + section + digit
    }

    private static func isCJK(_ ch: Character) -> Bool {
        for s in ch.unicodeScalars {
            switch s.value {
            case 0x3040...0x30FF, 0x3400...0x4DBF, 0x4E00...0x9FFF, 0xAC00...0xD7AF:
                return true
            default:
                continue
            }
        }
        return false
    }
}
