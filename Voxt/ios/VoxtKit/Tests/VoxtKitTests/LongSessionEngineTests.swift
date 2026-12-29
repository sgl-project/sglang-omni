import Foundation
import Testing
@testable import VoxtKit

@Suite struct LongSessionEngineTests {
    // MARK: - 1. TakeStore.readPCMRange (O(1) RAM seek/pread)

    @Test func takeStoreReadPCMRangeReadsExactSlicesAndClampsEOF() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-pcm-range-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = TakeStore(directory: dir)
        let take = try store.begin(feature: .transcribe, source: "")

        // Write 3 MB of deterministic bytes in 256 KB chunks while status is still `.recording`.
        let totalBytes = 3 * 1024 * 1024
        let chunkBytes = 256 * 1024
        for chunkIndex in 0..<(totalBytes / chunkBytes) {
            let baseOffset = chunkIndex * chunkBytes
            var chunk = Data(count: chunkBytes)
            chunk.withUnsafeMutableBytes { raw in
                let ptr = raw.bindMemory(to: UInt8.self)
                for i in 0..<chunkBytes {
                    let globalIdx = baseOffset + i
                    ptr[i] = UInt8((globalIdx * 31 + 17) & 0xFF)
                }
            }
            try store.appendPCM16(chunk, to: take.id)
        }

        #expect(store.pcmByteCount(take.id) == Int64(totalBytes))
        #expect(store.pcmByteCount(UUID()) == 0)

        func expectedBytes(offset: Int, length: Int) -> Data {
            var out = Data(count: length)
            out.withUnsafeMutableBytes { raw in
                let ptr = raw.bindMemory(to: UInt8.self)
                for i in 0..<length {
                    let globalIdx = offset + i
                    ptr[i] = UInt8((globalIdx * 31 + 17) & 0xFF)
                }
            }
            return out
        }

        // Start slice (while handle is still open for recording).
        let head = try store.readPCMRange(id: take.id, offset: 0, length: 4096)
        #expect(head == expectedBytes(offset: 0, length: 4096))

        // Mid-file arbitrary unaligned slice.
        let midOffset = 1_500_003
        let mid = try store.readPCMRange(id: take.id, offset: Int64(midOffset), length: 65_537)
        #expect(mid == expectedBytes(offset: midOffset, length: 65_537))

        // Near-EOF slice clamps cleanly to remaining bytes.
        let tailOffset = totalBytes - 1234
        let tail = try store.readPCMRange(id: take.id, offset: Int64(tailOffset), length: 10_000)
        #expect(tail.count == 1234)
        #expect(tail == expectedBytes(offset: tailOffset, length: 1234))

        // Offset at or past EOF returns empty Data.
        #expect(try store.readPCMRange(id: take.id, offset: Int64(totalBytes), length: 1024).isEmpty)
        #expect(try store.readPCMRange(id: take.id, offset: Int64(totalBytes + 5000), length: 1024).isEmpty)

        // Zero or negative length returns empty Data.
        #expect(try store.readPCMRange(id: take.id, offset: 100, length: 0).isEmpty)
        #expect(try store.readPCMRange(id: take.id, offset: 100, length: -5).isEmpty)
    }

    // MARK: - 2. SlidingWindowPolisher (O(1) prompt size on 15-min / 3,600-char session)

    @Test func slidingWindowPolisherFreezesSentenceAlignedBlocksWithO1BeforeContext() async throws {
        let recorded = RecordedPolishCalls()
        let polisher = SlidingWindowPolisher(
            config: SlidingWindowPolisherConfig(
                minBlockChars: 250,
                maxBlockChars: 350,
                carryMaxChars: 400,
                pauseThreshold: .seconds(2),
                pauseMinChars: 80,
                maxBeforeChars: 300
            )
        ) { input in
            await recorded.record(input)
            return "[P\(input.blockIndex)] \(input.rawText)"
        }

        // Build a ~3,648-char realistic 15-minute transcript (96 Chinese sentences, 38 chars each),
        // fed as realistic mid-sentence committed ASR utterances to verify unfinished sentence carry!
        let sentenceCount = 96
        var utterances: [String] = []
        var fullRaw = ""
        for idx in 1...sentenceCount {
            let tag = String(format: "%02d", idx)
            let partA = "第\(tag)段会议讨论了音频流切片、"
            let partB = "长时录音稳定性以及后台增量润色的关键工程指标。"
            utterances.append(partA)
            utterances.append(partB)
            fullRaw += partA + partB
        }
        #expect(fullRaw.count >= 3600)

        for utterance in utterances {
            await polisher.appendRaw(utterance)
        }

        let finalTranscript = await polisher.finish()
        let calls = await recorded.all()

        // Expect ~10–14 independent blocks for ~3,648 chars.
        #expect(calls.count >= 10 && calls.count <= 14)

        // Every intermediate block (excluding possible short final tail) must end at a sentence boundary
        // and stay within [250, 350] chars.
        for call in calls.dropLast() {
            #expect(call.rawText.count >= 250 && call.rawText.count <= 350)
            #expect(call.rawText.hasSuffix("。"))
        }

        // O(1) prompt size invariant: EVERY call's `beforeContext` is strictly <= 300 chars!
        #expect(calls.first?.beforeContext.isEmpty == true)
        for call in calls.dropFirst() {
            #expect(!call.beforeContext.isEmpty)
            #expect(call.beforeContext.count <= 300)
        }
        #expect(await polisher.maxObservedBeforeChars <= 300)

        // Verify full transcript completeness: every sentence index 01...96 appears in order.
        for idx in 1...sentenceCount {
            let marker = "第\(String(format: "%02d", idx))段"
            #expect(finalTranscript.contains(marker))
        }

        // Verify massive O(1) token savings vs naive full-document re-polishing.
        let slidingPromptChars = calls.reduce(0) { $0 + $1.beforeContext.count + $1.rawText.count }
        var naiveFullDocChars = 0
        var cumulative = 0
        for call in calls {
            cumulative += call.rawText.count
            naiveFullDocChars += cumulative
        }
        #expect(slidingPromptChars * 3 < naiveFullDocChars)
    }

    @Test func slidingWindowPolisherAchievesMassiveTokenReductionOnSimulatedOneHourSession() async throws {
        // Simulate a 1-hour spoken session (~18,000 Chinese chars / ~60 blocks).
        let recorded = RecordedPolishCalls()
        let polisher = SlidingWindowPolisher { input in
            await recorded.record(input)
            return input.rawText
        }

        for idx in 1...480 {
            let tag = String(format: "%03d", idx)
            await polisher.appendRaw("第\(tag)段讨论了长时间会议音频分段、增量润色缓存命中与断网补传的关键指标。")
        }
        _ = await polisher.finish()

        let calls = await recorded.all()
        #expect(calls.count >= 50 && calls.count <= 72)
        let maxBefore = calls.map(\.beforeContext.count).max() ?? 0
        #expect(maxBefore <= 300)

        let slidingTotalPromptChars = calls.reduce(0) { $0 + $1.beforeContext.count + $1.rawText.count }
        var naiveBlockFullDocChars = 0
        var cumulative = 0
        for call in calls {
            cumulative += call.rawText.count
            naiveBlockFullDocChars += cumulative
        }
        // Even if full-doc speculation only fired once per 250-char block, sliding window saves >15x.
        let blockRatio = Double(naiveBlockFullDocChars) / Double(max(1, slidingTotalPromptChars))
        #expect(blockRatio > 15.0)

        // Compared against old pause-cadence full-document speculation (~1 trigger every 10s = 360 triggers/hr
        // over 17,280 chars => avg 8,640 chars * 360 = 3,110,400 prompt chars), sliding window saves >60x!
        let oldSpeculativeOneHourChars = 360 * (cumulative / 2)
        let speculativeRatio = Double(oldSpeculativeOneHourChars) / Double(max(1, slidingTotalPromptChars))
        #expect(speculativeRatio > 60.0)
    }

    @Test func slidingWindowPolisherFlushesOnPauseAndIsolatesTransientErrors() async throws {
        struct TransientLLMError: Error {}
        let attemptCounter = AttemptCounter()

        let polisher = SlidingWindowPolisher(
            config: SlidingWindowPolisherConfig(
                minBlockChars: 250,
                maxBlockChars: 350,
                carryMaxChars: 400,
                pauseThreshold: .seconds(2),
                pauseMinChars: 80,
                maxBeforeChars: 300
            )
        ) { input in
            let attempt = await attemptCounter.increment(blockIndex: input.blockIndex)
            if input.blockIndex == 1 && attempt == 1 {
                throw TransientLLMError()
            }
            return "POLISHED[\(input.blockIndex)]:\(input.rawText)"
        }

        // Block 0: 95 chars (< 250), flushed via 2.0s pause.
        let b0 = "We reviewed the latency budget for the long recording pipeline and confirmed that the disk spool stays constant."
        #expect(b0.count >= 80 && b0.count < 250)
        await polisher.appendRaw(b0)
        // Short pause (1.0s) must NOT flush yet.
        await polisher.notePause(.seconds(1))
        #expect(await polisher.blockCount == 0)
        // Pause >= 2.0s flushes Block 0.
        await polisher.notePause(.seconds(2))
        #expect(await polisher.blockCount == 1)

        // Block 1: triggers transient error on first attempt, must preserve raw text and queue retry
        // WITHOUT blocking Block 2!
        let b1 = "This second block hits a simulated transient language model timeout and must preserve its raw words while queuing a retry."
        await polisher.appendRaw(b1)
        await polisher.notePause(.seconds(2))

        // Block 2: succeeds right after Block 1 failed.
        let b2 = "This third block arrives immediately afterward and must polish cleanly without being blocked by the earlier failure."
        await polisher.appendRaw(b2)
        await polisher.notePause(.seconds(2))

        let beforeRetry = await polisher.finish()
        let pendingRetries = await polisher.pendingRetryBlockIndices
        #expect(pendingRetries == [1])
        #expect(beforeRetry.contains("POLISHED[0]:"))
        #expect(beforeRetry.contains(b1)) // Raw text preserved!
        #expect(!beforeRetry.contains("POLISHED[1]:"))
        #expect(beforeRetry.contains("POLISHED[2]:"))

        // Now retry failed blocks -> Block 1 recovers and transcript updates cleanly.
        await polisher.retryFailedBlocks()
        #expect(await polisher.pendingRetryBlockIndices.isEmpty)
        let afterRetry = await polisher.currentTranscript()
        #expect(afterRetry.contains("POLISHED[1]:"))
    }

    // MARK: - 3. RotatingStreamCoordinator (0-drop proactive rotation, watchdog, loop guard, gap range)

    @Test func rotatingStreamCoordinatorProactivelyRotatesAcrossThreeSessionsWithZeroDroppedPCM() async throws {
        let factory = MockASRStreamFactory { index in
            MockASRStream(sessionIndex: index, finalText: "Segment \(index + 1).")
        }
        let clock = TestManualClock()

        let coordinator = RotatingStreamCoordinator(
            config: RotatingStreamConfig(
                softRotationAge: .milliseconds(100),
                hardRotationAge: .milliseconds(200),
                stallTimeout: .milliseconds(120),
                pauseDurationForSoftRotate: .milliseconds(20),
                sampleRate: 16_000
            ),
            now: { clock.now },
            streamFactory: { try await factory.open() }
        )

        try await coordinator.start()

        var allInputPCM = Data()
        let silentFrame = Self.makePCM16(amplitude: 0, byteCount: 640, tagSeed: 0)      // 20ms silence

        // Session 0: push speech + emit partial, reach softRotationAge (100ms), then 20ms silence -> soft rotate!
        for i in 0..<6 {
            let chunk = Self.makeTaggedPCM16(amplitude: 12_000, byteCount: 640, tag: UInt8(i + 1))
            allInputPCM.append(chunk)
            try await coordinator.pushPCM16(chunk)
            await factory.emitPartial(session: 0, text: "partial 0.\(i)")
            clock.advance(by: .milliseconds(20))
        }
        // Silence triggers clean soft rotation into Session 1.
        allInputPCM.append(silentFrame)
        try await coordinator.pushPCM16(silentFrame)
        clock.advance(by: .milliseconds(20))

        // Session 1: continuous speech (no pause) past hardRotationAge (200ms) -> hard rotate into Session 2!
        for i in 0..<11 {
            let chunk = Self.makeTaggedPCM16(amplitude: 12_000, byteCount: 640, tag: UInt8(50 + i))
            allInputPCM.append(chunk)
            try await coordinator.pushPCM16(chunk)
            await factory.emitPartial(session: 1, text: "partial 1.\(i)")
            clock.advance(by: .milliseconds(20))
        }

        // Session 2: push a few more chunks, then finish.
        for i in 0..<3 {
            let chunk = Self.makeTaggedPCM16(amplitude: 12_000, byteCount: 640, tag: UInt8(100 + i))
            allInputPCM.append(chunk)
            try await coordinator.pushPCM16(chunk)
            await factory.emitPartial(session: 2, text: "partial 2.\(i)")
            clock.advance(by: .milliseconds(20))
        }

        let transcript = try await coordinator.finish()
        let streams = await factory.openedStreams()

        #expect(streams.count >= 3)
        #expect(await coordinator.rotationCount >= 2)
        #expect(transcript == "Segment 1. Segment 2. Segment 3.")

        // Verify ZERO dropped PCM bytes across all rotated streams!
        var receivedAcrossAllStreams = Data()
        for s in streams {
            receivedAcrossAllStreams.append(await s.receivedPCM())
        }
        #expect(receivedAcrossAllStreams.count == allInputPCM.count)
        #expect(receivedAcrossAllStreams == allInputPCM)
        #expect(await coordinator.ackedPCMByteOffset == Int64(allInputPCM.count))
    }

    @Test func rotatingStreamCoordinatorRecoversFromStallWatchdog() async throws {
        let factory = MockASRStreamFactory { index in
            MockASRStream(sessionIndex: index, finalText: index == 0 ? "" : "Recovered after stall.")
        }
        let clock = TestManualClock()

        let coordinator = RotatingStreamCoordinator(
            config: RotatingStreamConfig(
                softRotationAge: .seconds(540),
                hardRotationAge: .seconds(600),
                stallTimeout: .milliseconds(120),
                sampleRate: 16_000
            ),
            now: { clock.now },
            streamFactory: { try await factory.open() }
        )

        try await coordinator.start()

        let speech = Self.makePCM16(amplitude: 15_000, byteCount: 640, tagSeed: 7)
        // Push 140ms of active speech with ZERO partials arriving -> must trip 120ms stall watchdog!
        for _ in 0..<7 {
            try await coordinator.pushPCM16(speech)
            clock.advance(by: .milliseconds(20))
        }

        let reasons = await coordinator.rotationReasons
        #expect(reasons.contains(.stallWatchdog))
        #expect(await factory.openedStreams().count >= 2)

        // Session 1 responds normally.
        try await coordinator.pushPCM16(speech)
        await factory.emitPartial(session: 1, text: "Recovered")
        let transcript = try await coordinator.finish()
        #expect(transcript.contains("Recovered after stall."))
    }

    @Test func rotatingStreamCoordinatorDetectsAndBreaksRepetitionLoop() async throws {
        // Direct unit check on collapseLoops matching Mac repeat.go semantics.
        #expect(RotatingStreamCoordinator.collapseLoops("你好测试测试测试测试测试") == "你好测试")
        #expect(RotatingStreamCoordinator.collapseLoops("对对对对对") == "对对对对对")
        #expect(RotatingStreamCoordinator.collapseLoops("100000000") == "100000000")
        #expect(RotatingStreamCoordinator.collapseLoops("哈哈哈哈哈哈哈哈") == "哈")

        let factory = MockASRStreamFactory { index in
            MockASRStream(
                sessionIndex: index,
                finalText: index == 0
                    ? "开头正常测试测试测试测试测试测试测试测试"
                    : "旋转后恢复正常。"
            )
        }
        let clock = TestManualClock()

        let coordinator = RotatingStreamCoordinator(
            config: RotatingStreamConfig(
                softRotationAge: .seconds(540),
                hardRotationAge: .seconds(600),
                stallTimeout: .seconds(30),
                sampleRate: 16_000
            ),
            now: { clock.now },
            streamFactory: { try await factory.open() }
        )

        try await coordinator.start()

        let speech = Self.makePCM16(amplitude: 12_000, byteCount: 640, tagSeed: 3)
        try await coordinator.pushPCM16(speech)
        await factory.emitPartial(session: 0, text: "开头正常测试测试测试测试测试")
        clock.advance(by: .milliseconds(20))
        // Next push observes the loop partial, commits collapsed text once, and rotates stream!
        try await coordinator.pushPCM16(speech)

        #expect(await coordinator.rotationReasons.contains(.repetitionLoop))
        #expect(await factory.openedStreams().count == 2)

        let transcript = try await coordinator.finish()
        #expect(transcript.contains("开头正常测试"))
        #expect(!transcript.contains("测试测试测试"))
        #expect(transcript.contains("旋转后恢复正常。"))
    }

    @Test func rotatingStreamCoordinatorEmitsExactAckedGapRangeOnNetworkDrop() async throws {
        struct SimulatedDropError: Error {}

        let factory = MockASRStreamFactory { index in
            // Session 1 fails on its 3rd send to simulate a mid-stream network drop.
            MockASRStream(
                sessionIndex: index,
                finalText: "Session \(index).",
                failOnSendNumber: index == 1 ? 3 : nil,
                sendError: SimulatedDropError()
            )
        }
        let clock = TestManualClock()
        let recordedGaps = RecordedGapRanges()

        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-gap-replay-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = TakeStore(directory: dir)
        let take = try store.begin(feature: .transcribe, source: "")

        let coordinator = RotatingStreamCoordinator(
            config: RotatingStreamConfig(
                softRotationAge: .milliseconds(60),
                hardRotationAge: .milliseconds(120),
                stallTimeout: .seconds(30),
                pauseDurationForSoftRotate: .milliseconds(20),
                sampleRate: 16_000
            ),
            now: { clock.now },
            onGapDetected: { range in
                Task { await recordedGaps.record(range) }
            },
            streamFactory: { try await factory.open() }
        )

        try await coordinator.start()

        // Session 0: 4 chunks of 640 bytes (2560 bytes total), then pause -> clean rotation!
        // Acked offset becomes 2560 + 640 = 3200 bytes.
        for i in 0..<4 {
            let chunk = Self.makeTaggedPCM16(amplitude: 12_000, byteCount: 640, tag: UInt8(i + 1))
            try store.appendPCM16(chunk, to: take.id)
            try await coordinator.pushPCM16(chunk)
            await factory.emitPartial(session: 0, text: "s0 \(i)")
            clock.advance(by: .milliseconds(20))
        }
        let pauseChunk = Self.makePCM16(amplitude: 0, byteCount: 640, tagSeed: 0)
        try store.appendPCM16(pauseChunk, to: take.id)
        try await coordinator.pushPCM16(pauseChunk)
        clock.advance(by: .milliseconds(20))

        let ackedAfterSession0 = await coordinator.ackedPCMByteOffset
        #expect(ackedAfterSession0 == 3200)

        // Session 1: sends 2 chunks OK (1280 bytes), 3rd chunk (640 bytes) hits network drop!
        // Unacked gap must cover exact range 3200..<5120 (3 chunks = 1920 bytes).
        var expectedGapData = Data()
        for i in 0..<3 {
            let chunk = Self.makeTaggedPCM16(amplitude: 12_000, byteCount: 640, tag: UInt8(20 + i))
            expectedGapData.append(chunk)
            try store.appendPCM16(chunk, to: take.id)
            try await coordinator.pushPCM16(chunk)
            clock.advance(by: .milliseconds(20))
        }

        // Wait briefly for async gap callback delivery.
        for _ in 0..<50 {
            if !(await recordedGaps.all()).isEmpty { break }
            try await Task.sleep(for: .milliseconds(5))
        }

        let gaps = await recordedGaps.all()
        try #require(gaps.count == 1)
        let gap = gaps[0]
        #expect(gap == Int64(3200)..<Int64(5120))

        // Verify TakeStore.readPCMRange reads the EXACT dropped audio bytes for gap replay!
        let replayed = try store.readPCMRange(
            id: take.id,
            offset: gap.lowerBound,
            length: Int(gap.upperBound - gap.lowerBound)
        )
        #expect(replayed == expectedGapData)

        // Session 2 is now live and recovers cleanly on finish.
        let postRecovery = Self.makeTaggedPCM16(amplitude: 12_000, byteCount: 640, tag: 99)
        try store.appendPCM16(postRecovery, to: take.id)
        try await coordinator.pushPCM16(postRecovery)
        let finalText = try await coordinator.finish()
        #expect(finalText.contains("Session 0."))
        #expect(finalText.contains("Session 2."))
    }

    @Test func processRequestEncodesBeforeAndSummaryContext() throws {
        var req = ProcessRequest(
            task: "transcribe",
            text: "这是一段新的录音文本。",
            mainLanguage: "zh",
            feature: CoreFeature(cleanup: true),
            provider: CoreProvider(preset: "openai")
        )
        req.before = "上一段已经润色好的结尾。"
        req.summaryContext = "讨论 Voxt 长录音架构"
        let data = try JSONEncoder().encode(req)
        let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        #expect(obj?["before"] as? String == "上一段已经润色好的结尾。")
        #expect(obj?["summaryContext"] as? String == "讨论 Voxt 长录音架构")
    }

    @Test func remoteSpeechEngineCompressesLongM4APresetsOnly() {
        #expect(RemoteSpeechEngine.shouldCompressToM4A(preset: "openai", durationSeconds: 20.0) == true)
        #expect(!RemoteSpeechEngine.shouldCompressToM4A(preset: "openai", model: "gpt-live-transcribe", durationSeconds: 60))
        #expect(RemoteSpeechEngine.shouldCompressToM4A(preset: "siliconflow", durationSeconds: 15.0) == true)
        #expect(RemoteSpeechEngine.shouldCompressToM4A(preset: "soniox", durationSeconds: 60.0) == true)
        #expect(RemoteSpeechEngine.shouldCompressToM4A(preset: "openrouter", durationSeconds: 25.0) == true)
        #expect(RemoteSpeechEngine.shouldCompressToM4A(preset: "openai", durationSeconds: 14.9) == false)
        #expect(RemoteSpeechEngine.shouldCompressToM4A(preset: "aliyun", durationSeconds: 30.0) == false)
        #expect(RemoteSpeechEngine.shouldCompressToM4A(preset: "doubao", durationSeconds: 30.0) == false)
        #expect(RemoteSpeechEngine.shouldCompressToM4A(preset: "mimo", durationSeconds: 30.0) == false)
    }

    @Test @MainActor func voiceSessionPolishesLongTranscribeInSlidingWindowBlocks() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-long-session-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        final class RecordingCore: CoreService, @unchecked Sendable {
            private let lock = NSLock()
            var requests: [ProcessRequest] = []

            func process(_ request: ProcessRequest) async throws -> ProcessResult {
                lock.withLock { requests.append(request) }
                return ProcessResult(text: request.text, latencyMillis: 5)
            }
            func transcribe(_ request: SpeechRequest) async throws -> SpeechResult { SpeechResult(text: "", latencyMillis: 1) }
            func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
            func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
            func presets() async throws -> [Preset] { [] }
            func speechPresets() async throws -> [SpeechPreset] { [] }
            func languages() async throws -> [Language] { [] }
            func readLibrary(at path: String, snippets: [Snippet]) async throws -> Library { Library() }
            func writeLibrary(_ library: Library, to path: String) async throws {}
        }

        struct FixedSpeech: SpeechEngine {
            let text: String
            func transcribe(_ input: SpeechInput) async throws -> String { text }
        }

        let sentence = "今天我们重点讨论语音输入法在超长独白场景下的流式落盘和分段润色机制，确保内存恒定并且停止后一秒内就能完整输出最终稿件，同时保持上下文连贯和专有名词拼写完全准确。"
        let longTranscript = Array(repeating: sentence, count: 12).joined()
        #expect(longTranscript.count > 900)

        let core = RecordingCore()
        let recorder = FakeRecorder()
        let keys = MemoryKeyStore(["llm.openai": "test-key"])
        let history = HistoryStore(directory: dir)
        var settings = AppSettings()
        settings.transcribe.cleanup = true
        settings.general.mainLanguage = "zh"
        let speechEngine = FixedSpeech(text: longTranscript)
        let env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: keys,
            history: history,
            speech: { _, _ in speechEngine },
            microphoneAllowed: { true },
            beginBackgroundTask: nil
        )
        let session = VoiceSession(environment: env, feature: .transcribe, settings: { settings })
        await session.start()
        session.stop()
        await session.settled()
        #expect(session.state == SessionState.done)
        #expect(core.requests.count >= 3, "Long 900+ char transcript should be polished in multiple O(1) blocks, got \(core.requests.count)")
        for req in core.requests {
            #expect(req.text.count <= 450, "Each sliding-window block must stay bounded, got \(req.text.count)")
            #expect((req.before?.count ?? 0) <= 300, "Before context must stay <= 300 chars")
        }
        #expect((core.requests.dropFirst().first?.before ?? "").isEmpty == false, "Subsequent blocks must carry prior polished before context")
    }

    // MARK: - Helpers

    private static func makePCM16(amplitude: Int16, byteCount: Int, tagSeed: UInt8) -> Data {
        var data = Data(count: byteCount)
        data.withUnsafeMutableBytes { raw in
            let samples = raw.bindMemory(to: Int16.self)
            for i in 0..<samples.count {
                let sign: Int16 = (i % 2 == 0) ? 1 : -1
                let val: Int16 = amplitude == 0 ? 0 : (sign * amplitude) &+ Int16(tagSeed)
                samples[i] = val.littleEndian
            }
        }
        return data
    }

    private static func makeTaggedPCM16(amplitude: Int16, byteCount: Int, tag: UInt8) -> Data {
        var data = makePCM16(amplitude: amplitude, byteCount: byteCount, tagSeed: tag)
        if data.count >= 2 {
            // Embed unique tag in last sample so every chunk is uniquely identifiable.
            let sample = Int16(tag).littleEndian
            withUnsafeBytes(of: sample) { bytes in
                data.replaceSubrange((data.count - 2)..<data.count, with: bytes)
            }
        }
        return data
    }
}

// MARK: - Test Doubles

private final class TestManualClock: @unchecked Sendable {
    private let lock = NSLock()
    private var current: ContinuousClock.Instant = ContinuousClock.now

    var now: ContinuousClock.Instant {
        lock.withLock { current }
    }

    func advance(by duration: Duration) {
        lock.withLock { current = current.advanced(by: duration) }
    }
}

private actor RecordedPolishCalls {
    private var calls: [PolishBlockInput] = []
    func record(_ input: PolishBlockInput) { calls.append(input) }
    func all() -> [PolishBlockInput] { calls }
}

private actor AttemptCounter {
    private var counts: [Int: Int] = [:]
    func increment(blockIndex: Int) -> Int {
        let next = (counts[blockIndex] ?? 0) + 1
        counts[blockIndex] = next
        return next
    }
}

private actor RecordedGapRanges {
    private var ranges: [Range<Int64>] = []
    func record(_ range: Range<Int64>) { ranges.append(range) }
    func all() -> [Range<Int64>] { ranges }
}

private actor MockASRStream: RotatingASRStream {
    let sessionIndex: Int
    private let finalText: String
    private let failOnSendNumber: Int?
    private let sendError: (any Error)?
    private var sendCount = 0
    private var pcm = Data()
    private let partialBox = PartialHandlerBox()

    init(
        sessionIndex: Int,
        finalText: String,
        failOnSendNumber: Int? = nil,
        sendError: (any Error)? = nil
    ) {
        self.sessionIndex = sessionIndex
        self.finalText = finalText
        self.failOnSendNumber = failOnSendNumber
        self.sendError = sendError
    }

    nonisolated func setPartialHandler(_ onPartial: @escaping @Sendable (String) -> Void) {
        partialBox.set(onPartial)
    }

    func emitPartial(_ text: String) {
        partialBox.emit(text)
    }

    func sendPCM16(_ data: Data) async throws {
        sendCount += 1
        if let failOn = failOnSendNumber, sendCount == failOn, let err = sendError {
            throw err
        }
        pcm.append(data)
    }

    func finish() async throws -> String {
        finalText
    }

    func cancel() async {}

    func receivedPCM() -> Data {
        pcm
    }
}

private final class PartialHandlerBox: @unchecked Sendable {
    private let lock = NSLock()
    private var handler: (@Sendable (String) -> Void)?

    func set(_ h: @escaping @Sendable (String) -> Void) {
        lock.withLock { handler = h }
    }

    func emit(_ text: String) {
        let h = lock.withLock { handler }
        h?(text)
    }
}

private actor MockASRStreamFactory {
    private let builder: @Sendable (Int) -> MockASRStream
    private var streams: [MockASRStream] = []

    init(builder: @escaping @Sendable (Int) -> MockASRStream) {
        self.builder = builder
    }

    func open() async throws -> any RotatingASRStream {
        let idx = streams.count
        let stream = builder(idx)
        streams.append(stream)
        return stream
    }

    func openedStreams() -> [MockASRStream] {
        streams
    }

    func emitPartial(session: Int, text: String) async {
        guard session < streams.count else { return }
        await streams[session].emitPartial(text)
    }
}
