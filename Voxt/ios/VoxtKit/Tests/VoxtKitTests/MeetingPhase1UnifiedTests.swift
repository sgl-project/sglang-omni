import Foundation
import KotoSessionKit
import Testing
@testable import VoxtKit
@testable import VoxtUI

@Suite("Phase 1B Unified Meeting, Routing & KeyStore Tests")
struct MeetingPhase1UnifiedTests {

    private final class StreamingMeetingCoreStub: CoreService, @unchecked Sendable {
        private let lock = NSLock()
        var startRequests: [MeetingSummaryRequest] = []
        var followUpRequests: [MeetingFollowUpRequest] = []
        var streamStartRequests: [StreamStartRequest] = []
        var streamPushCount = 0
        var streamSegmentsByEpoch: [[KotoSpeakerSegment]] = []
        private var activeStreamEpoch = 0
        private var summaryCallIndex = 0

        func process(_ request: ProcessRequest) async throws -> ProcessResult {
            ProcessResult(text: request.text, latencyMillis: 5)
        }

        func transcribe(_ request: SpeechRequest) async throws -> SpeechResult {
            SpeechResult(text: "fallback transcript", latencyMillis: 5)
        }

        func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
        func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
        func presets() async throws -> [Preset] { [] }
        func speechPresets() async throws -> [SpeechPreset] { [] }
        func languages() async throws -> [Language] { [] }

        func streamStart(_ request: StreamStartRequest) async throws -> StreamStartResult {
            lock.withLock {
                streamStartRequests.append(request)
                activeStreamEpoch += 1
                return StreamStartResult(streaming: true, streamID: "stream-\(activeStreamEpoch)")
            }
        }

        func streamPush(_ request: StreamPushRequest) async throws -> StreamPushResult {
            lock.withLock {
                streamPushCount += 1
                let idx = max(0, activeStreamEpoch - 1)
                let segs = streamSegmentsByEpoch.indices.contains(idx) ? streamSegmentsByEpoch[idx] : []
                let partial = segs.map(\.text).joined(separator: " ")
                return StreamPushResult(bytesSent: 320, partial: partial, segments: segs)
            }
        }

        func streamFinish(_ request: StreamFinishRequest) async throws -> SpeechResult {
            lock.withLock {
                let idx = max(0, activeStreamEpoch - 1)
                let segs = streamSegmentsByEpoch.indices.contains(idx) ? streamSegmentsByEpoch[idx] : []
                return SpeechResult(text: segs.map(\.text).joined(separator: " "), latencyMillis: 5, segments: segs)
            }
        }

        func streamCancel(_ request: StreamCancelRequest) async throws -> StreamCancelResult {
            StreamCancelResult(closed: true)
        }

        func meetingSummarizeStart(_ request: MeetingSummaryRequest) async throws -> MeetingSummaryStartResult {
            lock.withLock {
                startRequests.append(request)
                summaryCallIndex += 1
                return MeetingSummaryStartResult(jobID: "job-\(summaryCallIndex)")
            }
        }

        func meetingSummarizePoll(_ request: MeetingSummaryPollRequest) async throws -> MeetingSummaryPollResult {
            let seq = (request.afterSeq ?? 0) + 1
            if seq == 1 {
                return MeetingSummaryPollResult(
                    seq: 1,
                    done: false,
                    draft: MeetingSummaryDraft(title: "Streaming Title", body: "Draft body...")
                )
            }
            let versionNum = Int(request.jobID.replacingOccurrences(of: "job-", with: "")) ?? 1
            return MeetingSummaryPollResult(
                seq: 2,
                done: true,
                result: MeetingSummaryResult(
                    title: "Summary v\(versionNum)",
                    body: "Final summary body v\(versionNum).",
                    takeaways: ["Decision \(versionNum) confirmed"],
                    todos: ["Owner ships item \(versionNum)"],
                    latencyMillis: 15
                )
            )
        }

        func meetingSummarizeCancel(_ request: MeetingSummaryCancelRequest) async throws -> MeetingSummaryCancelResult {
            MeetingSummaryCancelResult(cancelled: true)
        }

        func followUpMeeting(_ request: MeetingFollowUpRequest) async throws -> MeetingFollowUpResult {
            lock.withLock { followUpRequests.append(request) }
            return MeetingFollowUpResult(
                answer: "Grounded answer for: \(request.question)",
                model: request.provider.model ?? "gpt-5.4",
                latencyMillis: 12
            )
        }
    }

    private final class ProfileRecordingRecorder: AudioRecorder, MicrophoneHolder, @unchecked Sendable {
        private let lock = NSLock()
        let seconds: Double
        var startedProfiles: [AudioCaptureProfile] = []
        private let prebuiltSamples: [Float]

        init(seconds: Double) {
            self.seconds = seconds
            let total = Int(Double(Recording.sampleRate) * seconds)
            let tile = (0..<160).map { Float(sin(Double($0) * 0.08)) * 0.2 }
            var out: [Float] = []
            out.reserveCapacity(total)
            while out.count + tile.count <= total {
                out.append(contentsOf: tile)
            }
            if out.count < total {
                out.append(contentsOf: tile.prefix(total - out.count))
            }
            self.prebuiltSamples = out
        }

        func start(onLevel: @escaping @Sendable (Float) -> Void, onInterrupted: @escaping @Sendable () -> Void) async throws {
            try await start(profile: .closeFieldDictation, onLevel: onLevel, onInterrupted: onInterrupted)
        }

        func start(
            profile: AudioCaptureProfile,
            onLevel: @escaping @Sendable (Float) -> Void,
            onInterrupted: @escaping @Sendable () -> Void
        ) async throws {
            lock.withLock { startedProfiles.append(profile) }
            onLevel(0.25)
        }

        func samples(from index: Int) -> [Float] {
            guard index < prebuiltSamples.count else { return [] }
            let end = min(prebuiltSamples.count, index + 3200)
            return Array(prebuiltSamples[index..<end])
        }

        func stop() -> Recording {
            Recording(samples: prebuiltSamples)
        }

        func cancel() {}
        func hold(onLost: @escaping @Sendable () -> Void) async throws {}
        func release() {}
    }

    @Test func codexAccountsAreStrictlyDeviceLocalInKeychainPolicy() {
        #expect(KeychainStore.isDeviceLocalAccount("llm.codex") == true)
        #expect(KeychainStore.isDeviceLocalAccount("llm.codex-2") == true)
        #expect(KeychainStore.isDeviceLocalAccount("LLM.CODEX-3") == true)
        #expect(KeychainStore.isDeviceLocalAccount("llm.openai") == false)
        #expect(KeychainStore.isDeviceLocalAccount("asr.soniox") == false)
        #expect(KeychainStore.isDeviceLocalAccount("mcp.notion") == false)
    }

    @Test func audioCaptureProfileDifferentiatesKeyboardAndAmbientMeeting() {
        let candidates = [
            MicRecorder.BuiltInMicCandidate(
                id: 0,
                orientation: .bottom,
                supportedPatterns: [.cardioid, .subcardioid, .omnidirectional]
            ),
            MicRecorder.BuiltInMicCandidate(
                id: 1,
                orientation: .front,
                supportedPatterns: [.cardioid, .omnidirectional]
            ),
        ]

        let dictationChoice = MicRecorder.preferredBuiltInMicChoice(from: candidates, profile: .closeFieldDictation)
        let ambientChoice = MicRecorder.preferredBuiltInMicChoice(from: candidates, profile: .ambientMeeting)
        #expect(dictationChoice?.id == 0)
        #expect(dictationChoice?.pattern == .cardioid)
        #expect(ambientChoice?.id == 0)
        #expect(ambientChoice?.pattern == .omnidirectional)

        #expect(MicRecorder.shouldEnableVoiceProcessing(
            portType: "MicrophoneBuiltIn",
            isBluetoothHighQualityRecordingEnabled: false,
            hasHardwareVoiceCallProcessing: false,
            profile: .closeFieldDictation
        ) == true)
        #expect(MicRecorder.shouldEnableVoiceProcessing(
            portType: "MicrophoneBuiltIn",
            isBluetoothHighQualityRecordingEnabled: false,
            hasHardwareVoiceCallProcessing: false,
            profile: .ambientMeeting
        ) == false)
    }

    @Test func fourRoleRoutingInheritsPrimaryAndRespectsExplicitOverrides() throws {
        let keys = MemoryKeyStore([
            KeyAccount.languageModel("openai"): "sk-openai",
            KeyAccount.languageModel("anthropic"): "sk-claude",
            KeyAccount.speech("soniox"): "sk-soniox",
        ])
        var settings = AppSettings()
        settings.languageModel = AppSettings.LanguageModel(preset: "openai", model: "gpt-4.1-mini")
        settings.speech.engine = .onDevice
        settings.providerAccounts = [
            ProviderAccount(id: "openai", providerID: "openai", supportsSpeech: true, supportsLanguage: true),
            ProviderAccount(id: "anthropic", providerID: "anthropic", supportsSpeech: false, supportsLanguage: true),
            ProviderAccount(id: "soniox", providerID: "soniox", supportsSpeech: true, supportsLanguage: false),
        ]

        // Default nil overrides inherit primary settings cleanly.
        let inheritedLLM = try #require(settings.resolvedLLMForSummary(keys: keys))
        #expect(inheritedLLM.provider.preset == "openai")
        #expect(inheritedLLM.provider.model == "gpt-4.1-mini")
        #expect(inheritedLLM.provider.key == "sk-openai")
        #expect(settings.resolvedSpeechForLongSession()?.engine == .onDevice)

        // Explicit secondary role overrides resolve configured provider & key.
        settings.summaryLLMOverride = AppSettings.LanguageRoleOverride(
            accountID: "anthropic",
            slotID: "anthropic",
            model: "claude-sonnet-4-5"
        )
        settings.speechLongOverride = AppSettings.SpeechRoleOverride(
            engine: .remote,
            accountID: "soniox",
            slotID: "soniox",
            model: "stt-rt-v4"
        )
        let customLLM = try #require(settings.resolvedLLMForSummary(keys: keys))
        #expect(customLLM.provider.preset == "anthropic")
        #expect(customLLM.provider.model == "claude-sonnet-4-5")
        #expect(customLLM.provider.key == "sk-claude")

        let longSpeech = try #require(settings.resolvedSpeechForLongSession())
        #expect(longSpeech.engine == .remote)
        #expect(longSpeech.preset == "soniox")
        #expect(longSpeech.model == "stt-rt-v4")

        // Voxt's own recognition is not a remote service: it must not fall back to the primary engine.
        settings.speechLongOverride = AppSettings.SpeechRoleOverride(engine: .local, accountID: "", slotID: "", model: "")
        #expect(settings.resolvedSpeechForLongSession()?.engine == .local)
    }

    @Test @MainActor func pauseResumePreservesLiveDiarizationAndStreamsSummaryWithVersionsAndFollowUp() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-p1b-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = StreamingMeetingCoreStub()
        core.streamSegmentsByEpoch = [
            [
                KotoSpeakerSegment(
                    id: "seg-1",
                    speaker: "1",
                    startMs: 0,
                    endMs: 12_000,
                    text: "We need to finalize the release schedule for the mobile meeting summary rollout this week."
                ),
            ],
            [
                KotoSpeakerSegment(
                    id: "seg-1",
                    speaker: "2",
                    startMs: 1_000,
                    endMs: 14_000,
                    text: "Agreed, I will run the full evaluation suite and push the internal TestFlight build tonight for verification."
                ),
            ],
        ]
        let recorder = ProfileRecordingRecorder(seconds: 2.0)
        let history = HistoryStore(directory: dir)
        let keys = MemoryKeyStore([
            KeyAccount.languageModel("openai"): "sk-openai",
            KeyAccount.speech("soniox"): "sk-soniox",
        ])
        var appSettings = AppSettings()
        appSettings.speech.engine = .remote
        appSettings.speech.preset = "soniox"
        appSettings.speech.model = "stt-rt-v4"
        appSettings.languageModel = AppSettings.LanguageModel(preset: "openai", model: "gpt-4.1")
        appSettings.developer.liveStreamingEnabled = true

        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: keys,
            history: history,
            speech: SessionEnvironment.speechEngine(core: core, scratch: dir),
            microphoneAllowed: { true },
            beginBackgroundTask: nil
        )
        env.enableLiveStreaming = true
        env.enableSpeakerDiarization = true
        env.captureProfile = .ambientMeeting
        env.streamInterval = .milliseconds(15)

        let session = VoiceSession(environment: env, settings: { appSettings })
        await session.start()
        for _ in 0..<40 where session.liveSegments.isEmpty {
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(recorder.startedProfiles == [.ambientMeeting])
        #expect(session.liveSegments.count == 1)

        // Drop a bookmark and typed note during Leg 1.
        session.addSessionBookmark()
        session.addSessionNote("Verify TestFlight Me group only")
        #expect(session.liveNotes.count == 2)

        // Pause and resume: Leg 1 diarized segments MUST NOT be wiped.
        session.pause()
        #expect(session.state == .paused)
        #expect(session.liveSegments.count == 1)

        await session.resume()
        for _ in 0..<40 where session.liveSegments.count < 2 {
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(session.liveSegments.count == 2)
        // Leg 2 timestamp is strictly offset past Leg 1's 2s duration!
        #expect(session.liveSegments[1].startMs >= 2_000)

        session.stop()
        for _ in 0..<80 where session.state != .done || session.isGeneratingSummary {
            try await Task.sleep(for: .milliseconds(25))
        }
        #expect(session.state == .done)
        #expect(session.latestCompletedDurationSeconds >= 3.5)
        #expect(core.startRequests.count == 1)
        #expect(core.startRequests.first?.notes?.count == 2)
        #expect(session.meetingSummary?.title == "Summary v1")
        #expect(session.meetingSummary?.takeaways == ["Decision 1 confirmed"])
        #expect(session.meetingSummary?.versions.count == 1)

        // Regenerate with executive template + steering instruction -> creates v2 without erasing v1.
        await session.generateMeetingSummary(templateID: "executive", instruction: "Keep it brief")
        #expect(core.startRequests.count == 2)
        #expect(core.startRequests.last?.templateID == "executive")
        #expect(core.startRequests.last?.instruction == "Keep it brief")
        #expect(session.meetingSummary?.versions.count == 2)
        #expect(session.meetingSummary?.title == "Summary v2")

        // Roll back non-destructively to v1.
        let v1ID = try #require(session.meetingSummary?.versions.first?.id)
        session.selectSummaryVersion(id: v1ID)
        #expect(session.meetingSummary?.title == "Summary v1")
        #expect(session.meetingSummary?.versions.count == 2)

        // Rename speaker and verify roster persists to SQLite.
        session.renameSpeaker(speakerID: "s1", displayName: "Alice")
        #expect(session.meetingSummary?.roster.displayLabel(for: "s1") == "Alice")
        #expect(history.entries().first?.meeting?.roster.displayLabel(for: "s1") == "Alice")

        // Follow-up Q&A calls `meeting.followup`.
        let qa = try await session.askFollowUp(question: "Who is pushing the build?")
        #expect(qa.answer.contains("Who is pushing the build?"))
        #expect(core.followUpRequests.count == 1)
        #expect(core.followUpRequests.first?.speakerNames?["s1"] == "Alice")
    }

    @Test @MainActor func rawModeSkipsUninvitedAutoSummaryButAllowsManualSummarize() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-p1b-raw-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = StreamingMeetingCoreStub()
        let recorder = ProfileRecordingRecorder(seconds: 2.0)
        let history = HistoryStore(directory: dir)
        let keys = MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-openai"])
        var appSettings = AppSettings()
        appSettings.transcribe.cleanup = false // User explicitly chose Raw mode!
        appSettings.developer.liveStreamingEnabled = false

        let longText = Array(repeating: "testing raw transcription output without automatic summary", count: 8).joined(separator: " ")
        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: keys,
            history: history,
            speech: { _, _ in StaticSpeechEngine(text: longText) },
            microphoneAllowed: { true },
            beginBackgroundTask: nil
        )
        env.enableLiveStreaming = false

        let session = VoiceSession(environment: env, settings: { appSettings })
        await session.start()
        // Bookmark + >= 30 units would auto-summarize when cleanup is ON, but MUST stay skipped when cleanup == false.
        session.addSessionBookmark()
        session.stop()
        for _ in 0..<80 where session.state != .done {
            try await Task.sleep(for: .milliseconds(25))
        }
        #expect(session.state == .done)
        #expect(core.startRequests.isEmpty)

        // Manual tap on Summarize still works on demand.
        await session.generateMeetingSummary()
        #expect(core.startRequests.count == 1)
        #expect(session.meetingSummary?.title == "Summary v1")
    }

    @Test func historyStoreRetainsBeyond500RowsAndPersistsFirstClassArtifacts() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-p2-unlimited-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = HistoryStore(directory: dir)
        let batch = (0..<520).map { i in
            HistoryEntry(
                date: Date(timeIntervalSince1970: Double(1_700_000_000 + i)),
                feature: .transcribe,
                speech: "item \(i)",
                result: "item \(i)",
                seconds: 2.0
            )
        }
        try store.addAll(batch)
        // Production store no longer hard-deletes at 500 text entries.
        #expect(store.totalCount() == 520)

        let rec = batch[0]
        let artifact = HistoryArtifact(
            kind: .summary,
            sourceRecordingIDs: [rec.id],
            seconds: 120.0,
            summary: KotoMeetingSummary(title: "Design Review", body: "Aligned on phase 2.", takeaways: ["Keep all text"])
        )
        try store.saveArtifact(artifact)

        let page = store.artifactPage(kind: .summary, limit: 20, offset: 0)
        #expect(page.totalMatching == 1)
        #expect(page.artifacts.first?.id == artifact.id)
        #expect(page.artifacts.first?.sourceRecordingIDs == [rec.id])
        #expect(store.totalCount() == 520)
    }

    @Test @MainActor func overlappingSummariesShareRecordingWithIndependentDeletion() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-art-overlap-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = StreamingMeetingCoreStub()
        let recorder = ProfileRecordingRecorder(seconds: 1.0)
        let keys = MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-openai"])
        let model = AppModel(
            core: core,
            keys: keys,
            recorder: recorder,
            directory: dir,
            microphoneAllowed: { true }
        )

        var roster = KotoSpeakerRoster()
        roster.bind(speakerID: "s1", displayName: "Alice")
        let note = KotoSessionNote(timestampMs: 1200, text: "Key decision")
        let recA = HistoryEntry(date: Date(timeIntervalSince1970: 1_700_000_100), feature: .transcribe, speech: "A", result: "Recording A", seconds: 20)
        let recB = HistoryEntry(
            date: Date(timeIntervalSince1970: 1_700_000_200),
            feature: .transcribe,
            speech: "B",
            result: "Recording B",
            seconds: 40,
            audioID: UUID(),
            meeting: KotoMeetingSummary(
                refinedBy: "soniox",
                segments: [
                    KotoSpeakerSegment(speaker: "s1", startMs: 0, endMs: 3000, text: "Hello"),
                    KotoSpeakerSegment(speaker: "s2", startMs: 3500, endMs: 6000, text: "Hi"),
                ],
                roster: roster,
                notes: [note]
            )
        )
        let recC = HistoryEntry(date: Date(timeIntervalSince1970: 1_700_000_300), feature: .transcribe, speech: "C", result: "Recording C", seconds: 30)
        try model.historyStore.addAll([recA, recB, recC])

        let s0 = HistoryArtifact(
            kind: .summary,
            sourceRecordingIDs: [recB.id],
            seconds: recB.seconds,
            summary: KotoMeetingSummary(title: "B Solo", body: "Summary for B.")
        )
        let s1 = HistoryArtifact(
            kind: .summary,
            sourceRecordingIDs: [recA.id, recB.id],
            seconds: recA.seconds + recB.seconds,
            summary: KotoMeetingSummary(title: "A+B Combined", body: "Summary for A and B.")
        )
        let s2 = HistoryArtifact(
            kind: .summary,
            sourceRecordingIDs: [recB.id, recC.id],
            seconds: recB.seconds + recC.seconds,
            summary: KotoMeetingSummary(title: "B+C Combined", body: "Summary for B and C.")
        )
        try model.historyStore.saveArtifact(s0)
        try model.historyStore.saveArtifact(s1)
        try model.historyStore.saveArtifact(s2)
        model.reloadHistory()

        #expect(model.historyStore.artifacts(forRecordingID: recB.id, kind: .summary).count == 3)
        #expect(model.historyStore.artifactCounts(forRecordingIDs: [recA.id, recB.id, recC.id], kind: .summary) == [
            recA.id: 1,
            recB.id: 3,
            recC.id: 1,
        ])
        // `All` recordings strictly contains only [A, B, C] with zero summary rows mixed in.
        #expect(model.historyStore.totalCount() == 3)

        model.deleteArtifacts([s1.id])
        #expect(model.historyStore.artifact(id: s1.id) == nil)
        #expect(model.historyStore.artifact(id: s0.id) != nil)
        #expect(model.historyStore.artifact(id: s2.id) != nil)
        #expect(model.historyStore.totalCount() == 3)
        #expect(model.historyStore.artifacts(forRecordingID: recB.id, kind: .summary).count == 2)

        model.deleteArtifacts([s0.id])
        #expect(model.historyStore.artifact(id: s0.id) == nil)
        let keptB = try #require(model.historyStore.entry(id: recB.id))
        #expect(keptB.audioID == recB.audioID)
        #expect(keptB.meeting?.segments.count == 2)
        #expect(keptB.meeting?.roster.displayLabel(for: "s1") == "Alice")
        #expect(keptB.meeting?.notes.count == 1)
        #expect(keptB.meeting?.refinedBy == "soniox")
        let keptS2 = try #require(model.historyStore.artifact(id: s2.id))
        #expect(keptS2.sourceRecordingIDs == [recB.id, recC.id])
    }

    @Test @MainActor func deletingUnderlyingRecordingPreservesOverlappingArtifactsWithoutZombies() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-art-delrec-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = StreamingMeetingCoreStub()
        let recorder = ProfileRecordingRecorder(seconds: 1.0)
        let keys = MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-openai"])
        let model = AppModel(core: core, keys: keys, recorder: recorder, directory: dir, microphoneAllowed: { true })

        let recA = HistoryEntry(date: Date(timeIntervalSince1970: 1_700_001_000), feature: .transcribe, speech: "A", result: "A", seconds: 10)
        let recB = HistoryEntry(date: Date(timeIntervalSince1970: 1_700_002_000), feature: .transcribe, speech: "B", result: "B", seconds: 20)
        let recC = HistoryEntry(date: Date(timeIntervalSince1970: 1_700_003_000), feature: .transcribe, speech: "C", result: "C", seconds: 30)
        try model.historyStore.addAll([recA, recB, recC])

        let s1 = HistoryArtifact(kind: .summary, sourceRecordingIDs: [recA.id, recB.id], seconds: 30, summary: KotoMeetingSummary(title: "AB", body: "Body AB"))
        let s2 = HistoryArtifact(kind: .summary, sourceRecordingIDs: [recB.id, recC.id], seconds: 50, summary: KotoMeetingSummary(title: "BC", body: "Body BC"))
        try model.historyStore.saveArtifact(s1)
        try model.historyStore.saveArtifact(s2)
        model.reloadHistory()

        model.deleteHistory([recB.id])
        #expect(model.historyStore.entry(id: recB.id) == nil)
        #expect(model.historyStore.artifact(id: s1.id)?.sourceRecordingIDs == [recA.id])
        #expect(model.historyStore.artifact(id: s1.id)?.summary.body == "Body AB")
        #expect(model.historyStore.artifact(id: s2.id)?.sourceRecordingIDs == [recC.id])

        // Deleting A as well leaves S1 as a valid standalone summary (never a zombie recording in All).
        model.deleteHistory([recA.id])
        let orphanedS1 = try #require(model.historyStore.artifact(id: s1.id))
        #expect(orphanedS1.sourceRecordingIDs.isEmpty)
        #expect(orphanedS1.summary.body == "Body AB")
        #expect(!model.historyStore.entries().contains(where: { $0.id == s1.id }))

        model.deleteArtifacts([s1.id])
        #expect(model.historyStore.artifact(id: s1.id) == nil)
        #expect(model.historyStore.artifactTotalCount(kind: .summary) == 1)
    }

    @Test func legacyBuild117InlineAndCombinedSummariesMigrateLosslesslyOnOpen() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-art-migrate-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let dbURL = dir.appendingPathComponent("history.sqlite3")
        let db = try SQLiteDatabase(url: dbURL)
        try db.exec("""
            PRAGMA user_version = 0;
            CREATE TABLE history (
                id TEXT PRIMARY KEY NOT NULL,
                seq INTEGER NOT NULL,
                date REAL NOT NULL,
                feature TEXT NOT NULL,
                speech TEXT NOT NULL,
                source TEXT NOT NULL,
                result TEXT NOT NULL,
                title TEXT NOT NULL,
                warning TEXT NOT NULL,
                seconds REAL NOT NULL,
                audio_id TEXT,
                noise_floor_db REAL,
                speech_level_db REAL,
                unit_count INTEGER NOT NULL DEFAULT 0,
                is_noisy INTEGER NOT NULL DEFAULT 0,
                is_whisper INTEGER NOT NULL DEFAULT 0,
                metrics_json TEXT,
                meeting_json TEXT,
                has_summary INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE artifact_sources (
                artifact_entry_id TEXT NOT NULL,
                source_entry_id TEXT NOT NULL,
                sort_order INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (artifact_entry_id, source_entry_id)
            );
            CREATE TABLE history_stats (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                total_sessions INTEGER NOT NULL DEFAULT 0,
                total_units INTEGER NOT NULL DEFAULT 0,
                total_seconds REAL NOT NULL DEFAULT 0,
                longest_seconds REAL NOT NULL DEFAULT 0,
                noisy_rescues INTEGER NOT NULL DEFAULT 0,
                whisper_sessions INTEGER NOT NULL DEFAULT 0
            );
            INSERT INTO history_stats VALUES (1, 3, 30, 180, 90, 0, 0);
            """)

        let r1ID = UUID()
        let r2ID = UUID()
        let c1ID = UUID()

        var roster = KotoSpeakerRoster()
        roster.bind(speakerID: "s1", displayName: "Alice")
        var r1Meeting = KotoMeetingSummary(
            title: "R1 Summary Title",
            body: "R1 summary body.",
            takeaways: ["Decision 1"],
            todos: ["Todo 1"],
            generatedAt: Date(timeIntervalSince1970: 1_700_000_000),
            refinedBy: "soniox",
            segments: [
                KotoSpeakerSegment(speaker: "s1", startMs: 0, endMs: 4000, text: "hello"),
                KotoSpeakerSegment(speaker: "s2", startMs: 4500, endMs: 8000, text: "world"),
            ],
            roster: roster,
            notes: [KotoSessionNote(timestampMs: 1000, text: "Important note")]
        )
        r1Meeting.recordVersion(title: "R1 Summary Title", body: "R1 summary body.", takeaways: ["Decision 1"], todos: ["Todo 1"])
        let r1JSON = String(decoding: try JSONEncoder().encode(r1Meeting), as: UTF8.self)

        let r2Meeting = KotoMeetingSummary(
            segments: [
                KotoSpeakerSegment(speaker: "s1", startMs: 0, endMs: 2000, text: "one"),
                KotoSpeakerSegment(speaker: "s2", startMs: 2500, endMs: 5000, text: "two"),
            ]
        )
        let r2JSON = String(decoding: try JSONEncoder().encode(r2Meeting), as: UTF8.self)

        let c1Meeting = KotoMeetingSummary(title: "Combined R1+R2", body: "Combined summary body.", takeaways: ["Merged"])
        let c1JSON = String(decoding: try JSONEncoder().encode(c1Meeting), as: UTF8.self)

        let ins = try db.prepare("""
            INSERT INTO history (id, seq, date, feature, speech, source, result, title, warning, seconds, audio_id, noise_floor_db, speech_level_db, unit_count, is_noisy, is_whisper, metrics_json, meeting_json, has_summary)
            VALUES (?, ?, ?, 'transcribe', 's', '', 'r', ?, '', ?, NULL, NULL, NULL, 10, 0, 0, NULL, ?, ?);
            """)
        for (id, seq, title, secs, json, flag) in [
            (r1ID, Int64(1), "R1 Summary Title", 60.0, r1JSON, Int64(1)),
            (r2ID, Int64(2), "", 30.0, r2JSON, Int64(1)), // stale flag on diarized-only row
            (c1ID, Int64(3), "Combined R1+R2", 90.0, c1JSON, Int64(1)),
        ] {
            ins.reset()
            ins.bind(1, text: id.uuidString)
            ins.bind(2, int64: seq)
            ins.bind(3, double: Date(timeIntervalSince1970: 1_700_000_000 + Double(seq * 10)).timeIntervalSinceReferenceDate)
            ins.bind(4, text: title)
            ins.bind(5, double: secs)
            ins.bind(6, text: json)
            ins.bind(7, int64: flag)
            try ins.stepDone()
        }

        let srcIns = try db.prepare("INSERT INTO artifact_sources (artifact_entry_id, source_entry_id, sort_order) VALUES (?, ?, ?);")
        for (order, srcID) in [r1ID, r2ID].enumerated() {
            srcIns.reset()
            srcIns.bind(1, text: c1ID.uuidString)
            srcIns.bind(2, text: srcID.uuidString)
            srcIns.bind(3, int64: Int64(order))
            try srcIns.stepDone()
        }

        let store = HistoryStore(directory: dir)
        #expect(store.totalCount() == 2)
        #expect(store.entry(id: c1ID) == nil)
        #expect(store.artifactTotalCount(kind: .summary) == 2)

        let migratedCombined = try #require(store.artifact(id: c1ID))
        #expect(migratedCombined.kind == .summary)
        #expect(migratedCombined.sourceRecordingIDs == [r1ID, r2ID])
        #expect(migratedCombined.summary.body == "Combined summary body.")

        let r1Artifacts = store.artifacts(forRecordingID: r1ID, kind: .summary)
        #expect(r1Artifacts.count == 2)
        let r1Single = try #require(r1Artifacts.first(where: { $0.id != c1ID }))
        #expect(r1Single.sourceRecordingIDs == [r1ID])
        #expect(r1Single.summary.body == "R1 summary body.")

        let r1Reloaded = try #require(store.entry(id: r1ID))
        #expect(r1Reloaded.title.isEmpty)
        #expect(r1Reloaded.meeting?.hasSummaryContent == false)
        #expect(r1Reloaded.meeting?.segments.count == 2)
        #expect(r1Reloaded.meeting?.roster.displayLabel(for: "s1") == "Alice")
        #expect(r1Reloaded.meeting?.notes.count == 1)
        #expect(r1Reloaded.meeting?.refinedBy == "soniox")

        // R2 only appears as a source of C1, never as its own single-recording summary.
        let r2Artifacts = store.artifacts(forRecordingID: r2ID, kind: .summary)
        #expect(r2Artifacts.map(\.id) == [c1ID])

        // Reopening is strictly idempotent.
        let reopened = HistoryStore(directory: dir)
        #expect(reopened.totalCount() == 2)
        #expect(reopened.artifactTotalCount(kind: .summary) == 2)
    }

    @Test @MainActor func combineHistorySummariesCreatesFirstClassArtifactInChronologicalOrder() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-p2-combine-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = StreamingMeetingCoreStub()
        let recorder = ProfileRecordingRecorder(seconds: 1.0)
        let keys = MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-openai"])
        let model = AppModel(
            core: core,
            keys: keys,
            recorder: recorder,
            directory: dir,
            microphoneAllowed: { true }
        )

        let first = HistoryEntry(
            date: Date(timeIntervalSince1970: 1_700_000_100),
            feature: .transcribe,
            speech: "Kickoff notes",
            result: "Kickoff notes about roadmap.",
            title: "Morning Kickoff",
            seconds: 40.0
        )
        let second = HistoryEntry(
            date: Date(timeIntervalSince1970: 1_700_000_900),
            feature: .transcribe,
            speech: "Afternoon wrap-up",
            result: "Afternoon wrap-up confirming launch.",
            title: "Afternoon Sync",
            seconds: 55.0
        )
        try model.historyStore.addAll([first, second])
        model.reloadHistory()

        let combined = try await model.combineHistorySummaries([second, first])
        #expect(combined.kind == .summary)
        #expect(combined.sourceRecordingIDs == [first.id, second.id])
        #expect(combined.seconds == 95.0)
        #expect(model.historyStore.totalCount() == 2)
        #expect(core.startRequests.count == 1)
        #expect(core.startRequests.first?.sources?.count == 2)
        #expect(core.startRequests.first?.sources?.first?.title == "Morning Kickoff")
        #expect(core.startRequests.first?.sources?.last?.title == "Afternoon Sync")

        let reopened = HistoryStore(directory: dir)
        let fetched = try #require(reopened.artifact(id: combined.id))
        #expect(fetched.sourceRecordingIDs == [first.id, second.id])
        let summaries = reopened.artifactPage(kind: .summary, limit: 20, offset: 0)
        #expect(summaries.artifacts.contains(where: { $0.id == combined.id }))
    }

    @Test @MainActor func voiceSessionAutoSummaryAndDeleteUsesFirstClassArtifact() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-session-delete-summary-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = StreamingMeetingCoreStub()
        let recorder = ProfileRecordingRecorder(seconds: 2.0)
        let history = HistoryStore(directory: dir)
        let keys = MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-openai"])
        var appSettings = AppSettings()
        appSettings.transcribe.cleanup = false
        appSettings.developer.liveStreamingEnabled = false

        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: keys,
            history: history,
            speech: { _, _ in StaticSpeechEngine(text: "Live session transcript text.") },
            microphoneAllowed: { true },
            beginBackgroundTask: nil
        )
        env.enableLiveStreaming = false

        let session = VoiceSession(environment: env, settings: { appSettings })
        await session.start()
        session.stop()
        for _ in 0..<80 where session.state != .done {
            try await Task.sleep(for: .milliseconds(25))
        }
        #expect(session.state == .done)

        await session.generateMeetingSummary()
        let entryID = try #require(session.currentEntryID)
        #expect(session.meetingSummary?.hasSummaryContent == true)
        #expect(history.artifactTotalCount(kind: .summary) == 1)
        #expect(history.artifacts(forRecordingID: entryID, kind: .summary).count == 1)

        session.deleteMeetingSummary()
        #expect(session.meetingSummary?.hasSummaryContent != true)
        #expect(session.title.isEmpty)
        #expect(session.result == "Live session transcript text.")
        #expect(history.artifactTotalCount(kind: .summary) == 0)
        #expect(history.totalCount() == 1)
    }

    @Test @MainActor func explicitSummaryModelAutoSummarizesMeetingEvenInRawDictationMode() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-b119-raw-override-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = StreamingMeetingCoreStub()
        let recorder = ProfileRecordingRecorder(seconds: 2.0)
        let history = HistoryStore(directory: dir)
        let keys = MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-openai"])
        var appSettings = AppSettings()
        appSettings.providerAccounts = [
            ProviderAccount(id: "openai", providerID: "openai", supportsSpeech: true, supportsLanguage: true)
        ]
        appSettings.transcribe.cleanup = false // Raw dictation mode!
        appSettings.summaryLLMOverride = AppSettings.LanguageRoleOverride(
            accountID: "openai",
            slotID: "openai",
            model: "gpt-4o"
        )
        appSettings.developer.liveStreamingEnabled = false

        #expect(appSettings.hasConfiguredSummaryModel(keys: keys) == true)

        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: keys,
            history: history,
            speech: { _, _ in StaticSpeechEngine(text: "Quick meeting recap.") },
            microphoneAllowed: { true },
            beginBackgroundTask: nil
        )
        env.enableLiveStreaming = false

        let session = VoiceSession(environment: env, settings: { appSettings })
        await session.start()
        session.addSessionBookmark()
        session.stop()
        for _ in 0..<80 where session.state != .done || session.isGeneratingSummary {
            try await Task.sleep(for: .milliseconds(25))
        }
        #expect(session.state == .done)
        #expect(core.startRequests.count == 1)
        #expect(session.meetingSummary?.hasSummaryContent == true)
        #expect(history.artifactTotalCount(kind: .summary) == 1)
    }

    @Test @MainActor func shortTwoSpeakerMeetingAutoSummarizesWhenSummaryModelConfigured() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-b119-short-2spk-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = StreamingMeetingCoreStub()
        core.streamSegmentsByEpoch = [
            [
                KotoSpeakerSegment(id: "s1-1", speaker: "s1", startMs: 0, endMs: 4000, text: "Ready to ship?"),
                KotoSpeakerSegment(id: "s2-1", speaker: "s2", startMs: 4500, endMs: 9000, text: "Yes let us go."),
            ]
        ]
        let recorder = ProfileRecordingRecorder(seconds: 12.0)
        let history = HistoryStore(directory: dir)
        let keys = MemoryKeyStore([
            KeyAccount.languageModel("openai"): "sk-openai",
            KeyAccount.speech("soniox"): "sk-soniox",
        ])
        var appSettings = AppSettings()
        appSettings.speech.engine = .remote
        appSettings.speech.preset = "soniox"
        appSettings.speech.model = "stt-rt-v4"
        appSettings.transcribe.cleanup = true
        appSettings.developer.liveStreamingEnabled = true

        #expect(appSettings.hasConfiguredSummaryModel(keys: keys) == true)

        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: keys,
            history: history,
            speech: SessionEnvironment.speechEngine(core: core, scratch: dir),
            microphoneAllowed: { true },
            beginBackgroundTask: nil
        )
        env.enableLiveStreaming = true
        env.enableSpeakerDiarization = true
        env.captureProfile = .ambientMeeting
        env.streamInterval = .milliseconds(20)

        let session = VoiceSession(environment: env, settings: { appSettings })
        await session.start()
        for _ in 0..<40 where session.liveSegments.count < 2 {
            try await Task.sleep(for: .milliseconds(25))
        }
        #expect(session.liveSegments.count == 2)
        session.stop()
        for _ in 0..<80 where session.state != .done || session.isGeneratingSummary {
            try await Task.sleep(for: .milliseconds(25))
        }
        #expect(session.state == .done)
        #expect(core.startRequests.count == 1)
        #expect(session.meetingSummary?.hasSummaryContent == true)
        #expect(history.artifactTotalCount(kind: .summary) == 1)
    }

    @Test @MainActor func unconfiguredSummaryModelSkipsAutoSummary() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-b119-unconf-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = StreamingMeetingCoreStub()
        core.streamSegmentsByEpoch = [
            [
                KotoSpeakerSegment(id: "s1-1", speaker: "s1", startMs: 0, endMs: 4000, text: "Hello there"),
                KotoSpeakerSegment(id: "s2-1", speaker: "s2", startMs: 4500, endMs: 9000, text: "Hi back"),
            ]
        ]
        let recorder = ProfileRecordingRecorder(seconds: 12.0)
        let history = HistoryStore(directory: dir)
        let keys = MemoryKeyStore([KeyAccount.speech("soniox"): "sk-soniox"]) // No LLM key!
        var appSettings = AppSettings()
        appSettings.speech.engine = .remote
        appSettings.speech.preset = "soniox"
        appSettings.speech.model = "stt-rt-v4"
        appSettings.transcribe.cleanup = true
        appSettings.summaryLLMOverride = nil
        appSettings.developer.liveStreamingEnabled = true

        #expect(appSettings.hasConfiguredSummaryModel(keys: keys) == false)

        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: keys,
            history: history,
            speech: SessionEnvironment.speechEngine(core: core, scratch: dir),
            microphoneAllowed: { true },
            beginBackgroundTask: nil
        )
        env.enableLiveStreaming = true
        env.enableSpeakerDiarization = true
        env.captureProfile = .ambientMeeting
        env.streamInterval = .milliseconds(20)

        let session = VoiceSession(environment: env, settings: { appSettings })
        await session.start()
        for _ in 0..<40 where session.liveSegments.count < 2 {
            try await Task.sleep(for: .milliseconds(25))
        }
        #expect(session.liveSegments.count == 2)
        session.addSessionBookmark()
        session.stop()
        for _ in 0..<80 where session.state != .done {
            try await Task.sleep(for: .milliseconds(25))
        }
        #expect(session.state == .done)
        #expect(core.startRequests.isEmpty)
        #expect(session.meetingSummary?.hasSummaryContent != true)
        #expect(history.artifactTotalCount(kind: .summary) == 0)
    }

    private struct StaticSpeechEngine: SpeechEngine {
        let text: String
        func transcribe(_ input: SpeechInput) async throws -> String { text }
    }
}
