import Foundation
import Testing
@testable import VoxtDesign
@testable import VoxtKit
@testable import VoxtUI

@Suite struct Build126PerfBucketBTests {
    @Test func voxtNoticeUsesCardRadiusAndHairlineWithoutBorderFocused() throws {
        // Preserve icon semantics (no checkmark on warning or error).
        #expect(VoxtNotice.symbolName(for: .neutral) == "info.circle")
        #expect(VoxtNotice.symbolName(for: .success) == "checkmark.circle")
        #expect(VoxtNotice.symbolName(for: .warning) == "exclamationmark.triangle")
        #expect(VoxtNotice.symbolName(for: .error) == "exclamationmark.circle.fill")

        let statusBarURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/VoxtDesign/Components/VoxtStatusBar.swift")
        let src = try String(contentsOf: statusBarURL, encoding: .utf8)
        let noticeRange = try #require(src.range(of: "public struct VoxtNotice: View"))
        let noticeSrc = String(src[noticeRange.lowerBound...])
        #expect(noticeSrc.contains("VoxtRadius.card"))
        #expect(noticeSrc.contains("VoxtBorder.hairline"))
        #expect(!noticeSrc.contains("borderFocused"))
    }

    @Test func interruptedRecordingErrorStringsLocalizeAcrossLocales() {
        let prev = UILanguage.current
        defer { UILanguage.current = prev }

        UILanguage.current = "zh-Hans"
        let retryZH = VoxtErrorDisplay.message(for: "Recording interrupted — tap Retry to transcribe.")
        let histZH = VoxtErrorDisplay.message(for: "Recording interrupted — saved in History.")
        #expect(!retryZH.isEmpty && !retryZH.contains("tap Retry"))
        #expect(!histZH.isEmpty && !histZH.contains("saved in History"))
        #expect(retryZH.contains("录音已中断"))
        #expect(histZH.contains("录音已中断"))

        UILanguage.current = "en"
        let retryEN = VoxtErrorDisplay.message(for: "Recording interrupted — tap Retry to transcribe.")
        let histEN = VoxtErrorDisplay.message(for: "Recording interrupted — saved in History.")
        #expect(retryEN.contains("Recording interrupted"))
        #expect(histEN.contains("Recording interrupted"))
    }

    @Test func takeStoreHasAudioPreservesCrossProcessInvalidationAfterThrottle() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-b126-b1-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let storeA = TakeStore(directory: dir)
        let storeB = TakeStore(directory: dir)
        storeA.dataVersionCheckMinInterval = 0.05

        // Seed initial take through storeA and prime audioIDsCache.
        let t1 = try storeA.begin(feature: .transcribe, source: "")
        try storeA.appendPCM16(Data(repeating: 0x01, count: 640), to: t1.id)
        try storeA.mark(t1.id, .failed, feature: .transcribe, source: "", turns: [])
        #expect(storeA.hasAudio(t1.id) == true)

        // Second process (storeB) writes a new take to the shared SQLite DB.
        let t2ID = try storeB.savePCM16(Data(repeating: 0x02, count: 640), feature: .transcribe, status: .failed)

        // Explicit takes() must ALWAYS observe cross-process writes immediately (force: true).
        #expect(storeA.takes().contains(where: { $0.id == t2ID }))

        // Re-prime audioIDsCache via t1, then write t3 from storeB and verify hasAudio observes it after throttle expires.
        #expect(storeA.hasAudio(t1.id) == true)
        let t3ID = try storeB.savePCM16(Data(repeating: 0x03, count: 640), feature: .transcribe, status: .failed)
        Thread.sleep(forTimeInterval: 0.08)
        #expect(storeA.hasAudio(t3ID) == true)
    }

    @Test func takeStoreAppendPCM16ThrottledSyncPreservesImmediateReadabilityAndCloseDurability() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-b126-b2-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = TakeStore(directory: dir)
        store.appendSyncInterval = 15.0
        let take = try store.begin(feature: .transcribe, source: "")
        let chunk = Data(repeating: 0x33, count: 1600)

        try store.appendPCM16(chunk, to: take.id)
        try store.appendPCM16(chunk, to: take.id)
        try store.appendPCM16(chunk, to: take.id)

        // Immediately readable while open handle is still active.
        #expect(store.pcmByteCount(take.id) == Int64(chunk.count * 3))
        let slice = try store.readPCMRange(id: take.id, offset: 1600, length: 1600)
        #expect(slice == chunk)

        // Close via mark() and verify full recording survives durably.
        try store.mark(take.id, .failed, feature: .transcribe, source: "", turns: [])
        let rec = try store.recording(take.id)
        #expect(rec.samples.count == (chunk.count * 3) / 2)
    }

    @Test func voxtEntitlementsIncludesIncreasedMemoryLimit() throws {
        let entURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("App/Support/Voxt.entitlements")
        let data = try Data(contentsOf: entURL)
        let plist = try #require(PropertyListSerialization.propertyList(from: data, format: nil) as? [String: Any])
        #expect(plist["com.apple.developer.kernel.increased-memory-limit"] as? Bool == true)
    }

    @Test func voiceSessionFlushIntervalIsSubSecondForCrashBaseline() {
        let env = SessionEnvironment(
            core: FakeCore(),
            recorder: FakeRecorder(),
            keys: MemoryKeyStore([:]),
            history: HistoryStore(directory: FileManager.default.temporaryDirectory.appendingPathComponent("voxt-b126-fi-\(UUID().uuidString)")),
            speech: { _, _ in FakeSpeech("ok") },
            microphoneAllowed: { true }
        )
        #expect(env.flushInterval <= .milliseconds(500))
    }

    private final class ObservingCrashSpeechEngine: SpeechEngine, @unchecked Sendable {
        let onEnter: @Sendable () -> Void
        init(onEnter: @escaping @Sendable () -> Void) { self.onEnter = onEnter }
        func transcribe(_ input: SpeechInput) async throws -> String {
            onEnter()
            // Simulate an immediate OOM/crash inside ASR before returning.
            throw SpeechError.unavailable("simulated_oom")
        }
    }

    @Test @MainActor
    func stopFlushesTailAudioDurablyBeforeASRRuns() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-b126-crash-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let takes = TakeStore(directory: dir.appendingPathComponent("takes"))
        let history = HistoryStore(directory: dir.appendingPathComponent("history"))
        let recorder = FakeRecorder()
        // 1.0 s of non-silent audio at 16 kHz = 16,000 Float samples = 32,000 PCM16 bytes.
        let sampleCount = 16_000
        recorder.stopSamples = (0..<sampleCount).map { Float(sin(Double($0) * 0.08)) * 0.4 }
        recorder.recordedSoFar = [] // Force ALL samples to be flushed at stop time via tailPersistJob!

        let expectedBytes = Int64(sampleCount * 2)
        final class ByteBox: @unchecked Sendable {
            private let lock = NSLock()
            var bytesAtASREntry: Int64 = -1
            func set(_ v: Int64) { lock.withLock { bytesAtASREntry = v } }
            func get() -> Int64 { lock.withLock { bytesAtASREntry } }
        }
        let observed = ByteBox()
        final class TakeIDBox: @unchecked Sendable {
            private let lock = NSLock()
            var id: UUID?
            func set(_ v: UUID?) { lock.withLock { id = v } }
            func get() -> UUID? { lock.withLock { id } }
        }
        let takeIDBox = TakeIDBox()

        var env = SessionEnvironment(
            core: FakeCore(),
            recorder: recorder,
            keys: MemoryKeyStore([:]),
            history: history,
            speech: { _, _ in
                ObservingCrashSpeechEngine {
                    if let id = takeIDBox.get() {
                        observed.set(takes.pcmByteCount(id))
                    }
                }
            },
            microphoneAllowed: { true }
        )
        env.takes = takes
        env.enableLiveStreaming = false

        var settings = AppSettings()
        settings.speech.engine = .remote
        settings.speech.preset = "openai"

        let session = VoiceSession(environment: env, settings: { settings })
        await session.start()
        #expect(session.state == .recording)
        let activeTakes = takes.takes()
        // Beginning a take leaves status = .recording (not in unsent takes list yet), so query via DB recover or capture ID.
        _ = activeTakes
        // Find the single .pcm file in takes directory to get the live take ID.
        let pcmFiles = try FileManager.default.contentsOfDirectory(at: dir.appendingPathComponent("takes"), includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "pcm" }
        let liveID = try #require(pcmFiles.first.flatMap { UUID(uuidString: $0.deletingPathExtension().lastPathComponent) })
        takeIDBox.set(liveID)

        session.stop()
        // Wait for session work to finish handling the simulated failure.
        for _ in 0..<100 {
            if case .failed = session.state { break }
            try? await Task.sleep(for: .milliseconds(20))
        }

        // Key crash-durability invariant: 100% of spoken PCM bytes were ALREADY persisted
        // on disk BEFORE `transcribe(_:)` even started executing.
        #expect(observed.get() == expectedBytes)

        // Simulate abrupt crash recovery from a brand-new TakeStore instance pointing at the same directory.
        let recoveredStore = TakeStore(directory: dir.appendingPathComponent("takes"))
        recoveredStore.recover()
        let rescued = recoveredStore.takes()
        let matched = try #require(rescued.first(where: { $0.id == liveID }))
        let recoveredRec = try recoveredStore.recording(matched.id)
        #expect(recoveredRec.samples.count == sampleCount)
    }
}
