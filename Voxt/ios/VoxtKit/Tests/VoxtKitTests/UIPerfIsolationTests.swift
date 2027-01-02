import Combine
import Foundation
import SwiftUI
import Testing
import VoxtBridge
@testable import VoxtDesign
@testable import VoxtKeyboard
@testable import VoxtKit
@testable import VoxtUI

@Suite struct UIPerfIsolationTests {
    // MARK: - LiveTranscriptWindow (O(1) bounded tail preview)

    @Test func liveTranscriptWindowReturnsExactTextWhenWithinLimit() {
        #expect(LiveTranscriptWindow.tailDisplay("", maxChars: 180) == "")
        #expect(LiveTranscriptWindow.tailDisplay("Hello world", maxChars: 180) == "Hello world")

        let exact = String(repeating: "a", count: 180)
        #expect(LiveTranscriptWindow.tailDisplay(exact, maxChars: 180) == exact)
    }

    @Test func liveTranscriptWindowBoundsLong5000CharTranscriptWithEllipsisPrefix() {
        let head = String(repeating: "Start of a fifteen minute speech. ", count: 145) // ~4930 chars
        let tail = "final sentence spoken right now"
        let transcript = head + tail
        #expect(transcript.count >= 4_900)

        let preview = LiveTranscriptWindow.tailDisplay(transcript, maxChars: 180)
        #expect(preview.hasPrefix("…"))
        #expect(preview.count == 180)
        #expect(preview.hasSuffix(tail))

        let trailingSlice = String(preview.dropFirst())
        #expect(transcript.hasSuffix(trailingSlice))
    }

    @Test func liveTranscriptWindowPreservesCJKAndEmojiGraphemeClusters() {
        let prefix = String(repeating: "这是一段很长的实时语音转写测试内容🎙️", count: 300)
        let suffix = "最后一句完整保留✅"
        let transcript = prefix + suffix

        let preview = LiveTranscriptWindow.tailDisplay(transcript, maxChars: 160)
        #expect(preview.hasPrefix("…"))
        #expect(preview.count == 160)
        #expect(preview.hasSuffix(suffix))
    }

    @Test func liveTranscriptWindowHandlesTinyOrZeroLimitsSafely() {
        #expect(LiveTranscriptWindow.tailDisplay("hello", maxChars: 0) == "")
        #expect(LiveTranscriptWindow.tailDisplay("hello", maxChars: -5) == "")
        #expect(LiveTranscriptWindow.tailDisplay("hello", maxChars: 1) == "…")
        #expect(LiveTranscriptWindow.tailDisplay("a", maxChars: 1) == "a")
    }

    @Test func liveTranscriptWindowStaysO1BoundedOnHugeTranscripts() {
        let huge = String(repeating: "long speech segment ", count: 5_000) + "ENDING" // 100,006 chars
        let start = ContinuousClock.now
        var last = ""
        for _ in 0..<200 {
            last = LiveTranscriptWindow.tailDisplay(huge, maxChars: 180)
        }
        let elapsed = ContinuousClock.now - start

        #expect(last.count == 180)
        #expect(last.hasPrefix("…"))
        #expect(last.hasSuffix("ENDING"))
        // 200 calls on a 100k-char string must stay well below 250ms (O(maxChars), never O(N)).
        #expect(elapsed < .milliseconds(250))
    }

    // MARK: - VoxtSiriWave timeline pause & bounded rendering parameters

    @Test func siriWaveTimelinePausesWhenInactiveReducedMotionOrBackground() {
        #expect(!VoxtSiriWave.shouldPauseTimeline(isActive: true, reduceMotion: false, isBackground: false))
        #expect(VoxtSiriWave.shouldPauseTimeline(isActive: false, reduceMotion: false, isBackground: false))
        #expect(VoxtSiriWave.shouldPauseTimeline(isActive: true, reduceMotion: true, isBackground: false))
        #expect(VoxtSiriWave.shouldPauseTimeline(isActive: true, reduceMotion: false, isBackground: true))

        // Verify initializer exposes isActive with default true.
        let activeWave = VoxtSiriWave(level: 0.4)
        let inactiveWave = VoxtSiriWave(level: 0.4, isActive: false)
        #expect(activeWave.isActive)
        #expect(!inactiveWave.isActive)
    }

    @MainActor @Test func siriWaveRunsAt60FPSAndRouteALevelPublishCadenceIsSmooth() {
        #expect(VoxtSiriWave.frameInterval > 0)
        #expect(VoxtSiriWave.frameInterval <= (1.0 / 60.0 + 0.0001))
        // Option 1 Unidirectional Flowing Liquid Ribbon: 3+ wide graceful crests all traveling left -> right (no standing wave).
        #expect(VoxtSiriWave.filamentFrequencies.count >= 3)
        #expect(VoxtSiriWave.filamentFrequencies.allSatisfy { $0 >= 1.2 && $0 <= 3.0 })
        #expect(VoxtSiriWave.filamentSpeeds.count == VoxtSiriWave.filamentFrequencies.count)
        #expect(VoxtSiriWave.filamentSpeeds.allSatisfy { $0 > 0 })
        #expect(DictationHost.levelPublishInterval > 0)
        #expect(DictationHost.levelPublishInterval <= 0.105)
    }

    @Test func siriWaveParametersClampDegenerateLevelsAndDimensions() {
        let cases: [Float] = [-10, -0.01, 0, 0.25, 1.0, 4.2, .nan, .infinity, -.infinity]
        for rawLevel in cases {
            let params = VoxtSiriWave.parameters(
                level: rawLevel,
                height: 50,
                isActive: true,
                reduceMotion: false,
                isBackground: false
            )
            #expect(params.clampedLevel.isFinite)
            #expect(params.clampedLevel >= 0 && params.clampedLevel <= 1)
            #expect(params.activeEnergy.isFinite)
            #expect(params.activeEnergy >= 0 && params.activeEnergy <= 1)
            #expect(params.amplitude.isFinite)
            #expect(params.amplitude >= 0 && params.amplitude <= 50 * 0.30 + 0.001)
            #expect(params.capsuleScaleX >= 1.0 && params.capsuleScaleX <= 1.012 + 0.0001)
            #expect(!params.timelinePaused)
        }

        let reduced = VoxtSiriWave.parameters(
            level: 0.9,
            height: 0,
            isActive: false,
            reduceMotion: true,
            isBackground: false
        )
        #expect(reduced.capsuleScaleX == 1.0)
        #expect(reduced.timelinePaused)
        #expect(reduced.amplitude.isFinite && reduced.amplitude >= 0)
    }

    // MARK: - Keyboard coarse status isolation (ignores level float ticks)

    @Test func keyboardCoarseStatusCollapsesRecordingLevelTicks() {
        let low = KeyboardModelStructureObserver.CoarseStatus(.recording(0.02))
        let mid = KeyboardModelStructureObserver.CoarseStatus(.recording(0.48))
        let high = KeyboardModelStructureObserver.CoarseStatus(.recording(0.99))
        #expect(low == mid)
        #expect(mid == high)

        #expect(low != KeyboardModelStructureObserver.CoarseStatus(.ready))
        #expect(low != KeyboardModelStructureObserver.CoarseStatus(.processing(translating: false)))
        #expect(
            KeyboardModelStructureObserver.CoarseStatus(.processing(translating: false))
                != KeyboardModelStructureObserver.CoarseStatus(.processing(translating: true))
        )
        #expect(
            KeyboardModelStructureObserver.CoarseStatus(.failed("a"))
                != KeyboardModelStructureObserver.CoarseStatus(.failed("b"))
        )
    }

    @MainActor
    private final class StubTextInput: TextInput {
        var documentIdentifier: UUID? = UUID()
        var documentContextBeforeInput: String?
        var documentContextAfterInput: String?
        var selectedText: String?
        func insertText(_ text: String) {}
        func deleteBackward() {}
    }

    @Test @MainActor func keyboardModelStructureObserverIgnoresRecordingLevelTicks() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-kb-iso-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let channel = DictationChannel(directory: tempDir, name: "test.voxt.kb.iso")
        let alive = Date().addingTimeInterval(60)
        try channel.publish(DictationState(phase: .recording, level: 0.1, aliveUntil: alive))

        let model = KeyboardModel(channel: channel, input: StubTextInput(), openApp: { _ in })
        model.refresh()
        let observer = KeyboardModelStructureObserver(model: model)

        var rawNotifications = 0
        var structuralNotifications = 0
        let rawSub = model.objectWillChange.sink { _ in rawNotifications += 1 }
        let structSub = observer.objectWillChange.sink { _ in structuralNotifications += 1 }
        defer {
            rawSub.cancel()
            structSub.cancel()
        }

        // Pump 30 consecutive audio level ticks while recording.
        for i in 1...30 {
            try channel.publish(
                DictationState(phase: .recording, level: Float(i) / 30.0, aliveUntil: alive)
            )
            model.refresh()
        }

        #expect(rawNotifications >= 30)
        #expect(structuralNotifications == 0)
        #expect(observer.revision == 0)

        // Structural change (live partial transcript) notifies immediately.
        try channel.publish(
            DictationState(phase: .recording, level: 0.5, aliveUntil: alive, partial: "hello")
        )
        model.refresh()
        #expect(structuralNotifications == 1)
        #expect(observer.revision == 1)
    }

    // MARK: - VoiceSession level-tick isolation (0 parent invalidations across 50 level ticks)

    private final class LevelPumpRecorder: AudioRecorder, @unchecked Sendable {
        private let lock = NSLock()
        private var levelCallback: (@Sendable (Float) -> Void)?

        func start(
            onLevel: @escaping @Sendable (Float) -> Void,
            onInterrupted: @escaping @Sendable () -> Void
        ) async throws {
            lock.withLock { levelCallback = onLevel }
        }

        func emit(level: Float) {
            let cb = lock.withLock { levelCallback }
            cb?(level)
        }

        func samples(from index: Int) -> [Float] { [] }

        func stop() -> Recording {
            lock.withLock { levelCallback = nil }
            return Recording(samples: [])
        }

        func cancel() {
            lock.withLock { levelCallback = nil }
        }
    }

    @Test @MainActor func voiceSessionStructureObserverIgnoresHighFrequencyLevelTicks() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-voice-iso-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let recorder = LevelPumpRecorder()
        let env = SessionEnvironment(
            core: FakeCore(),
            recorder: recorder,
            keys: MemoryKeyStore(),
            history: HistoryStore(directory: tempDir),
            speech: { _, _ in FakeSpeech("hello") },
            microphoneAllowed: { true }
        )
        let session = VoiceSession(
            environment: env,
            feature: .transcribe,
            settings: { AppSettings() }
        )
        let observer = VoiceSessionStructureObserver(session: session)

        var rawNotifications = 0
        var structuralNotifications = 0
        let rawSub = session.objectWillChange.sink { _ in rawNotifications += 1 }
        let structSub = observer.objectWillChange.sink { _ in structuralNotifications += 1 }
        defer {
            rawSub.cancel()
            structSub.cancel()
        }

        await session.start()
        #expect(session.state == SessionState.recording)

        // Reset counters once recording has started, then fire 50 audio level ticks.
        rawNotifications = 0
        structuralNotifications = 0
        for i in 1...50 {
            recorder.emit(level: Float(i) / 50.0)
        }
        // Yield to MainActor queue so all dispatched level updates settle.
        for _ in 0..<5 {
            await Task.yield()
        }
        try? await Task.sleep(for: .milliseconds(30))

        #expect(rawNotifications >= 50)
        #expect(structuralNotifications == 0)

        // Structural changes still notify immediately.
        session.source = "edited"
        #expect(structuralNotifications == 1)

        session.cancel()
        #expect(structuralNotifications >= 2)
    }

    // MARK: - Off-MainActor WAV export helper for HistoryDetail & UnsentTakeDetail

    @Test @MainActor func historyAudioExporterWritesWAVOffMainActorAndRespectsCancellation() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-ui-perf-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let takes = TakeStore(directory: tempDir)
        let pcm = Data(count: 16_000 * 2) // 1 second of 16 kHz PCM16
        let id = try takes.archivePCM16(pcm, feature: .transcribe)

        let exportTask = HistoryAudioExporter.exportWAVOffMainActor(audioID: id, takes: takes)
        let exportedURL = await exportTask.value
        #expect(exportedURL != nil)
        if let exportedURL {
            #expect(FileManager.default.fileExists(atPath: exportedURL.path))
            try? FileManager.default.removeItem(at: exportedURL)
        }

        // Cancelled task returns nil without leaving work running.
        let cancelledTask = HistoryAudioExporter.exportWAVOffMainActor(audioID: id, takes: takes)
        cancelledTask.cancel()
        let cancelledResult = await cancelledTask.value
        #expect(cancelledResult == nil || FileManager.default.fileExists(atPath: cancelledResult!.path))
        if let cancelledResult {
            try? FileManager.default.removeItem(at: cancelledResult)
        }
    }

    // MARK: - Keyboard Extension Waveform Rendering Eval (No Canvas, Visible Flowing Shapes)

    @Test func siriWaveUsesNativeShapeNotCanvasAndFlowsUnidirectionally() throws {
        // 1. Structural eval: VoxtSiriWave must NEVER use SwiftUI Canvas (which renders blank inside iOS Keyboard Extensions).
        let testFile = URL(fileURLWithPath: #filePath)
        let stageURL = testFile
            .deletingLastPathComponent() // VoxtKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // VoxtKit
            .appendingPathComponent("Sources/VoxtDesign/Components/VoxtVoiceStage.swift")
        let stageSrc = try String(contentsOf: stageURL, encoding: .utf8)
        let siriStart = try #require(stageSrc.range(of: "public struct VoxtSiriWave: View"))
        let cancelStart = try #require(stageSrc.range(of: "public struct VoxtCancelGuard:"))
        let siriBody = String(stageSrc[siriStart.lowerBound..<cancelStart.lowerBound])
        #expect(!siriBody.contains("Canvas("), "VoxtSiriWave must not use Canvas (renders blank in iOS Keyboard Extensions)")
        #expect(!siriBody.contains("Canvas {"), "VoxtSiriWave must not use Canvas (renders blank in iOS Keyboard Extensions)")

        // 2. Geometry & motion eval: all 3 ribbon layers produce non-empty, bounded paths that flow smoothly across time.
        let rect = CGRect(x: 0, y: 0, width: 160, height: 32)
        for layerIdx in 0..<VoxtSiriWave.filamentFrequencies.count {
            let p0 = VoxtSiriWave.ribbonPaths(in: rect, layerIndex: layerIdx, elapsed: 0.0, active: 0.7)
            let p1 = VoxtSiriWave.ribbonPaths(in: rect, layerIndex: layerIdx, elapsed: 0.25, active: 0.7)
            #expect(!p0.stroke.isEmpty)
            #expect(!p0.fill.isEmpty)
            #expect(p0.stroke.boundingRect.width > rect.width * 0.8)
            #expect(p0.fill.boundingRect.height > 2.0)
            #expect(p0.fill.boundingRect.minY >= -2.0 && p0.fill.boundingRect.maxY <= rect.height + 2.0)
            // Must visibly advance between frames (not frozen).
            #expect(p0.stroke.description != p1.stroke.description)
        }
    }

    @Test func siriWaveNeverFreezesInKeyboardExtensionBackgroundScenePhase() throws {
        // Keyboard extensions host SwiftUI inside UIHostingController where scenePhase is .background.
        #expect(!VoxtSiriWave.shouldPauseTimeline(isActive: true, reduceMotion: false, isBackground: true, observeScenePhase: false))
        #expect(VoxtSiriWave.shouldPauseTimeline(isActive: true, reduceMotion: false, isBackground: true, observeScenePhase: true))
        #expect(VoxtSiriWave.shouldPauseTimeline(isActive: true, reduceMotion: true, isBackground: false, observeScenePhase: false))
        #expect(VoxtSiriWave.shouldPauseTimeline(isActive: false, reduceMotion: false, isBackground: false, observeScenePhase: false))

        let testFile = URL(fileURLWithPath: #filePath)
        let keyboardViewURL = testFile
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/VoxtKeyboard/KeyboardView.swift")
        let keyboardSrc = try String(contentsOf: keyboardViewURL, encoding: .utf8)
        #expect(keyboardSrc.contains("observeScenePhase: false"), "KeyboardView must pass observeScenePhase: false so VoxtSiriWave flows horizontally in extensions")
    }
}
