@preconcurrency import AVFoundation
import Foundation
import KotoLiveActivityKit
import Testing
import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit
@testable import VoxtUI

@Suite(.serialized) struct Build126ColdLaunchHardeningTests {
    // MARK: - Local fault-injection doubles

    private final class B126SessionDriver: AudioSessionDriver, @unchecked Sendable {
        private let lock = NSLock()
        var recordPermissionGranted = true
        var queuedSetActiveErrors: [Error] = []
        var callLog: [String] = []
        var setActiveAttempts = 0
        var activeObserverCount = 0
        private var onInterruption: (@Sendable (_ began: Bool, _ shouldResume: Bool) -> Void)?

        func fireInterruptionBegan() {
            let cb = lock.withLock { onInterruption }
            cb?(true, false)
        }

        func configure(mixWithOthers: Bool) throws {
            lock.withLock { callLog.append("configure") }
        }

        func setActive(_ active: Bool) throws {
            try lock.withLock {
                if active {
                    setActiveAttempts += 1
                    callLog.append("setActive:true")
                    if !queuedSetActiveErrors.isEmpty {
                        throw queuedSetActiveErrors.removeFirst()
                    }
                } else {
                    callLog.append("setActive:false")
                }
            }
        }

        func observe(
            onInterruption: @escaping @Sendable (_ began: Bool, _ shouldResume: Bool) -> Void,
            onMediaReset: @escaping @Sendable () -> Void
        ) -> [NSObjectProtocol] {
            lock.withLock {
                self.onInterruption = onInterruption
                callLog.append("observe")
                activeObserverCount += 2
            }
            return [NSObject(), NSObject()]
        }

        func removeObservers(_ observers: [NSObjectProtocol]) {
            lock.withLock {
                activeObserverCount = max(0, activeObserverCount - observers.count)
            }
        }
    }

    private final class B126EngineDriver: AudioEngineDriver, @unchecked Sendable {
        private let lock = NSLock()
        private var _running = false
        var rebuildCount = 0

        var isRunning: Bool { lock.withLock { _running } }
        var voiceProcessingStatus: String { "off" }

        func startTap(onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void) throws {
            lock.withLock { _running = true }
        }

        func startTap(profile: AudioCaptureProfile, onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void) throws {
            lock.withLock { _running = true }
        }

        func stopAndReset() {
            lock.withLock { _running = false }
        }

        func rebuild() {
            lock.withLock {
                rebuildCount += 1
                _running = false
            }
        }

        func observeConfigurationChange(_ handler: @escaping @Sendable () -> Void) -> NSObjectProtocol {
            NSObject()
        }

        func removeObserver(_ observer: NSObjectProtocol) {}
    }

    @MainActor
    private final class SpyLiveActivityDriver: VoxtLiveActivityDriving {
        var startOrUpdateCalls: [(sessionId: String, title: String, state: KotoLiveState)] = []
        var endCalls = 0
        var cleanupCalls = 0
        var shouldFailStart = false
        var liveActivitiesEnabled = true
        var dropAfterStart = false
        private(set) var active = false

        var isLiveActivityActive: Bool { active }
        var areLiveActivitiesEnabled: Bool { liveActivitiesEnabled }

        func startOrUpdate(sessionId: String, title: String, state: KotoLiveState) {
            startOrUpdateCalls.append((sessionId, title, state))
            if shouldFailStart || !liveActivitiesEnabled {
                active = false
            } else {
                active = !dropAfterStart
            }
        }

        func end() {
            active = false
            endCalls += 1
        }

        func cleanupOrphans() {
            active = false
            cleanupCalls += 1
        }
    }

    private final class B126FakeCore: CoreService, @unchecked Sendable {
        func process(_ request: ProcessRequest) async throws -> ProcessResult {
            ProcessResult(text: request.text, latencyMillis: 1)
        }
        func transcribe(_ request: SpeechRequest) async throws -> SpeechResult {
            SpeechResult(text: "ok", latencyMillis: 1)
        }
        func testProvider(_ provider: CoreProvider) async throws -> TestResult {
            TestResult(latencyMillis: 1)
        }
        func testSpeech(_ provider: SpeechProvider) async throws -> TestResult {
            TestResult(latencyMillis: 1)
        }
        func presets() async throws -> [Preset] { [] }
        func speechPresets() async throws -> [SpeechPreset] { [] }
        func languages() async throws -> [Language] { [] }
    }

    // MARK: - 1. AVAudioSession transient retry & observer ordering

    @Test func transientSiriActivationErrorsRetryAndObserveBeforeActivate() async throws {
        let session = B126SessionDriver()
        session.queuedSetActiveErrors = [
            NSError(domain: NSOSStatusErrorDomain, code: 1_936_290_409), // siriIsRecording
            NSError(domain: NSOSStatusErrorDomain, code: 560_557_684),   // cannotInterruptOthers
        ]
        let engine = B126EngineDriver()
        let recorder = MicRecorder(
            session: session,
            engine: engine,
            clock: { 0 },
            activationRetryDelays: [0.005, 0.005, 0.005]
        )
        defer { recorder.cancel() }

        try await recorder.start(onLevel: { _ in }, onInterrupted: {})
        #expect(session.setActiveAttempts == 3)
        let firstObserve = session.callLog.firstIndex(of: "observe")
        let firstActivate = session.callLog.firstIndex(of: "setActive:true")
        #expect(firstObserve != nil && firstActivate != nil && firstObserve! < firstActivate!)
        #expect(engine.rebuildCount == 0)
    }

    @Test func mediaServicesFailedRebuildsEngineBeforeRetrying() async throws {
        let session = B126SessionDriver()
        session.queuedSetActiveErrors = [
            NSError(domain: NSOSStatusErrorDomain, code: 1_836_282_486) // mediaServicesFailed
        ]
        let engine = B126EngineDriver()
        let recorder = MicRecorder(
            session: session,
            engine: engine,
            clock: { 0 },
            activationRetryDelays: [0.005, 0.005]
        )
        defer { recorder.cancel() }

        try await recorder.start(onLevel: { _ in }, onInterrupted: {})
        #expect(session.setActiveAttempts == 2)
        #expect(engine.rebuildCount == 1)
    }

    @Test func nonTransientActivationErrorFailsImmediatelyWithoutRetry() async {
        let session = B126SessionDriver()
        session.queuedSetActiveErrors = [
            NSError(domain: NSOSStatusErrorDomain, code: -50) // paramErr (non-transient)
        ]
        let engine = B126EngineDriver()
        let recorder = MicRecorder(
            session: session,
            engine: engine,
            clock: { 0 },
            activationRetryDelays: [0.005, 0.005, 0.005]
        )
        defer { recorder.cancel() }

        var threw = false
        do {
            try await recorder.start(onLevel: { _ in }, onInterrupted: {})
        } catch {
            threw = true
        }
        #expect(threw)
        #expect(session.setActiveAttempts == 1)
    }

    // MARK: - 2. Process lifecycle & zero silent ANE downgrade

    @Test func aneSelectionNeverSilentlyDowngradesToAppleSpeechUnderLowMemory() {
        var settings = AppSettings()
        settings.speech.engine = .localANE
        let keys = MemoryKeyStore()
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-b126-mem-\(UUID().uuidString)")
        let factory = SessionEnvironment.speechEngine(
            core: B126FakeCore(),
            scratch: scratch,
            isBackground: { true },
            availableMemoryMB: { 48.0 }
        )
        let selected = factory(settings, keys)
        #expect(selected is Qwen3ASRANESpeechEngine)
        #expect(!(selected is AppleSpeechEngine))

        var onDeviceANESettings = AppSettings()
        onDeviceANESettings.speech.engine = .onDevice
        onDeviceANESettings.speech.localModel = .qwen3ASR17BANE
        let selectedOnDevice = factory(onDeviceANESettings, keys)
        #expect(selectedOnDevice is Qwen3ASRANESpeechEngine)
        #expect(!(selectedOnDevice is AppleSpeechEngine))
    }

    @Test func processLifecycleTracksBackgroundStateThreadSafely() {
        let original = VoxtProcessLifecycle.shared.isBackground
        defer { VoxtProcessLifecycle.shared.isBackground = original }
        VoxtProcessLifecycle.shared.isBackground = true
        #expect(VoxtProcessLifecycle.shared.isBackground == true)
        VoxtProcessLifecycle.shared.isBackground = false
        #expect(VoxtProcessLifecycle.shared.isBackground == false)
    }

    // MARK: - 3. Synchronous Live Activity guarantee on AudioRecordingIntent start

    @Test @MainActor func startRecordingSyncsLiveActivityBeforeReturning() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-b126-la-\(UUID().uuidString)")
        let suite = "voxt.b126.la.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        let spy = SpyLiveActivityDriver()
        let keys = MemoryKeyStore([KeyAccount.speech("openai"): "sk-fake"])
        let model = AppModel(
            core: B126FakeCore(),
            keys: keys,
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            liveActivityDriver: spy,
            microphoneAllowed: { true }
        )
        model.settings.speech.engine = .remote
        model.settings.speech.preset = "openai"
        VoxtSystemIntentBridge.shared.register(model)
        defer {
            model.session.cancel()
            VoxtSystemIntentBridge.shared.resetForTesting()
            UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: dir)
        }

        let started = try await VoxtSystemIntentBridge.shared.startRecording()
        #expect(started == true)
        #expect(spy.startOrUpdateCalls.contains(where: { $0.state.state == "active" }))
    }

    // MARK: - 4. Structural guardrails for cold-launch intents & VoxtApp.init()

    @Test func coldLaunchIntentsAndVoxtAppInitGuardrails() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let liveIntents = try String(contentsOf: root.appendingPathComponent("App/LiveActivity/VoxtLiveActivityIntents.swift"), encoding: .utf8)
        let appIntents = try String(contentsOf: root.appendingPathComponent("App/Sources/VoxtAppIntents.swift"), encoding: .utf8)
        let voxtApp = try String(contentsOf: root.appendingPathComponent("App/Sources/VoxtApp.swift"), encoding: .utf8)

        #expect(liveIntents.contains("struct StartVoxtRecordingIntent: AudioRecordingIntent, LiveActivityIntent"))
        #expect(!liveIntents.contains("struct ToggleVoxtRecordingIntent"))
        #expect(liveIntents.contains("#if !VOXT_MAIN_APP"))
        #expect(liveIntents.contains("static var isDiscoverable: Bool = false"))
        #expect(liveIntents.contains("authenticationPolicy: IntentAuthenticationPolicy = .alwaysAllowed"))
        #expect(liveIntents.contains("#if VOXT_MAIN_APP"))

        #expect(appIntents.contains("struct ToggleVoxtRecordingIntent: AudioRecordingIntent, LiveActivityIntent"))
        #expect(appIntents.contains("struct StartVoxtRecordingWithModeIntent: AudioRecordingIntent, LiveActivityIntent"))
        #expect(appIntents.components(separatedBy: "authenticationPolicy: IntentAuthenticationPolicy = .alwaysAllowed").count - 1 >= 2)
        #expect(appIntents.contains(#"Use \(.applicationName) to start recording"#))

        // VoxtApp.init() only registers the update callback; it must NOT directly invoke
        // VoxtSpotlightIndexer.refreshAll() during background cold launches.
        if let initRange = voxtApp.range(of: "init()"),
           let bodyRange = voxtApp.range(of: "var body: some Scene") {
            let initBlock = String(voxtApp[initRange.lowerBound..<bodyRange.lowerBound])
            let nonCallbackLines = initBlock
                .components(separatedBy: .newlines)
                .filter { line in
                    let trimmed = line.trimmingCharacters(in: .whitespaces)
                    return !trimmed.isEmpty && !trimmed.contains("onSpotlightIndexUpdated")
                }
            #expect(initBlock.contains("onSpotlightIndexUpdated = {"))
            #expect(nonCallbackLines.filter { $0.contains("VoxtSpotlightIndexer.refreshAll()") }.count == 1)
        }
        #expect(voxtApp.contains("didInitialSpotlightRefresh"))
        #expect(voxtApp.contains("VoxtSpotlightIndexer.refreshAll()"))
    }

    @Test func appShortcutsStringsExistAndContainApplicationNameTokenAcrossAll10Locales() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("App/Resources")
        let locales = ["en", "zh-Hans", "zh-Hant", "ja", "ko", "de", "es", "fr", "hi", "ru"]
        for locale in locales {
            let url = root.appendingPathComponent("\(locale).lproj/AppShortcuts.strings")
            #expect(FileManager.default.fileExists(atPath: url.path), "Missing AppShortcuts.strings for \(locale)")
            let data = try Data(contentsOf: url)
            let dict = try #require(
                PropertyListSerialization.propertyList(from: data, format: nil) as? [String: String],
                "Invalid AppShortcuts.strings plist for \(locale)"
            )
            #expect(dict.count >= 12)
            for (k, v) in dict {
                #expect(k.contains("${applicationName}"), "Key missing token in \(locale): \(k)")
                #expect(v.contains("${applicationName}"), "Value missing token in \(locale): \(v)")
            }
        }
    }

    @Test func liveActivityExtensionNeverExposesDuplicateDiscoverableIntents() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let liveIntents = try String(contentsOf: root.appendingPathComponent("App/LiveActivity/VoxtLiveActivityIntents.swift"), encoding: .utf8)
        let discoverableFalseCount = liveIntents.components(separatedBy: "static var isDiscoverable: Bool = false").count - 1
        // PauseResume + Stop + Cancel + (!VOXT_MAIN_APP StartVoxtRecordingIntent) == 4
        #expect(discoverableFalseCount == 4, "Expected all 4 extension-compiled intents to set isDiscoverable = false, got \(discoverableFalseCount)")
        #expect(!liveIntents.contains("ToggleVoxtRecordingIntent"))
    }

    @Test @MainActor func startRecordingStartsLiveActivityBeforeAudioSessionRetryCompletes() async throws {
        let starting = VoxtLiveActivityMapper.liveState(
            for: .starting,
            feature: .transcribe,
            startedAt: nil,
            liveTranscript: "",
            inputDevice: nil
        )
        #expect(starting?.state == "active")

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-b127-la-\(UUID().uuidString)")
        let suite = "voxt.b127.la.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        let recorder = FakeRecorder()
        recorder.startError = RecorderError.busy
        let spy = SpyLiveActivityDriver()
        let model = AppModel(
            core: B126FakeCore(),
            keys: MemoryKeyStore([:]),
            recorder: recorder,
            directory: dir,
            defaults: defaults,
            liveActivityDriver: spy,
            microphoneAllowed: { true }
        )
        VoxtSystemIntentBridge.shared.register(model)
        defer {
            model.session.cancel()
            VoxtSystemIntentBridge.shared.resetForTesting()
            UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: dir)
        }

        var threw = false
        do {
            _ = try await VoxtSystemIntentBridge.shared.startRecording()
        } catch {
            threw = true
        }
        #expect(threw)
        // Frame 0 started an active Live Activity immediately, and cleaned it up after failure.
        #expect(spy.startOrUpdateCalls.contains(where: { $0.state.state == "active" }))
        #expect(spy.endCalls >= 1)
    }

    // MARK: - 5. Build 128 AudioRecordingIntent Live Activity hard guardrails

    @MainActor
    private func makeIntentTestModel(spy: SpyLiveActivityDriver, recorder: FakeRecorder) -> (AppModel, String, URL) {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-b128-la-\(UUID().uuidString)")
        let suite = "voxt.b128.la.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        let keys = MemoryKeyStore([KeyAccount.speech("openai"): "sk-fake"])
        let model = AppModel(
            core: B126FakeCore(),
            keys: keys,
            recorder: recorder,
            directory: dir,
            defaults: defaults,
            liveActivityDriver: spy,
            microphoneAllowed: { true }
        )
        model.settings.speech.engine = .remote
        model.settings.speech.preset = "openai"
        VoxtSystemIntentBridge.shared.register(model)
        return (model, suite, dir)
    }

    @Test @MainActor func audioIntentDoesNotActivateAudioWhenBackgroundLiveActivityFails() async throws {
        let spy = SpyLiveActivityDriver()
        spy.shouldFailStart = true
        let recorder = FakeRecorder()
        let (model, suite, dir) = makeIntentTestModel(spy: spy, recorder: recorder)
        defer {
            model.session.cancel()
            VoxtSystemIntentBridge.shared.resetForTesting()
            UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: dir)
        }

        let outcome = try await VoxtSystemIntentBridge.shared.startRecordingForAudioIntent(isInForeground: false)
        #expect(outcome == .needsForeground(liveActivitiesEnabled: true))
        #expect(recorder.started == 0)
        #expect(!model.session.isUsingMicrophone)
    }

    @Test @MainActor func audioIntentSucceedsOnForegroundRetryAfterLiveActivityStarts() async throws {
        let spy = SpyLiveActivityDriver()
        spy.shouldFailStart = true
        let recorder = FakeRecorder()
        let (model, suite, dir) = makeIntentTestModel(spy: spy, recorder: recorder)
        defer {
            model.session.cancel()
            VoxtSystemIntentBridge.shared.resetForTesting()
            UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: dir)
        }

        let bgOutcome = try await VoxtSystemIntentBridge.shared.startRecordingForAudioIntent(isInForeground: false)
        #expect(bgOutcome == .needsForeground(liveActivitiesEnabled: true))
        #expect(recorder.started == 0)

        spy.shouldFailStart = false
        let fgOutcome = try await VoxtSystemIntentBridge.shared.startRecordingForAudioIntent(isInForeground: true)
        #expect(fgOutcome == .started)
        #expect(model.hasActiveLiveActivity)
        #expect(recorder.started == 1)
    }

    @Test @MainActor func audioIntentSchedulesForegroundStartWhenLiveActivitiesDisabled() async throws {
        let spy = SpyLiveActivityDriver()
        spy.liveActivitiesEnabled = false
        let recorder = FakeRecorder()
        let (model, suite, dir) = makeIntentTestModel(spy: spy, recorder: recorder)
        defer {
            model.session.cancel()
            VoxtSystemIntentBridge.shared.resetForTesting()
            UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: dir)
        }

        let outcome = try await VoxtSystemIntentBridge.shared.startRecordingForAudioIntent(feature: .transcribe, isInForeground: true)
        #expect(outcome == .scheduledAfterForegroundReturn)
        #expect(recorder.started == 0)
        #expect(model.pendingForegroundRecordFeature == .transcribe)

        await model.consumePendingForegroundAutoStartRecording()
        #expect(model.pendingForegroundRecordFeature == nil)
        #expect(recorder.started == 1)
    }

    @Test @MainActor func audioIntentCancelsSessionIfLiveActivityDropsDuringStart() async throws {
        let spy = SpyLiveActivityDriver()
        spy.dropAfterStart = true
        let recorder = FakeRecorder()
        let (model, suite, dir) = makeIntentTestModel(spy: spy, recorder: recorder)
        defer {
            model.session.cancel()
            VoxtSystemIntentBridge.shared.resetForTesting()
            UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: dir)
        }

        let outcome = try await VoxtSystemIntentBridge.shared.startRecordingForAudioIntent(isInForeground: false)
        #expect(outcome == .needsForeground(liveActivitiesEnabled: true))
        #expect(!model.session.isUsingMicrophone)
        #expect(model.session.state != .recording)
    }

    @Test func audioRecordingIntentsSupportDynamicForegroundContinuation() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let liveIntents = try String(contentsOf: root.appendingPathComponent("App/LiveActivity/VoxtLiveActivityIntents.swift"), encoding: .utf8)
        let appIntents = try String(contentsOf: root.appendingPathComponent("App/Sources/VoxtAppIntents.swift"), encoding: .utf8)

        #expect(liveIntents.contains("static var supportedModes: IntentModes { [.background, .foreground(.dynamic)] }"))
        #expect(liveIntents.contains("continueInForeground(alwaysConfirm: false)"))

        let modesCount = appIntents.components(separatedBy: "static var supportedModes: IntentModes { [.background, .foreground(.dynamic)] }").count - 1
        #expect(modesCount >= 2, "ToggleVoxtRecordingIntent and StartVoxtRecordingWithModeIntent must declare dynamic foreground supportedModes")
        let contCount = appIntents.components(separatedBy: "continueInForeground(alwaysConfirm: false)").count - 1
        #expect(contCount >= 2, "ToggleVoxtRecordingIntent and StartVoxtRecordingWithModeIntent must call continueInForeground(alwaysConfirm: false)")
    }

    // MARK: - 6. Build 129 Siri "Paused by interruption" auto-recovery & silent AudioRecordingIntents

    private final class B129InterruptionRecorder: AudioRecorder, @unchecked Sendable {
        private let lock = NSLock()
        private let segments: [[Float]]
        private var index = 0
        private var current: [Float] = []
        private var onInterrupted: (@Sendable () -> Void)?
        private(set) var startCount = 0

        init(segments: [[Float]]) {
            self.segments = segments
        }

        func start(onLevel: @escaping @Sendable (Float) -> Void, onInterrupted: @escaping @Sendable () -> Void) async throws {
            lock.withLock {
                let seg = index < segments.count ? segments[index] : [Float](repeating: 0.25, count: 16_000)
                index += 1
                startCount += 1
                current = seg
                self.onInterrupted = onInterrupted
            }
            onLevel(0.25)
        }

        func samples(from offset: Int) -> [Float] {
            lock.withLock {
                guard offset < current.count else { return [] }
                return Array(current[offset...])
            }
        }

        func stop() -> Recording {
            lock.withLock {
                let out = current
                current = []
                onInterrupted = nil
                return Recording(samples: out)
            }
        }

        func cancel() {
            lock.withLock {
                current = []
                onInterrupted = nil
            }
        }

        func fireInterruptionBegan() {
            let cb = lock.withLock { onInterrupted }
            cb?()
        }
    }

    @MainActor
    private final class B129SpeechEngine: SpeechEngine {
        var capturedSampleCounts: [Int] = []
        func transcribe(_ input: SpeechInput) async throws -> String {
            capturedSampleCounts.append(input.recording.samples.count)
            return "recovered transcript"
        }
    }

    private final class B129InterruptionHub: @unchecked Sendable {
        private let lock = NSLock()
        private var handlers: [UUID: @Sendable (Bool) -> Void] = [:]

        func observe(_ handler: @escaping @Sendable (Bool) -> Void) -> () -> Void {
            let id = UUID()
            lock.withLock { handlers[id] = handler }
            return { [weak self] in
                _ = self?.lock.withLock { self?.handlers.removeValue(forKey: id) }
            }
        }

        func fireEnded(shouldResume: Bool) {
            let current = lock.withLock { Array(handlers.values) }
            for handler in current {
                handler(shouldResume)
            }
        }
    }

    @MainActor
    private func waitForCondition(_ condition: () -> Bool, timeout: Duration = .seconds(3)) async throws {
        let deadline = ContinuousClock.now + timeout
        while !condition() {
            if ContinuousClock.now >= deadline {
                Issue.record("Timed out waiting for condition")
                return
            }
            try await Task.sleep(for: .milliseconds(15))
        }
    }

    @Test func audioRecordingIntentsDoNotSpeakOverNewRecording() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let liveIntents = try String(contentsOf: root.appendingPathComponent("App/LiveActivity/VoxtLiveActivityIntents.swift"), encoding: .utf8)
        let appIntents = try String(contentsOf: root.appendingPathComponent("App/Sources/VoxtAppIntents.swift"), encoding: .utf8)

        #expect(!liveIntents.contains("ProvidesDialog"), "StartVoxtRecordingIntent must not speak dialog over a newly started recording")

        for intentName in ["ToggleVoxtRecordingIntent", "StartVoxtRecordingWithModeIntent"] {
            let parts = appIntents.components(separatedBy: "struct \(intentName):")
            #expect(parts.count == 2, "Missing \(intentName) in VoxtAppIntents.swift")
            if parts.count == 2 {
                let tail = parts[1]
                let body = tail.components(separatedBy: "\n@available").first ?? tail
                #expect(!body.contains("ProvidesDialog"), "\(intentName) must not conform to ProvidesDialog (Siri TTS hijacks audio session)")
                #expect(!body.contains("dialog:"), "\(intentName) must not return dialog: over a newly started recording")
            }
        }
    }

    @Test @MainActor func voiceSessionAutoResumesAfterInterruptionEndedWhenShouldResume() async throws {
        let seg1 = [Float](repeating: 0.2, count: 16_000)
        let seg2 = [Float](repeating: 0.3, count: 16_000)
        let recorder = B129InterruptionRecorder(segments: [seg1, seg2])
        let speech = B129SpeechEngine()
        let hub = B129InterruptionHub()
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-b129-resume-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        var env = SessionEnvironment(
            core: B126FakeCore(),
            recorder: recorder,
            keys: MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-test"]),
            history: HistoryStore(directory: dir),
            speech: { _, _ in speech },
            microphoneAllowed: { true }
        )
        env.enableLiveStreaming = false
        env.pauseOnInterruption = true
        env.interruptionResumeSettleDelay = .milliseconds(20)
        env.observeInterruptionEnded = { cb in hub.observe(cb) }

        let session = VoiceSession(environment: env, settings: { AppSettings() })
        await session.start()
        #expect(session.state == .recording)

        recorder.fireInterruptionBegan()
        try await waitForCondition { session.state == .paused }
        #expect(session.pausedByInterruption)

        hub.fireEnded(shouldResume: true)
        try await waitForCondition { session.state == .recording }
        #expect(!session.pausedByInterruption)

        session.stop()
        try await waitForCondition { session.state == .done }
        #expect(speech.capturedSampleCounts == [seg1.count + seg2.count])
    }

    @Test @MainActor func voiceSessionDoesNotAutoResumeManualPauseWhenInterruptionEnds() async throws {
        let seg1 = [Float](repeating: 0.2, count: 16_000)
        let recorder = B129InterruptionRecorder(segments: [seg1])
        let speech = B129SpeechEngine()
        let hub = B129InterruptionHub()
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-b129-manual-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        var env = SessionEnvironment(
            core: B126FakeCore(),
            recorder: recorder,
            keys: MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-test"]),
            history: HistoryStore(directory: dir),
            speech: { _, _ in speech },
            microphoneAllowed: { true }
        )
        env.enableLiveStreaming = false
        env.pauseOnInterruption = true
        env.interruptionResumeSettleDelay = .milliseconds(15)
        env.observeInterruptionEnded = { cb in hub.observe(cb) }

        let session = VoiceSession(environment: env, settings: { AppSettings() })
        await session.start()
        session.pause(byInterruption: false)
        #expect(session.state == .paused)
        #expect(!session.pausedByInterruption)

        hub.fireEnded(shouldResume: true)
        try await Task.sleep(for: .milliseconds(80))
        #expect(session.state == .paused)
        #expect(recorder.startCount == 1)
    }

    @Test @MainActor func audioIntentStartupWindowAutoResumesEvenWithoutShouldResumeOrEnded() async throws {
        // Case A: Inside startup window, .ended(shouldResume: false) still auto-resumes.
        do {
            let recorder = B129InterruptionRecorder(segments: [[Float](repeating: 0.2, count: 8_000), [Float](repeating: 0.2, count: 8_000)])
            let hub = B129InterruptionHub()
            let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-b129-caseA-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: dir) }
            let speech = B129SpeechEngine()
            var env = SessionEnvironment(
                core: B126FakeCore(),
                recorder: recorder,
                keys: MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-test"]),
                history: HistoryStore(directory: dir),
                speech: { _, _ in speech },
                microphoneAllowed: { true }
            )
            env.enableLiveStreaming = false
            env.pauseOnInterruption = true
            env.interruptionResumeSettleDelay = .milliseconds(20)
            env.audioIntentStartupProbeDelays = [.seconds(10)]
            env.observeInterruptionEnded = { cb in hub.observe(cb) }

            let session = VoiceSession(environment: env, settings: { AppSettings() })
            session.markAudioIntentStartupWindow(duration: 8)
            await session.start()
            recorder.fireInterruptionBegan()
            try await waitForCondition { session.state == .paused }
            hub.fireEnded(shouldResume: false)
            try await waitForCondition { session.state == .recording }
            #expect(session.state == .recording)
            session.cancel()
        }

        // Case B: Inside startup window, even if .ended NEVER fires, bounded probe auto-resumes.
        do {
            let recorder = B129InterruptionRecorder(segments: [[Float](repeating: 0.2, count: 8_000), [Float](repeating: 0.2, count: 8_000)])
            let hub = B129InterruptionHub()
            let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-b129-caseB-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: dir) }
            let speech = B129SpeechEngine()
            var env = SessionEnvironment(
                core: B126FakeCore(),
                recorder: recorder,
                keys: MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-test"]),
                history: HistoryStore(directory: dir),
                speech: { _, _ in speech },
                microphoneAllowed: { true }
            )
            env.enableLiveStreaming = false
            env.pauseOnInterruption = true
            env.audioIntentStartupProbeDelays = [.milliseconds(20), .milliseconds(50)]
            env.observeInterruptionEnded = { cb in hub.observe(cb) }

            let session = VoiceSession(environment: env, settings: { AppSettings() })
            session.markAudioIntentStartupWindow(duration: 8)
            await session.start()
            recorder.fireInterruptionBegan()
            try await waitForCondition { session.state == .paused }
            try await waitForCondition { session.state == .recording }
            #expect(session.state == .recording)
            session.cancel()
        }

        // Case C: Outside startup window, .ended(shouldResume: false) stays safely paused.
        do {
            let recorder = B129InterruptionRecorder(segments: [[Float](repeating: 0.2, count: 8_000)])
            let hub = B129InterruptionHub()
            let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-b129-caseC-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: dir) }
            let speech = B129SpeechEngine()
            var env = SessionEnvironment(
                core: B126FakeCore(),
                recorder: recorder,
                keys: MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-test"]),
                history: HistoryStore(directory: dir),
                speech: { _, _ in speech },
                microphoneAllowed: { true }
            )
            env.enableLiveStreaming = false
            env.pauseOnInterruption = true
            env.interruptionResumeSettleDelay = .milliseconds(15)
            env.observeInterruptionEnded = { cb in hub.observe(cb) }

            let session = VoiceSession(environment: env, settings: { AppSettings() })
            await session.start()
            recorder.fireInterruptionBegan()
            try await waitForCondition { session.state == .paused }
            hub.fireEnded(shouldResume: false)
            try await Task.sleep(for: .milliseconds(80))
            #expect(session.state == .paused)
            #expect(session.pausedByInterruption)
            session.cancel()
        }
    }

    // MARK: - 7. Release-hardening regression coverage (R1-1 through R1-11)

    private final class HoldingInterruptionRecorder: AudioRecorder, @unchecked Sendable {
        private let lock = NSLock()
        private var startContinuation: CheckedContinuation<Void, Error>?
        private var onInterrupted: (@Sendable () -> Void)?
        var holdNextStart = false
        private(set) var isHolding = false
        private(set) var startCalls = 0

        func start(onLevel: @escaping @Sendable (Float) -> Void, onInterrupted: @escaping @Sendable () -> Void) async throws {
            let shouldHold: Bool = lock.withLock {
                startCalls += 1
                self.onInterrupted = onInterrupted
                return holdNextStart
            }
            if shouldHold {
                try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
                    lock.withLock {
                        startContinuation = cont
                        isHolding = true
                    }
                }
            }
        }

        func fireInterruption() {
            let cb = lock.withLock { onInterrupted }
            cb?()
        }

        func finishStart() {
            let cont: CheckedContinuation<Void, Error>? = lock.withLock {
                isHolding = false
                let c = startContinuation
                startContinuation = nil
                return c
            }
            cont?.resume()
        }

        func samples(from index: Int) -> [Float] { [] }
        func stop() -> Recording { Recording(samples: [Float](repeating: 0.2, count: 16_000)) }
        func cancel() {}
    }

    @Test @MainActor func interruptionDuringStartingEntersPausedByInterruptionInsteadOfNoSpeech() async throws {
        let recorder = HoldingInterruptionRecorder()
        recorder.holdNextStart = true
        let hub = B129InterruptionHub()
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-r17-starting-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let speechEngine = B129SpeechEngine()
        var env = SessionEnvironment(
            core: B126FakeCore(),
            recorder: recorder,
            keys: MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-test"]),
            history: HistoryStore(directory: dir),
            speech: { _, _ in speechEngine },
            microphoneAllowed: { true }
        )
        env.enableLiveStreaming = false
        env.pauseOnInterruption = true
        env.interruptionResumeSettleDelay = .milliseconds(15)
        env.observeInterruptionEnded = { cb in hub.observe(cb) }

        let session = VoiceSession(environment: env, settings: { AppSettings() })
        let startTask = Task { await session.start() }
        try await waitForCondition { recorder.isHolding && session.state == .starting }

        recorder.fireInterruption()
        try await Task.sleep(for: .milliseconds(25))
        recorder.holdNextStart = false
        recorder.finishStart()
        await startTask.value

        #expect(session.state == .paused)
        #expect(session.pausedByInterruption)

        hub.fireEnded(shouldResume: true)
        try await waitForCondition { session.state == .recording }
        #expect(session.state == .recording)
        #expect(!session.pausedByInterruption)
        session.cancel()
    }

    @Test @MainActor func resumeResetsStartedTimestampSoBookmarksNeverDoubleCountPauseGap() async throws {
        let seg1 = [Float](repeating: 0.2, count: Recording.sampleRate) // 1.0s
        let seg2 = [Float](repeating: 0.2, count: Recording.sampleRate)
        let recorder = B129InterruptionRecorder(segments: [seg1, seg2])
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-r19-bookmark-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let speechEngine = B129SpeechEngine()
        var env = SessionEnvironment(
            core: B126FakeCore(),
            recorder: recorder,
            keys: MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-test"]),
            history: HistoryStore(directory: dir),
            speech: { _, _ in speechEngine },
            microphoneAllowed: { true }
        )
        env.enableLiveStreaming = false

        let session = VoiceSession(environment: env, settings: { AppSettings() })
        await session.start()
        session.pause()
        #expect(abs(session.elapsedRecordedSeconds - 1.0) < 0.05)

        // Wait noticeably while paused so a stale `started` would inflate post-resume timestamps.
        try await Task.sleep(for: .milliseconds(250))
        let resumed = await session.resume()
        #expect(resumed == true)
        session.addSessionBookmark()

        let bookmarkMs = try #require(session.liveNotes.last?.timestampMs)
        // Expected ~1000ms (1.0s prior audio + ~0ms since resume), NOT ~1250ms+ double-counted!
        #expect(bookmarkMs >= 950 && bookmarkMs < 1180, "Bookmark timestamp \(bookmarkMs)ms should not double-count paused wall-clock gap")
        session.cancel()
    }

    /// A cancel that lands just before the samples start, here at the reading of the clock, must still stop the start.
    @Test func aCancelAtTheLastMomentLeavesNothingRecording() async throws {
        final class Cancel: @unchecked Sendable { weak var recorder: MicRecorder?; let lease = UUID() }
        let cancel = Cancel(), engine = B126EngineDriver()
        let recorder = MicRecorder(session: B126SessionDriver(), engine: engine, clock: {
            cancel.recorder?.markLeaseCancelled(cancel.lease)
            return 0
        })
        cancel.recorder = recorder
        await #expect(throws: CancellationError.self) {
            try await recorder.start(lease: cancel.lease, profile: .closeFieldDictation, onLevel: { _ in }, onInterrupted: {})
        }
        #expect(!engine.isRunning)
        cancel.recorder = nil
        try await recorder.start(onLevel: { _ in }, onInterrupted: {})  // was .busy
        recorder.cancel()
    }

    @Test @MainActor func rapidStartCancelStartOnMicRecorderNeverFailsWithBogusMicrophoneBusy() async throws {
        let sessionDriver = B126SessionDriver()
        let engineDriver = B126EngineDriver()
        let recorder = MicRecorder(
            session: sessionDriver,
            engine: engineDriver,
            clock: { 0 },
            activationRetryDelays: [0.005, 0.005]
        )
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-r15-rapid-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let speechEngine = B129SpeechEngine()
        var env = SessionEnvironment(
            core: B126FakeCore(),
            recorder: recorder,
            keys: MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-test"]),
            history: HistoryStore(directory: dir),
            speech: { _, _ in speechEngine },
            microphoneAllowed: { true }
        )
        env.enableLiveStreaming = false

        let session = VoiceSession(environment: env, settings: { AppSettings() })
        for _ in 0..<5 {
            let first = Task { await session.start() }
            await Task.yield()
            session.cancel()
            await session.start()
            await first.value
            #expect(session.state == .recording, "Rapid start -> cancel -> start must reach .recording without .microphoneBusy, got \(session.state)")
            session.cancel()
            #expect(session.state == .idle)
        }
    }

    @Test func heldMicRecorderRearmRetriesTransientSiriErrorWithoutLosingHold() async throws {
        final class AtomicBool: @unchecked Sendable {
            private let lock = NSLock()
            private var value = false
            func set(_ v: Bool) { lock.withLock { value = v } }
            func get() -> Bool { lock.withLock { value } }
        }
        let session = B126SessionDriver()
        let engine = B126EngineDriver()
        let recorder = MicRecorder(
            session: session,
            engine: engine,
            clock: { 10 },
            activationRetryDelays: [0.005, 0.005, 0.005]
        )
        let holdLost = AtomicBool()
        try await recorder.hold(onLost: { holdLost.set(true) })
        engine.stopAndReset()
        session.fireInterruptionBegan()
        try await Task.sleep(for: .milliseconds(25))

        // Simulate transient siriIsRecording (1936290409) during explicit start() rearm.
        session.queuedSetActiveErrors = [
            NSError(domain: NSOSStatusErrorDomain, code: 1_936_290_409),
            NSError(domain: NSOSStatusErrorDomain, code: 1_936_290_409),
        ]
        try await recorder.start(onLevel: { _ in }, onInterrupted: {})
        #expect(session.setActiveAttempts == 4)
        #expect(!holdLost.get())
        recorder.cancel()
        recorder.release()
    }

    @Test @MainActor func audioIntentPreservesFinishingAndPausedLiveActivitiesWhenBusyOrResumeFails() async throws {
        // Case A: When session is already `.recognizing`, startRecordingForAudioIntent preserves
        // the finishing Live Activity and never clobbers it or starts a second recording.
        do {
            let spy = SpyLiveActivityDriver()
            let recorder = FakeRecorder()
            recorder.seconds = 1.0
            let core = FakeCore()
            core.hang = true
            let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-r111-busy-\(UUID().uuidString)")
            let suite = "voxt.r111.busy.\(UUID().uuidString)"
            let defaults = UserDefaults(suiteName: suite)!
            let model = AppModel(
                core: core,
                keys: MemoryKeyStore([KeyAccount.speech("openai"): "sk-fake"]),
                recorder: recorder,
                directory: dir,
                defaults: defaults,
                liveActivityDriver: spy,
                microphoneAllowed: { true }
            )
            VoxtSystemIntentBridge.shared.register(model)
            defer {
                model.session.cancel()
                VoxtSystemIntentBridge.shared.resetForTesting()
                UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite)
                try? FileManager.default.removeItem(at: dir)
            }

            await model.session.start()
            model.session.stop()
            #expect(model.session.state == .recognizing || model.session.state == .composing)
            let startsBefore = recorder.started
            let endsBefore = spy.endCalls

            let outcome = try await VoxtSystemIntentBridge.shared.startRecordingForAudioIntent(isInForeground: false)
            #expect(outcome == .started)
            #expect(recorder.started == startsBefore)
            #expect(spy.endCalls == endsBefore)
            #expect(spy.startOrUpdateCalls.last?.state.state == "finishing")
        }

        // Case B: When `.paused` resume fails, startRecordingForAudioIntent restores the `.paused`
        // Live Activity instead of ending it to `.idle`.
        do {
            let spy = SpyLiveActivityDriver()
            let recorder = FakeRecorder()
            recorder.seconds = 1.0
            let (model, suite, dir) = makeIntentTestModel(spy: spy, recorder: recorder)
            defer {
                model.session.cancel()
                VoxtSystemIntentBridge.shared.resetForTesting()
                UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite)
                try? FileManager.default.removeItem(at: dir)
            }

            await model.session.start()
            model.session.pause()
            #expect(model.session.state == .paused)

            recorder.startError = RecorderError.busy
            let endsBefore = spy.endCalls
            var threw = false
            do {
                _ = try await VoxtSystemIntentBridge.shared.startRecordingForAudioIntent(isInForeground: false)
            } catch {
                threw = true
            }
            #expect(threw)
            #expect(model.session.state == .paused)
            #expect(model.session.lastResumeProblem == .microphoneBusy)
            #expect(spy.endCalls == endsBefore, "Failed resume must NOT dismiss the active paused Live Activity")
            #expect(spy.startOrUpdateCalls.last?.state.state == "paused")
        }
    }

    @Test @MainActor func dictationStateDecodesLegacyJSONAndBlocksKeyboardWhileMainAppRecords() throws {
        // Legacy state.json without mainAppRecording decodes cleanly as false.
        let legacyJSON = #"{"phase":"ready","feature":"transcribe","level":0,"result":"","resultID":0,"message":"","command":0,"aliveUntil":0}"#
        let decoded = try JSONDecoder().decode(DictationState.self, from: Data(legacyJSON.utf8))
        #expect(decoded.mainAppRecording == false)

        // When mainAppRecording is true on DictationChannel, KeyboardModel.press() refuses recording.
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-r16-kb-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let channel = DictationChannel(directory: dir, name: "test.r16.\(UUID().uuidString)")
        channel.setMainAppRecording(true)
        #expect(channel.mainAppRecording == true)

        final class DummyInput: TextInput {
            var documentIdentifier: UUID? = UUID()
            var documentContextBeforeInput: String? = nil
            var documentContextAfterInput: String? = nil
            var selectedText: String? = nil
            func insertText(_ text: String) {}
            func deleteBackward() {}
        }
        var openedApp = false
        let kb = KeyboardModel(channel: channel, input: DummyInput(), openApp: { _ in openedApp = true })
        kb.press()
        #expect(!openedApp)
        #expect(kb.stage == nil)
        if case .failed(let msg) = kb.status {
            #expect(!msg.isEmpty)
        } else {
            Issue.record("Expected keyboard press to show busy failure while Main App is recording, got \(kb.status)")
        }
    }
}
