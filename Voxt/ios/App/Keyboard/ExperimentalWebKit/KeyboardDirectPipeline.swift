import Darwin
import Foundation
import Security
import UIKit
import VoxtBridge
import VoxtKeyboard

/// Isolated experimental in-keyboard voice backend combining `WebKitAudioCapture`
/// with a lightweight pure-Swift `URLSession` client for OpenAI-compatible remote
/// ASR and macOS-parity LLM cleanup/translation.
///
/// Key optimizations:
/// - Pre-warms TLS/HTTP2 connections to ASR + LLM hosts while speaking.
/// - Trims leading/trailing silence (with 120 ms safety pad) before WAV upload.
/// - Shares the exact macOS Go `compose` cleanup/structure rules (zh-Hans & en),
///   dictionary terms, and `gpt-5*`/`o*` reasoning-effort handling.
/// - Emits per-stage millisecond telemetry (`stopToAudioMs`, `asrMs`, `llmMs`,
///   `llmStatus`, `totalStopMs`) to cross-process Debug Diagnostics.
@MainActor
final class KeyboardDirectPipeline: InKeyboardVoiceBackend {
    private let channel: DictationChannel?
    private let capture: WebKitAudioCapture
    private var inFlight: Task<Void, Never>?
    private var warmupTask: Task<Void, Never>?
    private var realtimeStreamer: KeyboardRealtimeStreamer?
    private var speculativeCleaner: KeyboardSpeculativeCleaner?
    private var speculativeDebounceTask: Task<Void, Never>?
    private var onPartial: (@MainActor (String) -> Void)?
    private var onRawSpeech: (@MainActor (String) -> Void)?
    private var onPolishDegraded: (@MainActor (String) -> Void)?
    private var onInputDevice: (@MainActor (String?) -> Void)?
    private var onStarted: (@MainActor () -> Void)?
    private var onNoisyEnvironment: (@MainActor () -> Void)?
    private var onAvailabilityChanged: (@MainActor () -> Void)?
    private var streamHighPass = PCM16ButterworthHPF(sampleRate: 16_000, cutoffHz: 140)
    private var liveNoiseMonitor = LiveNoiseMonitor()
    private var activeConfig: ExperimentalKeyboardMicConfig?
    private var activeLLMKey: String = ""
    /// Pre-dismiss 16 kHz mono PCM16 audio stitched in front of a resumed recording.
    private var prefixPCM = Data()
    /// Pre-dismiss already-streamed ASR transcript preserved across brief keyboard dismiss/resume.
    private var prefixTranscript = ""
    /// Cached `experimental_mic.json` keyed by file mtime+size so 1 Hz keyboard polls
    /// never re-read and decode ~14 KB of prompt JSON synchronously on the main thread.
    private var cachedConfigStamp: String?
    private var cachedConfig: ExperimentalKeyboardMicConfig?
    /// Cached non-blocking Keychain values per account so neither `isAvailable`, `start()`,
    /// nor `finish()` ever invokes synchronous `SecItemCopyMatching` IPC on `@MainActor`.
    private var cachedKeys: [String: String] = [:]
    private var cachedKeyCheckAt: [String: Date] = [:]
    private var keychainRefreshTasks: [String: Task<Void, Never>] = [:]
    private var startBatteryPct: Int?
    private var startBatteryCharging: Bool = false
    private var startResidentMB: Double?
    private var startEnergyMJ: Int?
    private let pendingRawSlot = PendingRawSlot()

    private struct PendingRawContext: Sendable {
        let transcript: String
        let pcm16: Data
        let hasResumedPrefix: Bool
        let feature: DictationFeature
        let config: ExperimentalKeyboardMicConfig
        let stopAt: ContinuousClock.Instant
        let dspMs: Int?
        let dspEngine: String?
        let asrMs: Int
        let asrSubStages: [PerformanceSubStageMetric]
        let uploadBytes: Int?
        let audioCodec: String?
        let asrConnectionReused: Bool?
        let channelRef: DictationChannel?
        let skipFailureHistorySave: Bool
        let startBatteryPct: Int?
        let startBatteryCharging: Bool
        let startResidentMB: Double?
        let startEnergyMJ: Int?
        let onComplete: @MainActor (Result<String, Error>) -> Void
    }

    private final class StreamDeltaFlag: @unchecked Sendable {
        private let lock = NSLock()
        private var value = false
        func set(_ next: Bool) { lock.withLock { value = next } }
        func get() -> Bool { lock.withLock { value } }
    }

    private final class PendingRawSlot: @unchecked Sendable {
        private let lock = NSLock()
        private var context: PendingRawContext?
        private var consumed = false

        func reset() {
            lock.withLock {
                context = nil
                consumed = false
            }
        }

        func set(_ ctx: PendingRawContext) {
            lock.withLock {
                guard !consumed else { return }
                context = ctx
            }
        }

        func takeForUseRaw() -> PendingRawContext? {
            lock.withLock {
                guard !consumed, let ctx = context else { return nil }
                consumed = true
                context = nil
                return ctx
            }
        }

        func tryClaimCompletion() -> Bool {
            lock.withLock {
                guard !consumed else { return false }
                consumed = true
                context = nil
                return true
            }
        }
    }

    private static func currentBatterySample() -> (percent: Int?, charging: Bool) {
        let device = UIDevice.current
        let wasEnabled = device.isBatteryMonitoringEnabled
        if !wasEnabled {
            device.isBatteryMonitoringEnabled = true
        }
        defer {
            if !wasEnabled {
                device.isBatteryMonitoringEnabled = false
            }
        }
        let level = device.batteryLevel
        let pct = level >= 0 ? Int((level * 100.0).rounded()) : nil
        let charging = device.batteryState == .charging || device.batteryState == .full
        return (pct, charging)
    }

    nonisolated private static func currentEnergyMJ() -> Int? {
        #if arch(arm64)
        var p = task_power_info_v2_data_t()
        var n = mach_msg_type_number_t(MemoryLayout<task_power_info_v2_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &p) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) {
                task_info(mach_task_self_, task_flavor_t(TASK_POWER_INFO_V2), $0, &n)
            }
        }
        guard kr == KERN_SUCCESS else { return nil }
        return Int(p.task_energy / 1_000_000)
        #else
        return nil
        #endif
    }

    nonisolated private static func energyDeltaMJ(start: Int?, end: Int?) -> Int? {
        guard let start, let end else { return nil }
        return max(0, end - start)
    }

    nonisolated private static func currentResidentMB() -> Double? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return nil }
        return Double(info.phys_footprint) / 1_048_576.0
    }

    nonisolated private static func currentThermalState() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    nonisolated private static func speechProviderLabel(for config: ExperimentalKeyboardMicConfig) -> String {
        let trimmed = config.speechPreset.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? config.speechEngine : trimmed
    }

    nonisolated private static func llmProviderLabel(for config: ExperimentalKeyboardMicConfig, feature: DictationFeature) -> String {
        let enabled = feature == .translate ? config.translateCleanup : config.transcribeCleanup
        guard enabled else { return "" }
        return config.llmPreset.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    nonisolated private static func recordDirectTelemetry(
        channel: DictationChannel?,
        id: UUID = UUID(),
        config: ExperimentalKeyboardMicConfig,
        feature: DictationFeature,
        audioDurationMs: Int?,
        totalMs: Int?,
        dspMs: Int? = nil,
        asrMs: Int? = nil,
        llmMs: Int? = nil,
        success: Bool,
        errorCategory: String? = nil,
        startBatteryPct: Int?,
        startBatteryCharging: Bool,
        startResidentMB: Double?,
        startEnergyMJ: Int? = nil,
        endBatteryPct: Int?,
        endBatteryCharging: Bool,
        endEnergyMJ: Int? = nil,
        detail: String? = nil,
        breakdown: PerformanceStageBreakdown? = nil
    ) {
        let endResident = currentResidentMB()
        let resolvedEndEnergy = endEnergyMJ ?? currentEnergyMJ()
        let energyDelta = energyDeltaMJ(start: startEnergyMJ, end: resolvedEndEnergy)
        let charging = startBatteryCharging || endBatteryCharging
        let batDelta: Double? = {
            guard !charging, let before = startBatteryPct, let after = endBatteryPct else { return nil }
            return Double(max(0, before - after))
        }()
        let peakMB: Double? = {
            let value = max(startResidentMB ?? 0, endResident ?? 0)
            return value > 0 ? value : nil
        }()
        channel?.recordKeyboardTelemetryRun(DiagnosticsStore.TelemetryRun(
            id: id,
            source: "keyboard_direct",
            stage: "utterance",
            speechProvider: speechProviderLabel(for: config),
            llmProvider: llmProviderLabel(for: config, feature: feature),
            audioDurationMs: audioDurationMs,
            totalMs: totalMs,
            dspMs: dspMs,
            asrMs: asrMs,
            llmMs: llmMs,
            success: success,
            errorCategory: errorCategory,
            batteryBeforePct: startBatteryPct,
            batteryAfterPct: endBatteryPct,
            batteryDeltaPct: batDelta,
            batteryCharging: charging,
            residentMB: endResident,
            peakResidentMB: peakMB,
            thermalState: currentThermalState(),
            memoryMode: "remote",
            detail: detail,
            energyMJ: energyDelta,
            breakdown: breakdown
        ))
    }

    init(channel: DictationChannel?, hostView: UIView?) {
        self.channel = channel
        self.capture = WebKitAudioCapture(hostView: hostView, channel: channel) { [weak channel] stage, detail in
            channel?.appendKeyboardDiagnostic(event: "kb.webkit.\(stage)", detail: detail)
        }
        // Never synchronously instantiate WKWebView inside UIInputViewController.viewDidLoad():
        // spawning WebContent XPC during keyboard presentation consumes memory and can stall
        // extension startup. Pre-fetch Keychain keys asynchronously off the main thread.
        if let config = currentMicConfig(), config.supportsStandaloneCapture {
            scheduleKeychainRefresh(for: config.speechKeyAccount)
            scheduleKeychainRefresh(for: config.llmKeyAccount)
        }
    }

    func setAvailabilityChangeHandler(_ handler: (@MainActor () -> Void)?) {
        onAvailabilityChanged = handler
    }

    func prewarmIfNeeded() {
        guard isAvailable else { return }
        capture.prewarm()
    }

    func setPartialHandler(_ handler: (@MainActor (String) -> Void)?) {
        onPartial = handler
    }

    func setRawSpeechHandler(_ handler: (@MainActor (String) -> Void)?) {
        onRawSpeech = handler
    }

    func setPolishDegradedHandler(_ handler: (@MainActor (String) -> Void)?) {
        onPolishDegraded = handler
    }

    @discardableResult
    func useRawNow() -> Bool {
        guard let ctx = pendingRawSlot.takeForUseRaw() else { return false }
        inFlight?.cancel()
        inFlight = nil
        let formatted = Self.applyTranscribeFormatting(ctx.transcript, feature: ctx.feature, config: ctx.config)
        let rawDurMs = (ctx.pcm16.count / 2) * 1000 / 16_000
        let totalStopMs = Self.elapsedMs(since: ctx.stopAt)
        Task.detached(priority: .userInitiated) {
            let endBat = await MainActor.run { Self.currentBatterySample() }
            let endResident = Self.currentResidentMB()
            let endEnergy = Self.currentEnergyMJ()
            let energyDelta = Self.energyDeltaMJ(start: ctx.startEnergyMJ, end: endEnergy)
            let charging = ctx.startBatteryCharging || endBat.charging
            let batDelta: Double? = {
                guard !charging, let b = ctx.startBatteryPct, let a = endBat.percent else { return nil }
                return Double(max(0, b - a))
            }()
            let peakMB: Double? = {
                let v = max(ctx.startResidentMB ?? 0, endResident ?? 0)
                return v > 0 ? v : nil
            }()
            let thermal = Self.currentThermalState()
            let rawBreakdown = PerformanceStageBreakdown(
                pathKind: .remote,
                dspEngine: ctx.dspEngine,
                dspMs: ctx.dspMs,
                asrMs: ctx.asrMs,
                llmMs: nil,
                asrSubStages: ctx.asrSubStages,
                llmSubStages: [],
                uploadBytes: ctx.uploadBytes,
                audioCodec: ctx.audioCodec,
                asrConnectionReused: ctx.asrConnectionReused
            )
            let historyItem = PendingKeyboardHistoryItem(
                date: Date(),
                feature: ctx.feature,
                speech: ctx.transcript,
                result: formatted,
                warning: "",
                seconds: Double(rawDurMs) / 1000.0,
                totalMs: totalStopMs,
                dspMs: ctx.dspMs,
                asrMs: ctx.asrMs,
                llmMs: nil,
                speechProvider: Self.speechProviderLabel(for: ctx.config),
                llmProvider: "",
                speechModel: (ctx.config.asrPlan?.model.isEmpty == false ? ctx.config.asrPlan?.model : (ctx.config.speechModel.isEmpty ? nil : ctx.config.speechModel)),
                llmModel: nil,
                memoryMode: "remote",
                batteryBeforePct: ctx.startBatteryPct,
                batteryAfterPct: endBat.percent,
                batteryDeltaPct: batDelta,
                batteryCharging: charging,
                residentMB: endResident,
                peakResidentMB: peakMB,
                thermalState: thermal,
                energyMJ: energyDelta,
                breakdown: rawBreakdown
            )
            Self.recordDirectTelemetry(
                channel: ctx.channelRef,
                id: historyItem.id,
                config: ctx.config,
                feature: ctx.feature,
                audioDurationMs: rawDurMs,
                totalMs: totalStopMs,
                dspMs: ctx.dspMs,
                asrMs: ctx.asrMs,
                llmMs: nil,
                success: true,
                startBatteryPct: ctx.startBatteryPct,
                startBatteryCharging: ctx.startBatteryCharging,
                startResidentMB: ctx.startResidentMB,
                startEnergyMJ: ctx.startEnergyMJ,
                endBatteryPct: endBat.percent,
                endBatteryCharging: endBat.charging,
                endEnergyMJ: endEnergy,
                breakdown: rawBreakdown
            )
            ctx.channelRef?.appendKeyboardDiagnostic(
                event: "kb.webkit.use_raw",
                detail: "asrMs=\(ctx.asrMs) totalStopMs=\(totalStopMs) chars=\(formatted.count)"
            )
            // Strictly write-before-onComplete for dismiss durability.
            ctx.channelRef?.appendPendingHistory(
                historyItem,
                pcm16: ctx.config.archiveAudio ? ctx.pcm16 : nil,
                archiveActiveSpool: ctx.config.archiveAudio && !ctx.hasResumedPrefix
            )
            ctx.channelRef?.clearInterruptedInKeyboardRecording()
            ctx.channelRef?.clearActiveInKeyboardSpool()
            await MainActor.run { ctx.onComplete(.success(formatted)) }
        }
        return true
    }

    func setInputDeviceHandler(_ handler: (@MainActor (String?) -> Void)?) {
        onInputDevice = handler
    }

    func setStartedHandler(_ handler: (@MainActor () -> Void)?) {
        onStarted = handler
    }

    func setNoisyEnvironmentHandler(_ handler: (@MainActor () -> Void)?) {
        onNoisyEnvironment = handler
    }

    func availableAudioInputs() -> [AudioInputOption] {
        capture.availableAudioInputs()
    }

    func setAvailableInputsHandler(_ handler: (@MainActor ([AudioInputOption]) -> Void)?) {
        capture.setAvailableInputsHandler(handler)
    }

    func switchAudioInput(
        to option: AudioInputOption?,
        completion: @escaping @MainActor (Result<String?, Error>) -> Void
    ) {
        let pref = option.map {
            PreferredAudioInput(uid: $0.id, name: $0.name, isBuiltIn: $0.isBuiltIn)
        }
        try? channel?.setPreferredAudioInput(pref, for: capture.availableAudioInputs())
        let wasCapturing = capture.isCapturing
        capture.switchInput(to: option) { [weak self] result in
            guard let self else {
                completion(result)
                return
            }
            switch result {
            case .success(let label):
                if wasCapturing {
                    self.streamHighPass.reset()
                    self.realtimeStreamer?.resetAudioFrontEnd()
                    self.liveNoiseMonitor.reset()
                    self.channel?.appendKeyboardDiagnostic(
                        event: "kb.webkit.input_switched",
                        detail: "to=\(label ?? "auto") midRecording=true"
                    )
                    self.onInputDevice?(label)
                }
                completion(.success(label))
            case .failure(let error):
                self.channel?.appendKeyboardDiagnostic(
                    event: "kb.webkit.input_switch_failed",
                    detail: "err=\(error.localizedDescription)"
                )
                completion(.failure(error))
            }
        }
    }

    func onKeyboardDismiss() {
        capture.closeAudioContext()
    }

    private func currentMicConfig() -> ExperimentalKeyboardMicConfig? {
        guard let channel else { return nil }
        let stamp = channel.experimentalMicConfigStamp()
        if stamp == cachedConfigStamp {
            return cachedConfig
        }
        cachedConfigStamp = stamp
        cachedConfig = stamp == nil ? nil : channel.experimentalMicConfig()
        return cachedConfig
    }

    func snapshotCapturedPCM() -> Data {
        var combined = Data()
        if !prefixPCM.isEmpty { combined.append(prefixPCM) }
        let current = capture.currentCapturedPCM
        if !current.isEmpty { combined.append(current) }
        return combined
    }

    func prependPrefixPCM(_ pcm: Data) {
        prefixPCM = pcm
    }

    func prependPrefixTranscript(_ text: String) {
        prefixTranscript = text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var isAvailable: Bool {
        guard let config = currentMicConfig(), config.supportsStandaloneCapture else {
            return false
        }
        refreshCachedKeyIfNeeded(account: config.llmKeyAccount)
        if config.speechKeyOptional {
            return true
        }
        let account = config.speechKeyAccount
        refreshCachedKeyIfNeeded(account: account)
        return !(cachedKeys[account]?.isEmpty ?? true)
    }

    private func refreshCachedKeyIfNeeded(account: String) {
        guard !account.isEmpty else { return }
        let now = Date()
        let lastCheck = cachedKeyCheckAt[account] ?? .distantPast
        if now.timeIntervalSince(lastCheck) >= 30 {
            scheduleKeychainRefresh(for: account)
        }
    }

    private func scheduleKeychainRefresh(for account: String) {
        guard !account.isEmpty else { return }
        cachedKeyCheckAt[account] = Date()
        keychainRefreshTasks[account]?.cancel()
        keychainRefreshTasks[account] = Task.detached(priority: .utility) { [weak self] in
            let key = (Self.readKeychainKey(account: account) ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            await MainActor.run { [weak self] in
                guard let self, !Task.isCancelled else { return }
                let hadKey = !(self.cachedKeys[account]?.isEmpty ?? true)
                self.cachedKeys[account] = key
                let hasKey = !key.isEmpty
                if hadKey != hasKey {
                    self.onAvailabilityChanged?()
                }
            }
        }
    }

    func start(
        onLevel: @escaping @MainActor (Float) -> Void,
        onFailure: @escaping @MainActor (String) -> Void
    ) -> Bool {
        guard isAvailable else { return false }
        inFlight?.cancel()
        inFlight = nil
        teardownActiveStream()

        if let config = currentMicConfig() {
            activeConfig = config
            prewarmConnections(config: config)
            let speechKey = cachedKeys[config.speechKeyAccount] ?? ""
            let llmKey = cachedKeys[config.llmKeyAccount] ?? ""
            activeLLMKey = llmKey
            refreshCachedKeyIfNeeded(account: config.speechKeyAccount)
            refreshCachedKeyIfNeeded(account: config.llmKeyAccount)

            if config.speculativeHeadStartEnabled && config.transcribeCleanup {
                speculativeCleaner = KeyboardSpeculativeCleaner()
            }

            if let streamer = KeyboardRealtimeStreamer(
                config: config,
                apiKey: speechKey,
                urlSession: Self.ephemeralSession,
                onPartial: { [weak self] text, isCompleted in
                    Task { @MainActor in
                        self?.handleLivePartial(text, isCompleted: isCompleted)
                    }
                }
            ) {
                realtimeStreamer = streamer
                streamer.start()
            }
        }

        capture.preferredInput = channel?.resolvedPreferredAudioInput(for: capture.availableAudioInputs())
        streamHighPass.reset()
        liveNoiseMonitor.reset()
        let bat = Self.currentBatterySample()
        startBatteryPct = bat.percent
        startBatteryCharging = bat.charging
        startResidentMB = Self.currentResidentMB()
        startEnergyMJ = Self.currentEnergyMJ()
        let activeStreamer = realtimeStreamer
        let onChunk: (@MainActor (Data) -> Void) = { [weak self, weak activeStreamer] pcm in
            guard let self else { return }
            let filtered = self.streamHighPass.process(pcm)
            activeStreamer?.append(pcm16: filtered)
            if self.liveNoiseMonitor.ingest(pcm16: filtered) {
                self.channel?.appendKeyboardDiagnostic(event: "kb.webkit.noisy_detected")
                self.onNoisyEnvironment?()
            }
        }
        return capture.start(
            onLevel: onLevel,
            onChunk: onChunk,
            onInputDevice: { [weak self] label in
                self?.onInputDevice?(label)
            },
            onStarted: { [weak self] in
                self?.onStarted?()
            },
            onFailure: { [weak self] reason in
                self?.teardownActiveStream()
                onFailure(reason)
            }
        )
    }

    func finish(
        feature: DictationFeature,
        onComplete: @escaping @MainActor (Result<String, Error>) -> Void
    ) {
        guard let config = currentMicConfig(), config.supportsStandaloneCapture else {
            teardownActiveStream()
            capture.cancel()
            onComplete(.failure(PipelineError.unavailable))
            return
        }
        let cachedSpeechKey = cachedKeys[config.speechKeyAccount] ?? ""
        let cachedLLMKey = cachedKeys[config.llmKeyAccount] ?? ""
        let stopAt = ContinuousClock.now
        let channelRef = channel

        let activeStreamer = realtimeStreamer
        let activeSpeculative = (feature == .transcribe && config.transcribeCleanup && config.speculativeHeadStartEnabled)
            ? speculativeCleaner
            : nil
        speculativeDebounceTask?.cancel()
        speculativeDebounceTask = nil
        if activeSpeculative == nil {
            speculativeCleaner?.cancelAll()
        }
        realtimeStreamer = nil
        speculativeCleaner = nil

        // Do NOT launch a speculative LLM call at Stop on an unfinalized `latestText`:
        // streaming ASR (e.g. Soniox) finalizes trailing tokens ~300ms after Stop, so
        // speculating on a mid-sentence `latestText` both forces a false mid-sentence period
        // and serializes two back-to-back LLM calls. Complete sentences spoken before Stop
        // are already cleaned in the background by `handleLivePartial`.

        let carriedPrefix = prefixPCM
        let carriedTranscript = prefixTranscript
        prefixPCM.removeAll(keepingCapacity: false)
        prefixTranscript = ""

        let startDelayMs = capture.lastStartDelayMs
        let batBeforePct = startBatteryPct
        let batBeforeCharging = startBatteryCharging
        let resBeforeMB = startResidentMB
        let energyBeforeMJ = startEnergyMJ
        capture.stop { [weak self] audioResult in
            guard let self else {
                activeStreamer?.cancel()
                activeSpeculative?.cancelAll()
                return
            }
            let stopToAudioMs = Self.elapsedMs(since: stopAt)
            let resolvedResult: Result<WebKitAudioCapture.CapturedAudio, Error>
            switch audioResult {
            case .success(let captured):
                if carriedPrefix.isEmpty {
                    resolvedResult = .success(captured)
                } else {
                    var combined = Data(capacity: carriedPrefix.count + captured.fullPCM.count)
                    combined.append(carriedPrefix)
                    combined.append(captured.fullPCM)
                    resolvedResult = .success(WebKitAudioCapture.CapturedAudio(fullPCM: combined, trailingPCM: captured.trailingPCM))
                }
            case .failure(let error):
                if carriedPrefix.count >= 9600 {
                    resolvedResult = .success(WebKitAudioCapture.CapturedAudio(fullPCM: carriedPrefix, trailingPCM: Data()))
                } else {
                    resolvedResult = .failure(error)
                }
            }
            switch resolvedResult {
            case .failure(let error):
                activeStreamer?.cancel()
                activeSpeculative?.cancelAll()
                let endBat = Self.currentBatterySample()
                Self.recordDirectTelemetry(
                    channel: channelRef,
                    config: config,
                    feature: feature,
                    audioDurationMs: carriedPrefix.isEmpty ? nil : (carriedPrefix.count / 2) * 1000 / 16_000,
                    totalMs: stopToAudioMs,
                    success: false,
                    errorCategory: "audio",
                    startBatteryPct: batBeforePct,
                    startBatteryCharging: batBeforeCharging,
                    startResidentMB: resBeforeMB,
                    startEnergyMJ: energyBeforeMJ,
                    endBatteryPct: endBat.percent,
                    endBatteryCharging: endBat.charging,
                    detail: String(error.localizedDescription.prefix(120))
                )
                channelRef?.appendKeyboardDiagnostic(
                    event: "kb.webkit.audio_error",
                    detail: "stopToAudioMs=\(stopToAudioMs) err=\(error.localizedDescription)"
                )
                onComplete(.failure(error))
            case .success(let captured):
                let pcm16 = captured.fullPCM
                let trailingPCM = captured.trailingPCM.isEmpty ? Data() : self.streamHighPass.process(captured.trailingPCM)
                let hasResumedPrefix = !carriedPrefix.isEmpty
                self.inFlight?.cancel()
                self.pendingRawSlot.reset()
                let rawSlot = self.pendingRawSlot
                let rawHandler = self.onRawSpeech
                let partialHandler = self.onPartial
                let degradedHandler = self.onPolishDegraded
                self.inFlight = Task.detached(priority: .userInitiated) {
                    await Self.runFinishPipeline(
                        pcm16: pcm16,
                        trailingPCM: trailingPCM,
                        hasResumedPrefix: hasResumedPrefix,
                        carriedTranscript: carriedTranscript,
                        feature: feature,
                        config: config,
                        cachedSpeechKey: cachedSpeechKey,
                        cachedLLMKey: cachedLLMKey,
                        stopAt: stopAt,
                        stopToAudioMs: stopToAudioMs,
                        startDelayMs: startDelayMs,
                        channelRef: channelRef,
                        activeStreamer: activeStreamer,
                        activeSpeculative: activeSpeculative,
                        startBatteryPct: batBeforePct,
                        startBatteryCharging: batBeforeCharging,
                        startResidentMB: resBeforeMB,
                        startEnergyMJ: energyBeforeMJ,
                        pendingRawSlot: rawSlot,
                        onPartial: partialHandler,
                        onRawSpeech: rawHandler,
                        onPolishDegraded: degradedHandler,
                        onComplete: onComplete
                    )
                }
            }
        }
    }

    func transcribeInterruptedPCM(
        _ pcm16: Data,
        feature: DictationFeature,
        liveTranscript: String,
        onComplete: @escaping @MainActor (Result<String, Error>) -> Void
    ) -> Bool {
        guard isAvailable, let config = currentMicConfig(), config.supportsStandaloneCapture else {
            return false
        }
        let isAliyunWSOnly = (config.asrPlan?.transport == "ws_aliyun_inference" || config.asrPlan?.transport == "ws_aliyun_realtime")
            || (config.asrPlan == nil && config.speechPreset.lowercased() == "aliyun")
        let trimmedLive = liveTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
        if isAliyunWSOnly && trimmedLive.isEmpty {
            // Aliyun realtime-only WS presets have no HTTP batch endpoint; return false so
            // KeyboardModel rescues the PCM into History where the main app can replay it.
            return false
        }
        let cachedSpeechKey = cachedKeys[config.speechKeyAccount] ?? ""
        let cachedLLMKey = cachedKeys[config.llmKeyAccount] ?? ""
        let stopAt = ContinuousClock.now
        let channelRef = channel

        inFlight?.cancel()
        if isAliyunWSOnly {
            let rawDurMs = (pcm16.count / 2) * 1000 / 16_000
            let batBefore = Self.currentBatterySample()
            let resBeforeMB = Self.currentResidentMB()
            let energyBeforeMJ = Self.currentEnergyMJ()
            let degradedHandler = onPolishDegraded
            inFlight = Task.detached(priority: .userInitiated) {
                let llmKey: String
                if !Self.isDeviceLocalAccount(config.llmKeyAccount), (!cachedLLMKey.isEmpty || config.llmKeyOptional) {
                    llmKey = cachedLLMKey
                } else {
                    llmKey = (Self.readKeychainKey(account: config.llmKeyAccount) ?? cachedLLMKey)
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                }
                let llmStart = ContinuousClock.now
                let transcript = Self.applyDictionaryAliases(trimmedLive, entries: config.dictionaryAliases)
                let res = await Self.maybeProcessLLM(
                    speech: transcript,
                    feature: feature,
                    config: config,
                    apiKey: llmKey
                )
                guard !Task.isCancelled else { return }
                let finalText = Self.applyTranscribeFormatting(res.text, feature: feature, config: config)
                let reportedLlmMs: Int? = (res.status == "ok" || res.status.hasPrefix("err:")) ? Self.elapsedMs(since: llmStart) : nil
                let totalStopMs = Self.elapsedMs(since: stopAt)
                let endBat = await MainActor.run { Self.currentBatterySample() }
                let endResident = Self.currentResidentMB()
                let endEnergy = Self.currentEnergyMJ()
                let energyDelta = Self.energyDeltaMJ(start: energyBeforeMJ, end: endEnergy)
                let charging = batBefore.charging || endBat.charging
                let batDelta: Double? = {
                    guard !charging, let b = batBefore.percent, let a = endBat.percent else { return nil }
                    return Double(max(0, b - a))
                }()
                let peakMB: Double? = {
                    let v = max(resBeforeMB ?? 0, endResident ?? 0)
                    return v > 0 ? v : nil
                }()
                let thermal = Self.currentThermalState()
                let warningText: String = {
                    if res.status.hasPrefix("err:") { return String(res.status.dropFirst(4)) }
                    if res.status == "no_key" { return "Missing language model API key" }
                    if res.status == "no_config" { return "Language model is not configured" }
                    if res.status == "empty_output" { return "Language model returned empty output" }
                    return ""
                }()
                let translateFailed = (feature == .translate && res.status != "ok")
                let llmRan = (reportedLlmMs != nil)
                let liveBreakdown = PerformanceStageBreakdown(
                    pathKind: .remote,
                    dspEngine: nil,
                    dspMs: nil,
                    asrMs: nil,
                    llmMs: reportedLlmMs,
                    asrSubStages: [],
                    llmSubStages: llmRan ? (res.httpMetrics?.subStages(isLLM: true) ?? []) : [],
                    llmConnectionReused: llmRan ? res.httpMetrics?.reusedConnection : nil
                )
                let historyItem = PendingKeyboardHistoryItem(
                    date: Date(),
                    feature: feature,
                    speech: transcript,
                    result: finalText,
                    warning: warningText,
                    seconds: Double(rawDurMs) / 1000.0,
                    totalMs: totalStopMs,
                    llmMs: reportedLlmMs,
                    speechProvider: Self.speechProviderLabel(for: config),
                    llmProvider: llmRan ? Self.llmProviderLabel(for: config, feature: feature) : "",
                    speechModel: (config.asrPlan?.model.isEmpty == false ? config.asrPlan?.model : (config.speechModel.isEmpty ? nil : config.speechModel)),
                    llmModel: (llmRan && !res.model.isEmpty && res.model != "none") ? res.model : nil,
                    memoryMode: "remote",
                    batteryBeforePct: batBefore.percent,
                    batteryAfterPct: endBat.percent,
                    batteryDeltaPct: batDelta,
                    batteryCharging: charging,
                    residentMB: endResident,
                    peakResidentMB: peakMB,
                    thermalState: thermal,
                    energyMJ: energyDelta,
                    breakdown: liveBreakdown
                )
                Self.recordDirectTelemetry(
                    channel: channelRef,
                    id: historyItem.id,
                    config: config,
                    feature: feature,
                    audioDurationMs: rawDurMs,
                    totalMs: totalStopMs,
                    llmMs: reportedLlmMs,
                    success: true,
                    startBatteryPct: batBefore.percent,
                    startBatteryCharging: batBefore.charging,
                    startResidentMB: resBeforeMB,
                    startEnergyMJ: energyBeforeMJ,
                    endBatteryPct: endBat.percent,
                    endBatteryCharging: endBat.charging,
                    endEnergyMJ: endEnergy,
                    breakdown: liveBreakdown
                )
                // Strictly write-before-onComplete for dismiss durability; O(1) move from active spool when no carriedPrefix.
                channelRef?.appendPendingHistory(
                    historyItem,
                    pcm16: config.archiveAudio ? pcm16 : nil,
                    archiveActiveSpool: config.archiveAudio
                )
                if translateFailed {
                    let message = warningText.isEmpty ? "Translation failed (\(res.status))" : warningText
                    channelRef?.clearInKeyboardProcessing()
                    if !pcm16.isEmpty {
                        channelRef?.saveRetryableInKeyboardTake(
                            RetryableInKeyboardTake(
                                id: historyItem.id,
                                feature: feature,
                                documentID: nil,
                                errorMessage: message,
                                liveTranscript: trimmedLive
                            ),
                            pcm16: pcm16
                        )
                    }
                    await MainActor.run {
                        onComplete(.failure(PipelineError.httpStatus(502, message)))
                    }
                    return
                }
                let transcribePolishDegraded = (feature == .transcribe && config.transcribeCleanup && !warningText.isEmpty)
                let degradedNote: String? = nil
                channelRef?.clearRetryableInKeyboardTake()
                channelRef?.clearInKeyboardProcessing()
                if !finalText.isEmpty {
                    channelRef?.savePendingInKeyboardResult(PendingInKeyboardResult(
                        text: finalText,
                        documentID: nil,
                        note: degradedNote,
                        polishFailed: transcribePolishDegraded
                    ))
                }
                await MainActor.run {
                    if transcribePolishDegraded {
                        degradedHandler?(warningText)
                    }
                    onComplete(.success(finalText))
                }
            }
            return true
        }

        let batBefore = Self.currentBatterySample()
        let resBeforeMB = Self.currentResidentMB()
        let energyBeforeMJ = Self.currentEnergyMJ()
        pendingRawSlot.reset()
        let rawSlot = pendingRawSlot
        let rawHandler = onRawSpeech
        let partialHandler = onPartial
        let degradedHandler = onPolishDegraded
        inFlight = Task.detached(priority: .userInitiated) {
            await Self.runFinishPipeline(
                pcm16: pcm16,
                trailingPCM: Data(),
                hasResumedPrefix: false,
                carriedTranscript: "",
                feature: feature,
                config: config,
                cachedSpeechKey: cachedSpeechKey,
                cachedLLMKey: cachedLLMKey,
                stopAt: stopAt,
                stopToAudioMs: 0,
                startDelayMs: 0,
                channelRef: channelRef,
                activeStreamer: nil,
                activeSpeculative: nil,
                skipFailureHistorySave: true,
                startBatteryPct: batBefore.percent,
                startBatteryCharging: batBefore.charging,
                startResidentMB: resBeforeMB,
                startEnergyMJ: energyBeforeMJ,
                pendingRawSlot: rawSlot,
                onPartial: partialHandler,
                onRawSpeech: rawHandler,
                onPolishDegraded: degradedHandler,
                onComplete: onComplete
            )
        }
        return true
    }

    func repolishRawText(
        _ rawText: String,
        onComplete: @escaping @MainActor (Result<String, Error>) -> Void
    ) -> Bool {
        let trimmed = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let config = channel?.experimentalMicConfig() else {
            return false
        }
        let cachedLLM = cachedKeys[config.llmKeyAccount] ?? ""
        Task.detached(priority: .userInitiated) {
            let activityDone = Self.beginExpiringActivity(reason: "voxt.keyboard.repolish")
            defer { activityDone.signal() }
            let llmKey: String
            if !Self.isDeviceLocalAccount(config.llmKeyAccount), (!cachedLLM.isEmpty || config.llmKeyOptional) {
                llmKey = cachedLLM
            } else {
                llmKey = (Self.readKeychainKey(account: config.llmKeyAccount) ?? cachedLLM)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
            }
            let res = await Self.maybeProcessLLM(
                speech: trimmed,
                feature: .transcribe,
                config: config,
                apiKey: llmKey
            )
            let cleaned = res.text.trimmingCharacters(in: .whitespacesAndNewlines)
            await MainActor.run {
                if res.status == "ok" && !cleaned.isEmpty {
                    onComplete(.success(cleaned))
                } else {
                    onComplete(.failure(PipelineError.httpStatus(502, "Polish failed (\(res.status))")))
                }
            }
        }
        return true
    }

    nonisolated private static func beginExpiringActivity(reason: String) -> DispatchSemaphore {
        let done = DispatchSemaphore(value: 0)
        ProcessInfo.processInfo.performExpiringActivity(withReason: reason) { expired in
            if expired {
                done.signal()
                return
            }
            _ = done.wait(timeout: .now() + 30)
        }
        return done
    }

    nonisolated private static func runFinishPipeline(
        pcm16: Data,
        trailingPCM: Data,
        hasResumedPrefix: Bool,
        carriedTranscript: String,
        feature: DictationFeature,
        config: ExperimentalKeyboardMicConfig,
        cachedSpeechKey: String,
        cachedLLMKey: String,
        stopAt: ContinuousClock.Instant,
        stopToAudioMs: Int,
        startDelayMs: Int,
        channelRef: DictationChannel?,
        activeStreamer: KeyboardRealtimeStreamer?,
        activeSpeculative: KeyboardSpeculativeCleaner?,
        skipFailureHistorySave: Bool = false,
        startBatteryPct: Int? = nil,
        startBatteryCharging: Bool = false,
        startResidentMB: Double? = nil,
        startEnergyMJ: Int? = nil,
        pendingRawSlot: PendingRawSlot? = nil,
        onPartial: (@MainActor (String) -> Void)? = nil,
        onRawSpeech: (@MainActor (String) -> Void)? = nil,
        onPolishDegraded: (@MainActor (String) -> Void)? = nil,
        onComplete: @escaping @MainActor (Result<String, Error>) -> Void
    ) async {
        let activityDone = beginExpiringActivity(reason: "VoxtInKeyboardFinish")
        defer { activityDone.signal() }
        let speechKey: String
        if !cachedSpeechKey.isEmpty || config.speechKeyOptional {
            speechKey = cachedSpeechKey
        } else {
            speechKey = (Self.readKeychainKey(account: config.speechKeyAccount) ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        // Resolve LLM Keychain secret concurrently with ASR so stop-to-ASR never stalls on LLM Keychain IPC.
        let llmKeyTask = Task.detached(priority: .userInitiated) { () -> String in
            if !Self.isDeviceLocalAccount(config.llmKeyAccount), (!cachedLLMKey.isEmpty || config.llmKeyOptional) {
                return cachedLLMKey
            }
            return (Self.readKeychainKey(account: config.llmKeyAccount) ?? cachedLLMKey)
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        defer { llmKeyTask.cancel() }
        let rawDurMs = (pcm16.count / 2) * 1000 / 16_000
        var audioStats: PCM16Stats?

        do {
            let asrStart = ContinuousClock.now
            let rawTranscript: String
            var path = "batch"
            var wsMs = -1
            var turns = 0
            var uploadKB = 0
            var audioCodec = "stream"
            var gainDB: Double = 0.0

            // Try realtime streamer FIRST so we skip redundant full-buffer HPF + normalization
            // whenever live streaming already delivered a transcript.
            var realtimeResolved = false
            var streamedResult = ""
            var fallbackReason: String?

            if let activeStreamer, (!hasResumedPrefix || !carriedTranscript.isEmpty) {
                let outcome = await activeStreamer.finish(trailingPCM: trailingPCM)
                wsMs = outcome.wsConnectMs
                turns = outcome.completedTurns
                fallbackReason = outcome.fallbackReason
                gainDB = outcome.appliedGainDB
                if let streamed = outcome.text, !streamed.isEmpty {
                    streamedResult = Self.joinTranscripts(carriedTranscript, streamed)
                    path = hasResumedPrefix ? "realtime_resumed" : "realtime"
                    realtimeResolved = true
                } else if hasResumedPrefix && !carriedTranscript.isEmpty && pcm16.count < 9600 {
                    streamedResult = carriedTranscript
                    path = "realtime_resumed"
                    realtimeResolved = true
                } else if (config.asrPlan?.preset ?? config.speechPreset).lowercased() == "aliyun"
                            && config.asrPlan?.transport != "http_chat_audio" {
                    let stats = Self.analyzePCM16(pcm16, sampleRate: 16_000)
                    audioStats = stats
                    throw PipelineError.httpStatus(0, "Stream ended without transcript (\(outcome.fallbackReason ?? "empty"))")
                }
            } else {
                activeStreamer?.cancel()
            }

            var deferredStatsTask: Task<PCM16Stats, Never>?
            var dspMs: Int?
            var dspEngine: String?
            var asrNetworkStart = asrStart
            var asrSubStages: [PerformanceSubStageMetric] = []
            var uploadBytes: Int?
            var asrConnectionReused: Bool?
            if realtimeResolved {
                rawTranscript = streamedResult
                if wsMs >= 0 {
                    asrSubStages = [PerformanceSubStageMetric(kind: .asrConnect, ms: wsMs)]
                }
                // Overlap acoustic stats with LLM call; awaited strictly BEFORE appendPendingHistory & onComplete.
                deferredStatsTask = Task.detached(priority: .utility) {
                    Self.analyzePCM16(pcm16, sampleRate: 16_000)
                }
            } else {
                try Task.checkCancellation()
                // Full-buffer 100 Hz high-pass filter + single-pass acoustic analysis & soft normalization
                // runs strictly off @MainActor and ONLY when batch upload is actually needed.
                let dspStart = ContinuousClock.now
                let filteredPCM = PCM16HighPassFilter.filter(pcm16, sampleRate: 16_000, cutoffHz: 100)
                let stats = Self.analyzePCM16(filteredPCM, sampleRate: 16_000)
                audioStats = stats
                // Digital silence gate matching AudioSilenceGate (peak < -55 dBFS AND p90 < -65 dBFS):
                // never upload pure digital silence to remote ASR providers that hallucinate `[music]`.
                if stats.maxAbs < 0.00178 && (stats.p90SpeechDB ?? -120.0) < -65.0 {
                    channelRef?.appendKeyboardDiagnostic(
                        event: "kb.webkit.audio",
                        detail: "\(stats.summary) rawMs=\(rawDurMs) startMs=\(startDelayMs) silenceGate=drop"
                    )
                    throw PipelineError.emptyTranscript
                }
                let (normalizedPCM, appliedGainDB) = Self.normalizePCM16(filteredPCM, sampleRate: 16_000, precomputed: stats)
                gainDB = appliedGainDB
                dspMs = max(1, Self.elapsedMs(since: dspStart))
                dspEngine = "swift_hpf_norm"
                channelRef?.appendKeyboardDiagnostic(
                    event: "kb.webkit.audio",
                    detail: "\(stats.summary) rawMs=\(rawDurMs) startMs=\(startDelayMs) dspMs=\(dspMs ?? 0) gainDB=\(String(format: "%+.1f", gainDB)) hpf=100Hz\(hasResumedPrefix ? " resumed=true" : "")"
                )
                asrNetworkStart = ContinuousClock.now
                let encodeStart = ContinuousClock.now
                let encoded = Self.encodeBatchAudio(pcm16: normalizedPCM, config: config)
                let encodeMs = Self.elapsedMs(since: encodeStart)
                uploadBytes = encoded.data.count
                uploadKB = max(1, encoded.data.count / 1024)
                audioCodec = encoded.format
                let asrMetrics = HTTPStageMetricsCollector()
                var didStreamSSE = false
                let transcribed = try await Self.transcribe(
                    audio: encoded.data,
                    fileName: encoded.fileName,
                    contentType: encoded.contentType,
                    config: config,
                    apiKey: speechKey,
                    metricsCollector: asrMetrics,
                    onPartialDelta: { partial in
                        didStreamSSE = true
                        if let onPartial {
                            await MainActor.run {
                                onPartial(partial)
                            }
                        }
                    }
                )
                rawTranscript = transcribed.text
                if transcribed.streamed {
                    didStreamSSE = true
                }
                if let snap = asrMetrics.snapshot() {
                    asrConnectionReused = snap.reusedConnection
                    if let sent = snap.uploadBytes, sent > 0 { uploadBytes = sent }
                    asrSubStages = snap.subStages(encodeMs: encodeMs, isLLM: false)
                } else {
                    asrSubStages = [PerformanceSubStageMetric(kind: .encode, ms: encodeMs)]
                }
                if activeStreamer != nil {
                    path = hasResumedPrefix
                        ? (didStreamSSE ? "batch_stream_resumed" : "batch_resumed")
                        : (didStreamSSE ? "batch_stream_fallback(\(fallbackReason ?? "empty"))" : "batch_fallback(\(fallbackReason ?? "empty"))")
                } else if didStreamSSE {
                    path = hasResumedPrefix ? "batch_stream_resumed" : "batch_stream"
                } else if hasResumedPrefix {
                    path = "batch_resumed"
                }
            }

            let sanitizedTranscript = ASRTranscriptSanitizer.clean(rawTranscript)
            if sanitizedTranscript.isEmpty {
                throw PipelineError.emptyTranscript
            }
            let transcript = Self.applyDictionaryAliases(sanitizedTranscript, entries: config.dictionaryAliases)
            let asrMs = Self.elapsedMs(since: asrNetworkStart)
            try Task.checkCancellation()

            let willRunLLM = (feature == .translate) || config.transcribeCleanup
            if willRunLLM, !transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                pendingRawSlot?.set(PendingRawContext(
                    transcript: transcript,
                    pcm16: pcm16,
                    hasResumedPrefix: hasResumedPrefix,
                    feature: feature,
                    config: config,
                    stopAt: stopAt,
                    dspMs: dspMs,
                    dspEngine: dspEngine,
                    asrMs: asrMs,
                    asrSubStages: asrSubStages,
                    uploadBytes: uploadBytes,
                    audioCodec: audioCodec,
                    asrConnectionReused: asrConnectionReused,
                    channelRef: channelRef,
                    skipFailureHistorySave: skipFailureHistorySave,
                    startBatteryPct: startBatteryPct,
                    startBatteryCharging: startBatteryCharging,
                    startResidentMB: startResidentMB,
                    startEnergyMJ: startEnergyMJ,
                    onComplete: onComplete
                ))
                await MainActor.run { onRawSpeech?(transcript) }
            }

            let llmStart = ContinuousClock.now
            let llmKey = await llmKeyTask.value
            var cleaned: String
            let llmStatus: String
            let resolvedModel: String
            var llmHTTPMetrics: HTTPStageTimingSnapshot?
            var headStart = "miss"
            if let activeSpeculative {
                switch await activeSpeculative.resolveOrPrefix(finalText: transcript) {
                case .exact(let hit):
                    cleaned = hit.text
                    llmStatus = hit.status
                    resolvedModel = hit.model
                    headStart = "hit"
                case .prefix(let cleanedPrefix, let rawTail, _):
                    let smartRes = await Self.maybeProcessSmartIncrementalLLM(
                        alreadyCleaned: cleanedPrefix,
                        rawDelta: rawTail,
                        config: config,
                        apiKey: llmKey
                    )
                    if smartRes.status == "ok", !smartRes.text.isEmpty {
                        cleaned = smartRes.text
                        llmStatus = smartRes.status
                        resolvedModel = smartRes.model
                        llmHTTPMetrics = smartRes.httpMetrics
                        headStart = "smart_\(smartRes.mode)"
                    } else {
                        let res = await Self.maybeProcessLLM(
                            speech: transcript,
                            feature: feature,
                            config: config,
                            apiKey: llmKey
                        )
                        cleaned = res.text
                        llmStatus = res.status
                        resolvedModel = res.model
                        llmHTTPMetrics = res.httpMetrics
                        headStart = "smart_fallback"
                    }
                case .none:
                    let res = await Self.maybeProcessLLM(
                        speech: transcript,
                        feature: feature,
                        config: config,
                        apiKey: llmKey
                    )
                    cleaned = res.text
                    llmStatus = res.status
                    resolvedModel = res.model
                    llmHTTPMetrics = res.httpMetrics
                }
            } else {
                let res = await Self.maybeProcessLLM(
                    speech: transcript,
                    feature: feature,
                    config: config,
                    apiKey: llmKey
                )
                cleaned = res.text
                llmStatus = res.status
                resolvedModel = res.model
                llmHTTPMetrics = res.httpMetrics
            }
            cleaned = Self.applyTranscribeFormatting(cleaned, feature: feature, config: config)
            let llmMs = Self.elapsedMs(since: llmStart)
            let llmRan = (llmStatus == "ok" || llmStatus == "empty_output" || llmStatus.hasPrefix("err:"))
            let reportedLlmMs: Int? = llmRan ? llmMs : nil
            let totalStopMs = Self.elapsedMs(since: stopAt)
            try Task.checkCancellation()

            if let deferredStatsTask {
                let stats = await deferredStatsTask.value
                audioStats = stats
                channelRef?.appendKeyboardDiagnostic(
                    event: "kb.webkit.audio",
                    detail: "\(stats.summary) rawMs=\(rawDurMs) startMs=\(startDelayMs) gainDB=\(String(format: "%+.1f", gainDB)) hpf=140Hz_bw4_stream\(hasResumedPrefix ? " resumed=true" : "")"
                )
            }
            channelRef?.appendKeyboardDiagnostic(
                event: "kb.webkit.timing",
                detail: "path=\(path) codec=\(audioCodec) wsMs=\(wsMs) turns=\(turns) headStart=\(headStart) stopToAudioMs=\(stopToAudioMs) wavKB=\(uploadKB) asrMs=\(asrMs) llmMs=\(reportedLlmMs ?? 0) llmStatus=\(llmStatus) llmModel=\(resolvedModel) totalStopMs=\(totalStopMs)"
            )
            if config.includeDiagnosticsText {
                let rawPreview = transcript.replacingOccurrences(of: "\n", with: " ").prefix(180)
                let outPreview = cleaned.replacingOccurrences(of: "\n", with: " ").prefix(180)
                channelRef?.appendKeyboardDiagnostic(
                    event: "kb.webkit.text",
                    detail: "raw=\(rawPreview) | out=\(outPreview)"
                )
            }
            let warningText: String = {
                if llmStatus.hasPrefix("err:") { return String(llmStatus.dropFirst(4)) }
                if llmStatus == "no_key" { return "Missing language model API key" }
                if llmStatus == "no_config" { return "Language model is not configured" }
                if llmStatus == "empty_output" { return "Language model returned empty output" }
                return ""
            }()
            let translateFailed = (feature == .translate && llmStatus != "ok")
            let endBat = await MainActor.run { Self.currentBatterySample() }
            let endResident = Self.currentResidentMB()
            let endEnergy = Self.currentEnergyMJ()
            let energyDelta = Self.energyDeltaMJ(start: startEnergyMJ, end: endEnergy)
            let charging = startBatteryCharging || endBat.charging
            let batDelta: Double? = {
                guard !charging, let b = startBatteryPct, let a = endBat.percent else { return nil }
                return Double(max(0, b - a))
            }()
            let peakMB: Double? = {
                let v = max(startResidentMB ?? 0, endResident ?? 0)
                return v > 0 ? v : nil
            }()
            let thermal = Self.currentThermalState()
            let runBreakdown = PerformanceStageBreakdown(
                pathKind: .remote,
                dspEngine: dspEngine,
                dspMs: dspMs,
                asrMs: asrMs,
                llmMs: reportedLlmMs,
                asrSubStages: asrSubStages,
                llmSubStages: llmRan ? (llmHTTPMetrics?.subStages(isLLM: true) ?? []) : [],
                uploadBytes: uploadBytes,
                audioCodec: audioCodec,
                asrConnectionReused: asrConnectionReused,
                llmConnectionReused: llmRan ? llmHTTPMetrics?.reusedConnection : nil
            )
            let historyItem = PendingKeyboardHistoryItem(
                date: Date(),
                feature: feature,
                speech: transcript,
                result: cleaned,
                warning: warningText,
                seconds: Double(rawDurMs) / 1000.0,
                noiseFloorDB: audioStats?.p10FloorDB,
                speechLevelDB: audioStats?.p90SpeechDB,
                totalMs: totalStopMs,
                dspMs: dspMs,
                asrMs: asrMs,
                llmMs: reportedLlmMs,
                speechProvider: Self.speechProviderLabel(for: config),
                llmProvider: llmRan ? Self.llmProviderLabel(for: config, feature: feature) : "",
                speechModel: (config.asrPlan?.model.isEmpty == false ? config.asrPlan?.model : (config.speechModel.isEmpty ? nil : config.speechModel)),
                llmModel: (llmRan && !resolvedModel.isEmpty && resolvedModel != "none") ? resolvedModel : nil,
                memoryMode: "remote",
                batteryBeforePct: startBatteryPct,
                batteryAfterPct: endBat.percent,
                batteryDeltaPct: batDelta,
                batteryCharging: charging,
                residentMB: endResident,
                peakResidentMB: peakMB,
                thermalState: thermal,
                energyMJ: energyDelta,
                breakdown: runBreakdown
            )
            Self.recordDirectTelemetry(
                channel: channelRef,
                id: historyItem.id,
                config: config,
                feature: feature,
                audioDurationMs: rawDurMs,
                totalMs: totalStopMs,
                dspMs: dspMs,
                asrMs: asrMs,
                llmMs: reportedLlmMs,
                success: true,
                startBatteryPct: startBatteryPct,
                startBatteryCharging: startBatteryCharging,
                startResidentMB: startResidentMB,
                startEnergyMJ: startEnergyMJ,
                endBatteryPct: endBat.percent,
                endBatteryCharging: endBat.charging,
                endEnergyMJ: endEnergy,
                breakdown: runBreakdown
            )
            if let pendingRawSlot, !pendingRawSlot.tryClaimCompletion() {
                return
            }
            // Strictly write-before-onComplete for dismiss durability; O(1) move from active spool when no carriedPrefix.
            channelRef?.appendPendingHistory(
                historyItem,
                pcm16: config.archiveAudio ? pcm16 : nil,
                archiveActiveSpool: config.archiveAudio && !hasResumedPrefix
            )

            if translateFailed {
                let message = warningText.isEmpty ? "Translation failed (\(llmStatus))" : warningText
                channelRef?.clearInKeyboardProcessing()
                if !pcm16.isEmpty {
                    channelRef?.saveRetryableInKeyboardTake(
                        RetryableInKeyboardTake(
                            id: historyItem.id,
                            feature: feature,
                            documentID: nil,
                            errorMessage: message,
                            liveTranscript: carriedTranscript
                        ),
                        pcm16: pcm16
                    )
                }
                await MainActor.run {
                    onComplete(.failure(PipelineError.httpStatus(502, message)))
                }
            } else {
                let transcribePolishDegraded = (feature == .transcribe && config.transcribeCleanup && !warningText.isEmpty)
                let degradedNote: String? = nil
                channelRef?.clearRetryableInKeyboardTake()
                channelRef?.clearInKeyboardProcessing()
                // Persist before invoking onComplete so a deallocated VC never drops the answer.
                if !cleaned.isEmpty {
                    channelRef?.savePendingInKeyboardResult(PendingInKeyboardResult(
                        text: cleaned,
                        documentID: nil,
                        note: degradedNote,
                        polishFailed: transcribePolishDegraded
                    ))
                }
                await MainActor.run {
                    if transcribePolishDegraded {
                        onPolishDegraded?(warningText)
                    }
                    onComplete(.success(cleaned))
                }
            }
        } catch is CancellationError {
            channelRef?.clearInKeyboardProcessing()
            activeStreamer?.cancel()
            activeSpeculative?.cancelAll()
            return
        } catch {
            if let pendingRawSlot, !pendingRawSlot.tryClaimCompletion() {
                return
            }
            channelRef?.clearInKeyboardProcessing()
            activeStreamer?.cancel()
            activeSpeculative?.cancelAll()
            let totalStopMs = Self.elapsedMs(since: stopAt)
            let stats = audioStats ?? Self.analyzePCM16(pcm16, sampleRate: 16_000)
            let floorDB = stats.p10FloorDB ?? -120.0
            let snrDB = (stats.p90SpeechDB ?? -120.0) - floorDB
            let isSeverelyNoisy = floorDB > -36.0 || (floorDB > -42.0 && snrDB < 7.0)
            let surfacedError: Error = (error is PipelineError && error.localizedDescription == PipelineError.emptyTranscript.localizedDescription && isSeverelyNoisy)
                ? PipelineError.noisyNoSpeech
                : error
            let errMessage = surfacedError.localizedDescription.isEmpty ? "Transcription failed." : surfacedError.localizedDescription
            let endBat = await MainActor.run { Self.currentBatterySample() }
            let endResident = Self.currentResidentMB()
            let endEnergy = Self.currentEnergyMJ()
            let energyDelta = Self.energyDeltaMJ(start: startEnergyMJ, end: endEnergy)
            let charging = startBatteryCharging || endBat.charging
            let batDelta: Double? = {
                guard !charging, let b = startBatteryPct, let a = endBat.percent else { return nil }
                return Double(max(0, b - a))
            }()
            let peakMB: Double? = {
                let v = max(startResidentMB ?? 0, endResident ?? 0)
                return v > 0 ? v : nil
            }()
            let thermal = Self.currentThermalState()
            let failedID = UUID()
            Self.recordDirectTelemetry(
                channel: channelRef,
                id: failedID,
                config: config,
                feature: feature,
                audioDurationMs: rawDurMs,
                totalMs: totalStopMs,
                success: false,
                errorCategory: "asr",
                startBatteryPct: startBatteryPct,
                startBatteryCharging: startBatteryCharging,
                startResidentMB: startResidentMB,
                startEnergyMJ: startEnergyMJ,
                endBatteryPct: endBat.percent,
                endBatteryCharging: endBat.charging,
                endEnergyMJ: endEnergy,
                detail: String(errMessage.prefix(120))
            )
            channelRef?.appendKeyboardDiagnostic(
                event: "kb.webkit.pipeline_error",
                detail: "totalStopMs=\(totalStopMs) noisy=\(isSeverelyNoisy) err=\(errMessage)"
            )
            if !skipFailureHistorySave && pcm16.count >= 9600 {
                let failedItem = PendingKeyboardHistoryItem(
                    id: failedID,
                    date: Date(),
                    feature: feature,
                    speech: "",
                    result: "",
                    warning: errMessage,
                    seconds: Double(rawDurMs) / 1000.0,
                    failedError: errMessage,
                    noiseFloorDB: stats.p10FloorDB,
                    speechLevelDB: stats.p90SpeechDB,
                    totalMs: totalStopMs,
                    speechProvider: Self.speechProviderLabel(for: config),
                    llmProvider: Self.llmProviderLabel(for: config, feature: feature),
                    speechModel: (config.asrPlan?.model.isEmpty == false ? config.asrPlan?.model : (config.speechModel.isEmpty ? nil : config.speechModel)),
                    llmModel: nil,
                    errorCategory: "asr",
                    memoryMode: "remote",
                    batteryBeforePct: startBatteryPct,
                    batteryAfterPct: endBat.percent,
                    batteryDeltaPct: batDelta,
                    batteryCharging: charging,
                    residentMB: endResident,
                    peakResidentMB: peakMB,
                    thermalState: thermal,
                    energyMJ: energyDelta
                )
                channelRef?.appendPendingHistory(failedItem, pcm16: pcm16)
            }
            if !pcm16.isEmpty {
                channelRef?.saveRetryableInKeyboardTake(
                    RetryableInKeyboardTake(
                        id: failedID,
                        feature: feature,
                        documentID: nil,
                        errorMessage: errMessage,
                        liveTranscript: carriedTranscript
                    ),
                    pcm16: pcm16
                )
            }
            await MainActor.run { onComplete(.failure(surfacedError)) }
        }
    }

    func cancel() {
        pendingRawSlot.reset()
        inFlight?.cancel()
        inFlight = nil
        warmupTask?.cancel()
        warmupTask = nil
        prefixPCM.removeAll(keepingCapacity: false)
        prefixTranscript = ""
        teardownActiveStream()
        capture.cancel()
    }

    func teardown() {
        cancel()
        capture.teardown()
    }

    private func teardownActiveStream() {
        speculativeDebounceTask?.cancel()
        speculativeDebounceTask = nil
        speculativeCleaner?.cancelAll()
        speculativeCleaner = nil
        realtimeStreamer?.cancel()
        realtimeStreamer = nil
        activeConfig = nil
        activeLLMKey = ""
    }

    private func handleLivePartial(_ text: String, isCompleted: Bool) {
        let combined = Self.joinTranscripts(prefixTranscript, text)
        guard !combined.isEmpty else { return }
        onPartial?(combined)
        guard isCompleted,
              let config = activeConfig,
              let cleaner = speculativeCleaner,
              config.speculativeHeadStartEnabled,
              config.transcribeCleanup,
              combined.count >= 12 else {
            return
        }
        let llmKey = activeLLMKey
        // Eval-proven SMART_INC v2: buffer incomplete mid-clause fragments and ONLY commit
        // complete sentences (ending in 。！？.!?) into the background semantic cleaner so
        // earlier paragraphs are already cleaned before Stop without mid-clause hallucinations.
        let completedOnly = Self.joinTranscripts(prefixTranscript, realtimeStreamer?.completedText ?? text)
        let (completeSentences, _) = Self.splitAtLastSentenceEnd(completedOnly)
        guard completeSentences.count >= 12 else { return }
        speculativeDebounceTask?.cancel()
        speculativeDebounceTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(120))
            guard !Task.isCancelled, self != nil else { return }
            cleaner.enqueueComplete(
                completedRaw: completeSentences,
                isFinalHint: false,
                cleanFull: { raw in
                    let r = await Self.maybeProcessLLM(speech: raw, feature: .transcribe, config: config, apiKey: llmKey)
                    return (r.text, r.status, r.model)
                },
                cleanSmartDelta: { settled, delta in
                    let r = await Self.maybeProcessSmartIncrementalLLM(
                        alreadyCleaned: settled,
                        rawDelta: delta,
                        config: config,
                        apiKey: llmKey
                    )
                    return (r.text, r.status, r.model, r.mode)
                }
            )
        }
    }

    nonisolated private static func applyTranscribeFormatting(
        _ text: String,
        feature: DictationFeature,
        config: ExperimentalKeyboardMicConfig
    ) -> String {
        guard feature == .transcribe else { return text }
        let mode = ChineseSpacingMode.parse(config.transcribeChineseSpacing) ?? .latin
        return TranscribeTextFormatter.format(
            text,
            omitTrailingPeriod: config.transcribeOmitTrailingPeriod,
            chineseSpacing: mode
        )
    }

    nonisolated private static func joinTranscripts(_ prefix: String, _ suffix: String) -> String {
        let a = prefix.trimmingCharacters(in: .whitespacesAndNewlines)
        let b = suffix.trimmingCharacters(in: .whitespacesAndNewlines)
        if a.isEmpty { return b }
        if b.isEmpty { return a }
        let aEndsCJK = a.last.map { isCJKChar($0) } ?? false
        let bStartsCJK = b.first.map { isCJKChar($0) } ?? false
        return (aEndsCJK && bStartsCJK) ? (a + b) : (a + " " + b)
    }

    nonisolated private static func joinCleaned(_ prefix: String, _ suffix: String) -> String {
        let a = prefix.trimmingCharacters(in: .whitespacesAndNewlines)
        let b = suffix.trimmingCharacters(in: .whitespacesAndNewlines)
        if a.isEmpty { return b }
        if b.isEmpty { return a }
        let aEndsCJK = a.last.map { isCJKChar($0) || "，。！？；：、".contains($0) } ?? false
        let bStartsCJK = b.first.map { isCJKChar($0) } ?? false
        if aEndsCJK && bStartsCJK { return a + b }
        return a + " " + b
    }

    nonisolated private static func isCJKChar(_ ch: Character) -> Bool {
        ch.unicodeScalars.contains { s in
            (0x4E00...0x9FFF).contains(s.value) || (0x3400...0x4DBF).contains(s.value)
        }
    }

    /// Splits raw transcript at the last terminal sentence punctuation (`。！？.!?`) so
    /// incomplete mid-clause fragments are buffered rather than committed prematurely.
    nonisolated private static func splitAtLastSentenceEnd(_ raw: String) -> (complete: String, pending: String) {
        let chars = Array(raw.trimmingCharacters(in: .whitespacesAndNewlines))
        var lastEnd = -1
        for (i, ch) in chars.enumerated() {
            switch ch {
            case "。", "！", "？", "!", "?":
                lastEnd = i
            case ".":
                if i == chars.count - 1 || chars[i + 1] == " " || chars[i + 1] == "\n" {
                    lastEnd = i
                }
            default:
                break
            }
        }
        guard lastEnd >= 0 else {
            return ("", String(chars))
        }
        let complete = String(chars[...lastEnd]).trimmingCharacters(in: .whitespacesAndNewlines)
        let pending = lastEnd + 1 < chars.count
            ? String(chars[(lastEnd + 1)...]).trimmingCharacters(in: .whitespacesAndNewlines)
            : ""
        return (complete, pending)
    }

    nonisolated private static func extractSemanticTag(_ raw: String, tag: String) -> String? {
        let open = "<\(tag)>"
        let close = "</\(tag)>"
        guard let start = raw.range(of: open) else { return nil }
        let rest = raw[start.upperBound...]
        let body: Substring
        if let end = rest.range(of: close) {
            body = rest[..<end.lowerBound]
        } else {
            body = rest
        }
        return String(body).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    nonisolated private static let maxIncrementalWindowChars = 600

    /// Splits a long `alreadyCleaned` string into `(frozenPrefix, separator, trailingWindow)`
    /// where `trailingWindow.count <= maxWindowChars` so incremental LLM calls stay O(1) per
    /// turn and `<replace>` never overflows `max_tokens: 2048` on multi-minute dictation.
    nonisolated private static func splitIncrementalWindow(
        _ cleaned: String,
        maxWindowChars: Int = maxIncrementalWindowChars
    ) -> (frozen: String, separator: String, window: String) {
        let trimmed = cleaned.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count > maxWindowChars, maxWindowChars > 0 else {
            return ("", "", trimmed)
        }
        let minStart = trimmed.index(trimmed.endIndex, offsetBy: -maxWindowChars)
        let tailSlice = trimmed[minStart...]

        if let r = tailSlice.range(of: "\n\n") {
            let frozen = String(trimmed[..<r.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            let window = String(trimmed[r.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
            if !frozen.isEmpty && !window.isEmpty {
                return (frozen, "\n\n", window)
            }
        }
        if let r = tailSlice.range(of: "\n") {
            let frozen = String(trimmed[..<r.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            let window = String(trimmed[r.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
            if !frozen.isEmpty && !window.isEmpty {
                return (frozen, "\n", window)
            }
        }
        // Prefer a sentence terminator inside the tail slice so we don't cut mid-sentence.
        var idx = tailSlice.startIndex
        while idx < tailSlice.endIndex {
            let ch = tailSlice[idx]
            let next = tailSlice.index(after: idx)
            let isTerm = (ch == "。" || ch == "！" || ch == "？" || ch == "!" || ch == "?")
                || (ch == "." && (next == tailSlice.endIndex || tailSlice[next] == " " || tailSlice[next] == "\n"))
            if isTerm, next < tailSlice.endIndex {
                let frozen = String(trimmed[..<next]).trimmingCharacters(in: .whitespacesAndNewlines)
                let window = String(trimmed[next...]).trimmingCharacters(in: .whitespacesAndNewlines)
                if !frozen.isEmpty && !window.isEmpty {
                    return (frozen, "", window)
                }
            }
            idx = next
        }
        if let spaceIdx = tailSlice.firstIndex(of: " "), spaceIdx < tailSlice.endIndex {
            let next = tailSlice.index(after: spaceIdx)
            let frozen = String(trimmed[..<spaceIdx]).trimmingCharacters(in: .whitespacesAndNewlines)
            let window = String(trimmed[next...]).trimmingCharacters(in: .whitespacesAndNewlines)
            if !frozen.isEmpty && !window.isEmpty {
                return (frozen, "", window)
            }
        }
        let frozen = String(trimmed[..<minStart]).trimmingCharacters(in: .whitespacesAndNewlines)
        let window = String(trimmed[minStart...]).trimmingCharacters(in: .whitespacesAndNewlines)
        return (frozen, "", window)
    }

    nonisolated private static func attachFrozenPrefix(
        frozen: String,
        separator: String,
        windowResult: String
    ) -> String {
        guard !frozen.isEmpty else { return windowResult }
        guard !windowResult.isEmpty else { return frozen }
        if !separator.isEmpty {
            return frozen + separator + windowResult
        }
        return joinCleaned(frozen, windowResult)
    }

    /// Eval-proven SMART_INC v2 incremental cleaner (`<append>`, `<append_paragraph>`,
    /// `<append_line>`, `<replace>`). Works identically across Qwen, DeepSeek, Doubao,
    /// Gemini, Anthropic, and OpenAI.
    nonisolated private static func maybeProcessSmartIncrementalLLM(
        alreadyCleaned: String,
        rawDelta: String,
        config: ExperimentalKeyboardMicConfig,
        apiKey: String
    ) async -> (text: String, status: String, model: String, mode: String, httpMetrics: HTTPStageTimingSnapshot?) {
        guard config.transcribeCleanup else {
            return (joinCleaned(alreadyCleaned, rawDelta), "cleanup_off", "none", "off", nil)
        }
        guard config.llmKeyOptional || !apiKey.isEmpty else {
            return (joinCleaned(alreadyCleaned, rawDelta), "no_key", "none", "no_key", nil)
        }
        let plan = resolveExecutionPlan(for: config)
        guard let plan, !plan.endpoint.isEmpty, !plan.model.isEmpty else {
            return (joinCleaned(alreadyCleaned, rawDelta), "no_config", config.llmModel, "no_config", nil)
        }
        let model = plan.model

        let (frozenPrefix, frozenSeparator, boundedCleaned) = splitIncrementalWindow(alreadyCleaned)
        let basePrompt = resolveSystemPrompt(speech: boundedCleaned + rawDelta, feature: .transcribe, config: config)
        let useZH = isPredominantlyChinese(boundedCleaned + rawDelta) || config.mainLanguage.lowercased().hasPrefix("zh")
        let protocolBlock: String
        if useZH {
            protocolBlock = """

            增量续写协议（严格遵守）：
            用户消息中 <already_cleaned> 是前文已经整理好的文本，<input> 是说话者紧接着新说的内容。
            先判断 <input> 与前文的关系，只选择以下四个标签之一输出（标签外不写任何内容）：
            1. <append>...</append>（同段续写）：<input> 紧接前文同一话题继续说明，只需把 <input> 的整理结果放进标签内（绝不重复 <already_cleaned>）。
            2. <append_paragraph>...</append_paragraph>（另起新段）：<input> 开启了新话题、明显转折或结论收尾（如“但更有意思的是、另外、对了、所以结论很明确、最后”等），需要空一行分段；只把 <input> 的整理结果放进标签内（绝不重复 <already_cleaned>）。
            3. <append_line>...</append_line>（续写列表下一行）：<already_cleaned> 已经以列表项结尾，且 <input> 是下一条列表项（延续 2. / 3. 或 - ）；只把新列表项放进标签内。
            4. <replace>...</replace>（回改全文）：仅当 <input> 取消/否定/推翻/对调了前文内容（如改时间、改人名、推翻方案）、修正了前文同音错字、前文末尾被误加了句号截断了半句话需要与 <input> 连成通顺一句，或前文原本是散文但加上 <input> 后整体构成了 3 项以上的编号/无序列表需要把前文一起重排成列表时，把前文与新内容合并重整后的完整最终文本放进标签内。
            """
        } else {
            protocolBlock = """

            Incremental protocol (strictly follow):
            <already_cleaned> contains the already-cleaned prefix; <input> contains the speaker's newly spoken continuation.
            Choose EXACTLY ONE output tag (nothing outside the tags):
            1. <append>...</append> (same paragraph): <input> continues the same paragraph without altering <already_cleaned>. Output ONLY the cleaned continuation (NEVER repeat <already_cleaned>).
            2. <append_paragraph>...</append_paragraph> (new paragraph): <input> starts a new topic, pivot, or conclusion needing a blank-line paragraph break. Output ONLY the cleaned new paragraph.
            3. <append_line>...</append_line> (next list item): <already_cleaned> ends with a list item and <input> is the next list item. Output ONLY the cleaned next list item.
            4. <replace>...</replace> (retroactive rewrite): ONLY when <input> cancels, retracts, contradicts, swaps details, fixes an earlier homophone, or turns an earlier prose prefix into a unified multi-item list, output the COMPLETE revised text covering both <already_cleaned> and <input>.
            """
        }

        let userContent = "<already_cleaned>\n\(boundedCleaned)\n</already_cleaned>\n<input>\n\(rawDelta)\n</input>"
        let metricsCollector = HTTPStageMetricsCollector()
        do {
            let raw = try await UniversalLLMExecutor.shared.execute(
                plan: plan,
                secret: apiKey,
                system: basePrompt + protocolBlock,
                user: userContent,
                prediction: nil,
                onDelta: nil,
                onRotatedSecret: { rotated in
                    Self.writeKeychainKey(account: config.llmKeyAccount, value: rotated)
                },
                session: Self.ephemeralSession,
                taskDelegate: metricsCollector
            )
            let snap = metricsCollector.snapshot()
            let baseClean = boundedCleaned.trimmingCharacters(in: .whitespacesAndNewlines)
            if let rep = extractSemanticTag(raw, tag: "replace"), !rep.isEmpty {
                return (attachFrozenPrefix(frozen: frozenPrefix, separator: frozenSeparator, windowResult: rep), "ok", model, "replace", snap)
            }
            if let para = extractSemanticTag(raw, tag: "append_paragraph"), !para.isEmpty {
                let updated = baseClean + "\n\n" + para
                return (attachFrozenPrefix(frozen: frozenPrefix, separator: frozenSeparator, windowResult: updated), "ok", model, "para", snap)
            }
            if let line = extractSemanticTag(raw, tag: "append_line"), !line.isEmpty {
                let updated = baseClean + "\n" + line
                return (attachFrozenPrefix(frozen: frozenPrefix, separator: frozenSeparator, windowResult: updated), "ok", model, "line", snap)
            }
            if let app = extractSemanticTag(raw, tag: "append"), !app.isEmpty {
                let updated = joinCleaned(baseClean, app)
                return (attachFrozenPrefix(frozen: frozenPrefix, separator: frozenSeparator, windowResult: updated), "ok", model, "append", snap)
            }
            let fallback = LLMOutputSanitizer.cleanFinalOutput(extractOutputTag(raw))
            guard !fallback.isEmpty else {
                return (joinCleaned(alreadyCleaned, rawDelta), "empty_output", model, "empty", snap)
            }
            let updated = joinCleaned(baseClean, fallback)
            return (attachFrozenPrefix(frozen: frozenPrefix, separator: frozenSeparator, windowResult: updated), "ok", model, "append", snap)
        } catch {
            return (joinCleaned(alreadyCleaned, rawDelta), "err:\(error.localizedDescription.prefix(60))", model, "err", metricsCollector.snapshot())
        }
    }

    // MARK: - TLS / HTTP2 Pre-Warming During Speech

    private func prewarmConnections(config: ExperimentalKeyboardMicConfig) {
        warmupTask?.cancel()
        var urls: [URL] = []
        let primarySpeechEP = (config.asrPlan?.endpoint.isEmpty == false) ? (config.asrPlan?.endpoint ?? "") : config.speechEndpoint
        if let u = URL(string: primarySpeechEP), let origin = Self.originURL(from: u) {
            urls.append(origin)
        }
        if let restBase = config.asrPlan?.restBaseURL, !restBase.isEmpty,
           let u = URL(string: restBase), let origin = Self.originURL(from: u), !urls.contains(origin) {
            urls.append(origin)
        }
        if config.llmPlan?.skipPrewarm != true {
            let llmTarget = (config.llmPlan?.endpoint.isEmpty == false) ? (config.llmPlan?.endpoint ?? "") : config.llmBaseURL
            if let u = URL(string: llmTarget), let origin = Self.originURL(from: u), !urls.contains(origin) {
                urls.append(origin)
            }
        }
        let oauthLLMPlan: ResolvedLLMPlan? = (config.llmPlan?.auth.kind == "oauth_refresh") ? config.llmPlan : nil
        if let tokenEP = oauthLLMPlan?.auth.oauth?.tokenEndpoint,
           let u = URL(string: tokenEP),
           let origin = Self.originURL(from: u),
           !urls.contains(origin) {
            urls.append(origin)
        }
        let cachedLLMForPrewarm = cachedKeys[config.llmKeyAccount] ?? ""
        let llmAccountForPrewarm = config.llmKeyAccount
        guard !urls.isEmpty || oauthLLMPlan != nil else { return }
        warmupTask = Task.detached(priority: .utility) {
            // Warm `ephemeralSession` (the EXACT session pool used by `UniversalLLMExecutor`,
            // `KeyboardRealtimeStreamer`, and `transcribe`) concurrently to save cold TLS wait.
            await withTaskGroup(of: Void.self) { group in
                for url in urls {
                    group.addTask {
                        var req = URLRequest(url: url, timeoutInterval: 4)
                        req.httpMethod = "HEAD"
                        _ = try? await Self.ephemeralSession.data(for: req)
                    }
                }
                if let oauthLLMPlan {
                    group.addTask {
                        let secret = (Self.readKeychainKey(account: llmAccountForPrewarm) ?? cachedLLMForPrewarm)
                            .trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !secret.isEmpty else { return }
                        await UniversalLLMExecutor.shared.prewarmOAuth(
                            plan: oauthLLMPlan,
                            secret: secret,
                            onRotatedSecret: { Self.writeKeychainKey(account: llmAccountForPrewarm, value: $0) },
                            session: Self.ephemeralSession
                        )
                    }
                }
            }
        }
    }

    nonisolated private static func originURL(from url: URL) -> URL? {
        var comps = URLComponents()
        let rawScheme = (url.scheme ?? "https").lowercased()
        comps.scheme = (rawScheme == "wss") ? "https" : (rawScheme == "ws" ? "http" : rawScheme)
        comps.host = url.host
        comps.port = url.port
        comps.path = "/"
        return comps.url
    }

    nonisolated private static func elapsedMs(since start: ContinuousClock.Instant) -> Int {
        let d = start.duration(to: ContinuousClock.now)
        return Int(d.components.seconds * 1000 + d.components.attoseconds / 1_000_000_000_000_000)
    }

    // MARK: - Shared Keychain Reader

    /// Reads an API key from the shared Keychain access group, checking both
    /// iCloud Keychain (`kSecAttrSynchronizable = true`, used when iCloud sync is on)
    /// and device-only items (`kSecAttrSynchronizable = false`).
    /// Without `kSecAttrSynchronizable`, `SecItemCopyMatching` only searches
    /// non-synchronizable items and misses keys migrated to iCloud Keychain.
    nonisolated private static func isDeviceLocalAccount(_ account: String) -> Bool {
        let lower = account.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return lower == "llm.codex" || lower.hasPrefix("llm.codex-")
    }

    nonisolated private static func readKeychainKey(account: String) -> String? {
        if isDeviceLocalAccount(account) {
            if let local = readKeychainKey(account: account, synchronizable: false) {
                return local
            }
            return readKeychainKey(account: account, synchronizable: true)
        }
        if let synced = readKeychainKey(account: account, synchronizable: true) {
            return synced
        }
        return readKeychainKey(account: account, synchronizable: false)
    }

    nonisolated private static func readKeychainKey(account: String, synchronizable: Bool) -> String? {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: "Voxt",
            kSecAttrAccount as String: account,
            kSecAttrSynchronizable as String: synchronizable ? kCFBooleanTrue! : kCFBooleanFalse!,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne,
        ]
        var item: CFTypeRef?
        guard SecItemCopyMatching(query as CFDictionary, &item) == errSecSuccess,
              let data = item as? Data else {
            return nil
        }
        return String(data: data, encoding: .utf8)
    }

    /// Persists a rotated OAuth refresh-token blob back to the shared Keychain.
    /// Device-local OAuth tokens (`llm.codex*`) are written strictly with
    /// `kSecAttrSynchronizable = false` and `kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly`
    /// so Main App and Keyboard Extension share one non-synced source of truth.
    nonisolated private static func writeKeychainKey(account: String, value: String) {
        guard !account.isEmpty, let data = value.data(using: .utf8) else { return }
        if isDeviceLocalAccount(account) {
            let localQuery: [String: Any] = [
                kSecClass as String: kSecClassGenericPassword,
                kSecAttrService as String: "Voxt",
                kSecAttrAccount as String: account,
                kSecAttrSynchronizable as String: kCFBooleanFalse!,
            ]
            let updated = SecItemUpdate(
                localQuery as CFDictionary,
                [
                    kSecValueData as String: data,
                    kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly,
                ] as CFDictionary
            )
            if updated != errSecSuccess {
                var addQuery = localQuery
                addQuery[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
                addQuery[kSecValueData as String] = data
                _ = SecItemAdd(addQuery as CFDictionary, nil)
            }
            let syncedQuery: [String: Any] = [
                kSecClass as String: kSecClassGenericPassword,
                kSecAttrService as String: "Voxt",
                kSecAttrAccount as String: account,
                kSecAttrSynchronizable as String: kCFBooleanTrue!,
            ]
            _ = SecItemDelete(syncedQuery as CFDictionary)
            return
        }
        for sync in [true, false] {
            let query: [String: Any] = [
                kSecClass as String: kSecClassGenericPassword,
                kSecAttrService as String: "Voxt",
                kSecAttrAccount as String: account,
                kSecAttrSynchronizable as String: sync ? kCFBooleanTrue! : kCFBooleanFalse!,
            ]
            let status = SecItemUpdate(query as CFDictionary, [kSecValueData as String: data] as CFDictionary)
            if status == errSecSuccess {
                return
            }
        }
        let addQuery: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: "Voxt",
            kSecAttrAccount as String: account,
            kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlock,
            kSecValueData as String: data,
        ]
        _ = SecItemAdd(addQuery as CFDictionary, nil)
    }

    // MARK: - Ephemeral HTTP Client with Stale-Socket (-1005) Retry

    nonisolated private static let ephemeralSession: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.waitsForConnectivity = false
        cfg.timeoutIntervalForRequest = 10
        cfg.httpMaximumConnectionsPerHost = 4
        return URLSession(configuration: cfg)
    }()

    /// Executes an idempotent POST with bounded same-model fresh-socket retries on transient
    /// mobile HTTP/2 keep-alive drops (`NSURLErrorNetworkConnectionLost` -1005), zombie
    /// half-open sockets, and retryable HTTP 429 / 5xx (including incomplete chunked reads).
    nonisolated private static func performRequestWithRetry(
        _ request: URLRequest,
        firstAttemptTimeout: TimeInterval = 8,
        taskDelegate: (any URLSessionTaskDelegate)? = nil
    ) async throws -> (Data, URLResponse) {
        let maxRetries = 2
        for attempt in 0...maxRetries {
            let isFirst = (attempt == 0)
            let sessionToUse: URLSession
            let ownsSession: Bool
            var req = request
            if isFirst {
                sessionToUse = ephemeralSession
                ownsSession = false
                req.timeoutInterval = min(request.timeoutInterval, firstAttemptTimeout)
            } else {
                let freshCfg = URLSessionConfiguration.ephemeral
                freshCfg.waitsForConnectivity = false
                freshCfg.timeoutIntervalForRequest = request.timeoutInterval
                sessionToUse = URLSession(configuration: freshCfg)
                ownsSession = true
            }
            defer {
                if ownsSession {
                    sessionToUse.finishTasksAndInvalidate()
                }
            }
            do {
                let (data, response) = try await sessionToUse.data(for: req, delegate: taskDelegate)
                if let http = response as? HTTPURLResponse,
                   !(200..<300).contains(http.statusCode),
                   attempt < maxRetries {
                    let msg = String(data: data.prefix(4096), encoding: .utf8) ?? ""
                    let detail = UniversalLLMExecutor.extractHTTPErrorDetail(from: msg)
                    if TransientHTTPRetry.isRetryableHTTPStatus(http.statusCode, detail: detail),
                       let delayNs = TransientHTTPRetry.delayNanoseconds(
                           attempt: attempt + 1,
                           retryAfterHeader: http.value(forHTTPHeaderField: "Retry-After")
                       ) {
                        try await Task.sleep(nanoseconds: delayNs)
                        continue
                    }
                }
                return (data, response)
            } catch let err as URLError where isTransientSocketError(err) && attempt < maxRetries {
                if attempt >= 1,
                   let delayNs = TransientHTTPRetry.delayNanoseconds(attempt: attempt, retryAfterHeader: nil) {
                    try await Task.sleep(nanoseconds: delayNs)
                }
                continue
            }
        }
        preconditionFailure("performRequestWithRetry loop must return or throw on final attempt")
    }

    nonisolated private static func isTransientSocketError(_ error: URLError) -> Bool {
        switch error.code {
        case .networkConnectionLost, .cannotConnectToHost, .timedOut, .dnsLookupFailed:
            return true
        default:
            return false
        }
    }

    // MARK: - PCM16 Acoustic Summary & Silence Trimming

    private struct PCM16Stats: Sendable {
        let p10FloorDB: Double?
        let p90SpeechDB: Double?
        let maxAbs: Double
        let summary: String
    }

    nonisolated private static func analyzePCM16(_ pcm16: Data, sampleRate: Int) -> PCM16Stats {
        let totalSamples = pcm16.count / 2
        guard totalSamples > 0, sampleRate > 0 else {
            return PCM16Stats(p10FloorDB: nil, p90SpeechDB: nil, maxAbs: 0, summary: "samples=0")
        }
        let frameSamples = max(sampleRate / 50, 1) // 20 ms
        let frameCount = max(totalSamples / frameSamples, 1)
        var frameDBs: [Double] = []
        frameDBs.reserveCapacity(frameCount)
        var clipped = 0
        var maxAbs = 0.0
        pcm16.withUnsafeBytes { raw in
            let ptr = raw.bindMemory(to: Int16.self)
            for f in 0..<frameCount {
                let s = f * frameSamples
                let e = min(s + frameSamples, totalSamples)
                var sq = 0.0
                for i in s..<e {
                    let v = Double(Int16(littleEndian: ptr[i])) / 32768.0
                    sq += v * v
                    let a = abs(v)
                    if a > maxAbs { maxAbs = a }
                    if a >= 0.99 { clipped += 1 }
                }
                let r = sqrt(sq / Double(max(e - s, 1)))
                frameDBs.append(r > 0 ? max(20.0 * log10(r), -120.0) : -120.0)
            }
        }
        let sorted = frameDBs.sorted()
        let p10 = sorted[min(max(Int((Double(sorted.count - 1) * 0.10).rounded()), 0), sorted.count - 1)]
        let p90 = sorted[min(max(Int((Double(sorted.count - 1) * 0.90).rounded()), 0), sorted.count - 1)]
        let snr = max(0.0, p90 - p10)
        return PCM16Stats(
            p10FloorDB: p10,
            p90SpeechDB: p90,
            maxAbs: maxAbs,
            summary: String(format: "p10FloorDB=%.1f p90SpeechDB=%.1f estSNRDB=%.1f clipped=%d", p10, p90, snr, clipped)
        )
    }

    // MARK: - Non-Destructive Soft Gain Normalization & WAV Encoding

    /// Safely lifts quiet WebKit captures (e.g. -46 dBFS) toward -20 dBFS without ever
    /// trimming/chopping speech frames or clipping peaks (hard ceiling -3 dBFS).
    nonisolated private static func normalizePCM16(_ pcm16: Data, sampleRate: Int, precomputed: PCM16Stats? = nil) -> (Data, Double) {
        let totalSamples = pcm16.count / 2
        guard totalSamples > 0, sampleRate > 0 else { return (pcm16, 0) }
        let stats = precomputed ?? analyzePCM16(pcm16, sampleRate: sampleRate)
        guard stats.maxAbs > 1e-6, let p10 = stats.p10FloorDB, let p90 = stats.p90SpeechDB else { return (pcm16, 0) }
        let peakDB = 20.0 * log10(stats.maxAbs)
        // Only boost quiet captures when noise floor is safe (< -40 dBFS) and speech is below -22 dBFS.
        guard p10 < -40.0, p90 > -58.0, p90 < -22.0 else { return (pcm16, 0) }
        let desired = -20.0 - p90
        let floorBudget = max(0.0, -38.0 - p10)
        let peakBudget = max(0.0, -3.0 - peakDB)
        let gainDB = min(18.0, min(desired, min(floorBudget, peakBudget)))
        guard gainDB >= 1.0 else { return (pcm16, 0) }

        let linear = pow(10.0, gainDB / 20.0)
        var out = Data(count: totalSamples * 2)
        pcm16.withUnsafeBytes { rawIn in
            out.withUnsafeMutableBytes { rawOut in
                let src = rawIn.bindMemory(to: Int16.self)
                let dst = rawOut.bindMemory(to: Int16.self)
                for i in 0..<totalSamples {
                    let scaled = (Double(Int16(littleEndian: src[i])) * linear).rounded()
                    let clamped = max(-32768.0, min(32767.0, scaled))
                    dst[i] = Int16(clamped).littleEndian
                }
            }
        }
        return (out, gainDB)
    }

    nonisolated private static func wrapWAV(pcm16: Data, sampleRate: UInt32) -> Data {
        let dataSize = UInt32(pcm16.count)
        var out = Data(capacity: 44 + pcm16.count)
        func le32(_ v: UInt32) { var x = v.littleEndian; withUnsafeBytes(of: &x) { out.append(contentsOf: $0) } }
        func le16(_ v: UInt16) { var x = v.littleEndian; withUnsafeBytes(of: &x) { out.append(contentsOf: $0) } }
        out.append(contentsOf: "RIFF".utf8)
        le32(36 + dataSize)
        out.append(contentsOf: "WAVE".utf8)
        out.append(contentsOf: "fmt ".utf8)
        le32(16)
        le16(1)
        le16(1)
        le32(sampleRate)
        le32(sampleRate * 2)
        le16(2)
        le16(16)
        out.append(contentsOf: "data".utf8)
        le32(dataSize)
        out.append(pcm16)
        return out
    }

    /// Encodes normalized 16 kHz mono PCM16 into 32 kbps AAC `.m4a` when the recording exceeds
    /// 15 seconds and the provider's `ResolvedASRPlan.batchCodec` is `"m4a"`, falling back
    /// seamlessly to `.wav` on short clips, chat-audio transports, or any encoder failure.
    nonisolated private static func encodeBatchAudio(
        pcm16: Data,
        config: ExperimentalKeyboardMicConfig
    ) -> (data: Data, fileName: String, contentType: String, format: String) {
        let wantsM4A: Bool
        if let plan = config.asrPlan {
            wantsM4A = plan.batchCodec.lowercased() == "m4a" && plan.transport != "http_chat_audio"
        } else {
            let preset = config.speechPreset.lowercased()
            wantsM4A = ["openai", "soniox", "zhipu", "minimax", "moss", "siliconflow", "openrouter", "stepfun"].contains(preset)
        }
        if wantsM4A,
           pcm16.count >= AudioCompressor.defaultMinPCMBytes,
           let m4a = AudioCompressor.compressPCM16ToM4A(pcm16: pcm16) {
            return (m4a, "speech.m4a", "audio/mp4", "m4a")
        }
        return (wrapWAV(pcm16: pcm16, sampleRate: 16_000), "speech.wav", "audio/wav", "wav")
    }

    // MARK: - OpenAI-Compatible ASR & macOS-Parity LLM Cleanup

    private enum PipelineError: LocalizedError {
        case unavailable
        case badEndpoint
        case httpStatus(Int, String)
        case emptyTranscript
        case noisyNoSpeech

        var errorDescription: String? {
            switch self {
            case .unavailable: return "In-keyboard capture is not configured."
            case .badEndpoint: return "Invalid speech service endpoint."
            case .httpStatus(let code, let detail): return "Speech service error (\(code)): \(detail)"
            case .emptyTranscript: return "No speech was heard."
            case .noisyNoSpeech: return "Too noisy here — open Voxt for noise cancel."
            }
        }
    }

    nonisolated private static let defaultSilenceSubstrings: [String] = [
        "no speech", "no valid audio", "no valid fragment",
        "speech not detected", "no speech detected", "no voice detected", "speech not found",
    ]

    nonisolated private static func matchesSilenceSubstrings(_ message: String, plan: ResolvedASRPlan?) -> Bool {
        let low = message.lowercased()
        let list = (plan?.silenceSubstrings?.isEmpty == false) ? (plan?.silenceSubstrings ?? defaultSilenceSubstrings) : defaultSilenceSubstrings
        return list.contains { !($0.isEmpty) && low.contains($0.lowercased()) }
    }

    nonisolated private static func resolvedSpeechURL(endpoint: String, model: String, preset: String = "") -> URL? {
        let trimmed = endpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        let m = model.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let p = preset.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if p == "mimo" {
            var base = trimmed.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
            if base.isEmpty {
                base = "https://api.xiaomimimo.com/v1/chat/completions"
            } else if !base.lowercased().hasSuffix("/chat/completions") {
                base += "/chat/completions"
            }
            return URL(string: base)
        }
        let isChatAudio = !m.contains("/") && (
            (m.hasPrefix("qwen3-asr-flash") && !m.contains("realtime"))
            || m.contains("qwen-audio")
            || m.contains("audio-preview")
        )
        if isChatAudio {
            let source = trimmed.isEmpty ? "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions" : trimmed
            guard var comps = URLComponents(string: source) else { return nil }
            if comps.scheme?.lowercased() == "wss" { comps.scheme = "https" }
            if comps.scheme?.lowercased() == "ws" { comps.scheme = "http" }
            let lowPath = comps.path.trimmingCharacters(in: CharacterSet(charactersIn: "/")).lowercased()
            if lowPath.hasSuffix("chat/completions") {
                // Keep explicit path.
            } else if lowPath.isEmpty || lowPath.hasPrefix("api-ws/") || lowPath.hasPrefix("api/v1/") {
                comps.path = "/compatible-mode/v1/chat/completions"
                comps.query = nil
            } else if lowPath.hasSuffix("compatible-mode/v1") || lowPath.hasSuffix("v1") {
                comps.path = "/" + lowPath + "/chat/completions"
            }
            return comps.url
        }
        guard !trimmed.isEmpty else { return nil }
        let parts = trimmed.split(separator: "?", maxSplits: 1, omittingEmptySubsequences: false)
        var base = String(parts[0]).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        let lower = base.lowercased()
        let explicit = lower.contains("/audio/")
            || lower.hasSuffix("/speech_to_text")
            || lower.hasSuffix("/chat/completions")
            || lower.hasSuffix("/transcriptions")
            || lower.hasSuffix("/asr")
        if !explicit {
            let isMiniMax = lower.contains("minimax") || m.hasPrefix("asr-1")
            base += isMiniMax ? "/speech_to_text" : "/audio/transcriptions"
        }
        let full = parts.count > 1 ? "\(base)?\(parts[1])" : base
        return URL(string: full)
    }

    nonisolated private static func compactDictionaryNotes(_ raw: String, maxChars: Int = 500) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        var pieces: [String] = []
        for rawLine in trimmed.split(whereSeparator: \.isNewline) {
            var line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty { continue }
            let tableCheck = line.replacingOccurrences(of: "|", with: "")
                .replacingOccurrences(of: "-", with: "")
                .replacingOccurrences(of: ":", with: "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if tableCheck.isEmpty { continue }
            while line.hasPrefix("#") { line.removeFirst() }
            line = line.replacingOccurrences(of: "|", with: " ")
            let collapsed = line.split(whereSeparator: \.isWhitespace).joined(separator: " ")
            if !collapsed.isEmpty { pieces.append(collapsed) }
        }
        let joined = pieces.joined(separator: "; ")
        return joined.count <= maxChars ? joined : String(joined.prefix(maxChars))
    }

    nonisolated private static func stripPostTagsIfNeeded(_ text: String, model: String, planRegex: String?) -> String {
        let pattern: String
        if let planRegex, !planRegex.isEmpty {
            pattern = planRegex
        } else {
            let m = model.lowercased()
            guard m.contains("moss") && m.contains("diarize") else { return text }
            pattern = #"\[\s*(?:S\d+|\d+(?:\.\d+)?(?:\s*-\s*\d+(?:\.\d+)?)?)\s*\]"#
        }
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return text }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        let stripped = regex.stringByReplacingMatches(in: text, range: range, withTemplate: " ")
        return stripped.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }

    nonisolated private static func transcribeChatAudio(
        url: URL,
        wav: Data,
        model: String,
        config: ExperimentalKeyboardMicConfig,
        apiKey: String,
        metricsCollector: HTTPStageMetricsCollector? = nil
    ) async throws -> String {
        let plan = config.asrPlan
        let dataURI = "data:audio/wav;base64,\(wav.base64EncodedString())"
        var messages: [[String: Any]] = []
        let allowContext = plan?.supportsContext ?? (config.speechPreset.lowercased() != "mimo")
        if allowContext {
            if let planPrompt = plan?.prompt?.trimmingCharacters(in: .whitespacesAndNewlines), !planPrompt.isEmpty {
                messages.append(["role": "system", "content": String(planPrompt.prefix(650))])
            } else {
                var contextParts: [String] = []
                if !config.dictionaryTerms.isEmpty {
                    contextParts.append(config.dictionaryTerms.joined(separator: ", "))
                }
                let notes = compactDictionaryNotes(config.dictionaryNotes, maxChars: 500)
                if !notes.isEmpty {
                    contextParts.append(notes)
                }
                if !contextParts.isEmpty {
                    let ctx = contextParts.joined(separator: "\n")
                    messages.append([
                        "role": "system",
                        "content": String(ctx.prefix(650)),
                    ])
                }
            }
        }
        messages.append([
            "role": "user",
            "content": [
                [
                    "type": "input_audio",
                    "input_audio": [
                        "data": dataURI,
                        "format": "wav",
                    ],
                ],
            ],
        ])
        var payload: [String: Any] = [
            "model": model,
            "messages": messages,
            "stream": false,
        ]
        if let planOpts = plan?.asrOptions, !planOpts.isEmpty {
            payload["asr_options"] = planOpts.mapValues { $0.anyValue }
        } else {
            let host = (url.host ?? "").lowercased()
            let preset = config.speechPreset.lowercased()
            if preset == "mimo" || host.contains("xiaomimimo") {
                var iso = ""
                if let lang = config.speechLanguage, !lang.isEmpty {
                    iso = (lang.split(whereSeparator: { $0 == "-" || $0 == "_" }).first.map(String.init) ?? lang).lowercased()
                }
                let mimoLang = (iso == "zh" || iso == "en") ? iso : "auto"
                payload["asr_options"] = ["language": mimoLang]
            } else if host.contains("dashscope") || host.contains("aliyuncs") {
                var opts: [String: Any] = ["enable_itn": true]
                if let lang = config.speechLanguage, !lang.isEmpty {
                    let iso = lang.split(whereSeparator: { $0 == "-" || $0 == "_" }).first.map(String.init) ?? lang
                    if iso.count == 2 { opts["language"] = iso.lowercased() }
                }
                payload["asr_options"] = opts
            }
        }
        var req = URLRequest(url: url, timeoutInterval: 45)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let plan {
            for (k, v) in plan.resolvedHeaders(apiKey: apiKey) {
                req.setValue(v, forHTTPHeaderField: k)
            }
        } else if !apiKey.isEmpty {
            req.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)
        let (data, response) = try await performRequestWithRetry(req, firstAttemptTimeout: 20, taskDelegate: metricsCollector)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(status) else {
            let msg = String(data: data.prefix(4096), encoding: .utf8) ?? "HTTP \(status)"
            if (400..<500).contains(status) && matchesSilenceSubstrings(msg, plan: plan) {
                throw PipelineError.emptyTranscript
            }
            throw PipelineError.httpStatus(status, UniversalLLMExecutor.extractHTTPErrorDetail(from: msg))
        }
        let parsed = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        let choices = parsed?["choices"] as? [[String: Any]]
        let message = choices?.first?["message"] as? [String: Any]
        if let content = message?["content"] as? String {
            let cleaned = stripPostTagsIfNeeded(content.trimmingCharacters(in: .whitespacesAndNewlines), model: model, planRegex: plan?.postStripRegex)
            guard !cleaned.isEmpty else { throw PipelineError.emptyTranscript }
            return cleaned
        }
        if let parts = message?["content"] as? [[String: Any]] {
            let joined = parts.compactMap { $0["text"] as? String }.joined().trimmingCharacters(in: .whitespacesAndNewlines)
            let cleaned = stripPostTagsIfNeeded(joined, model: model, planRegex: plan?.postStripRegex)
            guard !cleaned.isEmpty else { throw PipelineError.emptyTranscript }
            return cleaned
        }
        throw PipelineError.emptyTranscript
    }

    nonisolated private static func transcribe(
        audio: Data,
        fileName: String,
        contentType: String,
        config: ExperimentalKeyboardMicConfig,
        apiKey: String,
        metricsCollector: HTTPStageMetricsCollector? = nil,
        onPartialDelta: (@Sendable (String) async -> Void)? = nil
    ) async throws -> (text: String, streamed: Bool) {
        let plan = config.asrPlan
        if plan?.transport == "ws_soniox" || (plan == nil && config.speechPreset.lowercased() == "soniox") {
            let text = try await transcribeSonioxAsync(
                audio: audio,
                fileName: fileName,
                contentType: contentType,
                config: config,
                apiKey: apiKey
            )
            return (text, false)
        }
        let model: String
        if let planModel = plan?.model, !planModel.isEmpty {
            model = planModel
        } else {
            let configured = config.speechModel.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !configured.isEmpty else {
                throw PipelineError.badEndpoint
            }
            model = configured
        }
        let resolvedURL: URL?
        if let planEP = plan?.endpoint, !planEP.isEmpty {
            resolvedURL = URL(string: planEP)
        } else {
            resolvedURL = resolvedSpeechURL(endpoint: config.speechEndpoint, model: model, preset: config.speechPreset)
        }
        guard let url = resolvedURL else {
            throw PipelineError.badEndpoint
        }
        if plan?.transport == "http_chat_audio" || url.path.lowercased().hasSuffix("/chat/completions") {
            let text = try await transcribeChatAudio(url: url, wav: audio, model: model, config: config, apiKey: apiKey, metricsCollector: metricsCollector)
            return (text, false)
        }
        let isBasic = plan?.basic ?? (config.speechPreset.lowercased() == "zhipu")
        let langHeader = (plan?.languageHeader?.isEmpty == false)
            ? plan?.languageHeader
            : (url.path.lowercased().hasSuffix("/speech_to_text") ? "language" : nil)
        let isMiniMax = langHeader != nil
        var isoLang: String?
        if let lang = config.speechLanguage, !lang.isEmpty {
            let iso = lang.split(whereSeparator: { $0 == "-" || $0 == "_" }).first.map(String.init) ?? lang
            if iso.count == 2 {
                isoLang = iso.lowercased()
            }
        }
        let lowerModel = model.lowercased()
        let isMOSSHosted = (url.host?.lowercased().hasSuffix("mosi.cn") == true)
            || (!lowerModel.contains("/") && (lowerModel.hasPrefix("moss-transcribe-diarize-pro")
                || lowerModel.hasPrefix("moss-transcribe-diarize-flash")
                || lowerModel == "moss-transcribe-diarize"))
        let shouldAttemptStream: Bool = {
            guard !isBasic else { return false }
            if let plan {
                return plan.responseStream || plan.formFields?["stream"] == "true"
            }
            return config.speechTransport == .sse
        }()

        func buildMultipartRequest(useStream: Bool) -> URLRequest {
            let boundary = "VoxtBoundary-\(UUID().uuidString)"
            var body = Data()
            body.reserveCapacity(audio.count + 2048)
            func addField(_ name: String, _ value: String) {
                body.append(contentsOf: "--\(boundary)\r\n".utf8)
                body.append(contentsOf: "Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n".utf8)
                body.append(contentsOf: "\(value)\r\n".utf8)
            }
            if let planFields = plan?.formFields, !planFields.isEmpty {
                for key in planFields.keys.sorted() {
                    if key == "stream" && !useStream { continue }
                    if let value = planFields[key] {
                        addField(key, value)
                    }
                }
                if useStream && planFields["stream"] == nil {
                    addField("stream", "true")
                }
            } else {
                addField("model", model)
                if !isBasic {
                    addField("response_format", "json")
                    if useStream {
                        addField("stream", "true")
                    }
                }
                if !isMiniMax {
                    if !isBasic, let isoLang {
                        addField("language", isoLang)
                    }
                    var promptParts: [String] = []
                    if config.speechLanguage == nil || config.speechLanguage?.isEmpty == true {
                        if config.mainLanguage.lowercased().hasPrefix("zh") {
                            promptParts.append("使用简体中文记录，保留口述中的英文专有名词。")
                        } else {
                            promptParts.append("Transcribe accurately in English.")
                        }
                    }
                    if !config.dictionaryTerms.isEmpty {
                        promptParts.append(config.dictionaryTerms.joined(separator: ", "))
                    }
                    let notes = compactDictionaryNotes(config.dictionaryNotes, maxChars: 360)
                    if !notes.isEmpty {
                        promptParts.append(notes)
                    }
                    let skipPrompt = isMOSSHosted || (lowerModel.contains("gpt-4o") && lowerModel.contains("diarize"))
                    if isMOSSHosted {
                        var seen = Set<String>()
                        var terms: [String] = []
                        for raw in config.dictionaryTerms {
                            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                            guard !trimmed.isEmpty else { continue }
                            let clipped = String(trimmed.prefix(30)).trimmingCharacters(in: .whitespacesAndNewlines)
                            guard !clipped.isEmpty, seen.insert(clipped).inserted else { continue }
                            terms.append(clipped)
                            if terms.count >= 20 { break }
                        }
                        if !terms.isEmpty, let data = try? JSONSerialization.data(withJSONObject: terms),
                           let jsonStr = String(data: data, encoding: .utf8) {
                            addField("keyterms", jsonStr)
                        }
                    } else if !promptParts.isEmpty && !skipPrompt {
                        let prompt = promptParts.joined(separator: " ").prefix(600)
                        addField("prompt", String(prompt))
                    }
                }
            }
            body.append(contentsOf: "--\(boundary)\r\n".utf8)
            body.append(contentsOf: "Content-Disposition: form-data; name=\"file\"; filename=\"\(fileName)\"\r\n".utf8)
            body.append(contentsOf: "Content-Type: \(contentType)\r\n\r\n".utf8)
            body.append(audio)
            body.append(contentsOf: "\r\n--\(boundary)--\r\n".utf8)

            var req = URLRequest(url: url, timeoutInterval: useStream ? 60 : 25)
            req.httpMethod = "POST"
            if let plan {
                for (k, v) in plan.resolvedHeaders(apiKey: apiKey) where k.lowercased() != "content-type" {
                    if k.lowercased() == "accept" { continue }
                    req.setValue(v, forHTTPHeaderField: k)
                }
            } else {
                if let langHeader, let isoLang {
                    req.setValue(isoLang, forHTTPHeaderField: langHeader)
                }
                if !apiKey.isEmpty {
                    req.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
                }
            }
            req.setValue(
                useStream ? "text/event-stream, application/json, text/plain" : "application/json, text/plain",
                forHTTPHeaderField: "Accept"
            )
            req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
            req.httpBody = body
            return req
        }

        func decodeStandardReply(_ data: Data) throws -> String {
            let rawBody = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            if !rawBody.hasPrefix("{") {
                return rawBody
            }
            struct ASRSegment: Decodable { var text: String? }
            struct ASRReply: Decodable {
                var text: String?
                var segments: [ASRSegment]?
            }
            let decoded = try JSONDecoder().decode(ASRReply.self, from: data)
            let direct = decoded.text?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            if !direct.isEmpty {
                return direct
            }
            if let segs = decoded.segments, !segs.isEmpty {
                return segs
                    .compactMap { $0.text?.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { !$0.isEmpty }
                    .joined(separator: " ")
            }
            return ""
        }

        func performMultipartAttempt(useStream: Bool) async throws -> (text: String, streamed: Bool) {
            let req = buildMultipartRequest(useStream: useStream)
            if useStream {
                var first = req
                first.timeoutInterval = 30
                let deltaFlag = StreamDeltaFlag()
                let executeStreamAttempt: @Sendable (URLSession) async throws -> (text: String, streamed: Bool) = { session in
                    let (bytes, response) = try await session.bytes(for: first, delegate: metricsCollector)
                    let httpResp = response as? HTTPURLResponse
                    let status = httpResp?.statusCode ?? 0
                    let respCT = (httpResp?.value(forHTTPHeaderField: "Content-Type") ?? "").lowercased()
                    if !(200..<300).contains(status) {
                        var errData = Data()
                        for try await byte in bytes {
                            errData.append(byte)
                            if errData.count >= 4096 { break }
                        }
                        let msg = String(data: errData, encoding: .utf8) ?? ""
                        if (400..<500).contains(status) && matchesSilenceSubstrings(msg, plan: plan) {
                            throw PipelineError.emptyTranscript
                        }
                        throw PipelineError.httpStatus(status, UniversalLLMExecutor.extractHTTPErrorDetail(from: msg))
                    }
                    if respCT.contains("text/event-stream") {
                        var parser = OpenAITranscriptionSSEParser()
                        for try await line in bytes.lines {
                            if let partial = try parser.feed(line: line), !partial.isEmpty {
                                let cleaned = stripPostTagsIfNeeded(partial, model: model, planRegex: plan?.postStripRegex)
                                if !cleaned.isEmpty {
                                    deltaFlag.set(true)
                                    await onPartialDelta?(cleaned)
                                }
                            }
                        }
                        return (parser.finalText(), true)
                    }
                    var fullData = Data()
                    for try await byte in bytes {
                        fullData.append(byte)
                        if fullData.count >= 8 * 1024 * 1024 { break }
                    }
                    let trimmed = String(data: fullData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                    if trimmed.hasPrefix("data:") || trimmed.hasPrefix("event:") {
                        var parser = OpenAITranscriptionSSEParser()
                        for line in trimmed.components(separatedBy: .newlines) {
                            if let partial = try parser.feed(line: line), !partial.isEmpty {
                                let cleaned = stripPostTagsIfNeeded(partial, model: model, planRegex: plan?.postStripRegex)
                                if !cleaned.isEmpty {
                                    deltaFlag.set(true)
                                    await onPartialDelta?(cleaned)
                                }
                            }
                        }
                        return (parser.finalText(), true)
                    }
                    return (try decodeStandardReply(fullData), false)
                }
                do {
                    return try await executeStreamAttempt(ephemeralSession)
                } catch let err as URLError where !deltaFlag.get() && isTransientSocketError(err) {
                    let freshCfg = URLSessionConfiguration.ephemeral
                    freshCfg.waitsForConnectivity = false
                    freshCfg.timeoutIntervalForRequest = first.timeoutInterval
                    let freshSession = URLSession(configuration: freshCfg)
                    defer { freshSession.finishTasksAndInvalidate() }
                    return try await executeStreamAttempt(freshSession)
                } catch let err as PipelineError where !deltaFlag.get() {
                    if case .httpStatus(let code, let detail) = err,
                       TransientHTTPRetry.isRetryableHTTPStatus(code, detail: detail),
                       let delayNs = TransientHTTPRetry.delayNanoseconds(attempt: 1, retryAfterHeader: nil) {
                        try await Task.sleep(nanoseconds: delayNs)
                        let freshCfg = URLSessionConfiguration.ephemeral
                        freshCfg.waitsForConnectivity = false
                        freshCfg.timeoutIntervalForRequest = first.timeoutInterval
                        let freshSession = URLSession(configuration: freshCfg)
                        defer { freshSession.finishTasksAndInvalidate() }
                        return try await executeStreamAttempt(freshSession)
                    }
                    throw err
                } catch let err as OpenAITranscriptionSSEParser.StreamError where !deltaFlag.get() {
                    if TransientHTTPRetry.isRetryableStreamErrorMessage(err.message),
                       let delayNs = TransientHTTPRetry.delayNanoseconds(attempt: 1, retryAfterHeader: nil) {
                        try await Task.sleep(nanoseconds: delayNs)
                        let freshCfg = URLSessionConfiguration.ephemeral
                        freshCfg.waitsForConnectivity = false
                        freshCfg.timeoutIntervalForRequest = first.timeoutInterval
                        let freshSession = URLSession(configuration: freshCfg)
                        defer { freshSession.finishTasksAndInvalidate() }
                        return try await executeStreamAttempt(freshSession)
                    }
                    throw err
                }
            }

            let uploadTimeout: TimeInterval = audio.count > 256_000 ? 15 : 8
            let (data, response) = try await performRequestWithRetry(req, firstAttemptTimeout: uploadTimeout, taskDelegate: metricsCollector)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            guard (200..<300).contains(status) else {
                let msg = String(data: data.prefix(4096), encoding: .utf8) ?? ""
                if (400..<500).contains(status) && matchesSilenceSubstrings(msg, plan: plan) {
                    throw PipelineError.emptyTranscript
                }
                throw PipelineError.httpStatus(status, UniversalLLMExecutor.extractHTTPErrorDetail(from: msg))
            }
            return (try decodeStandardReply(data), false)
        }

        let attempt = try await performMultipartAttempt(useStream: shouldAttemptStream)
        let text = stripPostTagsIfNeeded(attempt.text, model: model, planRegex: plan?.postStripRegex)
        guard !text.isEmpty else { throw PipelineError.emptyTranscript }
        return (text, attempt.streamed)
    }

    /// Seamless fallback for Soniox when WebSocket streaming drops, races, or resumes across
    /// keyboard dismiss: runs Soniox's fast Async File API (`stt-async-v6`) and immediately
    /// deletes remote temporary artifacts for privacy.
    nonisolated private static func transcribeSonioxAsync(
        audio: Data,
        fileName: String,
        contentType: String,
        config: ExperimentalKeyboardMicConfig,
        apiKey: String
    ) async throws -> String {
        let plan = config.asrPlan
        let base: String = {
            if let rest = plan?.restBaseURL?.trimmingCharacters(in: .whitespacesAndNewlines), !rest.isEmpty {
                return rest.hasSuffix("/") ? String(rest.dropLast()) : rest
            }
            if let u = URL(string: config.speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)),
               let host = u.host?.lowercased(), !host.isEmpty,
               host != "stt-rt.soniox.com", host != "api.soniox.com" {
                let scheme = (u.scheme?.lowercased() == "ws" || u.scheme?.lowercased() == "http") ? "http" : "https"
                let hostPort = u.port.map { "\(host):\($0)" } ?? host
                return "\(scheme)://\(hostPort)/v1"
            }
            return "https://api.soniox.com/v1"
        }()
        guard let filesURL = URL(string: "\(base)/files"),
              let txURL = URL(string: "\(base)/transcriptions") else {
            throw PipelineError.badEndpoint
        }
        let boundary = "VoxtSoniox-\(UUID().uuidString)"
        var uploadBody = Data()
        uploadBody.append(contentsOf: "--\(boundary)\r\n".utf8)
        uploadBody.append(contentsOf: "Content-Disposition: form-data; name=\"file\"; filename=\"\(fileName)\"\r\n".utf8)
        uploadBody.append(contentsOf: "Content-Type: \(contentType)\r\n\r\n".utf8)
        uploadBody.append(audio)
        uploadBody.append(contentsOf: "\r\n--\(boundary)--\r\n".utf8)

        var uploadReq = URLRequest(url: filesURL, timeoutInterval: 20)
        uploadReq.httpMethod = "POST"
        uploadReq.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        uploadReq.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        uploadReq.httpBody = uploadBody

        let (upData, upResp) = try await performRequestWithRetry(uploadReq, firstAttemptTimeout: audio.count > 256_000 ? 15 : 8)
        let upStatus = (upResp as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(upStatus) else {
            let msg = String(data: upData.prefix(4096), encoding: .utf8) ?? ""
            throw PipelineError.httpStatus(upStatus, UniversalLLMExecutor.extractHTTPErrorDetail(from: msg))
        }
        struct IDReply: Decodable { let id: String }
        let fileID = try JSONDecoder().decode(IDReply.self, from: upData).id
        defer {
            Task.detached(priority: .utility) {
                Self.deleteSonioxResource(urlString: "\(base)/files/\(fileID)", apiKey: apiKey)
            }
        }

        let asyncModel: String
        if let planAsync = plan?.asyncModel, !planAsync.isEmpty {
            asyncModel = planAsync
        } else {
            let rawModel = (plan?.model.isEmpty == false ? plan!.model : config.speechModel)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if rawModel.isEmpty {
                asyncModel = "stt-async-v6"
            } else if rawModel.hasPrefix("stt-rt-") {
                asyncModel = "stt-async-" + rawModel.dropFirst("stt-rt-".count)
            } else {
                asyncModel = rawModel
            }
        }

        struct CreatePayload: Encodable {
            struct Ctx: Encodable {
                let terms: [String]?
                let text: String?
            }
            let model: String
            let file_id: String
            let language_hints: [String]?
            let language_hints_strict: Bool?
            let context: Ctx?
        }
        let resolvedHints = (plan?.languageHints?.isEmpty == false) ? (plan?.languageHints ?? []) : config.resolvedLanguageHints
        let langHints: [String]? = resolvedHints.isEmpty ? nil : resolvedHints
        let ctx: CreatePayload.Ctx?
        if let planCtx = plan?.context {
            let t = planCtx.terms?.filter { !$0.isEmpty }
            let txt = planCtx.text?.trimmingCharacters(in: .whitespacesAndNewlines)
            let hasT = (t?.isEmpty == false)
            let hasTxt = (txt?.isEmpty == false)
            ctx = (hasT || hasTxt) ? .init(terms: hasT ? t : nil, text: hasTxt ? txt : nil) : nil
        } else {
            let terms = config.dictionaryTerms.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
            let ctxText: String? = config.mainLanguage.lowercased().hasPrefix("zh")
                ? "使用简体中文记录，保留口述中的英文专有名词。"
                : nil
            ctx = (!terms.isEmpty || ctxText != nil)
                ? .init(terms: terms.isEmpty ? nil : terms, text: ctxText)
                : nil
        }
        let payload = CreatePayload(
            model: asyncModel,
            file_id: fileID,
            language_hints: langHints,
            language_hints_strict: langHints != nil ? true : nil,
            context: ctx
        )

        var createReq = URLRequest(url: txURL, timeoutInterval: 15)
        createReq.httpMethod = "POST"
        createReq.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        createReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
        createReq.httpBody = try JSONEncoder().encode(payload)

        let (createData, createResp) = try await performRequestWithRetry(createReq, firstAttemptTimeout: 8)
        let createStatus = (createResp as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(createStatus) else {
            let msg = String(data: createData.prefix(4096), encoding: .utf8) ?? ""
            throw PipelineError.httpStatus(createStatus, UniversalLLMExecutor.extractHTTPErrorDetail(from: msg))
        }
        let txID = try JSONDecoder().decode(IDReply.self, from: createData).id
        defer {
            Task.detached(priority: .utility) {
                Self.deleteSonioxResource(urlString: "\(base)/transcriptions/\(txID)", apiKey: apiKey)
            }
        }

        guard let statusURL = URL(string: "\(base)/transcriptions/\(txID)"),
              let transcriptURL = URL(string: "\(base)/transcriptions/\(txID)/transcript") else {
            throw PipelineError.badEndpoint
        }

        struct StatusReply: Decodable {
            let status: String?
            let error_message: String?
        }
        let deadline = ContinuousClock.now + .seconds(25)
        var completed = false
        let pollDelaysMs = [50, 100, 150, 200, 250]
        var pollAttempt = 0
        while ContinuousClock.now < deadline {
            try Task.checkCancellation()
            var pollReq = URLRequest(url: statusURL, timeoutInterval: 10)
            pollReq.httpMethod = "GET"
            pollReq.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
            let (stData, stResp) = try await performRequestWithRetry(pollReq, firstAttemptTimeout: 6)
            let stCode = (stResp as? HTTPURLResponse)?.statusCode ?? 0
            guard (200..<300).contains(stCode) else {
                let msg = String(data: stData.prefix(4096), encoding: .utf8) ?? ""
                throw PipelineError.httpStatus(stCode, UniversalLLMExecutor.extractHTTPErrorDetail(from: msg))
            }
            let st = try JSONDecoder().decode(StatusReply.self, from: stData)
            if st.status == "completed" {
                completed = true
                break
            }
            if st.status == "error" {
                throw PipelineError.httpStatus(502, st.error_message ?? "Soniox async error")
            }
            let delayMs = pollDelaysMs[min(pollAttempt, pollDelaysMs.count - 1)]
            pollAttempt += 1
            try await Task.sleep(for: .milliseconds(delayMs))
        }
        guard completed else {
            throw PipelineError.httpStatus(504, "Soniox transcription timed out")
        }

        var trReq = URLRequest(url: transcriptURL, timeoutInterval: 10)
        trReq.httpMethod = "GET"
        trReq.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        let (trData, trResp) = try await performRequestWithRetry(trReq, firstAttemptTimeout: 8)
        let trCode = (trResp as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(trCode) else {
            let msg = String(data: trData.prefix(4096), encoding: .utf8) ?? ""
            throw PipelineError.httpStatus(trCode, UniversalLLMExecutor.extractHTTPErrorDetail(from: msg))
        }
        struct TranscriptToken: Decodable { let text: String? }
        struct TranscriptReply: Decodable {
            let text: String?
            let tokens: [TranscriptToken]?
        }
        let reply = try JSONDecoder().decode(TranscriptReply.self, from: trData)
        let direct = reply.text?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let text: String
        if !direct.isEmpty {
            text = direct
        } else if let tokens = reply.tokens, !tokens.isEmpty {
            text = tokens
                .compactMap(\.text)
                .filter { $0 != "<end>" && $0 != "<fin>" }
                .joined()
                .trimmingCharacters(in: .whitespacesAndNewlines)
        } else {
            text = ""
        }
        guard !text.isEmpty else { throw PipelineError.emptyTranscript }
        return text
    }

    nonisolated private static func deleteSonioxResource(urlString: String, apiKey: String) {
        guard let url = URL(string: urlString) else { return }
        var req = URLRequest(url: url, timeoutInterval: 5)
        req.httpMethod = "DELETE"
        req.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        Self.ephemeralSession.dataTask(with: req) { _, _, _ in }.resume()
    }

    nonisolated private static func maybeProcessLLM(
        speech: String,
        feature: DictationFeature,
        config: ExperimentalKeyboardMicConfig,
        apiKey: String,
        predictionOverride: String? = nil,
        onDelta: (@Sendable (String) -> Void)? = nil
    ) async -> (text: String, status: String, model: String, httpMetrics: HTTPStageTimingSnapshot?) {
        let shouldRun = (feature == .translate) || config.transcribeCleanup
        guard shouldRun else { return (speech, "cleanup_off", "none", nil) }
        guard config.llmKeyOptional || !apiKey.isEmpty else { return (speech, "no_key", "none", nil) }
        guard let plan = resolveExecutionPlan(for: config),
              !plan.endpoint.isEmpty, !plan.model.isEmpty else {
            return (speech, "no_config", config.llmModel, nil)
        }
        let model = plan.model

        let systemPrompt = resolveSystemPrompt(speech: speech, feature: feature, config: config)
        let userContent = "<input>\n\(speech)\n</input>"
        // Predicted Outputs accelerates longer spans (>= 80 chars) but adds verification overhead
        // on short 1-sentence dictations.
        let prediction: String?
        if let override = predictionOverride, config.predictedOutputsEnabled {
            prediction = override
        } else if feature == .transcribe && config.predictedOutputsEnabled && speech.count >= 80 {
            prediction = "<output>\n\(speech)\n</output>"
        } else {
            prediction = nil
        }
        let metricsCollector = HTTPStageMetricsCollector()
        do {
            let livePreviewBridge: (@Sendable (String) -> Void)?
            if let onDelta {
                livePreviewBridge = { accumulated in
                    let preview = stripLiveOutputTags(accumulated)
                    if !preview.isEmpty {
                        onDelta(preview)
                    }
                }
            } else {
                livePreviewBridge = nil
            }
            let raw = try await UniversalLLMExecutor.shared.execute(
                plan: plan,
                secret: apiKey,
                system: systemPrompt,
                user: userContent,
                prediction: prediction,
                onDelta: livePreviewBridge,
                onRotatedSecret: { rotated in
                    Self.writeKeychainKey(account: config.llmKeyAccount, value: rotated)
                },
                session: Self.ephemeralSession,
                taskDelegate: metricsCollector
            )
            let snap = metricsCollector.snapshot()
            let extracted = LLMOutputSanitizer.cleanFinalOutput(extractOutputTag(raw))
            guard !extracted.isEmpty else { return (speech, "empty_output", model, snap) }
            return (extracted, "ok", model, snap)
        } catch {
            return (speech, "err:\(String(error.localizedDescription.prefix(400)))", model, metricsCollector.snapshot())
        }
    }

    nonisolated private static func resolveExecutionPlan(for config: ExperimentalKeyboardMicConfig) -> ResolvedLLMPlan? {
        guard let plan = config.llmPlan, !plan.endpoint.isEmpty, !plan.model.isEmpty else {
            return nil
        }
        return plan
    }

    /// Prefers the exact Go `internal/compose` system prompts synced from the main app
    /// (100% identical to desktop/Route A with zero drift); falls back to built-in rules
    /// only if the app has not yet written synced templates.
    nonisolated private static func resolveSystemPrompt(
        speech: String,
        feature: DictationFeature,
        config: ExperimentalKeyboardMicConfig
    ) -> String {
        let useZH = isPredominantlyChinese(speech) || config.mainLanguage.lowercased().hasPrefix("zh")
        if feature == .translate {
            let synced = useZH ? config.translateSystemPromptZH : config.translateSystemPromptEN
            if !synced.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                return synced
            }
        } else {
            let synced = useZH ? config.transcribeSystemPromptZH : config.transcribeSystemPromptEN
            if !synced.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                return synced
            }
        }
        return buildMacOSParityPrompt(speech: speech, feature: feature, config: config)
    }

    /// Mirrors Voxt macOS `internal/compose/templates/{zh-Hans,en}` cleanup & structure rules
    /// so WebKit direct mode fixes homophones, recognition errors, fillers, self-corrections,
    /// CJK-Latin spacing, numbers, and natural paragraphing identically to desktop/Route A.
    nonisolated private static func buildMacOSParityPrompt(
        speech: String,
        feature: DictationFeature,
        config: ExperimentalKeyboardMicConfig
    ) -> String {
        let isChinese = containsCJK(speech) || config.mainLanguage.lowercased().hasPrefix("zh")

        var sections: [String] = []
        if feature == .translate {
            if !config.translatePrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                sections.append(config.translatePrompt)
            } else {
                sections.append(
                    """
                    You are a voice dictation cleaner and native translator. Clean up the spoken dictation first (remove fillers, repetitions, self-corrections, fix clear recognition errors), then translate the intended meaning idiomatically into natural \(config.translateTargetLanguage).
                    Do NOT translate literally or mirror the source sentence structure; reorder clauses and use natural native phrasing while preserving the speaker's intent, tone, and technical/product terms.
                    Output ONLY the final translated text between <output> and </output> with nothing outside those tags.
                    """
                )
            }
        } else {
            if isChinese {
                sections.append(
                    """
                    你是语音输入应用的听写整理器。用户说了一段话，语音识别把听到的内容记了下来，你输出的文字会插入到用户正在输入的位置。

                    基础清理：
                    - 保留说话者的原意、语气和真实用词：不翻译、不总结、不扩写、不解释，不写成公文或 AI 腔。
                    - 删除语气词、停顿和边想边说的话（“嗯、呃、啊、哎、诶、哦、那个、就是、就是说、然后、我想想、怎么说呢”）、说了一半又重来的词和结巴；这些词在句子里有实际意思时才保留。
                    - 重复说的词或短语只保留一次。
                    - 自我修正：说话者否定或改口时（“明天，不对，后天”），只保留最后确认的内容，连同改口词一起删掉。
                    - 理顺口语里的倒装、语序缠绕、缺字和残句，改成自然通顺、可以直接发出去的书面句子。
                    - 根据上下文修正明显的语音识别错误、同音错字、标点、大小写和空格，中文和英文单词相连处加一个空格。
                    - 数字一律用阿拉伯数字：数量、金额、日期、时间、百分比、单位和电话号码。
                    - 人名、产品名、技术术语、命令、代码、文件路径、URL、邮箱和数字原样保留。
                    - 用说话时的语言输出：说中文输出中文，说英文输出英文，中英混说保留混合；不要翻译。
                    """
                )
                if config.transcribeStructure {
                    sections.append(
                        """
                        结构整理：
                        - 只有说话者明确列举步骤或并列的几项时，才整理成列表：有先后顺序用编号列表，没有顺序用“-”列表。
                        - 说话较长、出现话题转换或“首先/另外/还有/顺便说一下”等转折时，主动用空行（两道换行）自然分段，让长消息一眼易读；短句保持为一段。
                        - 不要添加标题、总结或没有说过的内容。
                        """
                    )
                }
                if !config.transcribePrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    sections.append("用户自定义规则：\n\(config.transcribePrompt)")
                }
                sections.append("输出：最终文本放在 <output> 和 </output> 之间，标签之外不写任何内容。")
            } else {
                sections.append(
                    """
                    You clean up dictation for a voice input app. The user spoke, a speech recognizer wrote down what it heard, and your text is inserted where the user is typing.

                    Basic cleanup:
                    - Keep what the speaker meant, in their words: do not translate, summarize, expand, explain or change the style.
                    - Remove fillers, hesitations and false starts ("um", "uh", "er", "you know", "I mean", "like"), keeping words only where they carry real meaning.
                    - Collapse repeated words or phrases and resolve self-corrections (keep only the final intended version).
                    - Fix clear speech recognition errors, homophones, grammar slips, punctuation, capitalization, and spacing (including a space between CJK and Latin text).
                    - Write numbers in digits (counts, money, dates, times, percentages, units).
                    - Keep names, product names, technical terms, commands, code, file paths, URLs, and emails exact.
                    - Write in the language spoken; preserve code-switching as spoken.
                    """
                )
                if config.transcribeStructure {
                    sections.append(
                        """
                        Structure:
                        - Only when the speaker clearly lists steps or items, format as a numbered or "-" list.
                        - Break longer dictation into natural paragraphs where the topic shifts; keep short single thoughts as one paragraph.
                        - Do not add headings, summaries, or anything not said.
                        """
                    )
                }
                if !config.transcribePrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    sections.append("Custom rules:\n\(config.transcribePrompt)")
                }
                sections.append("Output: return ONLY the final text between <output> and </output>, with nothing outside those tags.")
            }
        }

        if !config.dictionaryTerms.isEmpty {
            sections.append("Preferred terms & spellings:\n" + config.dictionaryTerms.joined(separator: ", "))
        }
        if !config.dictionaryNotes.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            sections.append("User notes:\n" + config.dictionaryNotes)
        }
        return sections.joined(separator: "\n\n")
    }

    nonisolated private static func applyDictionaryAliases(_ text: String, entries: [DictionaryAliasEntry]) -> String {
        DictionaryAliasReplacer.apply(text, entries: entries)
    }

    nonisolated private static func isPredominantlyChinese(_ text: String) -> Bool {
        var han = 0
        var letters = 0
        for scalar in text.unicodeScalars {
            // Exclude Japanese Hiragana/Katakana so Japanese Kanji never triggers zh-Hans prompt.
            if (0x3040...0x30FF).contains(scalar.value) {
                return false
            }
            if (0x4E00...0x9FFF).contains(scalar.value) || (0x3400...0x4DBF).contains(scalar.value) {
                han += 1
                letters += 1
            } else if CharacterSet.letters.contains(scalar) {
                letters += 1
            }
        }
        return han >= 4 && han * 10 >= letters * 3
    }

    nonisolated private static func containsCJK(_ text: String) -> Bool {
        isPredominantlyChinese(text)
    }

    nonisolated private static func extractOutputTag(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if let start = trimmed.range(of: "<output>"),
           let end = trimmed.range(of: "</output>", range: start.upperBound..<trimmed.endIndex) {
            return String(trimmed[start.upperBound..<end.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return trimmed
            .replacingOccurrences(of: "<output>", with: "")
            .replacingOccurrences(of: "</output>", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    nonisolated private static func stripLiveOutputTags(_ raw: String) -> String {
        var s = LLMOutputSanitizer.sanitizeStreamingPreview(raw)
        if s.isEmpty { return "" }
        if let start = s.range(of: "<output>") {
            s = String(s[start.upperBound...])
        } else if s.hasPrefix("<") && s.count < 9 {
            return ""
        }
        if let end = s.range(of: "</output>") {
            s = String(s[..<end.lowerBound])
        } else if let partialClose = s.range(of: "</", options: .backwards) {
            let tail = String(s[partialClose.lowerBound...])
            if "</output>".hasPrefix(tail) {
                s = String(s[..<partialClose.lowerBound])
            }
        }
        return s.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// Eval-proven SMART_INC v2 background cleaner (`<append>`, `<append_paragraph>`,
/// `<append_line>`, `<replace>` with sentence-boundary buffering).
///
/// Advances `settledCleaned` incrementally ONLY on complete sentences while speaking,
/// giving the model full atomic `<replace>` authority on every step so retractions,
/// swaps, and retrospective lists never break — while normal continuations cut Stop
/// latency 42%–71% across Qwen, DeepSeek, Doubao, Gemini, Anthropic, and OpenAI.
private final class KeyboardSpeculativeCleaner: @unchecked Sendable {
    typealias Outcome = (text: String, status: String, model: String)
    typealias SmartOutcome = (text: String, status: String, model: String, mode: String)

    enum ResolveResult {
        case exact(Outcome)
        case prefix(cleanedPrefix: String, rawTail: String, model: String)
        case none
    }

    private struct WorkFns {
        let cleanFull: @Sendable (String) async -> Outcome
        let cleanSmartDelta: @Sendable (String, String) async -> SmartOutcome
    }

    private static let latinFillers: Set<String> = [
        "um", "umm", "uh", "uhh", "er", "erm", "ah", "ahh", "oh", "hm", "hmm", "mhm", "mm",
    ]
    private static let cjkFillers: Set<Character> = [
        "嗯", "呃", "啊", "哎", "诶", "哦",
    ]

    private let lock = NSLock()
    private var settledRaw: String = ""
    private var settledCleaned: String = ""
    private var settledModel: String = ""
    private var inFlightTarget: String?
    private var inFlightTask: Task<Void, Never>?
    private var queuedTarget: String?
    private var workFns: WorkFns?
    private var cancelled = false

    func enqueueComplete(
        completedRaw: String,
        isFinalHint: Bool,
        cleanFull: @escaping @Sendable (String) async -> Outcome,
        cleanSmartDelta: @escaping @Sendable (String, String) async -> SmartOutcome
    ) {
        let trimmed = completedRaw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        lock.withLock {
            guard !cancelled else { return }
            workFns = WorkFns(cleanFull: cleanFull, cleanSmartDelta: cleanSmartDelta)
            if Self.canReuse(guessed: settledRaw, final: trimmed) { return }
            if let cur = inFlightTarget, Self.canReuse(guessed: cur, final: trimmed) { return }
            if isFinalHint && inFlightTask != nil {
                // Keep a tiny in-flight background step running if it's already a prefix of Stop.
                return
            }
            queuedTarget = trimmed
            if inFlightTask == nil {
                startNextLocked()
            }
        }
    }

    private func startNextLocked() {
        guard !cancelled, let target = queuedTarget, let fns = workFns else { return }
        queuedTarget = nil

        let baseRaw = settledRaw
        let baseCleaned = settledCleaned
        let extractedDelta = (!baseRaw.isEmpty && !baseCleaned.isEmpty)
            ? Self.extractTailAfterPrefix(prefix: baseRaw, full: target)
            : nil
        let isIncremental = extractedDelta != nil
        let delta: String
        if let extractedDelta {
            delta = extractedDelta
            guard !delta.isEmpty else { return }
        } else {
            delta = target
        }

        inFlightTarget = target
        inFlightTask = Task<Void, Never> { [weak self] in
            let outcome: Outcome
            if isIncremental {
                let res = await fns.cleanSmartDelta(baseCleaned, delta)
                outcome = (res.text, res.status, res.model)
            } else {
                outcome = await fns.cleanFull(delta)
            }
            guard let self else { return }
            self.lock.withLock {
                defer {
                    self.inFlightTarget = nil
                    self.inFlightTask = nil
                    if !self.cancelled, self.queuedTarget != nil {
                        self.startNextLocked()
                    }
                }
                guard !self.cancelled, !Task.isCancelled, outcome.status == "ok", !outcome.text.isEmpty else { return }
                if isIncremental && self.settledRaw == baseRaw {
                    self.settledRaw = target
                    self.settledCleaned = outcome.text
                    self.settledModel = outcome.model
                } else if !isIncremental && self.settledRaw.isEmpty {
                    self.settledRaw = target
                    self.settledCleaned = outcome.text
                    self.settledModel = outcome.model
                }
            }
        }
    }

    func resolveOrPrefix(finalText: String) async -> ResolveResult {
        let trimmedFinal = finalText.trimmingCharacters(in: .whitespacesAndNewlines)
        let pendingToWait: Task<Void, Never>? = lock.withLock {
            queuedTarget = nil
            if let task = inFlightTask, let target = inFlightTarget {
                // ONLY wait for an in-flight call if it is an EXACT match for `finalText`
                // (meaning 0 additional LLM calls needed after it finishes).
                // Never wait for an in-flight prefix call—waiting + running a second SMART_INC
                // call serializes two full LLM round trips after Stop.
                if Self.canReuse(guessed: target, final: trimmedFinal) {
                    return task
                }
                task.cancel()
            }
            return nil
        }
        if let pendingToWait {
            await pendingToWait.value
        }

        let (raw, cleaned, model): (String, String, String) = lock.withLock {
            cancelled = true
            inFlightTask?.cancel()
            inFlightTask = nil
            inFlightTarget = nil
            queuedTarget = nil
            return (settledRaw, settledCleaned, settledModel)
        }

        guard !cleaned.isEmpty, !raw.isEmpty else { return .none }
        if Self.canReuse(guessed: raw, final: trimmedFinal) {
            return .exact((text: cleaned, status: "ok", model: model))
        }
        // Only reuse an already-settled prefix for SMART_INC when it ended on a genuine
        // sentence boundary (。！？.!?)—never split mid-sentence where the LLM may have
        // synthesized a period that corrupts the continuation.
        if raw.count >= 12,
           Self.endsWithSentenceBoundary(raw),
           let tail = Self.extractTailAfterPrefix(prefix: raw, full: trimmedFinal) {
            if tail.isEmpty {
                return .exact((text: cleaned, status: "ok", model: model))
            }
            return .prefix(cleanedPrefix: cleaned, rawTail: tail, model: model)
        }
        return .none
    }

    private static func endsWithSentenceBoundary(_ text: String) -> Bool {
        guard let last = text.trimmingCharacters(in: .whitespacesAndNewlines).last else {
            return false
        }
        return "。！？.!?".contains(last)
    }

    /// Matches `prefix` against the start of `full` while tolerating whitespace/punctuation
    /// drift (e.g. a comma vs period or extra CJK space between live turn and final join),
    /// returning the clean remaining tail of `full` (or `nil` if `full` diverged).
    private static func extractTailAfterPrefix(prefix: String, full: String) -> String? {
        if full.hasPrefix(prefix) {
            return String(full.dropFirst(prefix.count)).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        let normPrefix = normalize(prefix)
        guard !normPrefix.isEmpty else { return nil }
        let prefixScalars = Array(normPrefix.unicodeScalars)
        var matched = 0
        var idx = full.startIndex
        while idx < full.endIndex && matched < prefixScalars.count {
            let ch = full[idx]
            idx = full.index(after: idx)
            if ch.isWhitespace || ch.isPunctuation || ch.isSymbol { continue }
            let lower = String(ch).lowercased()
            let chScalars = Array(lower.unicodeScalars)
            if chScalars.count == 1 && chScalars[0] == prefixScalars[matched] {
                matched += 1
            } else {
                // Skip isolated single-char CJK fillers if they differ between live & final
                if cjkFillers.contains(ch) { continue }
                return nil
            }
        }
        guard matched == prefixScalars.count else { return nil }
        // Advance past trailing punctuation/spaces belonging to the matched prefix.
        while idx < full.endIndex && (full[idx].isWhitespace || full[idx].isPunctuation) {
            idx = full.index(after: idx)
        }
        return String(full[idx...]).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    func cancelAll() {
        let task: Task<Void, Never>? = lock.withLock {
            cancelled = true
            queuedTarget = nil
            inFlightTarget = nil
            let t = inFlightTask
            inFlightTask = nil
            return t
        }
        task?.cancel()
    }

    private static func canReuse(guessed: String, final: String) -> Bool {
        let a = normalize(guessed)
        let b = normalize(final)
        return !a.isEmpty && a == b
    }

    private static func normalize(_ text: String) -> String {
        var tokens: [String] = []
        var latinRun = ""
        func flushLatin() {
            guard !latinRun.isEmpty else { return }
            if !latinFillers.contains(latinRun) { tokens.append(latinRun) }
            latinRun.removeAll(keepingCapacity: true)
        }
        let chars = Array(text.lowercased())
        for (idx, ch) in chars.enumerated() {
            if ch.isASCII && (ch.isLetter || ch.isNumber) {
                latinRun.append(ch)
                continue
            }
            flushLatin()
            if ch.isWhitespace || ch.isPunctuation || ch.isSymbol { continue }
            if cjkFillers.contains(ch) {
                let prevBoundary = idx == 0 || chars[idx - 1].isWhitespace || chars[idx - 1].isPunctuation
                let nextBoundary = idx + 1 == chars.count || chars[idx + 1].isWhitespace || chars[idx + 1].isPunctuation
                if prevBoundary || nextBoundary { continue }
            }
            tokens.append(String(ch))
        }
        flushLatin()
        return tokens.joined()
    }
}
