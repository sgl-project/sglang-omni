import AVFoundation
import Combine
import Foundation
import SwiftUI
import VoxtBridge
import VoxtKit

/// The app's state the screens share: the settings (saved as they
/// change), the services the settings offer, the history and the voice
/// session.
@MainActor
public final class AppModel: ObservableObject {
    @Published public var settings: AppSettings {
        willSet {
            if newValue.general.language != settings.general.language {
                UILanguage.current = newValue.general.language
            }
        }
        didSet {
            guard settings != oldValue else { return }
            if settings.general.language != oldValue.general.language {
                try? channel?.setLanguage(settings.general.language)
                let chinese = showsChinese
                languages.sort { $0.displayName(chinese: chinese) < $1.displayName(chinese: chinese) }
            }
            if settings.diagnostics != oldValue.diagnostics {
                DiagnosticsLog.shared.setConfig(settings.diagnostics)
                try? channel?.setDiagnosticsEnabled(settings.diagnostics.enabled)
            }
            if settings.keyboard.ready != oldValue.keyboard.ready
                || settings.developer.experimentalInKeyboardMic != oldValue.developer.experimentalInKeyboardMic
                || settings.speech != oldValue.speech {
                reconcileBackgroundDictationHost()
            }
            if settings.dictionary != oldValue.dictionary {
                syncKnownDictionaryTerms()
            }
            if !isApplyingCloudUpdate {
                if settings.dictionary.terms != oldValue.dictionary.terms {
                    let prev = Set(oldValue.dictionary.terms.map { ICloudSettingsSync.normalizedKey($0.term) })
                    let curr = Set(settings.dictionary.terms.map { ICloudSettingsSync.normalizedKey($0.term) })
                    deletedTermTombstones = ICloudSettingsSync.updatedTombstones(
                        existing: deletedTermTombstones,
                        previousKeys: prev,
                        currentKeys: curr
                    )
                    Self.saveTombstones(deletedTermTombstones, to: defaults, key: ICloudSettingsSync.deletedTermsDefaultsKey)
                }
                if settings.snippets != oldValue.snippets {
                    let prev = Set(oldValue.snippets.map { ICloudSettingsSync.normalizedKey($0.trigger) })
                    let curr = Set(settings.snippets.map { ICloudSettingsSync.normalizedKey($0.trigger) })
                    deletedSnippetTombstones = ICloudSettingsSync.updatedTombstones(
                        existing: deletedSnippetTombstones,
                        previousKeys: prev,
                        currentKeys: curr
                    )
                    Self.saveTombstones(deletedSnippetTombstones, to: defaults, key: ICloudSettingsSync.deletedSnippetsDefaultsKey)
                }
            }
            let wasANE = oldValue.speech.engine == .localANE
                || (oldValue.speech.engine == .onDevice && oldValue.speech.effectiveLocalModel == .qwen3ASR17BANE)
            let isANE = settings.speech.engine == .localANE
                || (settings.speech.engine == .onDevice && settings.speech.effectiveLocalModel == .qwen3ASR17BANE)
            if wasANE && !isANE {
                aneModelManager.unloadWeightsNow()
            } else if !wasANE && isANE {
                aneModelManager.prewarmIfCompiled()
            }
            syncExperimentalKeyboardMicConfig()
            scheduleSave()
        }
    }
    @Published public private(set) var presets: [Preset] = []
    @Published public private(set) var speechPresets: [SpeechPreset] = []
    @Published public private(set) var languages: [Language] = []
    private var languagesByCode: [String: Language] = [:]
    /// Optional desktop sync backend (dictionary, snippets, preferences). Nil when standalone.
    public let syncProvider: SettingsSyncProvider?
    @Published public private(set) var syncStatus: VoxtSyncStatus = .localOnly
    /// True when the Voxt keyboard extension is enabled in iOS Settings → Keyboards.
    @Published public private(set) var isKeyboardAddedInSystem = false
    /// True when iOS microphone permission has already been granted.
    @Published public private(set) var microphonePermissionGranted = false
    /// Whether API keys (iCloud Keychain) and non-secret settings (iCloud KVS) sync via iCloud.
    @Published public private(set) var iCloudSyncEnabled = true
    /// Timestamp of the last completed iCloud settings sync, if any.
    @Published public private(set) var iCloudLastSyncedAt: Date?
    /// True when settings or an API key were restored automatically from iCloud on launch.
    @Published public private(set) var restoredFromICloud = false
    /// Pending `.voxtlibrary` file waiting for user confirmation in `LibraryImportSheet`.
    @Published public var pendingLibrary: Library?
    /// Filename of the pending `.voxtlibrary` file (e.g., `Voxt-Mac-settings.voxtlibrary`).
    @Published public var pendingLibraryFilename: String?
    /// Presents the system `.voxtlibrary` file picker (from Settings or Onboarding).
    @Published public var choosingLibrary = false
    /// Result or error message shown after opening/importing a `.voxtlibrary` file.
    @Published public var libraryMessage: String?
    /// True while a `.voxtlibrary` file is being exported.
    @Published public private(set) var exportingLibrary = false
    /// True while a `.voxtlibrary` file is being read.
    @Published public private(set) var readingLibrary = false
    /// Shown briefly when woken from the keyboard extension so the user knows to swipe back.
    @Published public var keyboardJustWoken = false
    /// True when the latest `voxt://dictation` wake came from the noisy-environment
    /// keyboard nudge so the top banner confirms noise reduction is active.
    @Published public var keyboardWokenForNoiseCancel = false
    /// Shown when waking the keyboard failed instead of falsely reporting ready.
    @Published public var keyboardWakeError: String?
    /// True when a `voxt://settings/mic` deep link asks Settings to push `KeyboardSettings`.
    @Published public var openKeyboardSettingsRequested = false
    /// Incremented whenever `voxt://settings/mic` arrives so `KeyboardSettings` scrolls to and highlights the mic toggle.
    @Published public var keyboardMicFocusNonce: Int = 0
    /// Experimental on-device Qwen3-ASR-1.7B ANE model downloader / compiler / telemetry controller.
    public let aneModelManager: Qwen3ASRANEModelManager
    /// Persisted first-open walkthrough progress.
    @Published public private(set) var onboarding: OnboardingProgress
    /// Number of history entries fetched per SQLite page in `HistoryView`.
    public static let historyPageSize = 40

    /// Lazy full-history accessor (kept for unit tests and batch helpers); UI screens read
    /// paginated `historyPageEntries`, `recentHistory`, and `historyTotalCount` instead so
    /// launch and tab switches never load the entire history table at once.
    public var history: [HistoryEntry] { historyStore.entries() }

    @Published public private(set) var historyPageEntries: [HistoryEntry] = []
    @Published public private(set) var historyTotalCount: Int = 0
    @Published public private(set) var historyFilteredTotal: Int = 0
    @Published public private(set) var hasMoreHistory: Bool = false
    @Published public private(set) var recentHistory: [HistoryEntry] = []
    /// Precomputed voice snapshot insights refreshed only when history mutates,
    /// eliminating repeated full-history string scans on every Voice tab render.
    @Published public private(set) var voiceInsights: VoiceInsights = VoiceInsights.summarize([])
    private var historyQueryFeature: Feature?
    private var historyQuerySearch: String = ""
    /// Takes whose text has not been delivered.
    @Published public private(set) var unsent: [Take] = []
    /// Latest in-app update check status (TestFlight & App Store channels).
    @Published public private(set) var appUpdateState: AppUpdateFetchState = .idle
    /// Incremented whenever the user taps the Live Activity to jump directly to the recording UI.
    @Published public var activeRecordingFocusNonce: Int = 0
    /// Presents the What's New / Update sheet from Home or Settings → About.
    @Published public var showAppUpdateSheet: Bool = false
    /// The take being retried, if any.
    @Published public private(set) var retryingID: UUID?

    public let session: VoiceSession
    /// The keyboard's session, when the app has its App Group.
    public let dictation: DictationHost?
    let core: CoreService
    let keys: KeyStore
    private let channel: DictationChannel?
    private let cloudSync: ICloudSettingsSync?
    private let microphoneAllowedClosure: @Sendable () async -> Bool
    private var iCloudObserver: NSObjectProtocol?
    private var liveActivityCoordinator: VoxtLiveActivityCoordinator?
    private var liveActivityCancellables: Set<AnyCancellable> = []
    private var isApplyingCloudUpdate = false
    private var deletedTermTombstones: [String: Date] = [:]
    private var deletedSnippetTombstones: [String: Date] = [:]
    private var readingLibraryTask: Task<Void, Never>?
    private let settingsStore: SettingsStore
    private let historyStore: HistoryStore
    private let defaults: UserDefaults
    private let updateChecker: AppUpdateChecker
    private let updateHintStore: AppUpdateHintStore?
    let takes: TakeStore
    /// The session that retries takes from History.
    private let retrying: VoiceSession
    private var pendingSave: Task<Void, Never>?
    private let saveDelay: Duration

    public init(core: CoreService, keys: KeyStore, recorder: AudioRecorder & MicrophoneHolder, directory: URL,
                saveDelay: Duration = .milliseconds(500), channel: DictationChannel? = nil,
                syncProvider: SettingsSyncProvider? = nil,
                cloudSync: ICloudSettingsSync? = nil,
                defaults: UserDefaults = .standard,
                updateChecker: AppUpdateChecker? = nil,
                aneModelManager: Qwen3ASRANEModelManager? = nil,
                microphoneAllowed: @escaping @Sendable () async -> Bool) {
        self.aneModelManager = aneModelManager ?? Qwen3ASRANEModelManager()
        self.saveDelay = saveDelay
        self.core = core
        self.keys = keys
        self.channel = channel
        self.cloudSync = cloudSync
        self.microphoneAllowedClosure = microphoneAllowed
        self.syncProvider = syncProvider
        self.defaults = defaults
        let persistedCheckedAt = defaults.object(forKey: AppUpdateChecker.lastCheckedDefaultsKey) as? Date
        self.updateChecker = updateChecker ?? AppUpdateChecker(lastCheckedAt: persistedCheckedAt)
        self.updateHintStore = channel.map(AppUpdateHintStore.forChannel) ?? AppUpdateHintStore.shared()
        self.syncStatus = syncProvider == nil ? .localOnly : .idle(lastSynced: nil)
        let syncOn = defaults.object(forKey: ICloudSettingsSync.enabledDefaultsKey) as? Bool ?? true
        self.iCloudSyncEnabled = syncOn
        settingsStore = SettingsStore(directory: directory)
        historyStore = HistoryStore(directory: directory)
        takes = TakeStore(directory: directory.appendingPathComponent("Takes", isDirectory: true))
        takes.recover()
        var loaded = settingsStore.load()
        var termTombstones = Self.loadTombstones(from: defaults, key: ICloudSettingsSync.deletedTermsDefaultsKey)
        var snippetTombstones = Self.loadTombstones(from: defaults, key: ICloudSettingsSync.deletedSnippetsDefaultsKey)
        var restoredCloud = false
        if syncOn, let remote = cloudSync?.readRemote() {
            let localTS = (defaults.object(forKey: ICloudSettingsSync.localTimestampDefaultsKey) as? Date) ?? .distantPast
            let result = ICloudSettingsSync.mergeWithTombstones(
                local: loaded,
                localUpdatedAt: localTS,
                localDeletedTerms: termTombstones,
                localDeletedSnippets: snippetTombstones,
                remote: remote
            )
            termTombstones = result.deletedTerms
            snippetTombstones = result.deletedSnippets
            Self.saveTombstones(termTombstones, to: defaults, key: ICloudSettingsSync.deletedTermsDefaultsKey)
            Self.saveTombstones(snippetTombstones, to: defaults, key: ICloudSettingsSync.deletedSnippetsDefaultsKey)
            if result.settings != loaded {
                loaded = result.settings
                _ = try? settingsStore.save(loaded)
                defaults.set(max(localTS, remote.updatedAt), forKey: ICloudSettingsSync.localTimestampDefaultsKey)
                restoredCloud = true
            }
            self.iCloudLastSyncedAt = remote.updatedAt
        }
        self.deletedTermTombstones = termTombstones
        self.deletedSnippetTombstones = snippetTombstones
        UILanguage.current = loaded.general.language
        if let dbURL = channel?.diagnosticsDatabaseURL {
            DiagnosticsLog.shared.attachDatabase(url: dbURL)
        }
        DiagnosticsLog.shared.setConfig(loaded.diagnostics)
        try? channel?.setDiagnosticsEnabled(loaded.diagnostics.enabled)
        try? channel?.setLanguage(loaded.general.language)
        // Fall back to Apple Speech if a restored backup selected Qwen3-ASR ANE on an unsupported device.
        if loaded.speech.engine == .onDevice,
           loaded.speech.effectiveLocalModel == .qwen3ASR17BANE,
           !Qwen3ASRANEModelStore.deviceCapability().isAllowed {
            loaded.speech.localModel = .appleSpeech
            _ = try? settingsStore.save(loaded)
        }
        settings = loaded
        let existingKey = keys.key(KeyAccount.languageModel(loaded.languageModel.preset)) ?? ""
        if syncOn && !existingKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            restoredCloud = true
        }
        self.restoredFromICloud = restoredCloud
        let initialHistoryCount = historyStore.totalCount()
        let initialKeyboardAdded = Self.detectKeyboardInSystem()
        isKeyboardAddedInSystem = initialKeyboardAdded
        microphonePermissionGranted = Self.detectMicrophoneGranted()
        onboarding = OnboardingProgress.load(
            from: defaults,
            alreadySetUp: initialHistoryCount > 0 || initialKeyboardAdded || loaded.keyboard.ready
        )
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("recordings")
        var env = SessionEnvironment(core: core, recorder: recorder, keys: keys, history: historyStore,
                                     speech: SessionEnvironment.speechEngine(core: core, scratch: scratch),
                                     microphoneAllowed: microphoneAllowed)
        env.takes = takes
        env.archiveDeliveredAudio = true
        var mainEnv = env
        mainEnv.pauseOnInterruption = true
        #if os(iOS)
        mainEnv.setScreenAwake = { awake in
            UIApplication.shared.isIdleTimerDisabled = awake
        }
        #endif
        session = VoiceSession(environment: mainEnv, feature: loaded.lastFeature, settings: { loaded })
        retrying = VoiceSession(environment: env, settings: { loaded })
        unsent = takes.takes()
        // The keyboard has a session of its own so its state is independent of the
        // Voice screen, while both share one MicRecorder (recording is exclusive).
        let keyboard = VoiceSession(environment: env, settings: { loaded })
        dictation = channel.map {
            DictationHost(channel: $0, session: keyboard, microphone: recorder, microphoneAllowed: microphoneAllowed,
                          describe: { $0.message })
        }
        refreshHistoryState(resetPagination: true)
        session.settings = { [weak self] in self?.settings ?? loaded }
        keyboard.settings = session.settings
        retrying.settings = session.settings
        session.onHistoryChange = { [weak self] in self?.reloadHistory() }
        keyboard.onHistoryChange = session.onHistoryChange
        session.microphoneBusy = { [weak keyboard] in keyboard?.isUsingMicrophone ?? false }
        keyboard.microphoneBusy = { [weak session] in session?.isUsingMicrophone ?? false }
        dictation?.onLearnedTerms = { [weak self] items in
            self?.ingestLearnedTerms(items)
        }
        dictation?.onPendingHistory = { [weak self] items in
            self?.ingestKeyboardHistory(items)
        }
        // Live Activity binds ONLY to Main App `session` (never keyboard `dictation`),
        // so foreground keyboard dictation stays completely uncluttered while Main App
        // long/background recordings surface Dynamic Island & Lock Screen controls.
        let coordinator = VoxtLiveActivityCoordinator(
            channel: channel,
            onStop: { [weak self] in
                guard let self, self.session.state == .recording else { return }
                self.session.stop()
            },
            onCancel: { [weak self] in
                guard let self, self.session.state == .recording || self.session.state == .recognizing || self.session.state == .composing else { return }
                self.session.cancel()
            }
        )
        coordinator.bind(to: session, cancellables: &liveActivityCancellables)
        #if os(iOS)
        NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.aneModelManager.unloadWeightsNow()
            }
        }
        #endif
        liveActivityCoordinator = coordinator
        ingestPendingLearnedTerms()
        ingestPendingKeyboardHistory()
        syncKnownDictionaryTerms()
        syncExperimentalKeyboardMicConfig()
        if cloudSync != nil {
            iCloudObserver = NotificationCenter.default.addObserver(
                forName: NSUbiquitousKeyValueStore.didChangeExternallyNotification,
                object: NSUbiquitousKeyValueStore.default,
                queue: .main
            ) { [weak self] _ in
                Task { @MainActor in
                    self?.pullFromICloud()
                }
            }
        }
    }

    deinit {
        if let iCloudObserver {
            NotificationCenter.default.removeObserver(iCloudObserver)
        }
    }

    /// The app on this device: the Go core, the Keychain, the microphone
    /// and Application Support.
    public static func live() -> AppModel {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Voxt", isDirectory: true)
        if let testAudioPath = ProcessInfo.processInfo.environment["VOXT_TEST_AUDIO_FILE"], !testAudioPath.isEmpty {
            return AppModel(
                core: VoxtCore(),
                keys: KeychainStore(),
                recorder: FileAudioRecorder(url: URL(fileURLWithPath: testAudioPath)),
                directory: support,
                channel: DictationChannel.shared(),
                cloudSync: ICloudSettingsSync(),
                microphoneAllowed: { true }
            )
        }
        return AppModel(core: VoxtCore(), keys: KeychainStore(), recorder: MicRecorder(), directory: support,
                        channel: DictationChannel.shared(), cloudSync: ICloudSettingsSync(),
                        microphoneAllowed: { await MicRecorder.requestPermission() })
    }

    /// The app came to the screen: refreshes system keyboard detection and turns
    /// the keyboard's session on when opted into Ready when Voxt opens.
    public func readyKeyboard() async {
        pullFromICloud()
        ingestPendingLearnedTerms()
        ingestPendingKeyboardHistory(rescueInterrupted: true)
        syncKnownDictionaryTerms()
        refreshKeyboardInstallation()
        refreshMicrophoneStatus()
        if shouldHoldBackgroundDictationHost {
            await dictation?.activate()
            if dictation?.active == true {
                keyboardWakeError = nil
            }
        } else if dictation?.active == true {
            dictation?.end()
        }
        prewarmANEModelIfActive()
    }

    private func prewarmANEModelIfActive() {
        let isANE = settings.speech.engine == .localANE
            || (settings.speech.engine == .onDevice && settings.speech.effectiveLocalModel == .qwen3ASR17BANE)
        if isANE {
            aneModelManager.prewarmIfCompiled()
        }
    }

    /// Handles a deep link from the keyboard extension (`voxt://dictation`).
    /// Activates the background session and remembers `keyboard.ready = true`
    /// so future launches keep the keyboard ready automatically. Only shows the
    /// ready banner when activation genuinely succeeded.
    public func handleExternalURL(_ url: URL) async {
        if AppUpdateHintStore.isUpdate(url) {
            if availableAppUpdate != nil {
                showAppUpdateSheet = true
            } else {
                await checkForAppUpdatesNow(presentSheetIfAvailable: true)
            }
            return
        }
        if DictationChannel.isKeyboardMicSettings(url) {
            openKeyboardSettingsRequested = true
            keyboardMicFocusNonce &+= 1
            return
        }
        if DictationChannel.isStart(url) {
            let wokenForNoise = channel?.peekPendingAutoRecord(now: Date())?.preferHostMic == true
            if !settings.keyboard.ready {
                settings.keyboard.ready = true
                saveNow()
            }
            await dictation?.open(url)
            prewarmANEModelIfActive()
            if dictation?.active == true {
                keyboardWakeError = nil
                keyboardJustWoken = true
                keyboardWokenForNoiseCancel = wokenForNoise
            } else {
                keyboardJustWoken = false
                keyboardWokenForNoiseCancel = false
                keyboardWakeError = dictation?.lastError
                    ?? L("Could not start the Voxt keyboard session. Check Microphone access in Settings.")
            }
        }
    }

    /// Activates the background keyboard dictation session now and remembers
    /// the opt-in for future foreground launches.
    public func activateKeyboardNow() async {
        settings.keyboard.ready = true
        saveNow()
        await dictation?.activate()
        if dictation?.active == true {
            keyboardWakeError = nil
            keyboardJustWoken = true
        } else {
            keyboardJustWoken = false
            keyboardWakeError = dictation?.lastError
                ?? L("Could not start the Voxt keyboard session. Check Microphone access in Settings.")
        }
    }

    /// Checks whether the Voxt keyboard extension is listed in iOS's active keyboard list.
    public func refreshKeyboardInstallation() {
        isKeyboardAddedInSystem = Self.detectKeyboardInSystem()
    }

    /// Refreshes the cached iOS microphone permission flag.
    public func refreshMicrophoneStatus() {
        microphonePermissionGranted = Self.detectMicrophoneGranted()
    }

    /// Prompts for iOS microphone access (e.g., during onboarding so iOS registers
    /// the Microphone row in Settings → Voxt before the user opens Settings).
    @discardableResult
    public func requestMicrophoneAccess() async -> Bool {
        let allowed = await microphoneAllowedClosure()
        microphonePermissionGranted = allowed || Self.detectMicrophoneGranted()
        return microphonePermissionGranted
    }

    private static func detectMicrophoneGranted() -> Bool {
        #if os(iOS)
        return AVAudioApplication.shared.recordPermission == .granted
        #else
        return true
        #endif
    }

    private static func detectKeyboardInSystem() -> Bool {
        #if os(iOS)
        let bundlePrefix = (Bundle.main.bundleIdentifier ?? "dev.hehehai.voxtnew.ios") + "."
        let installed = UserDefaults.standard.stringArray(forKey: "AppleKeyboards") ?? []
        return installed.contains { $0.hasPrefix(bundlePrefix) }
        #else
        return false
        #endif
    }

    public func advanceOnboarding() {
        onboarding.advance()
        onboarding.save(to: defaults)
    }

    public func finishOnboarding() {
        onboarding.finish()
        onboarding.save(to: defaults)
    }

    public func setUpOnboardingAgain() {
        onboarding.setUpAgain()
        onboarding.save(to: defaults)
    }

    public func goToOnboardingStep(_ step: OnboardingProgress.Step) {
        onboarding.goTo(step)
        onboarding.save(to: defaults)
    }

    /// Toggles iCloud sync for API keys (iCloud Keychain) and non-secret settings (iCloud KVS).
    public func setICloudSyncEnabled(_ enabled: Bool) {
        guard iCloudSyncEnabled != enabled else { return }
        iCloudSyncEnabled = enabled
        defaults.set(enabled, forKey: ICloudSettingsSync.enabledDefaultsKey)
        if let syncKeys = keys as? SyncCapableKeyStore {
            var accounts = presets.map { KeyAccount.languageModel($0.id) }
            accounts += speechPresets.map { KeyAccount.speech($0.id) }
            accounts += settings.savedLanguageModels.map { KeyAccount.languageModel($0.id) }
            accounts += settings.savedSpeechServices.map { KeyAccount.speech($0.id) }
            accounts.append(KeyAccount.languageModel(settings.languageModel.preset))
            accounts.append(KeyAccount.speech(settings.speech.preset))
            accounts.append(KeyAccount.speech)
            syncKeys.migrateKeys(accounts: Array(Set(accounts)), toSynchronizable: enabled)
        }
        if enabled {
            pullFromICloud()
            let now = Date()
            defaults.set(now, forKey: ICloudSettingsSync.localTimestampDefaultsKey)
            cloudSync?.push(
                settings,
                updatedAt: now,
                deletedTerms: deletedTermTombstones,
                deletedSnippets: deletedSnippetTombstones
            )
            iCloudLastSyncedAt = now
        }
        syncExperimentalKeyboardMicConfig()
    }

    /// Pulls and merges the latest remote iCloud KVS payload into local settings.
    public func pullFromICloud() {
        guard iCloudSyncEnabled, let remote = cloudSync?.readRemote() else { return }
        let localTS = (defaults.object(forKey: ICloudSettingsSync.localTimestampDefaultsKey) as? Date) ?? .distantPast
        let result = ICloudSettingsSync.mergeWithTombstones(
            local: settings,
            localUpdatedAt: localTS,
            localDeletedTerms: deletedTermTombstones,
            localDeletedSnippets: deletedSnippetTombstones,
            remote: remote
        )
        deletedTermTombstones = result.deletedTerms
        deletedSnippetTombstones = result.deletedSnippets
        Self.saveTombstones(deletedTermTombstones, to: defaults, key: ICloudSettingsSync.deletedTermsDefaultsKey)
        Self.saveTombstones(deletedSnippetTombstones, to: defaults, key: ICloudSettingsSync.deletedSnippetsDefaultsKey)
        iCloudLastSyncedAt = remote.updatedAt
        guard result.settings != settings else { return }
        isApplyingCloudUpdate = true
        settings = result.settings
        isApplyingCloudUpdate = false
        _ = try? settingsStore.save(settings)
        defaults.set(max(localTS, remote.updatedAt), forKey: ICloudSettingsSync.localTimestampDefaultsKey)
    }

    /// Turns the keyboard's session off and disables auto-ready on future
    /// foreground launches until the user enables it again.
    public func turnOffKeyboard() {
        settings.keyboard.ready = false
        dictation?.end()
    }

    /// Writes the settings now (the app leaving the screen) instead of
    /// when typing pauses.
    public func saveNow() {
        pendingSave?.cancel()
        pendingSave = nil
        _ = try? settingsStore.save(settings) // kept in memory when the disk refuses; saved again on the next change
        guard !isApplyingCloudUpdate else { return }
        let now = Date()
        defaults.set(now, forKey: ICloudSettingsSync.localTimestampDefaultsKey)
        if iCloudSyncEnabled {
            cloudSync?.push(
                settings,
                updatedAt: now,
                deletedTerms: deletedTermTombstones,
                deletedSnippets: deletedSnippetTombstones
            )
            iCloudLastSyncedAt = now
        }
    }

    private static func loadTombstones(from defaults: UserDefaults, key: String) -> [String: Date] {
        guard let raw = defaults.dictionary(forKey: key) as? [String: Double] else { return [:] }
        var out: [String: Date] = [:]
        for (k, ts) in raw {
            out[k] = Date(timeIntervalSince1970: ts)
        }
        return ICloudSettingsSync.pruneTombstones(out)
    }

    private static func saveTombstones(_ map: [String: Date], to defaults: UserDefaults, key: String) {
        let pruned = ICloudSettingsSync.pruneTombstones(map)
        var raw: [String: Double] = [:]
        for (k, date) in pruned {
            raw[k] = date.timeIntervalSince1970
        }
        defaults.set(raw, forKey: key)
    }

    /// The text fields change the settings on every keystroke: the document
    /// is written once typing pauses (saveDelay), and at once when the app
    /// leaves the screen (VoxtApp). A change in the last moment before the
    /// process is killed outright can be lost.
    private func scheduleSave() {
        pendingSave?.cancel()
        let delay = saveDelay
        pendingSave = Task { [weak self] in
            try? await Task.sleep(for: delay)
            guard !Task.isCancelled else { return }
            self?.saveNow()
        }
    }

    /// Waits for a scheduled save (tests).
    func waitForSave() async {
        await pendingSave?.value
    }

    /// Loads what the core offers (presets, speech presets, languages) once.
    func loadCatalogues() async {
        guard presets.isEmpty || speechPresets.isEmpty || languages.isEmpty else { return }
        async let presetList = try? core.presets()
        async let speechPresetList = try? core.speechPresets()
        async let languageList = try? core.languages()
        if let list = await presetList {
            presets = list
        }
        if let list = await speechPresetList {
            speechPresets = list
        }
        if let list = await languageList {
            let chinese = showsChinese
            languages = list.sorted { $0.displayName(chinese: chinese) < $1.displayName(chinese: chinese) }
            languagesByCode = Dictionary(list.map { ($0.code, $0) }, uniquingKeysWith: { first, _ in first })
        }
        syncExperimentalKeyboardMicConfig()
    }

    func reloadHistory() {
        refreshHistoryState(resetPagination: false)
        unsent = takes.takes()
    }

    /// Runs a paginated SQLite query (feature filter + case-insensitive search across all stored history),
    /// loading only the first page (`historyPageSize` entries) into memory.
    public func queryHistory(feature: Feature?, search: String) {
        let normalizedSearch = search.trimmingCharacters(in: .whitespacesAndNewlines)
        guard feature != historyQueryFeature || normalizedSearch != historyQuerySearch || historyPageEntries.isEmpty else {
            return
        }
        historyQueryFeature = feature
        historyQuerySearch = normalizedSearch
        let page = historyStore.page(
            feature: feature,
            search: normalizedSearch,
            limit: Self.historyPageSize,
            offset: 0
        )
        historyPageEntries = page.entries
        historyFilteredTotal = page.totalMatching
        hasMoreHistory = page.hasMore
    }

    /// Appends the next SQLite page (`historyPageSize` entries) for the current History filter & search.
    public func loadMoreHistory() {
        guard hasMoreHistory else { return }
        let page = historyStore.page(
            feature: historyQueryFeature,
            search: historyQuerySearch,
            limit: Self.historyPageSize,
            offset: historyPageEntries.count
        )
        if !page.entries.isEmpty {
            let existingIDs = Set(historyPageEntries.map(\.id))
            let fresh = page.entries.filter { !existingIDs.contains($0.id) }
            historyPageEntries.append(contentsOf: fresh)
        }
        historyFilteredTotal = page.totalMatching
        hasMoreHistory = page.hasMore
    }

    private func refreshHistoryState(resetPagination: Bool) {
        historyTotalCount = historyStore.totalCount()
        recentHistory = historyStore.recent(3)
        voiceInsights = historyStore.summarizeInsights()
        let limit = resetPagination
            ? Self.historyPageSize
            : max(Self.historyPageSize, historyPageEntries.count)
        let page = historyStore.page(
            feature: historyQueryFeature,
            search: historyQuerySearch,
            limit: limit,
            offset: 0
        )
        historyPageEntries = page.entries
        historyFilteredTotal = page.totalMatching
        hasMoreHistory = page.hasMore
    }

    /// Runs a saved take again and reloads History.
    func retry(_ take: Take) async {
        guard retryingID == nil else { return }
        dictation?.forget(take.id)
        retryingID = take.id
        await retrying.retry(take.id)
        retryingID = nil
        reloadHistory()
    }

    /// Deletes saved takes and reloads History.
    func deleteUnsent(_ ids: Set<UUID>) {
        for id in ids where takes.delete(id) { dictation?.forget(id) }
        reloadHistory()
    }

    func deleteHistory(_ ids: Set<UUID>) {
        let loadedMatches = historyPageEntries.filter { ids.contains($0.id) }
        let audioIDs: [UUID]
        if loadedMatches.count == ids.count {
            audioIDs = loadedMatches.compactMap(\.audioID)
        } else {
            audioIDs = historyStore.entries().filter { ids.contains($0.id) }.compactMap(\.audioID)
        }
        _ = try? historyStore.delete(ids)
        for audioID in audioIDs {
            takes.delete(audioID)
        }
        refreshHistoryState(resetPagination: false)
    }

    func clearHistory() {
        let audioIDs = historyStore.entries().compactMap(\.audioID)
        _ = try? historyStore.clear()
        for audioID in audioIDs {
            takes.delete(audioID)
        }
        dictation?.clearResult()
        refreshHistoryState(resetPagination: true)
    }

    /// Removes every saved transcript AND every unsent take from History while preserving
    /// lifetime cumulative `voiceInsights` milestones.
    func clearAllHistory() {
        let unsentIDs = Set(unsent.map(\.id))
        clearHistory()
        if !unsentIDs.isEmpty {
            deleteUnsent(unsentIDs)
        }
    }

    /// Permanently wipes all history transcripts, all saved/unsent audio recordings,
    /// diagnostic logs, AND lifetime cumulative `voiceInsights` milestones.
    /// Keeps model settings, dictionary, and API keys intact.
    public func resetAllData() {
        let unsentIDs = Set(unsent.map(\.id))
        _ = try? historyStore.clear()
        try? historyStore.resetLifetimeStats()
        takes.deleteAll()
        for id in unsentIDs {
            dictation?.forget(id)
        }
        dictation?.clearResult()
        clearDiagnostics()
        unsent = takes.takes()
        refreshHistoryState(resetPagination: true)
    }

    func hasAudio(for entry: HistoryEntry) -> Bool {
        guard let audioID = entry.audioID else { return false }
        return takes.hasAudio(audioID)
    }

    func exportAudioWAV(for entry: HistoryEntry) -> URL? {
        guard let audioID = entry.audioID else { return nil }
        return try? takes.exportWAV(audioID)
    }

    func hasAudio(for take: Take) -> Bool {
        takes.hasAudio(take.id)
    }

    func exportAudioWAV(for take: Take) -> URL? {
        try? takes.exportWAV(take.id)
    }

    func diagnosticSnapshot(prompts: ComposePromptsResult? = nil) -> DiagnosticsConfigSnapshot {
        let isZH = AppLocalization.isChinese(settings.general.language) || settings.mainLanguage().hasPrefix("zh")
        let defaultTranscribe = prompts.map { isZH ? $0.transcribeZH : $0.transcribeEN }
        let defaultTranslate = prompts.map { isZH ? $0.translateZH : $0.translateEN }
        let transcribeSys = settings.developer.transcribeSystemPromptOverride.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? defaultTranscribe
            : settings.developer.transcribeSystemPromptOverride
        let translateSys = settings.developer.translateSystemPromptOverride.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? defaultTranslate
            : settings.developer.translateSystemPromptOverride
        return DiagnosticsConfigSnapshot(
            settings: settings,
            transcribeSystemPrompt: transcribeSys,
            translateSystemPrompt: translateSys
        )
    }

    func diagnosticReport(
        timeRange: DiagnosticsTimeRange = .all,
        prompts: ComposePromptsResult? = nil,
        anonymize: Bool = false,
        compactPrompts: Bool = true
    ) -> String {
        let kbEntries = channel?.keyboardDiagnostics() ?? []
        return DiagnosticsLog.shared.exportReport(
            appVersion: AppBuildInfo.currentDisplay,
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            speechEngine: speechDisplayName,
            llmPreset: settings.languageModel.preset,
            keyboardEvents: kbEntries,
            timeRange: timeRange,
            snapshot: diagnosticSnapshot(prompts: prompts),
            anonymize: anonymize,
            compactPrompts: compactPrompts
        )
    }

    func exportDiagnosticBundle(
        timeRange: DiagnosticsTimeRange = .all,
        anonymize: Bool = false
    ) async -> URL? {
        // Ensure the most recent in-keyboard recording is ingested into History and
        // synced into DiagnosticsLog's latest audio snapshot before packaging the ZIP.
        ingestPendingKeyboardHistory()
        let now = Date()
        let prompts = settings.diagnostics.includePrompts ? await loadDefaultComposePrompts() : nil
        let kbEntries = channel?.keyboardDiagnostics() ?? []
        let cutoff = timeRange.cutoffDate(from: now)
        let matchingHistory: [HistoryEntry] = historyStore.entries()
            .filter { entry in
                if let cutoff { return entry.date >= cutoff }
                return true
            }
            .sorted { $0.date > $1.date }

        var extraAudio: [DiagnosticsLog.AudioSnapshotReference] = []
        if settings.diagnostics.enabled && settings.diagnostics.includeAudioDiagnostics {
            let maxArchivedClips = 5
            for (idx, entry) in matchingHistory.prefix(maxArchivedClips).enumerated() {
                if let wavURL = exportAudioWAV(for: entry),
                   let attrs = try? FileManager.default.attributesOfItem(atPath: wavURL.path),
                   let size = (attrs[.size] as? NSNumber)?.intValue, size > 0 {
                    let ext = wavURL.pathExtension.isEmpty ? "wav" : wavURL.pathExtension.lowercased()
                    let archiveName = idx == 0 ? "audio/raw.\(ext)" : "audio/recording-\(idx + 1).\(ext)"
                    extraAudio.append(DiagnosticsLog.AudioSnapshotReference(
                        archivePath: archiveName,
                        fileURL: wavURL,
                        byteCount: size,
                        capturedAt: entry.date
                    ))
                }
            }
        }

        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-diagnostics-export", isDirectory: true)
        return try? DiagnosticsLog.shared.exportBundle(
            appVersion: AppBuildInfo.currentDisplay,
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            speechSummary: speechDisplayName,
            llmSummary: settings.languageModel.preset,
            keyboardEvents: kbEntries,
            timeRange: timeRange,
            snapshot: diagnosticSnapshot(prompts: prompts),
            extraAudioFiles: extraAudio,
            recentHistoryEntries: Array(matchingHistory.prefix(20)),
            preferZip: true,
            anonymize: anonymize,
            now: now,
            to: dir
        )
    }

    /// Packages one History entry (lossless ALAC raw + on-demand DSP-cleaned comparison track +
    /// raw ASR + cleaned output + correlated keyboard timing/SNR + DSP report + config) into a `.zip`.
    func exportHistoryEntryDebugBundle(
        _ entry: HistoryEntry,
        anonymize: Bool = false
    ) async -> URL? {
        ingestPendingKeyboardHistory()
        let wavURL = exportAudioWAV(for: entry)
        var cleanedWAVURL: URL?
        var dspReport: AudioCleanReport?
        if let audioID = entry.audioID,
           let recording = try? takes.recording(audioID),
           !recording.samples.isEmpty {
            let rawSamples = recording.samples
            let pcmBase64 = await Task.detached(priority: .userInitiated) {
                WAV.encodePCM16(rawSamples[...]).base64EncodedString()
            }.value
            if let res = try? await core.cleanAudio(AudioCleanRequest(
                pcmBase64: pcmBase64,
                sampleRate: Recording.sampleRate
            )) {
                dspReport = res.report
                let cleanedB64 = res.pcmBase64
                cleanedWAVURL = await Task.detached(priority: .userInitiated) { () -> URL? in
                    guard let pcm = Data(base64Encoded: cleanedB64), !pcm.isEmpty else { return nil }
                    let cleanedSamples = WAV.decodePCM16(pcm)
                    guard !cleanedSamples.isEmpty else { return nil }
                    let url = FileManager.default.temporaryDirectory
                        .appendingPathComponent("voxt-cleaned-\(UUID().uuidString).wav")
                    do {
                        try WAV.encode(cleanedSamples, sampleRate: Recording.sampleRate).write(to: url, options: .atomic)
                        return url
                    } catch {
                        return nil
                    }
                }.value
            }
        }
        defer {
            if let cleanedWAVURL { try? FileManager.default.removeItem(at: cleanedWAVURL) }
        }
        let kbEntries = channel?.keyboardDiagnostics() ?? []
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-case-export", isDirectory: true)
        return try? DiagnosticsLog.shared.exportSingleEntryBundle(
            entry: entry,
            audioWAVURL: wavURL,
            cleanedAudioWAVURL: cleanedWAVURL,
            dspReport: dspReport,
            appVersion: AppBuildInfo.currentDisplay,
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            speechSummary: speechDisplayName,
            llmSummary: settings.languageModel.preset,
            keyboardEvents: kbEntries,
            snapshot: diagnosticSnapshot(prompts: nil),
            anonymize: anonymize,
            to: dir
        )
    }

    /// Packages one unsent/failed Take (exact WAV + error reason + correlated keyboard
    /// timing/SNR + non-secret config) into a single `.zip` for 1-tap sharing.
    func exportUnsentTakeDebugBundle(
        _ take: Take,
        anonymize: Bool = false
    ) async -> URL? {
        ingestPendingKeyboardHistory()
        let wavURL = exportAudioWAV(for: take)
        let kbEntries = channel?.keyboardDiagnostics() ?? []
        let synthetic = HistoryEntry(
            id: take.id,
            date: take.date,
            feature: take.feature,
            speech: "",
            source: take.source,
            result: "",
            warning: take.problem?.message ?? take.status.rawValue,
            seconds: take.seconds,
            audioID: take.id
        )
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-case-export", isDirectory: true)
        return try? DiagnosticsLog.shared.exportSingleEntryBundle(
            entry: synthetic,
            audioWAVURL: wavURL,
            appVersion: AppBuildInfo.currentDisplay,
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            speechSummary: speechDisplayName,
            llmSummary: settings.languageModel.preset,
            keyboardEvents: kbEntries,
            snapshot: diagnosticSnapshot(prompts: nil),
            anonymize: anonymize,
            to: dir
        )
    }

    func clearDiagnostics() {
        DiagnosticsLog.shared.clear()
        channel?.clearKeyboardDiagnostics()
    }

    var totalDiagnosticEventCount: Int {
        DiagnosticsLog.shared.count + (channel?.keyboardDiagnostics().count ?? 0)
    }

    /// Re-runs speech recognition + language model processing on a history entry's saved audio
    /// using the currently configured ASR and LLM settings.
    public func retranscribeHistory(_ entry: HistoryEntry, feature: Feature? = nil) async throws -> HistoryEntry {
        guard let audioID = entry.audioID else {
            throw SpeechError.noSpeech
        }
        let takesStore = takes
        let recording = try await Task.detached(priority: .userInitiated) {
            try takesStore.recording(audioID)
        }.value
        let snapshot = settings
        let targetFeature = feature ?? entry.feature
        let language = VoiceSession.speechLanguage(for: snapshot, feature: targetFeature)
        let languageHints = VoiceSession.speechLanguageHints(for: snapshot)
        let prompt = VoiceSession.speechPrompt(for: snapshot, resolvedLanguage: language)
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("recordings")
        let engine = SessionEnvironment.speechEngine(core: core, scratch: scratch)(snapshot, keys)
        let asrStart = ContinuousClock.now
        let speechText = try await engine.transcribe(SpeechInput(recording: recording, language: language, languageHints: languageHints, terms: snapshot.activeTerms, prompt: prompt))
        let asrMs = Int(asrStart.duration(to: ContinuousClock.now).components.seconds * 1000
                        + asrStart.duration(to: ContinuousClock.now).components.attoseconds / 1_000_000_000_000_000)
        return try await reprocessHistory(entry, speech: speechText, feature: targetFeature, snapshot: snapshot, asrMs: asrMs)
    }

    /// Re-runs only the language model step on a history entry's existing transcript text
    /// using the currently configured LLM settings.
    public func reprocessHistoryText(_ entry: HistoryEntry, feature: Feature? = nil) async throws -> HistoryEntry {
        let speechText = entry.speech.isEmpty ? entry.result : entry.speech
        return try await reprocessHistory(entry, speech: speechText, feature: feature ?? entry.feature, snapshot: settings)
    }

    /// Summary of a batch history re-transcribe or re-process operation.
    public struct BatchHistoryResult: Equatable, Sendable {
        public let total: Int
        public let succeeded: Int
        public let skipped: Int
        public let failed: Int
        public let firstError: String?
    }

    /// Exports selected history entries as text and/or WAV audio files ready for iOS sharing.
    public func exportHistory(_ entries: [HistoryEntry], options: HistoryExportOptions) throws -> HistoryExportBundle {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-exports", isDirectory: true)
        pruneOldExports(in: root)
        let labels = HistoryExportLabels(
            cleaned: L("Cleaned text"),
            rawTranscript: L("Raw transcript"),
            audio: L("Audio recordings")
        )
        return try HistoryExporter.export(
            entries: entries,
            options: options,
            rootDirectory: root,
            labels: labels,
            audioURLFor: { [weak self] entry in
                self?.exportAudioWAV(for: entry)
            }
        )
    }

    private func pruneOldExports(in root: URL) {
        let fm = FileManager.default
        guard let items = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: [.contentModificationDateKey]) else {
            return
        }
        let cutoff = Date().addingTimeInterval(-3600)
        for item in items {
            let mtime = (try? item.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            if mtime < cutoff {
                try? fm.removeItem(at: item)
            }
        }
    }

    /// Re-transcribes a single unsent/cancelled take using the current ASR + LLM models,
    /// inserting the resulting History entry and removing the unsent take on success.
    /// Designed to run safely in parallel across distinct takes via `withTaskGroup`.
    private func retranscribeUnsentTake(_ take: Take, snapshot: AppSettings) async throws -> HistoryEntry {
        guard takes.hasAudio(take.id) else {
            throw SpeechError.noSpeech
        }
        let takesStore = takes
        let recording = try await Task.detached(priority: .userInitiated) {
            try takesStore.recording(take.id)
        }.value
        let targetFeature = take.feature
        let language = VoiceSession.speechLanguage(for: snapshot, feature: targetFeature)
        let languageHints = VoiceSession.speechLanguageHints(for: snapshot)
        let prompt = VoiceSession.speechPrompt(for: snapshot, resolvedLanguage: language)
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("recordings")
        let engine = SessionEnvironment.speechEngine(core: core, scratch: scratch)(snapshot, keys)
        let asrStart = ContinuousClock.now
        let speechText: String
        do {
            speechText = try await engine.transcribe(SpeechInput(recording: recording, language: language, languageHints: languageHints, terms: snapshot.activeTerms, prompt: prompt))
        } catch {
            let problem: SessionProblem = (error as? SpeechError == .noSpeech)
                ? .noSpeech
                : .other(error.localizedDescription)
            try? takes.mark(take.id, .failed, feature: take.feature, source: take.source, turns: take.turns, problem: problem)
            unsent = takes.takes()
            throw error
        }
        let asrMs = Int(asrStart.duration(to: ContinuousClock.now).components.seconds * 1000
                        + asrStart.duration(to: ContinuousClock.now).components.attoseconds / 1_000_000_000_000_000)
        let request = VoiceSession.request(
            feature: targetFeature,
            speech: speechText,
            source: take.source,
            turns: take.turns,
            settings: snapshot,
            keys: keys
        )
        let llmStart = ContinuousClock.now
        let answer = try await core.process(request)
        let llmMs = Int(llmStart.duration(to: ContinuousClock.now).components.seconds * 1000
                        + llmStart.duration(to: ContinuousClock.now).components.attoseconds / 1_000_000_000_000_000)
        let speechLabel: String = {
            if snapshot.speech.engine == .onDevice {
                return snapshot.speech.effectiveLocalModel == .qwen3ASR17BANE ? "Qwen3-ASR 1.7B (ANE)" : "Apple Speech"
            }
            let label = snapshot.activeSpeechProfile.label.trimmingCharacters(in: .whitespacesAndNewlines)
            return label.isEmpty ? snapshot.speech.preset : label
        }()
        let llmLabel: String = {
            let label = snapshot.activeLanguageModelProfile.label.trimmingCharacters(in: .whitespacesAndNewlines)
            return label.isEmpty ? snapshot.languageModel.preset : label
        }()
        let aneRun = (snapshot.speech.engine == .onDevice && snapshot.speech.effectiveLocalModel == .qwen3ASR17BANE)
            ? Qwen3ASRANESpeechEngine.shared.latestRunSummary()
            : nil
        let metrics = HistoryPerformanceMetrics(
            totalMs: asrMs + llmMs,
            asrMs: asrMs,
            llmMs: llmMs,
            speechEngine: speechLabel,
            llmProvider: llmLabel,
            path: "retry",
            tokPerSec: aneRun?.tokPerSec,
            rtf: aneRun?.rtf,
            ttftMs: aneRun?.ttftMs,
            chunks: aneRun?.chunks
        )
        try? takes.mark(take.id, .archived, feature: take.feature, source: take.source, turns: take.turns, problem: nil)
        let audioID: UUID? = take.id
        dictation?.forget(take.id)
        let entry = HistoryEntry(
            date: take.date,
            feature: targetFeature,
            speech: speechText,
            source: take.source,
            result: answer.text,
            title: answer.title ?? "",
            warning: answer.degraded == true ? (answer.warning ?? "") : "",
            seconds: take.seconds,
            audioID: audioID,
            metrics: metrics
        )
        _ = try? historyStore.add(entry)
        refreshHistoryState(resetPagination: false)
        unsent = takes.takes()
        return entry
    }

    /// Re-transcribes multiple selected history entries concurrently (bounded parallelism)
    /// using the current ASR + LLM models. Entries without saved audio are skipped gracefully.
    public func batchRetranscribeHistory(
        _ entries: [HistoryEntry],
        maxConcurrency: Int = 4,
        onProgress: @escaping @MainActor (Int, Int) -> Void = { _, _ in }
    ) async -> BatchHistoryResult {
        await batchRetranscribeSelection(
            entries: entries,
            unsentTakes: [],
            maxConcurrency: maxConcurrency,
            onProgress: onProgress
        )
    }

    /// Re-transcribes a mixed selection of unsent/cancelled takes and saved history entries
    /// in parallel (bounded concurrency) through the current speech & language models.
    public func batchRetranscribeSelection(
        entries: [HistoryEntry],
        unsentTakes: [Take],
        maxConcurrency: Int = 4,
        onProgress: @escaping @MainActor (Int, Int) -> Void = { _, _ in }
    ) async -> BatchHistoryResult {
        enum Item {
            case unsent(Take)
            case history(HistoryEntry)
        }
        enum Outcome {
            case succeeded
            case skipped
            case failed(String)
            case cancelled
        }

        let work: [Item] = unsentTakes.map(Item.unsent) + entries.map(Item.history)
        let total = work.count
        guard total > 0 else {
            return BatchHistoryResult(total: 0, succeeded: 0, skipped: 0, failed: 0, firstError: nil)
        }

        let snapshot = settings
        let limit = max(1, min(maxConcurrency, total))
        var succeeded = 0
        var skipped = 0
        var failed = 0
        var firstError: String?
        var completed = 0
        var nextIndex = 0
        onProgress(1, total)

        await withTaskGroup(of: Outcome.self) { group in
            func enqueueNext() {
                guard nextIndex < total, !Task.isCancelled else { return }
                let item = work[nextIndex]
                nextIndex += 1
                group.addTask { @MainActor [weak self] in
                    guard let self, !Task.isCancelled else { return .cancelled }
                    switch item {
                    case .unsent(let take):
                        guard self.hasAudio(for: take) else { return .skipped }
                        do {
                            _ = try await self.retranscribeUnsentTake(take, snapshot: snapshot)
                            return .succeeded
                        } catch is CancellationError {
                            return .cancelled
                        } catch {
                            let msg = error.localizedDescription.isEmpty ? L("Transcription failed.") : error.localizedDescription
                            return .failed(msg)
                        }
                    case .history(let entry):
                        guard self.hasAudio(for: entry) else { return .skipped }
                        do {
                            _ = try await self.retranscribeHistory(entry)
                            return .succeeded
                        } catch is CancellationError {
                            return .cancelled
                        } catch {
                            let msg = error.localizedDescription.isEmpty ? L("Transcription failed.") : error.localizedDescription
                            return .failed(msg)
                        }
                    }
                }
            }

            for _ in 0..<limit {
                enqueueNext()
            }

            for await outcome in group {
                switch outcome {
                case .succeeded:
                    succeeded += 1
                case .skipped:
                    skipped += 1
                case .failed(let message):
                    failed += 1
                    if firstError == nil { firstError = message }
                case .cancelled:
                    break
                }
                completed += 1
                if completed < total {
                    onProgress(completed + 1, total)
                }
                enqueueNext()
            }
        }

        return BatchHistoryResult(total: total, succeeded: succeeded, skipped: skipped, failed: failed, firstError: firstError)
    }

    /// Re-processes multiple selected history entries in parallel (bounded concurrency) through the current LLM.
    public func batchReprocessHistoryText(
        _ entries: [HistoryEntry],
        maxConcurrency: Int = 4,
        onProgress: @escaping @MainActor (Int, Int) -> Void = { _, _ in }
    ) async -> BatchHistoryResult {
        enum Outcome {
            case succeeded
            case skipped
            case failed(String)
            case cancelled
        }

        let total = entries.count
        guard total > 0 else {
            return BatchHistoryResult(total: 0, succeeded: 0, skipped: 0, failed: 0, firstError: nil)
        }

        let limit = max(1, min(maxConcurrency, total))
        var succeeded = 0
        var skipped = 0
        var failed = 0
        var firstError: String?
        var completed = 0
        var nextIndex = 0
        onProgress(1, total)

        await withTaskGroup(of: Outcome.self) { group in
            func enqueueNext() {
                guard nextIndex < total, !Task.isCancelled else { return }
                let entry = entries[nextIndex]
                nextIndex += 1
                group.addTask { @MainActor [weak self] in
                    guard let self, !Task.isCancelled else { return .cancelled }
                    if entry.speech.isEmpty && entry.result.isEmpty {
                        return .skipped
                    }
                    do {
                        _ = try await self.reprocessHistoryText(entry)
                        return .succeeded
                    } catch is CancellationError {
                        return .cancelled
                    } catch {
                        return .failed(error.localizedDescription)
                    }
                }
            }

            for _ in 0..<limit {
                enqueueNext()
            }

            for await outcome in group {
                switch outcome {
                case .succeeded:
                    succeeded += 1
                case .skipped:
                    skipped += 1
                case .failed(let message):
                    failed += 1
                    if firstError == nil { firstError = message }
                case .cancelled:
                    break
                }
                completed += 1
                if completed < total {
                    onProgress(completed + 1, total)
                }
                enqueueNext()
            }
        }

        return BatchHistoryResult(total: total, succeeded: succeeded, skipped: skipped, failed: failed, firstError: firstError)
    }

    private func reprocessHistory(
        _ entry: HistoryEntry,
        speech: String,
        feature: Feature,
        snapshot: AppSettings,
        asrMs: Int? = nil
    ) async throws -> HistoryEntry {
        let request = VoiceSession.request(
            feature: feature,
            speech: speech,
            source: entry.source,
            turns: [],
            settings: snapshot,
            keys: keys
        )
        let llmStart = ContinuousClock.now
        let answer = try await core.process(request)
        let llmMs = Int(llmStart.duration(to: ContinuousClock.now).components.seconds * 1000
                        + llmStart.duration(to: ContinuousClock.now).components.attoseconds / 1_000_000_000_000_000)
        let speechLabel: String = {
            if snapshot.speech.engine == .onDevice {
                return snapshot.speech.effectiveLocalModel == .qwen3ASR17BANE ? "Qwen3-ASR 1.7B (ANE)" : "Apple Speech"
            }
            let label = snapshot.activeSpeechProfile.label.trimmingCharacters(in: .whitespacesAndNewlines)
            return label.isEmpty ? snapshot.speech.preset : label
        }()
        let llmLabel: String = {
            let label = snapshot.activeLanguageModelProfile.label.trimmingCharacters(in: .whitespacesAndNewlines)
            return label.isEmpty ? snapshot.languageModel.preset : label
        }()
        let aneRun = (asrMs != nil && snapshot.speech.engine == .onDevice && snapshot.speech.effectiveLocalModel == .qwen3ASR17BANE)
            ? Qwen3ASRANESpeechEngine.shared.latestRunSummary()
            : nil
        let metrics = HistoryPerformanceMetrics(
            totalMs: (asrMs ?? 0) + llmMs,
            asrMs: asrMs,
            llmMs: llmMs,
            speechEngine: asrMs != nil ? speechLabel : entry.metrics?.speechEngine,
            llmProvider: llmLabel,
            path: asrMs != nil ? "rerun" : "llm_rerun",
            tokPerSec: aneRun?.tokPerSec,
            rtf: aneRun?.rtf,
            ttftMs: aneRun?.ttftMs,
            chunks: aneRun?.chunks
        )
        var updated = entry
        updated.feature = feature
        updated.speech = speech
        updated.result = answer.text
        updated.title = answer.title ?? ""
        updated.warning = answer.degraded == true ? (answer.warning ?? "") : ""
        updated.metrics = metrics
        _ = try? historyStore.replace(updated)
        refreshHistoryState(resetPagination: false)
        return updated
    }

    var preset: Preset? {
        let canonical = SavedProviderProfile.canonicalPreset(for: settings.languageModel.preset)
        return presets.first { $0.id == settings.languageModel.preset }
            ?? presets.first { $0.id == canonical }
    }

    var speechPreset: SpeechPreset? {
        let canonical = SavedProviderProfile.canonicalPreset(for: settings.speech.preset)
        return speechPresets.first { $0.id == settings.speech.preset }
            ?? speechPresets.first { $0.id == canonical }
    }

    public var speechContextCapability: SpeechContextCapability {
        SpeechContextCapability.resolve(
            engine: settings.speech.engine,
            localModel: settings.speech.effectiveLocalModel,
            preset: speechPreset
        )
    }

    @discardableResult
    public func selectLocalSpeechModel(
        _ modelID: LocalSpeechModelID,
        capability: Qwen3ASRANEDeviceCapability = Qwen3ASRANEModelStore.deviceCapability()
    ) -> Bool {
        if modelID == .qwen3ASR17BANE && !capability.isAllowed {
            return false
        }
        settings.speech.engine = .onDevice
        settings.speech.localModel = modelID
        return true
    }

    public func selectSpeechPreset(_ preset: String) {
        _ = settings.selectSpeechPreset(preset)
    }

    public func selectSpeechService(id: String) {
        _ = settings.selectSpeechService(id: id)
    }

    @discardableResult
    public func addCustomSpeechService(
        label: String = "",
        endpoint: String = "",
        model: String = "",
        appID: String = ""
    ) -> SavedProviderProfile {
        settings.addCustomSpeechService(label: label, endpoint: endpoint, model: model, appID: appID)
    }

    /// Explicitly creates, saves, stores Keychain credentials for, and activates a new speech service
    /// from the Add Service modal sheet (never auto-mutates on tap before Save).
    @discardableResult
    public func saveNewSpeechService(
        presetID: String,
        label: String,
        endpoint: String,
        model: String,
        appID: String,
        apiKey: String
    ) -> SavedProviderProfile {
        let trimmedLabel = label.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedEndpoint = endpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedModel = model.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedAppID = appID.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)

        let profile: SavedProviderProfile
        if SavedProviderProfile.isCustomID(presetID) || presetID == "custom" {
            profile = settings.addCustomSpeechService(
                label: trimmedLabel,
                endpoint: trimmedEndpoint,
                model: trimmedModel,
                appID: trimmedAppID
            )
        } else {
            let created = SavedProviderProfile(
                id: presetID,
                preset: presetID,
                label: trimmedLabel,
                endpoint: trimmedEndpoint,
                model: trimmedModel,
                appID: trimmedAppID
            )
            settings.upsertSavedSpeechService(created, activate: true)
            profile = created
        }
        if !trimmedKey.isEmpty {
            _ = saveKey(trimmedKey, for: KeyAccount.speech(profile.id))
        }
        saveNow()
        return profile
    }

    public func removeSavedSpeechService(id: String) {
        _ = settings.removeSavedSpeechService(id: id)
    }

    public func syncCurrentSpeechProfile() {
        settings.syncCurrentSpeechToSaved()
    }

    public func updateActiveSpeechLabel(_ label: String) {
        var profile = settings.activeSpeechProfile
        profile.label = label
        settings.upsertSavedSpeechService(profile, activate: false)
    }

    public func selectLanguageModelPreset(_ preset: String) {
        _ = settings.selectLanguageModelPreset(preset)
    }

    public func selectLanguageModel(id: String) {
        _ = settings.selectLanguageModel(id: id)
    }

    @discardableResult
    public func addCustomLanguageModel(
        label: String = "",
        baseURL: String = "",
        model: String = ""
    ) -> SavedProviderProfile {
        settings.addCustomLanguageModel(label: label, baseURL: baseURL, model: model)
    }

    /// Explicitly creates, saves, stores Keychain credentials for, and activates a new language model
    /// from the Add Service modal sheet (never auto-mutates on tap before Save).
    @discardableResult
    public func saveNewLanguageModel(
        presetID: String,
        label: String,
        baseURL: String,
        model: String,
        apiKey: String
    ) -> SavedProviderProfile {
        let trimmedLabel = label.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedURL = baseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedModel = model.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)

        let profile: SavedProviderProfile
        if SavedProviderProfile.isCustomID(presetID) || presetID == "custom" {
            profile = settings.addCustomLanguageModel(
                label: trimmedLabel,
                baseURL: trimmedURL,
                model: trimmedModel
            )
        } else {
            let created = SavedProviderProfile(
                id: presetID,
                preset: presetID,
                label: trimmedLabel,
                endpoint: trimmedURL,
                model: trimmedModel
            )
            settings.upsertSavedLanguageModel(created, activate: true)
            profile = created
        }
        if !trimmedKey.isEmpty {
            _ = saveKey(trimmedKey, for: KeyAccount.languageModel(profile.id))
        }
        saveNow()
        return profile
    }

    public func removeSavedLanguageModel(id: String) {
        _ = settings.removeSavedLanguageModel(id: id)
    }

    public func syncCurrentLanguageModelProfile() {
        settings.syncCurrentLanguageModelToSaved()
    }

    public func updateActiveLanguageModelLabel(_ label: String) {
        var profile = settings.activeLanguageModelProfile
        profile.label = label
        settings.upsertSavedLanguageModel(profile, activate: false)
    }

    public func displayName(forSpeechProfile profile: SavedProviderProfile) -> String {
        let customLabel = profile.label.trimmingCharacters(in: .whitespacesAndNewlines)
        if !customLabel.isEmpty { return customLabel }
        if let preset = speechPresets.first(where: { $0.id == profile.id || $0.id == profile.preset }), !preset.name.isEmpty {
            if SavedProviderProfile.isCustomID(profile.id) && profile.id != "custom" {
                let suffix = profile.id.replacingOccurrences(of: "custom-", with: "")
                return "\(preset.name) #\(suffix)"
            }
            return preset.name
        }
        return profile.id.isEmpty ? L("Remote speech service") : profile.id
    }

    public func displayName(forLanguageModelProfile profile: SavedProviderProfile) -> String {
        let customLabel = profile.label.trimmingCharacters(in: .whitespacesAndNewlines)
        if !customLabel.isEmpty { return customLabel }
        if let preset = presets.first(where: { $0.id == profile.id || $0.id == profile.preset }), !preset.name.isEmpty {
            if SavedProviderProfile.isCustomID(profile.id) && profile.id != "custom" {
                let suffix = profile.id.replacingOccurrences(of: "custom-", with: "")
                return "\(preset.name) #\(suffix)"
            }
            return preset.name
        }
        return profile.id.isEmpty ? L("Language models") : profile.id
    }

    /// Snapshot of currently configured dictionary terms for duplicate-aware edit detection.
    public var knownDictionaryTerms: [KnownDictionaryTerm] {
        settings.dictionary.terms.map { KnownDictionaryTerm(term: $0.term, aliases: $0.aliases) }
    }

    /// Saves a user-confirmed edit-to-dictionary suggestion into `settings.dictionary.terms`,
    /// merging new aliases onto an existing term (case-insensitively) or appending a new entry.
    public func learnDictionarySuggestion(_ suggestion: DictionarySuggestion) {
        let term = suggestion.term.trimmingCharacters(in: .whitespacesAndNewlines)
        let alias = suggestion.alias.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !term.isEmpty else { return }

        var updated = settings
        if !updated.dictionary.enabled {
            updated.dictionary.enabled = true
        }
        let includeAlias = !alias.isEmpty && alias.caseInsensitiveCompare(term) != .orderedSame
        if let idx = updated.dictionary.terms.firstIndex(where: { $0.term.caseInsensitiveCompare(term) == .orderedSame }) {
            updated.dictionary.terms[idx].term = term
            if includeAlias,
               !updated.dictionary.terms[idx].aliases.contains(where: { $0.caseInsensitiveCompare(alias) == .orderedSame }) {
                updated.dictionary.terms[idx].aliases.append(alias)
            }
        } else {
            updated.dictionary.terms.append(Term(term: term, aliases: includeAlias ? [alias] : []))
        }
        settings = updated
        saveNow()
        channel?.clearDeferredCorrection(term: term)
        syncKnownDictionaryTerms()
    }

    /// Evaluates an inline Voice-screen edit with the same 3-tier dictionary filter
    /// and App Group repeat-memory used by the keyboard extension.
    public func evaluateEditedTranscript(original: String, edited: String) -> DictionarySuggestion? {
        let decision = DictionaryLearner.evaluateCorrection(
            original: original,
            edited: edited,
            knownTerms: knownDictionaryTerms,
            priorRepeatCount: { [weak self] key in
                self?.channel?.correctionCount(for: key) ?? 0
            }
        )
        switch decision {
        case .suggest(let suggestion):
            return suggestion
        case .deferUntilRepeated(let suggestion):
            channel?.recordDeferredCorrection(term: suggestion.term)
            return nil
        case .ignore:
            return nil
        }
    }

    /// Updates the current Voice screen result after inline user editing and keeps the
    /// matching newest history entry in sync.
    public func applyEditedSessionResult(_ edited: String, previous: String) {
        let trimmed = edited.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed != previous else { return }
        session.updateResult(trimmed)
        if var latest = recentHistory.first, latest.result == previous {
            latest.result = trimmed
            _ = try? historyStore.replace(latest)
            refreshHistoryState(resetPagination: false)
        }
    }

    /// Drains any dictionary suggestions queued by the keyboard extension while the app was inactive.
    public func ingestPendingLearnedTerms() {
        guard let items = channel?.drainLearnedTerms(), !items.isEmpty else { return }
        ingestLearnedTerms(items)
    }

    /// Drains any completed or interrupted in-keyboard dictations queued in the shared App Group into History,
    /// and promotes any orphaned `.recording` takes to `.interrupted` so locked-screen recordings are never hidden.
    public func ingestPendingKeyboardHistory(rescueInterrupted: Bool = false) {
        let activeID = session.activeTakeID ?? dictation?.activeTakeID
        takes.recoverStaleRecordings(excluding: activeID)
        let refreshedUnsent = takes.takes()
        if refreshedUnsent != unsent {
            unsent = refreshedUnsent
        }
        guard let items = channel?.drainPendingHistory(rescueInterrupted: rescueInterrupted), !items.isEmpty else { return }
        ingestKeyboardHistory(items)
    }

    private func ingestKeyboardHistory(_ items: [(item: PendingKeyboardHistoryItem, pcm16: Data?)]) {
        guard !items.isEmpty else { return }
        let ordered = items.sorted { $0.item.date < $1.item.date }
        var newHistoryEntries: [HistoryEntry] = []
        var addedFailed = false
        var latestKeyboardPCM: Data?
        for entry in ordered {
            let feature: Feature = entry.item.feature == .translate ? .translate : .transcribe
            if let pcm = entry.pcm16, !pcm.isEmpty {
                latestKeyboardPCM = pcm
            }
            if let failedErr = entry.item.failedError, !failedErr.isEmpty {
                if let pcm = entry.pcm16, !pcm.isEmpty {
                    _ = try? takes.savePCM16(
                        pcm,
                        feature: feature,
                        status: .failed,
                        date: entry.item.date,
                        problem: .other(failedErr)
                    )
                    addedFailed = true
                }
                continue
            }
            var audioID: UUID?
            if let pcm = entry.pcm16, !pcm.isEmpty {
                audioID = try? takes.archivePCM16(pcm, feature: feature, date: entry.item.date)
            }
            newHistoryEntries.append(HistoryEntry(
                id: entry.item.id,
                date: entry.item.date,
                feature: feature,
                speech: entry.item.speech,
                result: entry.item.result,
                warning: entry.item.warning,
                seconds: entry.item.seconds,
                audioID: audioID,
                noiseFloorDB: entry.item.noiseFloorDB,
                speechLevelDB: entry.item.speechLevelDB
            ))
        }
        if let latestKeyboardPCM {
            DiagnosticsLog.shared.saveRawAudioSnapshot(pcm16: latestKeyboardPCM)
        }
        if !newHistoryEntries.isEmpty {
            _ = try? historyStore.addAll(newHistoryEntries)
            refreshHistoryState(resetPagination: false)
        }
        if addedFailed {
            unsent = takes.takes()
        }
    }

    private func ingestLearnedTerms(_ items: [DictionarySuggestion]) {
        for item in items {
            learnDictionarySuggestion(item)
        }
    }

    private func syncKnownDictionaryTerms() {
        channel?.setKnownTerms(knownDictionaryTerms)
    }

    /// Returns the exact shared Go `internal/compose` system prompts for the current settings
    /// (used both by Developer Options inspection and by in-keyboard prompt sync).
    public func loadDefaultComposePrompts() async -> ComposePromptsResult {
        let req = ComposePromptsRequest(
            mainLanguage: settings.mainLanguage(),
            otherLanguages: settings.general.otherLanguages,
            transcribeCleanup: settings.transcribe.cleanup,
            transcribeStructure: settings.transcribe.structure,
            transcribePrompt: settings.transcribe.prompt,
            translateCleanup: settings.translate.cleanup,
            translateTarget: settings.translate.targetLanguage,
            translatePrompt: settings.translate.prompt,
            notes: settings.activeNotes,
            terms: settings.activeTerms
        )
        return (try? await core.composePrompts(req)) ?? ComposePromptsResult()
    }

    /// True when the container app should hold a background `DictationHost` audio session.
    /// When the experimental in-keyboard mic is enabled and supported by the active speech
    /// provider, the keyboard captures audio directly inside its WebKit process, so holding
    /// a competing `VoiceProcessingIO` `AVAudioEngine` in the main app is both unnecessary
    /// and causes CoreAudio/WebKit hardware contention on iOS.
    var shouldHoldBackgroundDictationHost: Bool {
        guard settings.keyboard.ready else { return false }
        return !experimentalMicSupportsStandaloneCapture
    }

    /// True when the active remote speech service supports standalone in-keyboard recording
    /// (independent of whether the user has turned the experimental toggle on yet).
    public var canSupportInKeyboardMic: Bool {
        guard settings.speech.engine == .remote else { return false }
        let sp = speechPreset
        let resolvedEndpoint = settings.speech.endpoint.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? (sp?.endpoint ?? (settings.speech.preset == "openai" ? "https://api.openai.com/v1/audio/transcriptions" : ""))
            : settings.speech.endpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        let probe = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: settings.speech.engine.rawValue,
            speechPreset: settings.speech.preset,
            speechEndpoint: resolvedEndpoint
        )
        return probe.supportsStandaloneCapture
    }

    /// True when the user should see the one-time lightweight prompt offering experimental
    /// in-keyboard recording (shown in Onboarding or on Home for existing users).
    public var shouldShowInKeyboardMicPrompt: Bool {
        !settings.developer.experimentalInKeyboardMic
            && !settings.keyboard.inKeyboardMicPromptDismissed
            && canSupportInKeyboardMic
    }

    /// Accepts the lightweight prompt: enables experimental in-keyboard recording and
    /// remembers the choice so the prompt is not shown again.
    public func enableExperimentalInKeyboardMicFromPrompt() {
        var next = settings
        next.developer.experimentalInKeyboardMic = true
        next.keyboard.inKeyboardMicPromptDismissed = true
        settings = next
        saveNow()
    }

    /// Dismisses the lightweight prompt while keeping the default main-app mic path.
    public func dismissInKeyboardMicPrompt() {
        guard !settings.keyboard.inKeyboardMicPromptDismissed else { return }
        settings.keyboard.inKeyboardMicPromptDismissed = true
        saveNow()
    }

    /// Available newer release from the latest successful update check, if any.
    public var availableAppUpdate: AppUpdateChannelRelease? {
        appUpdateState.availability?.availableRelease
    }

    /// Distribution channel for `availableAppUpdate` (`.testFlight` or `.appStore`).
    public var availableAppUpdateChannel: AppDistributionChannel? {
        appUpdateState.availability?.channel
    }

    /// True when the non-intrusive Voice home update card should be shown.
    /// Never interrupts active recording or transcribing.
    public var shouldShowUpdateBanner: Bool {
        session.state == .idle && (appUpdateState.availability?.shouldShowBanner == true)
    }

    /// Throttled silent update check triggered when the Main App enters foreground.
    /// Offline or transient network failures are ignored silently.
    public func checkForAppUpdatesIfNeeded(now: Date = Date()) async {
        let dismissed = defaults.object(forKey: AppUpdateChecker.dismissedBuildDefaultsKey) as? Int
        let result = await updateChecker.check(manual: false, now: now, dismissedBuild: dismissed)
        switch result {
        case .checked(let availability, let checkedAt):
            defaults.set(checkedAt, forKey: AppUpdateChecker.lastCheckedDefaultsKey)
            syncUpdateHintStore(availability: availability, checkedAt: checkedAt)
            appUpdateState = result
        case .idle, .checking, .failed:
            break
        }
    }

    /// Explicit user-triggered update check from Settings → About (bypasses throttle).
    public func checkForAppUpdatesNow(now: Date = Date(), presentSheetIfAvailable: Bool = true) async {
        appUpdateState = .checking
        let dismissed = defaults.object(forKey: AppUpdateChecker.dismissedBuildDefaultsKey) as? Int
        let result = await updateChecker.check(manual: true, now: now, dismissedBuild: dismissed)
        appUpdateState = result
        if case .checked(let availability, let checkedAt) = result {
            defaults.set(checkedAt, forKey: AppUpdateChecker.lastCheckedDefaultsKey)
            syncUpdateHintStore(availability: availability, checkedAt: checkedAt)
            if presentSheetIfAvailable && availability.availableRelease != nil {
                showAppUpdateSheet = true
            }
        }
    }

    /// Snoozes the Home update card for the currently offered build number until a newer build ships.
    public func dismissAppUpdateBanner() {
        guard let build = availableAppUpdate?.latestBuild else {
            showAppUpdateSheet = false
            return
        }
        defaults.set(build, forKey: AppUpdateChecker.dismissedBuildDefaultsKey)
        updateHintStore?.recordDismissed(build: build)
        showAppUpdateSheet = false
        Task { [weak self] in
            guard let self else { return }
            if let updated = await self.updateChecker.reevaluate(dismissedBuild: build) {
                self.appUpdateState = updated
            }
        }
    }

    private func syncUpdateHintStore(availability: AppUpdateAvailability, checkedAt: Date) {
        guard let updateHintStore else { return }
        switch availability {
        case .upToDate:
            updateHintStore.recordCheck(latestBuild: 0, minSupportedBuild: 0, checkedAt: checkedAt)
        case .updateAvailable(let release, _, _, _):
            updateHintStore.recordCheck(
                latestBuild: release.latestBuild,
                minSupportedBuild: release.minSupportedBuild,
                checkedAt: checkedAt
            )
        }
    }

    /// True when experimental in-keyboard mic is enabled and the current speech configuration
    /// supports standalone capture directly from the keyboard extension.
    var experimentalMicSupportsStandaloneCapture: Bool {
        settings.developer.experimentalInKeyboardMic && canSupportInKeyboardMic
    }

    private func reconcileBackgroundDictationHost() {
        if shouldHoldBackgroundDictationHost {
            Task { await self.dictation?.activate() }
        } else {
            dictation?.end()
        }
    }

    /// Syncs the non-secret Developer Option snapshot (including pre-rendered Go
    /// `internal/compose` system prompts) for optional experimental in-keyboard capture.
    /// API keys stay strictly in shared Keychain.
    func syncExperimentalKeyboardMicConfig() {
        guard let channel else { return }
        let sp = speechPreset
        let lp = preset
        let resolvedSpeechEndpoint = settings.speech.endpoint.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? (sp?.endpoint ?? (settings.speech.preset == "openai" ? "https://api.openai.com/v1/audio/transcriptions" : ""))
            : settings.speech.endpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolvedSpeechModel = settings.speech.model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? (sp?.defaultModel ?? (settings.speech.preset == "openai" ? "gpt-4o-mini-transcribe" : ""))
            : settings.speech.model.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolvedLLMBase = settings.languageModel.baseURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? (lp?.baseURL ?? (settings.languageModel.preset == "openai" ? "https://api.openai.com/v1" : ""))
            : settings.languageModel.baseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolvedLLMModel = settings.languageModel.model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? (lp?.defaultModel ?? (settings.languageModel.preset == "openai" ? "gpt-4.1-mini" : ""))
            : settings.languageModel.model.trimmingCharacters(in: .whitespacesAndNewlines)
        let speechLang: String? = settings.general.otherLanguages.isEmpty ? settings.mainLanguage() : nil
        let terms = settings.activeTerms.map(\.term)
        let aliases = settings.activeTerms.compactMap { entry -> DictionaryAliasEntry? in
            let cleaned = entry.aliases.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
            return cleaned.isEmpty ? nil : DictionaryAliasEntry(term: entry.term, aliases: cleaned)
        }
        let transcribeOverride = settings.developer.transcribeSystemPromptOverride.trimmingCharacters(in: .whitespacesAndNewlines)
        let translateOverride = settings.developer.translateSystemPromptOverride.trimmingCharacters(in: .whitespacesAndNewlines)
        let existing = channel.experimentalMicConfig()

        let cfg = ExperimentalKeyboardMicConfig(
            enabled: settings.developer.experimentalInKeyboardMic,
            speechEngine: settings.speech.engine.rawValue,
            speechPreset: settings.speech.preset,
            speechEndpoint: resolvedSpeechEndpoint,
            speechModel: resolvedSpeechModel,
            speechKeyAccount: KeyAccount.speech(settings.speech.preset),
            speechKeyOptional: sp?.keyOptional ?? false,
            speechLanguage: speechLang,
            llmPreset: settings.languageModel.preset,
            llmBaseURL: resolvedLLMBase,
            llmModel: resolvedLLMModel,
            llmKeyAccount: KeyAccount.languageModel(settings.languageModel.preset),
            llmKeyOptional: lp?.keyOptional ?? false,
            transcribeCleanup: settings.transcribe.cleanup,
            transcribeStructure: settings.transcribe.structure,
            transcribePrompt: settings.transcribe.prompt,
            transcribeOmitTrailingPeriod: settings.transcribe.omitTrailingPeriod,
            transcribeChineseSpacing: settings.transcribe.chineseSpacing.rawValue,
            translateCleanup: settings.translate.cleanup,
            translateTargetLanguage: settings.translate.targetLanguage,
            translatePrompt: settings.translate.prompt,
            mainLanguage: settings.mainLanguage(),
            otherLanguages: settings.general.otherLanguages,
            dictionaryTerms: terms,
            dictionaryAliases: aliases,
            dictionaryNotes: settings.activeNotes ?? "",
            liveStreamingEnabled: settings.developer.liveStreamingEnabled,
            speculativeHeadStartEnabled: settings.developer.speculativeHeadStartEnabled,
            predictedOutputsEnabled: settings.developer.predictedOutputsEnabled,
            archiveAudio: true,
            includeDiagnosticsText: DiagnosticsLog.shared.currentConfig().enabled && DiagnosticsLog.shared.currentConfig().includeTextContent,
            transcribeSystemPromptZH: transcribeOverride.isEmpty ? (existing?.transcribeSystemPromptZH ?? "") : transcribeOverride,
            transcribeSystemPromptEN: transcribeOverride.isEmpty ? (existing?.transcribeSystemPromptEN ?? "") : transcribeOverride,
            translateSystemPromptZH: translateOverride.isEmpty ? (existing?.translateSystemPromptZH ?? "") : translateOverride,
            translateSystemPromptEN: translateOverride.isEmpty ? (existing?.translateSystemPromptEN ?? "") : translateOverride,
            asrPlan: existing?.asrPlan
        )
        try? channel.setExperimentalMicConfig(cfg)

        // Refresh exact Go-rendered prompts + declarative ResolvedASRPlan asynchronously
        // (<1 ms local cgo calls) so the zero-Go keyboard stays 100% byte-for-byte identical
        // to desktop/Route A templates and wire protocols.
        let snapshotCfg = cfg
        let planRequest: SpeechPlanRequest? = settings.speech.engine == .remote
            ? SpeechPlanRequest(
                preset: SavedProviderProfile.canonicalPreset(for: settings.speech.preset),
                endpoint: resolvedSpeechEndpoint,
                model: resolvedSpeechModel,
                appID: settings.speech.appID.isEmpty ? nil : settings.speech.appID,
                language: speechLang,
                languageHints: VoiceSession.speechLanguageHints(for: settings),
                prompt: VoiceSession.speechPrompt(for: settings, resolvedLanguage: speechLang),
                terms: settings.activeTerms
            )
            : nil
        Task { [weak self] in
            guard let self else { return }
            let rendered = await self.loadDefaultComposePrompts()
            let resolvedPlan: ResolvedASRPlan?
            if let planRequest {
                resolvedPlan = try? await self.core.resolveASRPlan(planRequest)
            } else {
                resolvedPlan = nil
            }
            let hasPrompts = !rendered.transcribeZH.isEmpty || !rendered.transcribeEN.isEmpty
            guard hasPrompts || resolvedPlan != nil else { return }
            var updated = snapshotCfg
            if hasPrompts {
                if transcribeOverride.isEmpty {
                    updated.transcribeSystemPromptZH = rendered.transcribeZH
                    updated.transcribeSystemPromptEN = rendered.transcribeEN
                }
                if translateOverride.isEmpty {
                    updated.translateSystemPromptZH = rendered.translateZH
                    updated.translateSystemPromptEN = rendered.translateEN
                }
            }
            if let resolvedPlan {
                updated.asrPlan = resolvedPlan
            }
            try? channel.setExperimentalMicConfig(updated)
        }
    }

    /// Short display label for the currently selected language model service.
    var llmDisplayName: String {
        let activeLabel = settings.activeLanguageModelProfile.label.trimmingCharacters(in: .whitespacesAndNewlines)
        if !activeLabel.isEmpty { return activeLabel }
        if let name = preset?.name, !name.isEmpty {
            if SavedProviderProfile.isCustomID(settings.languageModel.preset) && settings.languageModel.preset != "custom" {
                let suffix = settings.languageModel.preset.replacingOccurrences(of: "custom-", with: "")
                return "\(name) #\(suffix)"
            }
            return name
        }
        let raw = settings.languageModel.preset
        return raw.isEmpty ? "OpenAI" : raw.prefix(1).uppercased() + raw.dropFirst()
    }

    /// True when the active language model either needs no key or has one saved in Keychain.
    var llmReady: Bool {
        if preset?.keyOptional == true { return true }
        let key = keys.key(KeyAccount.languageModel(settings.languageModel.preset)) ?? ""
        return !key.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    /// Short display label for the currently selected speech recognition engine.
    var speechDisplayName: String {
        switch settings.speech.engine {
        case .onDevice:
            switch settings.speech.effectiveLocalModel {
            case .appleSpeech:
                return L("Apple Speech")
            case .qwen3ASR17BANE:
                return L("Qwen3-ASR 1.7B (ANE)")
            }
        case .localANE:
            return L("Qwen3-ASR 1.7B (ANE)")
        case .remote:
            let activeLabel = settings.activeSpeechProfile.label.trimmingCharacters(in: .whitespacesAndNewlines)
            if !activeLabel.isEmpty { return activeLabel }
            if let name = speechPreset?.name, !name.isEmpty {
                if SavedProviderProfile.isCustomID(settings.speech.preset) && settings.speech.preset != "custom" {
                    let suffix = settings.speech.preset.replacingOccurrences(of: "custom-", with: "")
                    return "\(name) #\(suffix)"
                }
                return name
            }
            let raw = settings.speech.preset
            return raw.isEmpty ? L("Remote speech service") : raw.prefix(1).uppercased() + raw.dropFirst()
        }
    }

    /// True while the background keyboard dictation host is holding the microphone.
    var keyboardActive: Bool {
        dictation?.active == true
    }

    /// Honest trailing status label for Settings -> Voxt keyboard reflecting the active capture route.
    public var keyboardSettingsStatusLabel: String {
        if canSupportInKeyboardMic && settings.developer.experimentalInKeyboardMic {
            return L("In-keyboard mic")
        }
        if keyboardActive || settings.keyboard.ready {
            return L("Background mic")
        }
        return L("Off")
    }

    /// Active status dot indicator for Settings -> Voxt keyboard.
    public var keyboardSettingsStatusActive: Bool? {
        if canSupportInKeyboardMic && settings.developer.experimentalInKeyboardMic {
            return true
        }
        if keyboardActive {
            return true
        }
        return nil
    }

    /// Exports syncable dictionary, snippets, and preferences for desktop sync.
    public func makeSyncSnapshot(scopes: Set<VoxtSyncScope> = Set(VoxtSyncScope.allCases)) -> VoxtSyncSnapshot {
        VoxtSyncSnapshot.capture(from: settings, scopes: scopes)
    }

    /// Applies an incoming desktop sync snapshot while preserving local API keys and device state.
    public func applySyncSnapshot(_ snapshot: VoxtSyncSnapshot) {
        snapshot.apply(to: &settings)
        saveNow()
    }

    /// Runs a bidirectional pull/push cycle when a `SettingsSyncProvider` is attached.
    public func syncWithDesktop() async {
        guard let provider = syncProvider else { return }
        syncStatus = .syncing
        do {
            if let incoming = try await provider.pullSnapshot() {
                applySyncSnapshot(incoming)
            }
            try await provider.pushSnapshot(makeSyncSnapshot(scopes: provider.supportedScopes))
            syncStatus = .idle(lastSynced: Date())
        } catch {
            syncStatus = .failed(error.localizedDescription)
        }
    }

    /// Locale for SwiftUI's environment, matching settings.general.language.
    var uiLocale: Locale { AppLocalization.locale(for: settings.general.language) }

    func languageName(_ code: String) -> String {
        languagesByCode[code]?.displayName(chinese: showsChinese) ?? code
    }

    /// Saves an API key in the Keychain ("" removes it): the Keychain's
    /// status when it refuses the key, nil when it is kept.
    func saveKey(_ key: String, for account: String) -> OSStatus? {
        do {
            try keys.setKey(key, for: account)
            return nil
        } catch {
            return (error as? KeychainError)?.status ?? errSecParam
        }
    }

    // MARK: - Bidirectional Library Transfer (.voxtlibrary)

    /// Structured preview data for `LibraryImportSheet`.
    public struct LibraryPreview: Equatable, Sendable {
        public var languageModelName: String?
        public var languageModelDetail: String?
        public var languageModelSkippedNote: String?
        public var speechName: String?
        public var speechDetail: String?
        public var speechSkippedNote: String?
        public var termCount: Int
        public var snippetCount: Int
        public var totalKeysInFile: Int
        public var newKeysCount: Int
        public var existingKeysPreservedCount: Int
        public var protectedEndpointCount: Int
    }

    /// Reads a `.voxtlibrary` file from AirDrop, Files, or the import button.
    /// Copies into a scratch directory so read-only security-scoped URLs work cleanly,
    /// and cleans up any iOS `Documents/Inbox` copy so plaintext API keys don't linger.
    func readLibraryFile(_ url: URL) async throws -> Library {
        let scoped = url.startAccessingSecurityScopedResource()
        defer {
            if scoped { url.stopAccessingSecurityScopedResource() }
            Self.cleanupInboxCopyIfNeeded(url)
        }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let copy = dir.appendingPathComponent("import.voxtlibrary")
        try FileManager.default.copyItem(at: url, to: copy)
        return try await core.readLibrary(at: copy.path, snippets: settings.snippets)
    }

    /// Removes temporary files iOS places inside `<App>/Documents/Inbox` when a `.voxtlibrary`
    /// arrives via AirDrop or "Open In". Never touches files outside the app's own Inbox.
    static func cleanupInboxCopyIfNeeded(_ url: URL) {
        guard url.isFileURL else { return }
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
        let inbox = docs.appendingPathComponent("Inbox", isDirectory: true).standardizedFileURL.path
        let candidate = url.standardizedFileURL.path
        if candidate.hasPrefix(inbox + "/") {
            try? FileManager.default.removeItem(at: url)
        }
    }

    /// Opens a `.voxtlibrary` file and queues it for user confirmation in `LibraryImportSheet`.
    public func openLibrary(_ url: URL) {
        readingLibraryTask?.cancel()
        readingLibrary = true
        let filename = url.lastPathComponent
        readingLibraryTask = Task { [weak self] in
            guard let self else { return }
            defer { self.readingLibrary = false }
            await self.loadCatalogues()
            do {
                let library = try await self.readLibraryFile(url)
                guard !Task.isCancelled else { return }
                self.pendingLibraryFilename = filename
                self.pendingLibrary = library
            } catch {
                guard !Task.isCancelled else { return }
                self.libraryMessage = L("Could not import the settings: %@", error.localizedDescription)
            }
        }
    }

    /// Builds a structured preview of what importing `library` will change on this device.
    public func libraryPreview(for library: Library) -> LibraryPreview {
        var previewSettings = settings
        _ = previewSettings.apply(library, hasKey: hasKey)

        var llmName: String?
        var llmDetail: String?
        var llmSkipped: String?
        var protectedEndpoints = 0

        if let m = library.languageModel {
            llmName = presets.first { $0.id == m.preset }?.name ?? m.preset
            let endpoint = previewSettings.languageModel.baseURL
            let incomingBaseURL = m.baseURL ?? ""
            if !incomingBaseURL.isEmpty && endpoint != incomingBaseURL {
                protectedEndpoints += 1
            }
            let addr = endpoint.isEmpty ? L("default address") : endpoint
            let modelName = m.model ?? ""
            llmDetail = modelName.isEmpty ? addr : "\(modelName)\n\(addr)"
        } else if let skipped = library.skipped {
            if skipped.contains(Library.signInLanguageModel) {
                llmSkipped = L("Mac uses sign-in LLM (kept your current model)")
            } else if skipped.contains(Library.localLanguageModel) {
                llmSkipped = L("Mac uses a local model (kept your current model)")
            }
        }

        var speechName: String?
        var speechDetail: String?
        var speechSkipped: String?
        if let s = library.speech {
            speechName = speechPresets.first { $0.id == s.preset }?.name ?? s.preset
            let endpoint = previewSettings.speech.endpoint
            let incomingEndpoint = s.endpoint ?? ""
            if !incomingEndpoint.isEmpty && endpoint != incomingEndpoint {
                protectedEndpoints += 1
            }
            let addr = endpoint.isEmpty ? L("default address") : endpoint
            let modelName = s.model ?? ""
            speechDetail = modelName.isEmpty ? addr : "\(modelName)\n\(addr)"
        } else if library.skipped?.contains(Library.localSpeechModel) == true {
            speechSkipped = L("Mac uses an on-device speech model (kept your current setting)")
        }

        let allowedAccounts = Set(Self.libraryAccounts(previewSettings))
        let fileKeys = (library.keys ?? [:]).filter { !$0.value.isEmpty && allowedAccounts.contains($0.key) }
        let newKeys = fileKeys.filter { !hasKey($0.key) }.count
        let preservedKeys = fileKeys.count - newKeys

        return LibraryPreview(
            languageModelName: llmName,
            languageModelDetail: llmDetail,
            languageModelSkippedNote: llmSkipped,
            speechName: speechName,
            speechDetail: speechDetail,
            speechSkippedNote: speechSkipped,
            termCount: library.dictionary.terms?.count ?? 0,
            snippetCount: library.snippets?.count ?? 0,
            totalKeysInFile: fileKeys.count,
            newKeysCount: newKeys,
            existingKeysPreservedCount: preservedKeys,
            protectedEndpointCount: protectedEndpoints
        )
    }

    /// Applies `library`'s settings, dictionary, snippets, and any new API keys.
    /// Imported keys automatically flow into iCloud Keychain when iCloud sync is enabled,
    /// and merged settings push to iCloud KVS immediately.
    @discardableResult
    public func applyLibrary(_ library: Library) throws -> LibraryImport {
        var next = settings
        var result = next.apply(library, hasKey: hasKey)
        pendingSave?.cancel()
        pendingSave = nil
        try settingsStore.save(next)
        settings = next
        // Imported terms/snippets clear any local deletion tombstones so iCloud keeps them.
        for term in next.dictionary.terms {
            deletedTermTombstones.removeValue(forKey: ICloudSettingsSync.normalizedKey(term.term))
        }
        for snippet in next.snippets {
            deletedSnippetTombstones.removeValue(forKey: ICloudSettingsSync.normalizedKey(snippet.trigger))
        }
        Self.saveTombstones(deletedTermTombstones, to: defaults, key: ICloudSettingsSync.deletedTermsDefaultsKey)
        Self.saveTombstones(deletedSnippetTombstones, to: defaults, key: ICloudSettingsSync.deletedSnippetsDefaultsKey)

        for (account, key) in (library.keys ?? [:]).sorted(by: { $0.key < $1.key })
        where !key.isEmpty && !hasKey(account) && Self.libraryAccounts(next).contains(account) {
            do {
                try keys.setKey(key, for: account)
                result.keys += 1
            } catch {
                result.keyError = result.keyError ?? error.localizedDescription
            }
        }
        saveNow()
        syncKnownDictionaryTerms()
        syncExperimentalKeyboardMicConfig()
        objectWillChange.send()
        return result
    }

    /// Confirms and applies the pending `.voxtlibrary` file.
    public func confirmLibrary() {
        guard let library = pendingLibrary else { return }
        pendingLibrary = nil
        pendingLibraryFilename = nil
        do {
            let result = try applyLibrary(library)
            libraryMessage = libraryImportSummary(result)
        } catch {
            libraryMessage = L("Could not save the imported settings: %@", error.localizedDescription)
        }
    }

    /// Dismisses the pending `.voxtlibrary` import without making changes.
    public func cancelLibrary() {
        pendingLibrary = nil
        pendingLibraryFilename = nil
    }

    /// Exports this device's settings, dictionary, snippets (and optionally API keys) as a
    /// `.voxtlibrary` file that can set up Voxt on a Mac or another iPhone.
    public func exportLibrary(includeKeys: Bool = false) async throws -> URL {
        guard !exportingLibrary else {
            throw CoreError(code: CoreError.config, message: L("An export is already running."))
        }
        exportingLibrary = true
        defer { exportingLibrary = false }
        Self.removeExports()
        let dir = Self.exportDirectory
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let day = ISO8601DateFormatter.string(from: Date(), timeZone: .current, formatOptions: [.withFullDate])
        let url = dir.appendingPathComponent("Voxt-iPhone-settings-\(day).voxtlibrary")
        var library = settings.library
        if includeKeys {
            library.keys = Dictionary(
                uniqueKeysWithValues: Self.libraryAccounts(settings).compactMap { account in
                    keys.key(account).flatMap { $0.isEmpty ? nil : (account, $0) }
                }
            )
        }
        try await core.writeLibrary(library, to: url.path)
        return url
    }

    static let exportDirectory = FileManager.default.temporaryDirectory
        .appendingPathComponent("export", isDirectory: true)

    /// Deletes any temporary `.voxtlibrary` exports so plaintext API keys never linger on disk.
    public static func removeExports() {
        try? FileManager.default.removeItem(at: exportDirectory)
    }

    /// Keychain accounts for all services configured in `s` (active + saved multi-provider profiles).
    static func libraryAccounts(_ s: AppSettings) -> [String] {
        var accounts: [String] = []
        var seen: Set<String> = []
        func add(_ account: String) {
            if seen.insert(account).inserted {
                accounts.append(account)
            }
        }
        add(KeyAccount.languageModel(s.languageModel.preset))
        for profile in s.savedLanguageModels where !profile.id.isEmpty {
            add(KeyAccount.languageModel(profile.id))
        }
        if s.speech.engine == .remote {
            add(KeyAccount.speech(s.speech.preset))
        }
        for profile in s.savedSpeechServices where !profile.id.isEmpty {
            add(KeyAccount.speech(profile.id))
        }
        return accounts
    }

    private func hasKey(_ account: String) -> Bool {
        !(keys.key(account) ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private func libraryImportSummary(_ result: LibraryImport) -> String {
        var lines = [L("Imported settings: %d dictionary terms and %d snippets updated.", result.terms, result.snippets)]
        if result.keys > 0 {
            if iCloudSyncEnabled {
                lines.append(L("Saved %d API key(s) to iCloud Keychain. Delete the exported file on your other device when done.", result.keys))
            } else {
                lines.append(L("Saved %d API key(s) to this iPhone's Keychain. Delete the exported file on your other device when done.", result.keys))
            }
        } else if let preset = result.languageModel, !hasKey(KeyAccount.languageModel(preset)) {
            let name = presets.first { $0.id == preset }?.name ?? preset
            lines.append(L("Enter your %@ API key in Settings to start using it.", name))
        }
        if result.keptSpeech {
            lines.append(L("Your speech recognition setting stayed as-is because the Mac used an on-device model."))
        }
        if result.keptLanguageModel {
            lines.append(L("Your language model stayed as-is because the Mac used a sign-in model."))
        }
        if let keyError = result.keyError {
            lines.append(L("Could not save an API key in Keychain: %@", keyError))
        }
        return lines.joined(separator: "\n\n")
    }
}
