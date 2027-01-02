import AVFoundation
import Combine
import Foundation
import KotoSessionKit
import SwiftUI
import VoxtBridge
import VoxtDesign
import VoxtKit

@MainActor
final class ScreenAwakeCoordinator {
    private var sessionAwake = false
    private var aneBusy = false
    private var preparingModels = false
    private var downloading = false
    private(set) var isAwake = false

    func setSessionAwake(_ awake: Bool) {
        sessionAwake = awake
        apply()
    }

    func setANEBusy(_ busy: Bool) {
        aneBusy = busy
        apply()
    }

    func setPreparingModels(_ preparing: Bool) {
        preparingModels = preparing
        apply()
    }

    func setDownloading(_ on: Bool) {
        downloading = on
        apply()
    }

    private func apply() {
        isAwake = sessionAwake || aneBusy || preparingModels || downloading
        #if os(iOS)
        UIApplication.shared.isIdleTimerDisabled = isAwake
        #endif
    }
}

private final class CodexRotationBridge: @unchecked Sendable {
    private let lock = NSLock()
    private var activePreset: String?
    private weak var modelRef: AppModel?

    func bind(model: AppModel, preset: String) {
        lock.withLock {
            modelRef = model
            activePreset = Self.resolvedCodexSlot(for: preset)
        }
    }

    func setActivePreset(_ preset: String) {
        lock.withLock {
            activePreset = Self.resolvedCodexSlot(for: preset)
        }
    }

    func persistRotatedKey(_ rotated: String, keys: KeyStore) {
        let trimmed = rotated.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let (slot, model) = lock.withLock { (activePreset, modelRef) }
        guard let slot else { return }
        try? keys.setKey(trimmed, for: KeyAccount.languageModel(slot))
        Task { @MainActor in
            model?.persistRotatedLanguageModelKey(trimmed, preset: slot)
        }
    }

    private static func resolvedCodexSlot(for preset: String) -> String? {
        SavedProviderProfile.canonicalPreset(for: preset) == "codex" ? preset : nil
    }
}

/// The app's state the screens share: the settings (saved as they
/// change), the services the settings offer, the history and the voice
/// session.
@MainActor
public final class AppModel: ObservableObject {
    /// True strictly in private UI Lab testing builds (`VoxtUILabEnabled = true` in Info.plist)
    /// so public testers never see unreleased experiment toggles.
    public static var isUILabPinnedInInfoPlist: Bool {
        Bundle.main.object(forInfoDictionaryKey: "VoxtUILabEnabled") as? Bool == true
    }

    public static var isUILabAvailable: Bool {
        #if DEBUG
        return true
        #else
        return isUILabPinnedInInfoPlist
        #endif
    }

    private var isLoadingUILab = false

    @Published public var uiLab: UILabConfig = .classic {
        didSet {
            guard !isLoadingUILab, uiLab != oldValue else { return }
            try? channel?.setUILabConfig(uiLab)
        }
    }

    @Published public var settings: AppSettings {
        willSet {
            if newValue.general.language != settings.general.language {
                UILanguage.current = newValue.general.language
            }
        }
        didSet {
            guard settings != oldValue else { return }
            snapshot.current = settings
            if settings.speech.engine != oldValue.speech.engine {
                if settings.speech.engine != .local, downloader?.wasStarted == true, downloader?.hasExplicitParts != true, !modelsInstalled {
                    // another engine chosen while the local models download: their choice; the pause keeps it across a relaunch
                    downloader?.pause()
                }
            }
            if settings.speech.localCleanupModel != oldValue.speech.localCleanupModel { cleanupModelChanged() }
            if settings.speech != oldValue.speech { LocalEngines.preload(preparedSpeech, busy: dictating) }
            if settings.general.language != oldValue.general.language {
                try? channel?.setLanguage(settings.general.language, resolved: AppLocalization.resolve(settings.general.language))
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
            if settings.keyboard.idleTimeout != oldValue.keyboard.idleTimeout {
                dictation?.idleTimeout = settings.keyboard.idleTimeout.duration
                dictation?.refreshCompileNeeded()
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
            let wasLocal = oldValue.speech.engine == .local
            let isLocal = settings.speech.engine == .local
            let wasUses17B = oldValue.speech.uses17B
            let isUses17B = settings.speech.uses17B
            LocalEngines.keepsBoth = settings.speech.keepsBothModels
            if wasLocal && !isLocal {
                LocalEngines.makeRoom()
            }
            if wasUses17B && !isUses17B {
                aneModelManager.unloadWeightsNow()
            } else if !wasUses17B && isUses17B && !isLocal {
                aneModelManager.prewarmIfCompiled()
            }
            if settings.speech != oldValue.speech {
                dictation?.refreshCompileNeeded()
            }
            if settings.languageModel.preset != oldValue.languageModel.preset {
                codexRotationBridge.setActivePreset(settings.languageModel.preset)
            }
            if settings.speech != oldValue.speech
                || settings.languageModel != oldValue.languageModel
                || settings.general != oldValue.general
                || settings.transcribe.cleanup != oldValue.transcribe.cleanup
                || settings.transcribe.structure != oldValue.transcribe.structure
                || settings.transcribe.omitTrailingPeriod != oldValue.transcribe.omitTrailingPeriod
                || settings.transcribe.chineseSpacing != oldValue.transcribe.chineseSpacing
                || settings.translate.targetLanguage != oldValue.translate.targetLanguage
                || settings.translate.cleanup != oldValue.translate.cleanup
                || settings.diagnostics != oldValue.diagnostics
                || settings.developer.experimentalInKeyboardMic != oldValue.developer.experimentalInKeyboardMic
                || settings.developer.liveStreamingEnabled != oldValue.developer.liveStreamingEnabled
                || settings.developer.speculativeHeadStartEnabled != oldValue.developer.speculativeHeadStartEnabled
                || settings.developer.predictedOutputsEnabled != oldValue.developer.predictedOutputsEnabled {
                syncExperimentalKeyboardMicConfig()
            }
            if settings.providerAccounts != oldValue.providerAccounts
                || settings.savedSpeechServices != oldValue.savedSpeechServices
                || settings.savedLanguageModels != oldValue.savedLanguageModels
                || settings.speech != oldValue.speech
                || settings.languageModel != oldValue.languageModel
                || settings.activeSpeechServiceID != oldValue.activeSpeechServiceID
                || settings.activeLanguageModelID != oldValue.activeLanguageModelID
                || settings.transcribe.cleanup != oldValue.transcribe.cleanup
                || settings.recentSpeechModels != oldValue.recentSpeechModels
                || settings.recentLanguageModels != oldValue.recentLanguageModels
                || settings.pinnedSpeechModels != oldValue.pinnedSpeechModels
                || settings.pinnedLanguageModels != oldValue.pinnedLanguageModels
                || settings.speechLongOverride != oldValue.speechLongOverride
                || settings.summaryLLMOverride != oldValue.summaryLLMOverride {
                syncProviderStore()
            }
            settingsDirty = true
            scheduleSave()
        }
    }
    @Published public private(set) var presets: [Preset] = []
    @Published public private(set) var speechPresets: [SpeechPreset] = []
    @Published public private(set) var languages: [Language] = []
    @Published public var codexSignedIn = false
    @Published public var codexEmail = ""
    @Published public var codexNeedsReconnectAccountIDs: Set<String> = []
    var pendingCodexSession: CodexAuthStartResult?
    var pendingProviderAuthSession: ProviderAuthStartResult?
    var pendingMCPSessions: [String: MCPOAuthStartResult] = [:]
    var pendingCustomProviderOAuth: MCPOAuthStartResult?
    var mcpRefreshTasks: [String: Task<MCPOAuthTokenBundle?, Never>] = [:]

    /// Persistent device-local RFC 4122 host identifier sent as `ext_agent_host_id`
    /// in OpenAI's official Sign in with ChatGPT (OSS `dynamic_agent_client`) flow.
    public var openAIHostID: String {
        let key = "voxt.openai.siwc.hostID"
        if let existing = UserDefaults.standard.string(forKey: key),
           existing.hasPrefix("urn:uuid:"),
           !existing.isEmpty {
            return existing
        }
        let generated = "urn:uuid:\(UUID().uuidString.lowercased())"
        UserDefaults.standard.set(generated, forKey: key)
        return generated
    }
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
    /// Staged provisioning profile received from a `voxt://setup?data=...` link awaiting user confirmation.
    @Published public var pendingProvisioningProfile: VoxtProvisioningProfile?
    /// Active organization name when configured via MDM Managed App Configuration or a setup profile.
    @Published public private(set) var activeManagedOrganization: String?
    /// Active MDM mutability lock policy (`.unmanaged` on personal devices).
    @Published public private(set) var activeManagedPolicy: ManagedPolicy = .unmanaged
    private var applyingManagedConfiguration = false
    private var lastAppliedManagedProfile: VoxtProvisioningProfile?
    private var managedDefaultsObserver: NSObjectProtocol?
    /// Pending `.voxtlibrary` file waiting for user confirmation in `LibraryImportSheet`.
    @Published public var pendingLibrary: Library?
    /// Filename of the pending `.voxtlibrary` file (e.g., `Voxt-Mac-settings.voxtlibrary`).
    @Published public var pendingLibraryFilename: String?
    /// Presents the system `.voxtlibrary` file picker (from Settings or Onboarding).
    @Published public var choosingLibrary = false
    /// Result or error message shown after opening/importing a `.voxtlibrary` file.
    @Published public var libraryMessage: String?

    public enum ModelReselectionTarget: String, Identifiable, Sendable {
        case speech
        case language
        public var id: String { rawValue }
    }

    /// Fine-grained iOS 17+ `@Observable` unidirectional store for providers, models, and picker shortcuts.
    public let providerStore = ProviderModelStore()
    var isSyncingProviderStore = false

    /// Prompts the user to explicitly pick a replacement model instead of silently falling back.
    public var pendingModelReselection: ModelReselectionTarget? {
        get { providerStore.pendingReselection }
        set {
            guard providerStore.pendingReselection != newValue else { return }
            providerStore.send(.requestReselection(newValue))
            objectWillChange.send()
        }
    }
    /// Live state for a background history batch operation (combine, re-transcribe, re-process).
    public struct HistoryBatchJobState: Identifiable, Equatable, Sendable {
        public enum Kind: String, Equatable, Sendable {
            case combine
            case retranscribe
            case reprocess
        }
        public let id = UUID()
        public let kind: Kind
        public var title: String
        public var completed: Int
        public var total: Int
    }

    /// Typed feedback banner shown on HistoryView so warnings and errors never display checkmarks.
    public struct HistoryFeedbackNotice: Identifiable, Equatable, Sendable {
        public let id = UUID()
        public let tone: VoxtNoticeTone
        public let message: String
        public let detail: String?

        public init(tone: VoxtNoticeTone, message: String, detail: String? = nil) {
            self.tone = tone
            self.message = message
            self.detail = detail
        }
    }

    @Published public var activeHistoryBatchJob: HistoryBatchJobState?
    @Published public var historyFeedbackNotice: HistoryFeedbackNotice?
    @Published public var pendingCombinedArtifact: HistoryArtifact?
    private var historyBatchTask: Task<Void, Never>?
    private var historyBatchTaskID: UUID?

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
    /// True when a `voxt://settings/local-models` deep link asks Settings to push `LocalANEModelsView`.
    @Published public var openLocalModelsRequested = false
    /// Programmatic navigation triggers from skippable feature onboarding into Settings sub-screens.
    @Published public var openConnectorsRequested = false
    @Published public var openSystemShortcutsRequested = false
    /// One-shot root tab switch request from skippable feature onboarding.
    public enum HistoryDeepLinkTarget: Equatable, Hashable, Sendable {
        case summary(UUID)
        case recording(UUID)
        case recordingFromSummary(entryID: UUID, summaryID: UUID)
        case unsent(UUID)
    }

    @Published public var requestedRootTab: Int? = nil
    @Published public var pendingHistoryDeepLink: HistoryDeepLinkTarget? = nil
    /// Deferred foreground recording request scheduled after `AudioRecordingIntent`
    /// transitions to the foreground when Live Activities are unavailable.
    @Published public var pendingForegroundRecordFeature: Feature? = nil
    /// Incremented whenever `voxt://settings/mic` arrives so `KeyboardSettings` scrolls to and highlights the mic toggle.
    @Published public var keyboardMicFocusNonce: Int = 0
    /// Experimental on-device Qwen3-ASR-1.7B ANE model downloader / compiler / telemetry controller.
    public let aneModelManager: Qwen3ASRANEModelManager
    /// Persisted first-open walkthrough progress.
    @Published public private(set) var onboarding: OnboardingProgress
    /// Persisted discovery state for skippable post-upgrade feature onboarding.
    @Published public private(set) var featureOnboarding: FeatureOnboardingState
    /// Highlights currently presented in the skippable feature onboarding sheet, if visible.
    @Published public var activeFeatureOnboarding: [FeatureSpotlightID]? = nil
    /// Incremented whenever live `/models` discovery updates the local cache so open model catalogs refresh.
    @Published public internal(set) var modelDiscoveryRevision: Int = 0

    /// Per-account memoized derived model catalogs (`useMemo`-style) invalidated strictly by key changes.
    struct AccountCatalogCacheKey: Hashable {
        let accountID: String
        let providerID: String
        let supportsSpeech: Bool
        let supportsLanguage: Bool
        let llmBaseURL: String
        let speechEndpoint: String
        let customModelIDs: [String]
        let enabledModels: [String]
        let savedSpeechModel: String
        let savedLanguageModel: String
        let discoveryCacheRevision: Int
        let defaultsID: ObjectIdentifier
        let presetSpeechDefault: String
        let presetSpeechModelsCount: Int
        let presetLanguageDefault: String
        let presetLanguageModelsCount: Int
    }

    struct AccountCatalogSnapshot {
        let speechModels: [String]
        let languageModels: [String]
        let unclassifiedModels: [String]
        let enabledSpeechModels: [String]
        let enabledLanguageModels: [String]
        let enabledIDSet: Set<String>
        let enabledCount: Int
        let totalCatalogCount: Int
        let totalVisibleCatalogCount: Int
    }

    var accountCatalogCache: [String: (key: AccountCatalogCacheKey, value: AccountCatalogSnapshot)] = [:]

    /// Single source of truth for whether the Main App session actively holds or requests the microphone.
    /// Excludes `.recognizing` and `.composing` so finishing cloud/LLM work never blocks the keyboard.
    nonisolated static func isMainAppActivelyRecording(_ state: SessionState) -> Bool {
        switch state {
        case .starting, .recording, .paused:
            return true
        default:
            return false
        }
    }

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
    @Published public private(set) var summaryPageEntries: [HistoryArtifact] = []
    @Published public private(set) var summaryTotalCount: Int = 0
    @Published public private(set) var hasMoreSummaries: Bool = false
    @Published public private(set) var recordingSummaryCounts: [UUID: Int] = [:]
    private var summaryCountLoadedRecordingIDs: Set<UUID> = []
    internal private(set) var summaryCountFallbackQueryCount: Int = 0
    @Published public private(set) var recentHistory: [HistoryEntry] = []
    /// Precomputed voice snapshot insights refreshed only when history mutates,
    /// eliminating repeated full-history string scans on every Voice tab render.
    @Published public private(set) var voiceInsights: VoiceInsights = VoiceInsights.summarize([])
    private var historyQueryFeature: Feature?
    private var historyQuerySearch: String = ""
    private var summaryQuerySearch: String = ""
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
    private var didCleanupLiveActivityOrphans = false
    private var backgroundANEUnloadTask: Task<Void, Never>?
    var backgroundANEUnloadDelay: Duration = .seconds(12)
    let screenAwakeCoordinator = ScreenAwakeCoordinator()
    var keepsScreenAwake: Bool { screenAwakeCoordinator.isAwake }
    private let codexRotationBridge = CodexRotationBridge()
    private var isApplyingCloudUpdate = false
    private var deletedTermTombstones: [String: Date] = [:]
    private var deletedSnippetTombstones: [String: Date] = [:]
    private var readingLibraryTask: Task<Void, Never>?
    private let settingsStore: SettingsStore
    let historyStore: HistoryStore
    let defaults: UserDefaults
    private let updateChecker: AppUpdateChecker
    private let updateHintStore: AppUpdateHintStore?
    let takes: TakeStore
    /// The session that retries takes from History.
    let retrying: VoiceSession
    private var pendingSave: Task<Void, Never>?
    private var spotlightRefreshTask: Task<Void, Never>?
    private var settingsDirty = false
    private let saveDelay: Duration

    /// What the local models can do now, as their loader last said (LocalEngines.readiness).
    @Published public private(set) var localReadiness = LocalEngines.readiness

    func syncLocalReadiness(_ readiness: LocalReadiness) {
        localReadiness = readiness
    }
    /// P0 UI: the in-app download of the local models, as its downloader last said; nil when this build has none.
    @Published public internal(set) var download: DownloadState?
    var downloader: ModelDownloader?
    /// The download's version is in Models already: listed, and each file there with its size (read at launch and on a retry).
    var modelsInstalled = false
    var models: URL?
    /// The speech settings the local models load for (single source of truth on `AppSettings`).
    var preparedSpeech: AppSettings.Speech {
        settings.effectiveLocalSpeech
    }
    /// The settings for LocalSwitchCore, which answers off the main actor.
    private let snapshot: SettingsSnapshot

    public init(core: CoreService, keys: KeyStore, recorder: AudioRecorder & MicrophoneHolder, directory: URL,
                saveDelay: Duration = .milliseconds(500), channel: DictationChannel? = nil,
                syncProvider: SettingsSyncProvider? = nil,
                cloudSync: ICloudSettingsSync? = nil,
                defaults: UserDefaults = .standard,
                updateChecker: AppUpdateChecker? = nil,
                aneModelManager: Qwen3ASRANEModelManager? = nil,
                liveActivityDriver: VoxtLiveActivityDriving? = nil,
                microphoneAllowed: @escaping @Sendable () async -> Bool) {
        self.aneModelManager = aneModelManager ?? Qwen3ASRANEModelManager()
        self.saveDelay = saveDelay
        let rotationBridge = self.codexRotationBridge
        var wiredCore = core
        if var realCore = wiredCore as? VoxtCore, realCore.onRotatedCodexKey == nil {
            let keyStore = keys
            realCore.onRotatedCodexKey = { rotated in
                rotationBridge.persistRotatedKey(rotated, keys: keyStore)
            }
            wiredCore = realCore
        }
        self.core = wiredCore
        self.keys = keys
        self.channel = channel
        self.cloudSync = cloudSync
        self.microphoneAllowedClosure = microphoneAllowed
        self.syncProvider = syncProvider
        self.defaults = defaults
        let persistedCheckedAt = defaults.object(forKey: AppUpdateChecker.lastCheckedDefaultsKey) as? Date
        let persistedFailures = defaults.integer(forKey: AppUpdateChecker.failureCountDefaultsKey)
        let persistedNextRetry = defaults.object(forKey: AppUpdateChecker.nextAutoRetryDefaultsKey) as? Date
        self.updateChecker = updateChecker ?? AppUpdateChecker(
            lastCheckedAt: persistedCheckedAt,
            consecutiveFailures: persistedFailures,
            nextAllowedAutoAttemptAt: persistedNextRetry
        )
        self.updateHintStore = channel.map(AppUpdateHintStore.forChannel) ?? AppUpdateHintStore.shared()
        self.syncStatus = syncProvider == nil ? .localOnly : .idle(lastSynced: nil)
        let mdmProfile = VoxtProvisioningProfile.fromManagedDefaults(defaults)
        let mdmLocksICloud = mdmProfile?.resolvedManagedPolicy().isLocked(.iCloudSync) == true
        let syncOn = (mdmProfile?.disableICloudSync == true || mdmLocksICloud)
            ? false
            : (defaults.object(forKey: ICloudSettingsSync.enabledDefaultsKey) as? Bool ?? true)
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
        if let killedBG = VoxtCrashRecorder.shared.consumeInterruptedBackgroundResidency() {
            TelemetryAnalytics.recordInterruptedBackgroundRun(killedBG)
        }
        try? channel?.setLanguage(loaded.general.language, resolved: AppLocalization.resolve(loaded.general.language))
        if let channel {
            isLoadingUILab = true
            uiLab = channel.uiLabConfig()
            isLoadingUILab = false
        }
        // Fall back to Apple Speech if a restored backup selected Qwen3-ASR ANE on an unsupported device.
        if loaded.speech.engine == .onDevice,
           loaded.speech.effectiveLocalModel == .qwen3ASR17BANE,
           !Qwen3ASRANEModelStore.deviceCapability().isAllowed {
            loaded.speech.localModel = .appleSpeech
            _ = try? settingsStore.save(loaded)
        }
        loaded.speech.dropUnsupportedLocalModels()
        if loaded.repairCorruptedAliyunSpeechSelection() {
            _ = try? settingsStore.save(loaded)
        }
        settings = loaded
        LocalEngines.keepsBoth = loaded.speech.keepsBothModels
        let snapshot = SettingsSnapshot(loaded)
        self.snapshot = snapshot
        // Dictation runs on the local models only while the settings choose them (engine .local).
        let routed: CoreService = (wiredCore as? CoreService & LocalProcessing)
            .map { LocalSwitchCore(base: $0, settings: { snapshot.current }) } ?? wiredCore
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
        featureOnboarding = FeatureOnboardingState.load(from: defaults)
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("recordings")
        var env = SessionEnvironment(core: routed, recorder: recorder, keys: keys, history: historyStore,
                                     speech: SessionEnvironment.speechEngine(core: wiredCore, scratch: scratch),
                                     microphoneAllowed: microphoneAllowed)
        env.takes = takes
        env.archiveDeliveredAudio = true
        var mainEnv = env
        mainEnv.pauseOnInterruption = true
        mainEnv.enableSpeakerDiarization = true
        mainEnv.captureProfile = .ambientMeeting
        mainEnv.useLongSessionSpeechOverride = true
        let awakeCoordinator = self.screenAwakeCoordinator
        mainEnv.setScreenAwake = { awake in
            awakeCoordinator.setSessionAwake(awake)
        }
        session = VoiceSession(environment: mainEnv, feature: loaded.lastFeature, settings: { loaded })
        retrying = VoiceSession(environment: env, settings: { loaded })
        unsent = takes.takes()
        // The keyboard has a session of its own so its state is independent of the
        // Voice screen, while both share one MicRecorder (recording is exclusive).
        var keyboardEnv = env
        keyboardEnv.telemetrySource = "keyboard_host"
        let keyboard = VoiceSession(environment: keyboardEnv, settings: { loaded })
        let mainSession = session
        dictation = channel.map {
            DictationHost(
                channel: $0,
                session: keyboard,
                microphone: recorder,
                microphoneAllowed: microphoneAllowed,
                describe: { $0.message },
                isExternalRecordingActive: { [weak mainSession] in
                    mainSession.map { Self.isMainAppActivelyRecording($0.state) } ?? false
                }
            )
        }
        dictation?.idleTimeout = loaded.keyboard.idleTimeout.duration
        refreshHistoryState(resetPagination: true)
        session.settings = { [weak self] in self?.settings ?? loaded }
        keyboard.settings = session.settings
        retrying.settings = session.settings
        session.onHistoryChange = { [weak self] in self?.reloadHistory() }
        session.onArtifactCreated = { [weak self] artifact in
            Task { @MainActor [weak self] in
                _ = await self?.autoSendArtifactToEnabledConnectors(artifact)
            }
        }
        keyboard.onHistoryChange = session.onHistoryChange
        session.resolvePreferredAudioInput = { [weak channel] inputs in
            channel?.resolvedPreferredAudioInput(for: inputs)
        }
        keyboard.resolvePreferredAudioInput = session.resolvePreferredAudioInput
        session.onPreferredAudioInputChanged = { [weak channel] pref, inputs in
            try? channel?.setPreferredAudioInput(pref, for: inputs)
        }
        keyboard.onPreferredAudioInputChanged = session.onPreferredAudioInputChanged
        if let savedInput = channel?.resolvedPreferredAudioInput(for: recorder.availableAudioInputs), let uid = savedInput.uid {
            Task { [weak recorder] in
                _ = try? await recorder?.switchInput(to: uid)
            }
        }
        session.microphoneBusy = { [weak keyboard] in keyboard?.isUsingMicrophone ?? false }
        keyboard.microphoneBusy = { [weak session] in session?.isUsingMicrophone ?? false }
        codexRotationBridge.bind(model: self, preset: loaded.languageModel.preset)
        // models in memory leave too little room for another: with no dictation they go at once, and the compile runs then
        self.aneModelManager.busy = { [weak self] in
            let r = LocalEngines.readiness
            if self?.dictating == true || r.preparing { return true }
            guard r.asr == .ready || r.cleanup == .ready else { return false }
            LocalEngines.makeRoom()
            return true
        }
        self.aneModelManager.$phase
            .sink { [weak self, weak awakeCoordinator] phase in
                // the 1.7B is compiled: the clean-up model chosen with it is next
                if case .ready(_?) = phase, let self, self.settings.speech.uses17B {
                    LocalEngines.preload(self.preparedSpeech, busy: self.dictating)
                }
                let busy: Bool
                switch phase {
                case .downloading(let state):
                    busy = [.downloading, .verifying].contains(state.phase)  // not while it waits for a network
                case .compiling:
                    busy = true
                default:
                    busy = false
                }
                awakeCoordinator?.setANEBusy(busy)
            }
            .store(in: &liveActivityCancellables)
        self.aneModelManager.$phase
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _ in
                self?.dictation?.refreshCompileNeeded()
                self?.objectWillChange.send()
            }
            .store(in: &liveActivityCancellables)
        self.aneModelManager.$isLoadedInMemory
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _ in
                self?.dictation?.localReadinessChanged()
                self?.objectWillChange.send()
            }
            .store(in: &liveActivityCancellables)
        self.retrying.$state
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _ in self?.objectWillChange.send() }
            .store(in: &liveActivityCancellables)
        self.session.$state
            .sink { [weak self] state in
                guard let self else { return }
                let recordingActive = Self.isMainAppActivelyRecording(state)
                if let dictation = self.dictation {
                    dictation.setMainAppRecording(recordingActive)
                } else {
                    self.channel?.setMainAppRecording(recordingActive)
                }
            }
            .store(in: &liveActivityCancellables)
        LocalEngines.dictating = { [weak self] in self?.dictating ?? false }
        dictation?.waitingMessage = { [weak self] in
            self.map { LocalModelStatus.waiting(LocalEngines.readiness, $0.preparedSpeech, is17BLoadedInMemory: $0.aneModelManager.isLoadedInMemory) } ?? ""
        }
        dictation?.onIdleEnd = { [weak self] in self?.releaseModelsBeforeSuspension() }
        dictation?.onKeyboardAppeared = { [weak self] in self?.keyboardAppeared() }
        dictation?.compileNeededModelProvider = { [weak self] in self?.activeUncompiledLocalModelName }
        // the latest state, read on the main actor: hops from several loader threads may arrive out of order
        LocalEngines.readinessChanged = { [weak self] _ in
            Task { @MainActor in
                self?.localReadiness = LocalEngines.readiness
                self?.screenAwakeCoordinator.setPreparingModels(LocalEngines.readiness.preparing)
                self?.dictation?.localReadinessChanged()
                self?.dictation?.refreshCompileNeeded()
            }
        }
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
            driver: liveActivityDriver,
            onStop: { [weak self] in
                guard let self, self.session.state == .recording || self.session.state == .paused else { return }
                self.session.stop()
            },
            onCancel: { [weak self] in
                guard let self,
                      self.session.state == .recording
                        || self.session.state == .paused
                        || self.session.state == .recognizing
                        || self.session.state == .composing else { return }
                self.session.cancel()
            },
            onTogglePause: { [weak self] in
                guard let self else { return }
                if self.session.state == .recording {
                    self.session.pause()
                } else if self.session.state == .paused {
                    Task { await self.session.resume() }
                }
            }
        )
        coordinator.bind(
            to: session,
            engineLabel: { [weak self] in self?.speechDisplayName ?? "" },
            cancellables: &liveActivityCancellables
        )
        #if os(iOS)
        NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            DiagnosticsLog.shared.record(.app, "app.memory_warning")
            Task { @MainActor [weak self] in
                guard let self else { return }
                if !self.dictating && !LocalEngines.keepsBoth {
                    self.aneModelManager.unloadWeightsNow()
                }
                self.memoryWarning()
            }
        }
        #endif
        liveActivityCoordinator = coordinator
        ingestPendingLearnedTerms()
        ingestPendingKeyboardHistory()
        syncKnownDictionaryTerms()
        syncProviderStore()
        syncExperimentalKeyboardMicConfig()
        applyManagedConfigurationIfPresent()
        managedDefaultsObserver = NotificationCenter.default.addObserver(
            forName: UserDefaults.didChangeNotification,
            object: defaults,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.handleManagedDefaultsDidChange()
            }
        }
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
        backgroundANEUnloadTask?.cancel()
        if let managedDefaultsObserver {
            NotificationCenter.default.removeObserver(managedDefaultsObserver)
        }
        if let iCloudObserver {
            NotificationCenter.default.removeObserver(iCloudObserver)
        }
    }

    /// The app on this device: the Go core, the Keychain, the microphone
    /// and Application Support.
    public static func live() -> AppModel {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Voxt", isDirectory: true)
        VoxtCrashRecorder.shared.install(in: support.appendingPathComponent("crashes", isDirectory: true))
        let model: AppModel
        if let testAudioPath = ProcessInfo.processInfo.environment["VOXT_TEST_AUDIO_FILE"], !testAudioPath.isEmpty {
            model = AppModel(
                core: VoxtCore(),
                keys: KeychainStore(),
                recorder: FileAudioRecorder(url: URL(fileURLWithPath: testAudioPath)),
                directory: support,
                channel: DictationChannel.shared(),
                cloudSync: ICloudSettingsSync(),
                microphoneAllowed: { true }
            )
        } else {
            model = AppModel(core: VoxtCore(), keys: KeychainStore(), recorder: MicRecorder(), directory: support,
                             channel: DictationChannel.shared(), cloudSync: ICloudSettingsSync(),
                             microphoneAllowed: { await MicRecorder.requestPermission() })
        }
        DiagnosticsLog.shared.record(.app, "app.launch", fields: [
            "version": AppBuildInfo.currentDisplay,
            "previousUncleanExit": VoxtCrashRecorder.shared.previousUncleanExit ? "true" : "false",
            "crashArtifacts": "\(VoxtCrashRecorder.shared.collectArtifacts().count)"
        ])
        return model
    }

    public func noteScenePhaseActive() {
        VoxtProcessLifecycle.shared.isBackground = false
        backgroundANEUnloadTask?.cancel()
        backgroundANEUnloadTask = nil
        VoxtCrashRecorder.shared.clearBackgroundResidency()
        VoxtCrashRecorder.shared.markActive()
        DiagnosticsLog.shared.record(.app, "app.foreground")
        if !didCleanupLiveActivityOrphans && !session.isBusy {
            didCleanupLiveActivityOrphans = true
            liveActivityCoordinator?.cleanupOrphansOnLaunch()
        }
        _ = ensureLiveActivityStartedForActiveSession()
    }

    private var isAnyVoiceSessionBusy: Bool {
        session.isBusy || (dictation?.isBusy ?? false)
    }

    public func noteScenePhaseBackground() {
        VoxtProcessLifecycle.shared.isBackground = true
        VoxtCrashRecorder.shared.markCleanBackground()
        let loadedModels: [String] = [
            LocalEngines.readiness.asr == .ready ? (LocalEngines.readiness.loadedASR?.name ?? "local_asr") : nil,
            LocalEngines.readiness.cleanup == .ready ? (LocalEngines.readiness.loadedCleanup?.name ?? "local_cleanup") : nil,
            aneModelManager.isLoadedInMemory ? "Qwen3-ASR 1.7B (ANE)" : nil,
        ].compactMap { $0 }
        let memMode: String = {
            if settings.speech.engine == .local {
                if settings.speech.memoryMode == .onDemand { return "on_demand" }
                if !settings.speech.localCleanup { return "single_asr" }
                return settings.speech.memoryMode == .turns ? "turns" : "together"
            }
            if settings.speech.engine == .onDevice && settings.speech.effectiveLocalModel == .qwen3ASR17BANE {
                return settings.speech.memoryMode == .onDemand ? "on_demand" : "single_asr"
            }
            return "remote"
        }()
        let idleSec: Int? = (settings.speech.engine == .local || settings.speech.uses17B)
            ? Int(Qwen3ASRANEDeviceCapability.recommendedIdleUnloadSeconds(physicalMemoryGB: Qwen3ASRANEModelStore.physicalMemoryGB()).rounded())
            : nil
        TelemetryAnalytics.captureBackgroundResidency(
            dictationActive: dictation?.active == true || settings.keyboard.ready,
            loadedModels: loadedModels,
            memoryMode: memMode,
            idleUnloadSec: idleSec
        )
        DiagnosticsLog.shared.record(.app, "app.background")
        backgroundANEUnloadTask?.cancel()
        if !isAnyVoiceSessionBusy && dictation?.active != true {
            let delay = backgroundANEUnloadDelay
            backgroundANEUnloadTask = Task { @MainActor [weak self] in
                try? await Task.sleep(for: delay)
                guard !Task.isCancelled, let self, !self.isAnyVoiceSessionBusy, self.dictation?.active != true else { return }
                let had17B = self.aneModelManager.isLoadedInMemory
                self.aneModelManager.unloadWeightsNow()
                if had17B {
                    LocalEngines.recordModelUnload(reason: "background", provider: "Qwen3-ASR 1.7B (ANE)")
                }
                if LocalEngines.readiness.asr == .ready || LocalEngines.readiness.cleanup == .ready {
                    LocalEngines.makeRoom()
                    LocalEngines.recordModelUnload(reason: "background")
                }
            }
        }
    }

    /// Synchronously starts or refreshes the Live Activity for the active session
    /// (required before `AudioRecordingIntent.perform()` returns on iOS 18+).
    public var hasActiveLiveActivity: Bool {
        liveActivityCoordinator?.isLiveActivityActive ?? false
    }

    public var areLiveActivitiesEnabled: Bool {
        liveActivityCoordinator?.areLiveActivitiesEnabled ?? false
    }

    @discardableResult
    public func ensureLiveActivityStartedForActiveSession(overrideState: SessionState? = nil) -> Bool {
        guard let coordinator = liveActivityCoordinator else { return false }
        return coordinator.sync(
            state: overrideState ?? session.state,
            feature: session.feature,
            startedAt: session.startedAt ?? Date(),
            liveTranscript: session.liveTranscript,
            inputDevice: session.activeInputDevice,
            elapsedSeconds: Int(session.elapsedRecordedSeconds.rounded()),
            segments: session.liveSegments,
            pausedByInterruption: session.pausedByInterruption,
            engineLabel: speechDisplayName
        )
    }

    public func scheduleForegroundAutoStartRecording(feature: Feature) {
        pendingForegroundRecordFeature = feature
    }

    public func consumePendingForegroundAutoStartRecording() async {
        guard let feature = pendingForegroundRecordFeature else { return }
        pendingForegroundRecordFeature = nil
        requestedRootTab = 0
        if session.state == .paused {
            await session.resume()
            return
        }
        guard !session.isBusy else { return }
        session.feature = feature
        await session.start()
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

    func prewarmANEModelIfActive() {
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
    public static func historyDeepLink(for url: URL) -> HistoryDeepLinkTarget? {
        guard url.scheme?.lowercased() == "voxt" else { return nil }
        let host = (url.host ?? "").lowercased()
        let rawID = url.pathComponents.first(where: { $0 != "/" && !$0.isEmpty }) ?? ""
        guard let uuid = UUID(uuidString: rawID) else { return nil }
        switch host {
        case "summary":
            return .summary(uuid)
        case "recording":
            return .recording(uuid)
        default:
            return nil
        }
    }

    public func openSummary(id: UUID) {
        showAppUpdateSheet = false
        activeFeatureOnboarding = nil
        cancelLibrary()
        reloadHistory()
        requestedRootTab = 1
        if historyStore.artifact(id: id) != nil {
            pendingHistoryDeepLink = .summary(id)
        } else {
            historyFeedbackNotice = HistoryFeedbackNotice(tone: .neutral, message: L("No matching history."))
        }
    }

    public func openRecording(id: UUID) {
        showAppUpdateSheet = false
        activeFeatureOnboarding = nil
        cancelLibrary()
        reloadHistory()
        requestedRootTab = 1
        if historyStore.entry(id: id) != nil {
            pendingHistoryDeepLink = .recording(id)
        } else {
            historyFeedbackNotice = HistoryFeedbackNotice(tone: .neutral, message: L("No matching history."))
        }
    }

    @discardableResult
    public func openSpotlightItem(identifier: String) -> Bool {
        let trimmed = identifier.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        let uuid: UUID? = {
            if let direct = UUID(uuidString: trimmed) { return direct }
            let pattern = #"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}"#
            guard let range = trimmed.range(of: pattern, options: .regularExpression) else { return nil }
            return UUID(uuidString: String(trimmed[range]))
        }()
        guard let uuid else { return false }
        if historyStore.artifact(id: uuid) != nil {
            openSummary(id: uuid)
            return true
        }
        if historyStore.entry(id: uuid) != nil {
            openRecording(id: uuid)
            return true
        }
        return false
    }

    public func handleExternalURL(_ url: URL) async {
        if let target = Self.historyDeepLink(for: url) {
            switch target {
            case .summary(let id):
                openSummary(id: id)
            case .recording(let id), .recordingFromSummary(let id, _):
                openRecording(id: id)
            case .unsent(let id):
                showAppUpdateSheet = false
                activeFeatureOnboarding = nil
                cancelLibrary()
                reloadHistory()
                requestedRootTab = 1
                if unsent.contains(where: { $0.id == id }) {
                    pendingHistoryDeepLink = .unsent(id)
                } else {
                    historyFeedbackNotice = HistoryFeedbackNotice(tone: .neutral, message: L("No matching history."))
                }
            }
            return
        }
        if DictationChannel.isRecording(url) {
            showAppUpdateSheet = false
            activeFeatureOnboarding = nil
            cancelLibrary()
            activeRecordingFocusNonce &+= 1
            requestedRootTab = 0
            return
        }
        if DictationChannel.isHistory(url) {
            showAppUpdateSheet = false
            activeFeatureOnboarding = nil
            reloadHistory()
            requestedRootTab = 1
            return
        }
        if AppUpdateHintStore.isUpdate(url) {
            if availableAppUpdate != nil {
                showAppUpdateSheet = true
            } else {
                await checkForAppUpdatesNow(presentSheetIfAvailable: true)
            }
            return
        }
        if VoxtProvisioningProfile.isSetupURL(url) {
            guard !isScopeLocked(.importExport) && !(activeManagedPolicy.isManaged && !activeManagedPolicy.lockedScopes.isEmpty) else {
                return
            }
            pendingProvisioningProfile = VoxtProvisioningProfile.parseSetupURL(url)
            return
        }
        if DictationChannel.isKeyboardMicSettings(url) {
            showAppUpdateSheet = false
            activeFeatureOnboarding = nil
            openKeyboardSettingsRequested = true
            keyboardMicFocusNonce &+= 1
            requestedRootTab = 2
            return
        }
        if DictationChannel.isLocalModelsSettings(url) {
            showAppUpdateSheet = false
            activeFeatureOnboarding = nil
            requestedRootTab = 2
            openLocalModelsRequested = true
            let shouldCompile = URLComponents(url: url, resolvingAgainstBaseURL: false)?
                .queryItems?
                .contains(where: { $0.name == "compile" && $0.value == "1" }) == true
            if shouldCompile {
                compileActiveUncompiledLocalModelIfNeeded()
            }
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
            return
        }
        if url.isFileURL {
            openLibrary(url)
        }
    }

    // MARK: - Zero-Server MDM & Setup Link Provisioning

    /// Returns true when the given scope is currently locked by an active MDM policy.
    public func isScopeLocked(_ scope: ManagedPolicyScope) -> Bool {
        !applyingManagedConfiguration && activeManagedPolicy.isLocked(scope)
    }

    /// Standard native footer text naming the managing organization, or `nil` on unmanaged devices.
    public var managedOrganizationNotice: String? {
        guard activeManagedPolicy.isManaged else { return nil }
        if let org = activeManagedPolicy.organization, !org.isEmpty {
            return L("Managed by %@", org)
        }
        return L("Managed by your organization")
    }

    private func handleManagedDefaultsDidChange() {
        let current = VoxtProvisioningProfile.fromManagedDefaults(defaults)
        if current == lastAppliedManagedProfile { return }
        applyManagedConfigurationIfPresent()
    }

    /// Applies Apple MDM Managed App Configuration (`com.apple.configuration.managed`)
    /// idempotently if present in `defaults`, including credentials, policy locks, and
    /// onboarding skip for setup-free deployments. Resets locks if MDM removes the payload.
    public func applyManagedConfigurationIfPresent() {
        guard let profile = VoxtProvisioningProfile.fromManagedDefaults(defaults) else {
            if activeManagedPolicy.isManaged || lastAppliedManagedProfile != nil {
                activeManagedPolicy = .unmanaged
                activeManagedOrganization = nil
                lastAppliedManagedProfile = nil
            }
            return
        }
        applyingManagedConfiguration = true
        defer { applyingManagedConfiguration = false }
        activeManagedPolicy = profile.resolvedManagedPolicy()
        applyProvisioningProfile(profile, source: "mdm")
        if profile.isSetupFreeReady, !onboarding.isDone {
            onboarding.finish()
            onboarding.save(to: defaults)
        }
        lastAppliedManagedProfile = profile
    }

    /// Confirms and applies the staged `voxt://setup` provisioning profile.
    public func confirmPendingProvisioningProfile() {
        guard let profile = pendingProvisioningProfile else { return }
        pendingProvisioningProfile = nil
        applyProvisioningProfile(profile, source: "setup_url")
    }

    /// Dismisses the staged `voxt://setup` provisioning profile without changing settings.
    public func cancelPendingProvisioningProfile() {
        pendingProvisioningProfile = nil
    }

    /// Idempotently applies a validated provisioning profile. Secrets, policy locks, and
    /// non-OAuth MCP tokens are accepted ONLY when `source == "mdm"`.
    public func applyProvisioningProfile(_ profile: VoxtProvisioningProfile, source: String) {
        let isMDM = source == "mdm"
        if !isMDM && (isScopeLocked(.importExport) || (activeManagedPolicy.isManaged && !activeManagedPolicy.lockedScopes.isEmpty)) {
            DiagnosticsLog.shared.record(.app, "provisioning.blocked_by_mdm", fields: ["source": source])
            return
        }
        guard let valid = profile.validated(allowSecretsAndPolicy: isMDM) else { return }
        if isMDM {
            activeManagedPolicy = valid.resolvedManagedPolicy()
        }
        let wasApplying = applyingManagedConfiguration
        if isMDM { applyingManagedConfiguration = true }
        defer { applyingManagedConfiguration = wasApplying }

        if let org = valid.organization {
            activeManagedOrganization = org
        }

        if let baseURL = valid.llmBaseURL {
            let label = valid.llmProviderName ?? valid.organization ?? "Gateway"
            let keyToSave = isMDM ? valid.llmAPIKey : nil
            if var existing = settings.providerAccounts.first(where: { $0.llmBaseURL == baseURL }) {
                if existing.label.isEmpty { existing.label = label }
                _ = saveProviderAccount(existing, apiKey: keyToSave)
                if let modelID = valid.llmModel, !modelID.isEmpty {
                    setCustomPrimaryModelID(modelID, for: existing.id)
                }
                activateLanguageModel(account: existing, model: valid.llmModel ?? settings.languageModel.model)
            } else {
                let created = createCustomOpenAICompatibleAccount(
                    label: label,
                    llmBaseURL: baseURL,
                    apiKey: keyToSave ?? "",
                    supportsSpeech: false,
                    supportsLanguage: true
                ).account
                if let modelID = valid.llmModel, !modelID.isEmpty {
                    setCustomPrimaryModelID(modelID, for: created.id)
                }
                activateLanguageModel(account: created, model: valid.llmModel ?? "")
            }
        } else if let presetID = valid.llmPreset {
            settings.languageModel.preset = presetID
            if let modelID = valid.llmModel {
                settings.languageModel.model = modelID
            }
            if isMDM, let key = valid.llmAPIKey, !key.isEmpty {
                if let entry = AIProviderCatalog.entry(id: presetID) {
                    if let existing = settings.providerAccounts.first(where: { $0.providerID == presetID }) {
                        _ = saveProviderAccount(existing, apiKey: key)
                    } else {
                        _ = createProviderAccount(for: entry, label: valid.llmProviderName ?? "", apiKey: key)
                    }
                } else {
                    _ = saveKey(key, for: KeyAccount.languageModel(presetID))
                }
            }
            settings.transcribe.cleanup = true
        } else if let modelID = valid.llmModel {
            settings.languageModel.model = modelID
        }

        if valid.enforceLocalSpeech == true {
            settings.speech.engine = (valid.speechEngine == "local") ? .local : .onDevice
        } else {
            if let sPreset = valid.speechPreset, !sPreset.isEmpty {
                settings.speech.engine = .remote
                settings.speech.preset = sPreset
                if let sURL = valid.speechBaseURL {
                    settings.speech.endpoint = sURL
                }
                if let sModel = valid.speechModel {
                    settings.speech.model = sModel
                }
                settings.upsertSavedSpeechService(
                    SavedProviderProfile(
                        id: sPreset,
                        endpoint: valid.speechBaseURL ?? settings.speech.endpoint,
                        model: valid.speechModel ?? settings.speech.model
                    ),
                    activate: true
                )
                if isMDM, let sKey = valid.speechAPIKey, !sKey.isEmpty {
                    _ = saveKey(sKey, for: KeyAccount.speech(sPreset))
                }
            } else {
                if let sEngine = valid.speechEngine {
                    switch sEngine {
                    case "onDevice": settings.speech.engine = .onDevice
                    case "local": settings.speech.engine = .local
                    case "remote": settings.speech.engine = .remote
                    default: break
                    }
                }
                if let sURL = valid.speechBaseURL {
                    settings.speech.endpoint = sURL
                }
                if let sModel = valid.speechModel {
                    settings.speech.model = sModel
                }
            }
        }

        if let lang = valid.mainLanguage, !lang.isEmpty {
            settings.general.mainLanguage = lang
        }
        if let prompt = valid.transcribeSystemPrompt {
            settings.developer.transcribeSystemPromptOverride = prompt
        }
        if let prompt = valid.translateSystemPrompt {
            settings.developer.translateSystemPromptOverride = prompt
        }

        if valid.disableICloudSync == true || (isMDM && activeManagedPolicy.isLocked(.iCloudSync)) {
            defaults.set(false, forKey: ICloudSettingsSync.enabledDefaultsKey)
            setICloudSyncEnabled(false)
        }

        if let terms = valid.dictionaryTerms, !terms.isEmpty {
            var existingKeys = Set(settings.dictionary.terms.map { $0.term.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() })
            for raw in terms {
                let t = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !t.isEmpty, existingKeys.insert(t.lowercased()).inserted else { continue }
                settings.dictionary.terms.append(Term(term: t))
            }
        }

        if let servers = valid.mcpServers, !servers.isEmpty {
            for srv in servers {
                let resolvedAuthMode: KotoMCPAuthMode = {
                    guard isMDM else { return .oauth }
                    switch srv.authMode {
                    case "bearerToken": return .bearerToken
                    case "customHeader": return .customHeader
                    case "none": return .none
                    default: return .oauth
                    }
                }()
                let headerName = srv.authHeaderName ?? "Authorization"
                let token = isMDM ? (srv.authToken ?? "") : ""
                let readyWithoutLogin = isMDM && (resolvedAuthMode == .none || (!token.isEmpty && (resolvedAuthMode == .bearerToken || resolvedAuthMode == .customHeader)))

                if var existing = settings.connectors.first(where: {
                    $0.endpoint.caseInsensitiveCompare(srv.url) == .orderedSame
                }) {
                    if isMDM {
                        existing.name = srv.name
                        existing.authMode = resolvedAuthMode
                        existing.customHeaderName = headerName
                        if !token.isEmpty {
                            saveManagedConnectorToken(token, for: existing.id)
                        }
                        if readyWithoutLogin {
                            existing.connected = true
                            existing.needsReconnect = false
                        }
                        upsertConnector(existing)
                    }
                    continue
                }

                let slug = srv.name
                    .lowercased()
                    .filter { $0.isLetter || $0.isNumber || $0 == "-" }
                let id = "mcp-\(slug.isEmpty ? "server" : slug)-\(UUID().uuidString.prefix(6).lowercased())"
                let config = KotoMCPServerConfig(
                    id: id,
                    kind: "custom",
                    name: srv.name,
                    endpoint: srv.url,
                    authMode: resolvedAuthMode,
                    customHeaderName: headerName,
                    connected: readyWithoutLogin
                )
                if !token.isEmpty {
                    saveManagedConnectorToken(token, for: id)
                }
                upsertConnector(config)
            }
        }

        saveNow()
        syncExperimentalKeyboardMicConfig()
        DiagnosticsLog.shared.record(.app, "provisioning.applied", fields: ["source": source])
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
        if onboarding.isDone {
            featureOnboarding.markSeen(FeatureSpotlightID.allCases)
            featureOnboarding.save(to: defaults)
        }
    }

    public func finishOnboarding() {
        onboarding.finish()
        onboarding.save(to: defaults)
        featureOnboarding.markSeen(FeatureSpotlightID.allCases)
        featureOnboarding.save(to: defaults)
    }

    public func setUpOnboardingAgain() {
        onboarding.setUpAgain()
        onboarding.save(to: defaults)
    }

    public func goToOnboardingStep(_ step: OnboardingProgress.Step) {
        onboarding.goTo(step)
        onboarding.save(to: defaults)
    }

    /// Detects features already used in persisted app state so upgraders are never shown
    /// onboarding highlights for workflows they have already adopted.
    public func runtimeUsedFeatures() -> Set<FeatureSpotlightID> {
        var used = Set<FeatureSpotlightID>()
        if !settings.autoSendConnectorIDs.isEmpty {
            used.insert(.connectorsAutoSave)
        }
        let recentArtifacts = historyStore.artifactPage(kind: .summary, limit: 30, offset: 0).artifacts
        if recentArtifacts.contains(where: { $0.sourceRecordingIDs.count > 1 }) {
            used.insert(.multiRecordingSummaries)
        }
        return used
    }

    /// Presents the skippable feature onboarding sheet once when idle and unseen, unused
    /// highlights exist for an existing user who already completed initial onboarding.
    public func evaluateFeatureOnboardingIfNeeded() {
        guard onboarding.isDone,
              session.state == .idle,
              activeFeatureOnboarding == nil,
              pendingLibrary == nil,
              !showAppUpdateSheet else {
            return
        }
        let pending = featureOnboarding.pendingFeatures(runtimeUsed: runtimeUsedFeatures())
        guard !pending.isEmpty else { return }
        activeFeatureOnboarding = pending
    }

    public func markFeatureUsed(_ id: FeatureSpotlightID) {
        guard !featureOnboarding.usedIDs.contains(id) else { return }
        featureOnboarding.markUsed(id)
        featureOnboarding.save(to: defaults)
    }

    public func dismissFeatureOnboarding(markShownAsSeen: Bool = true) {
        if markShownAsSeen {
            let shown = activeFeatureOnboarding ?? FeatureSpotlightID.allCases
            featureOnboarding.markSeen(shown)
            featureOnboarding.save(to: defaults)
        }
        activeFeatureOnboarding = nil
    }

    public func presentFeatureOnboardingReplay() {
        activeFeatureOnboarding = FeatureSpotlightID.allCases
    }

    public func openFeatureFromOnboarding(_ feature: FeatureSpotlightID) {
        dismissFeatureOnboarding(markShownAsSeen: true)
        switch feature {
        case .systemVoiceAccess:
            requestedRootTab = 2
            openSystemShortcutsRequested = true
        case .connectorsAutoSave:
            requestedRootTab = 2
            openConnectorsRequested = true
        case .multiRecordingSummaries:
            requestedRootTab = 1
        }
    }

    /// Toggles iCloud sync for API keys (iCloud Keychain) and non-secret settings (iCloud KVS).
    public func setICloudSyncEnabled(_ enabled: Bool) {
        guard !isScopeLocked(.iCloudSync) else { return }
        guard iCloudSyncEnabled != enabled else { return }
        iCloudSyncEnabled = enabled
        defaults.set(enabled, forKey: ICloudSettingsSync.enabledDefaultsKey)
        if let syncKeys = keys as? SyncCapableKeyStore {
            // Keep rotating OAuth sessions (`codex`, `codex-*`) strictly device-local per Sync Primitive 2.
            func isSyncableAccount(_ account: String) -> Bool {
                !(account == "llm.codex" || account.hasPrefix("llm.codex-"))
            }
            var accounts = presets.filter { !($0.signIn ?? false) }.map { KeyAccount.languageModel($0.id) }
            accounts += speechPresets.map { KeyAccount.speech($0.id) }
            accounts += settings.savedLanguageModels.map { KeyAccount.languageModel($0.id) }
            accounts += settings.savedSpeechServices.map { KeyAccount.speech($0.id) }
            accounts.append(KeyAccount.languageModel(settings.languageModel.preset))
            accounts.append(KeyAccount.speech(settings.speech.preset))
            accounts.append(KeyAccount.speech)
            syncKeys.migrateKeys(accounts: Array(Set(accounts.filter(isSyncableAccount))), toSynchronizable: enabled)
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
        guard iCloudSyncEnabled, !isScopeLocked(.iCloudSync), let remote = cloudSync?.readRemote() else { return }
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
        keyboardWokenForNoiseCancel = false
        settings.keyboard.ready = false
        dictation?.end()
    }

    /// Writes the settings now (the app leaving the screen) instead of
    /// when typing pauses. Always persists even if callers updated Keychain or
    /// want an immediate sync flush.
    public func saveNow() {
        pendingSave?.cancel()
        pendingSave = nil
        settingsDirty = false
        syncKnownDictionaryTerms()
        syncProviderStore()
        syncExperimentalKeyboardMicConfig()
        _ = try? settingsStore.save(settings) // kept in memory when the disk refuses; saved again on the next change
        guard !isApplyingCloudUpdate else { return }
        let now = Date()
        defaults.set(now, forKey: ICloudSettingsSync.localTimestampDefaultsKey)
        if iCloudSyncEnabled && !isScopeLocked(.iCloudSync) {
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
    /// Saves only when settings were mutated since the last write (avoids redundant
    /// disk & iCloud pushes on `.inactive`/`.background` transitions).
    public func saveIfDirty() {
        guard settingsDirty else { return }
        saveNow()
    }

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
        await refreshCodexAuthStatus()
    }

    private func scheduleSpotlightRefresh() {
        spotlightRefreshTask?.cancel()
        spotlightRefreshTask = Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(1500))
            guard !Task.isCancelled else { return }
            VoxtSystemIntentBridge.shared.onSpotlightIndexUpdated?()
        }
    }

    func reloadHistory() {
        refreshHistoryState(resetPagination: false)
        unsent = takes.takes()
        scheduleSpotlightRefresh()
    }

    func reloadHistory(feature: Feature?, search: String) {
        let normalizedSearch = search.trimmingCharacters(in: .whitespacesAndNewlines)
        historyQueryFeature = feature
        historyQuerySearch = normalizedSearch
        summaryQuerySearch = normalizedSearch
        reloadHistory()
    }

    /// Runs a paginated SQLite query (feature filter + case-insensitive search across stored recordings),
    /// loading only the first page (`historyPageSize` entries) into memory.
    public func queryHistory(feature: Feature?, search: String) {
        let normalizedSearch = search.trimmingCharacters(in: .whitespacesAndNewlines)
        guard feature != historyQueryFeature
                || normalizedSearch != historyQuerySearch
                || historyPageEntries.isEmpty else {
            return
        }
        historyQueryFeature = feature
        historyQuerySearch = normalizedSearch
        let page = historyStore.page(
            feature: feature,
            summariesOnly: false,
            search: normalizedSearch,
            limit: Self.historyPageSize,
            offset: 0
        )
        historyPageEntries = page.entries
        historyFilteredTotal = page.totalMatching
        hasMoreHistory = page.hasMore
        refreshRecordingSummaryCounts()
    }

    /// Runs a paginated SQLite query over first-class summary artifacts (`kind == .summary`).
    public func querySummaries(search: String) {
        let normalizedSearch = search.trimmingCharacters(in: .whitespacesAndNewlines)
        guard normalizedSearch != summaryQuerySearch || summaryPageEntries.isEmpty else {
            return
        }
        summaryQuerySearch = normalizedSearch
        let page = historyStore.artifactPage(
            kind: .summary,
            search: normalizedSearch,
            limit: Self.historyPageSize,
            offset: 0
        )
        summaryPageEntries = page.artifacts
        summaryTotalCount = historyStore.artifactTotalCount(kind: .summary)
        hasMoreSummaries = page.hasMore
    }

    public func loadMoreSummaries() {
        guard hasMoreSummaries else { return }
        let page = historyStore.artifactPage(
            kind: .summary,
            search: summaryQuerySearch,
            limit: Self.historyPageSize,
            offset: summaryPageEntries.count
        )
        if !page.artifacts.isEmpty {
            let existingIDs = Set(summaryPageEntries.map(\.id))
            summaryPageEntries.append(contentsOf: page.artifacts.filter { !existingIDs.contains($0.id) })
        }
        hasMoreSummaries = page.hasMore
    }

    public func reloadSummaries() {
        refreshSummaryState(resetPagination: false)
        scheduleSpotlightRefresh()
    }

    private func refreshSummaryState(resetPagination: Bool) {
        summaryTotalCount = historyStore.artifactTotalCount(kind: .summary)
        let limit = resetPagination ? Self.historyPageSize : max(Self.historyPageSize, summaryPageEntries.count)
        let page = historyStore.artifactPage(
            kind: .summary,
            search: summaryQuerySearch,
            limit: limit,
            offset: 0
        )
        summaryPageEntries = page.artifacts
        hasMoreSummaries = page.hasMore
        refreshRecordingSummaryCounts()
    }

    private func refreshRecordingSummaryCounts() {
        var ids = historyPageEntries.map(\.id)
        ids.append(contentsOf: recentHistory.map(\.id))
        summaryCountLoadedRecordingIDs = Set(ids)
        recordingSummaryCounts = ids.isEmpty ? [:] : historyStore.artifactCounts(forRecordingIDs: ids, kind: .summary)
    }

    /// Looks up a single history entry by UUID in O(1) (used to trace N:M artifacts back to source recordings).
    public func historyEntry(id: UUID) -> HistoryEntry? {
        historyStore.entry(id: id)
    }

    public func artifact(id: UUID) -> HistoryArtifact? {
        historyStore.artifact(id: id)
    }

    public func artifacts(forRecordingID id: UUID, kind: HistoryArtifactKind = .summary) -> [HistoryArtifact] {
        historyStore.artifacts(forRecordingID: id, kind: kind)
    }

    public func summaryCount(forRecordingID id: UUID) -> Int {
        if summaryCountLoadedRecordingIDs.contains(id) {
            return recordingSummaryCounts[id] ?? 0
        }
        summaryCountFallbackQueryCount += 1
        return historyStore.artifactCounts(forRecordingIDs: [id], kind: .summary)[id] ?? 0
    }

    /// Appends the next SQLite page (`historyPageSize` entries) for the current History filter & search.
    public func loadMoreHistory() {
        guard hasMoreHistory else { return }
        let page = historyStore.page(
            feature: historyQueryFeature,
            summariesOnly: false,
            search: historyQuerySearch,
            limit: Self.historyPageSize,
            offset: historyPageEntries.count
        )
        var freshIDs: [UUID] = []
        if !page.entries.isEmpty {
            let existingIDs = Set(historyPageEntries.map(\.id))
            let fresh = page.entries.filter { !existingIDs.contains($0.id) }
            historyPageEntries.append(contentsOf: fresh)
            freshIDs = fresh.map(\.id)
        }
        historyFilteredTotal = page.totalMatching
        hasMoreHistory = page.hasMore
        if !freshIDs.isEmpty {
            let newCounts = historyStore.artifactCounts(forRecordingIDs: freshIDs, kind: .summary)
            var merged = recordingSummaryCounts
            for (id, count) in newCounts {
                merged[id] = count
            }
            recordingSummaryCounts = merged
            summaryCountLoadedRecordingIDs.formUnion(freshIDs)
        }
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
            summariesOnly: false,
            search: historyQuerySearch,
            limit: limit,
            offset: 0
        )
        historyPageEntries = page.entries
        historyFilteredTotal = page.totalMatching
        hasMoreHistory = page.hasMore
        refreshSummaryState(resetPagination: resetPagination)
    }

    /// Runs a saved take again, reloads History, and returns the created entry when successful.
    @discardableResult
    func retry(_ take: Take) async -> HistoryEntry? {
        guard retryingID == nil else { return nil }
        dictation?.forget(take.id)
        let beforeIDs = Set(historyStore.entries().map(\.id))
        retryingID = take.id
        if settings.speech.engine == .local, LocalEngines.prepare?(preparedSpeech) == true {
            for _ in 0..<1200 {
                if case .installing = localReadiness.asr {
                    try? await Task.sleep(for: .milliseconds(100))
                } else {
                    break
                }
            }
        }
        await retrying.retry(take.id)
        retryingID = nil
        reloadHistory()
        guard !unsent.contains(where: { $0.id == take.id }) else {
            return nil
        }
        let entries = historyStore.entries()
        return entries.first(where: { $0.audioID == take.id })
            ?? entries.first(where: { !beforeIDs.contains($0.id) })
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
        guard !isScopeLocked(.resetData) else { return }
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
        let providerSummaries = configuredProviderAccounts.map { account in
            DiagnosticsProviderSummary(
                id: account.id,
                providerID: account.providerID,
                supportsSpeech: account.supportsSpeech,
                supportsLanguage: account.supportsLanguage,
                enabledModelCount: account.enabledModels.count
            )
        }
        let connectorSummaries = settings.connectors.map { cfg in
            DiagnosticsConnectorSummary(
                id: cfg.id,
                kind: cfg.kind,
                connected: cfg.connected,
                needsReconnect: cfg.needsReconnect,
                defaultTool: cfg.defaultTool,
                discoveredToolCount: cfg.discoveredTools.count,
                hasDestination: cfg.destination != nil
            )
        }
        return DiagnosticsConfigSnapshot(
            settings: settings,
            transcribeSystemPrompt: transcribeSys,
            translateSystemPrompt: translateSys,
            providers: providerSummaries.isEmpty ? nil : providerSummaries,
            connectors: connectorSummaries.isEmpty ? nil : connectorSummaries
        )
    }

    func currentDiagnosticsSystemSnapshot() -> DiagnosticsSystemSnapshot {
        DiagnosticsSystemSnapshot.current(
            previousUncleanExit: VoxtCrashRecorder.shared.previousUncleanExit,
            historyCount: historyTotalCount,
            unsentTakeCount: unsent.count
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
            systemSnapshot: currentDiagnosticsSystemSnapshot(),
            crashArtifacts: VoxtCrashRecorder.shared.collectArtifacts(),
            anonymize: anonymize,
            compactPrompts: compactPrompts
        )
    }

    func telemetrySummary(for window: TelemetryTimeWindow) -> TelemetrySummary {
        let runs = telemetryRuns(for: window)
        return TelemetryAnalytics.summarize(runs: runs, window: window)
    }

    func telemetryRuns(for window: TelemetryTimeWindow) -> [DiagnosticsStore.TelemetryRun] {
        DiagnosticsLog.shared.queryTelemetryRuns(since: window.cutoffDate(), limit: 5000)
    }

    func clearTelemetryRuns() {
        DiagnosticsLog.shared.clearTelemetryRuns()
        objectWillChange.send()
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
            systemSnapshot: currentDiagnosticsSystemSnapshot(),
            crashArtifacts: VoxtCrashRecorder.shared.collectArtifacts(),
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
        VoxtCrashRecorder.shared.clearCrashArtifacts()
    }

    var totalDiagnosticEventCount: Int {
        DiagnosticsLog.shared.count + (channel?.keyboardDiagnosticCount() ?? 0)
    }

    /// Re-runs speech recognition + language model processing on a history entry's saved audio
    /// using the currently configured ASR and LLM settings (or an optional one-off Speech override
    /// that leaves global defaults untouched).
    public func retranscribeHistory(
        _ entry: HistoryEntry,
        feature: Feature? = nil,
        speechOverride: SpeechModelSelection? = nil
    ) async throws -> HistoryEntry {
        guard let audioID = entry.audioID else {
            throw SpeechError.noSpeech
        }
        let takesStore = takes
        let recording = try await Task.detached(priority: .userInitiated) {
            try takesStore.recording(audioID)
        }.value
        var snapshot = settings
        if let speechOverride {
            switch speechOverride {
            case .local(let localEngine):
                snapshot.speech.engine = localEngine
                if localEngine == .onDevice {
                    snapshot.speech.localModel = .appleSpeech
                }
            case .remote(let accountID, let modelID):
                if let account = configuredSpeechAccounts.first(where: { $0.id == accountID }),
                   let speechSlot = speechSlotID(for: account) {
                    let canonical = SavedProviderProfile.canonicalPreset(for: speechSlot)
                    let effectiveEP = account.speechEndpoint.isEmpty && account.providerID == "custom"
                        ? account.llmBaseURL
                        : account.speechEndpoint
                    let profile = SavedProviderProfile(
                        id: speechSlot,
                        preset: canonical,
                        label: account.label,
                        endpoint: effectiveEP,
                        model: modelID,
                        appID: account.appID
                    )
                    snapshot.speech.engine = .remote
                    snapshot.upsertSavedSpeechService(profile, activate: true)
                }
            }
        }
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
    /// using the currently configured LLM settings (or a one-off Language override that leaves
    /// global defaults untouched).
    public func reprocessHistoryText(
        _ entry: HistoryEntry,
        feature: Feature? = nil,
        languageOverride: LanguageModelSelection? = nil
    ) async throws -> HistoryEntry {
        let speechText = entry.speech.isEmpty ? entry.result : entry.speech
        var snapshot = settings
        if let languageOverride {
            switch languageOverride {
            case .off:
                snapshot.transcribe.cleanup = false
            case .remote(let accountID, let modelID):
                if let account = configuredLanguageAccounts.first(where: { $0.id == accountID }),
                   let llmSlot = llmSlotID(for: account) {
                    let canonical = SavedProviderProfile.canonicalPreset(for: llmSlot)
                    let profile = SavedProviderProfile(
                        id: llmSlot,
                        preset: canonical,
                        label: account.label,
                        endpoint: account.llmBaseURL,
                        model: modelID
                    )
                    snapshot.transcribe.cleanup = true
                    snapshot.speech.localCleanup = false
                    snapshot.speech.useCloudCleanupWithLocalASR = true
                    snapshot.upsertSavedLanguageModel(profile, activate: true)
                }
            }
        }
        return try await reprocessHistory(entry, speech: speechText, feature: feature ?? entry.feature, snapshot: snapshot)
    }

    /// Options for generating or regenerating a meeting summary (template, steering instruction,
    /// and optional one-off configured provider/model override).
    public struct SummaryRegenerateOptions: Equatable, Sendable {
        public var templateID: String
        public var instruction: String
        public var overrideAccountID: String?
        public var overrideSlotID: String?
        public var overrideModel: String?

        public init(
            templateID: String = "default",
            instruction: String = "",
            overrideAccountID: String? = nil,
            overrideSlotID: String? = nil,
            overrideModel: String? = nil
        ) {
            self.templateID = templateID
            self.instruction = instruction
            self.overrideAccountID = overrideAccountID
            self.overrideSlotID = overrideSlotID
            self.overrideModel = overrideModel
        }
    }

    /// Generates (or regenerates) a structured summary `HistoryArtifact` linked to a recording
    /// via streaming `meeting.summarize.start/poll`, recording an immutable `KotoSummaryVersion`
    /// and persisting to SQLite `artifacts` + `artifact_sources` without duplicating summary text in `history`.
    public func generateMeetingSummary(
        for entry: HistoryEntry,
        existingArtifact: HistoryArtifact? = nil,
        options: SummaryRegenerateOptions = SummaryRegenerateOptions(),
        onDraft: (@MainActor (KotoMeetingSummary) -> Void)? = nil
    ) async throws -> HistoryArtifact {
        let existingSegments = entry.meeting?.segments ?? []
        let existingNotes = entry.meeting?.notes ?? []
        let existingRoster = entry.meeting?.roster ?? KotoSpeakerRoster()
        let fallback = entry.result.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? entry.speech
            : entry.result
        let resolved: (provider: CoreProvider, keyAccount: String, modelLabel: String)
        if let slotID = options.overrideSlotID,
           let custom = settings.resolvedLanguageProvider(
               slotID: slotID,
               accountID: options.overrideAccountID,
               modelOverride: options.overrideModel,
               keys: keys
           ) {
            resolved = custom
        } else if let fallback = settings.resolvedLLMForSummary(keys: keys) {
            resolved = fallback
        } else {
            throw CoreError(code: CoreError.config, message: L("No language model is configured."))
        }
        let wireNotes = existingNotes.map(CoreSessionNote.init(from:))
        let cleanTemplate = options.templateID.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanInstruction = options.instruction.trimmingCharacters(in: .whitespacesAndNewlines)
        let req = MeetingSummaryRequest(
            segments: existingSegments.isEmpty ? nil : existingSegments,
            transcript: existingSegments.isEmpty ? fallback : nil,
            speakerNames: existingRoster.confirmedNames.isEmpty ? nil : existingRoster.confirmedNames,
            durationMS: Int64(max(0, entry.seconds) * 1000),
            mainLanguage: settings.mainLanguage(),
            templateID: cleanTemplate.isEmpty || cleanTemplate == "default" ? nil : cleanTemplate,
            instruction: cleanInstruction.isEmpty ? nil : cleanInstruction,
            notes: wireNotes.isEmpty ? nil : wireNotes,
            provider: resolved.provider
        )
        var working = existingArtifact?.summary.mergingRecordingMetadata(from: entry.meeting) ?? KotoMeetingSummary(
            title: entry.title,
            segments: existingSegments,
            roster: existingRoster,
            notes: existingNotes
        )
        var finalResult: MeetingSummaryResult?
        for try await event in core.streamMeetingSummary(req) {
            switch event {
            case .draft(let draft):
                if let t = draft.title, !t.isEmpty { working.title = t }
                if let b = draft.body, !b.isEmpty { working.body = b }
                if let tk = draft.takeaways, !tk.isEmpty { working.takeaways = tk }
                if let td = draft.todos, !td.isEmpty { working.todos = td }
                onDraft?(working)
            case .completed(let res):
                finalResult = res
            }
        }
        guard let res = finalResult else {
            throw CoreError(code: CoreError.empty, message: L("Summary response was empty."))
        }
        if let rotated = res.rotatedKey, !rotated.isEmpty {
            try? keys.setKey(rotated, for: resolved.keyAccount)
        }
        var artifact = existingArtifact ?? HistoryArtifact(
            kind: .summary,
            sourceRecordingIDs: [entry.id],
            seconds: entry.seconds,
            summary: KotoMeetingSummary()
        )
        artifact.updatedAt = Date()
        artifact.seconds = max(artifact.seconds, entry.seconds)
        artifact.summary.recordVersion(
            title: res.title,
            body: res.body,
            takeaways: res.takeaways ?? [],
            todos: res.todos ?? [],
            templateID: cleanTemplate.isEmpty ? "default" : cleanTemplate,
            modelLabel: resolved.modelLabel,
            instruction: cleanInstruction
        )
        try historyStore.saveArtifact(artifact)
        markFeatureUsed(.multiRecordingSummaries)
        refreshSummaryState(resetPagination: false)
        if existingArtifact == nil && !settings.autoSendConnectorIDs.isEmpty {
            let created = artifact
            Task { @MainActor [weak self] in
                _ = await self?.autoSendArtifactToEnabledConnectors(created)
            }
        }
        return artifact
    }

    /// Regenerates an existing `HistoryArtifact` (1-source or N-source) using its surviving source recordings.
    public func regenerateArtifact(
        _ artifact: HistoryArtifact,
        options: SummaryRegenerateOptions = SummaryRegenerateOptions(),
        onDraft: (@MainActor (KotoMeetingSummary) -> Void)? = nil
    ) async throws -> HistoryArtifact {
        let surviving = artifact.sourceRecordingIDs.compactMap { historyStore.entry(id: $0) }
        if surviving.count == 1 {
            return try await generateMeetingSummary(for: surviving[0], existingArtifact: artifact, options: options, onDraft: onDraft)
        }
        guard !surviving.isEmpty else {
            throw CoreError(code: CoreError.noText, message: L("Source recordings were removed."))
        }
        let sources = buildSummarySources(from: surviving.sorted { $0.date < $1.date })
        guard !sources.isEmpty else {
            throw CoreError(code: CoreError.noText, message: L("Source recordings were removed."))
        }
        let resolved: (provider: CoreProvider, keyAccount: String, modelLabel: String)
        if let slotID = options.overrideSlotID,
           let custom = settings.resolvedLanguageProvider(
               slotID: slotID,
               accountID: options.overrideAccountID,
               modelOverride: options.overrideModel,
               keys: keys
           ) {
            resolved = custom
        } else if let fallback = settings.resolvedLLMForSummary(keys: keys) {
            resolved = fallback
        } else {
            throw CoreError(code: CoreError.config, message: L("No language model is configured."))
        }
        let totalSeconds = surviving.reduce(0.0) { $0 + max(0, $1.seconds) }
        let cleanTemplate = options.templateID.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanInstruction = options.instruction.trimmingCharacters(in: .whitespacesAndNewlines)
        let req = MeetingSummaryRequest(
            durationMS: Int64(max(0, totalSeconds) * 1000),
            mainLanguage: settings.mainLanguage(),
            templateID: cleanTemplate.isEmpty || cleanTemplate == "default" ? nil : cleanTemplate,
            instruction: cleanInstruction.isEmpty ? nil : cleanInstruction,
            sources: sources,
            provider: resolved.provider
        )
        var working = artifact.summary
        var finalResult: MeetingSummaryResult?
        for try await event in core.streamMeetingSummary(req) {
            switch event {
            case .draft(let draft):
                if let t = draft.title, !t.isEmpty { working.title = t }
                if let b = draft.body, !b.isEmpty { working.body = b }
                if let tk = draft.takeaways, !tk.isEmpty { working.takeaways = tk }
                if let td = draft.todos, !td.isEmpty { working.todos = td }
                onDraft?(working)
            case .completed(let res):
                finalResult = res
            }
        }
        guard let res = finalResult else {
            throw CoreError(code: CoreError.empty, message: L("Summary response was empty."))
        }
        if let rotated = res.rotatedKey, !rotated.isEmpty {
            try? keys.setKey(rotated, for: resolved.keyAccount)
        }
        var updated = artifact
        updated.updatedAt = Date()
        updated.seconds = max(updated.seconds, totalSeconds)
        updated.summary.recordVersion(
            title: res.title,
            body: res.body,
            takeaways: res.takeaways ?? [],
            todos: res.todos ?? [],
            templateID: cleanTemplate.isEmpty ? "default" : cleanTemplate,
            modelLabel: resolved.modelLabel,
            instruction: cleanInstruction
        )
        try historyStore.saveArtifact(updated)
        refreshSummaryState(resetPagination: false)
        return updated
    }

    /// Switches the active summary version (`v1` / `v2` / ...) on a `HistoryArtifact` and persists it.
    public func selectSummaryVersion(id versionID: String, for artifact: HistoryArtifact) -> HistoryArtifact {
        var updated = artifact
        guard updated.summary.selectVersion(id: versionID) else { return artifact }
        updated.updatedAt = Date()
        if (try? historyStore.saveArtifact(updated)) != nil {
            refreshSummaryState(resetPagination: false)
        }
        return updated
    }

    /// Permanently deletes derived artifacts (`artifacts` + `artifact_sources`) while leaving
    /// every underlying recording and audio file untouched.
    public func deleteArtifacts(_ ids: Set<UUID>) {
        guard !ids.isEmpty else { return }
        _ = try? historyStore.deleteArtifacts(ids)
        for id in ids {
            session.clearSummaryIfMatching(artifactID: id)
        }
        refreshSummaryState(resetPagination: false)
    }

    /// Binds a human-confirmed display name for a speaker in a saved recording and persists it.
    public func renameSpeaker(speakerID: String, displayName: String, for entry: HistoryEntry) -> HistoryEntry {
        var meeting = entry.meeting ?? KotoMeetingSummary()
        meeting.clearSummary()
        meeting.roster.bind(speakerID: speakerID, displayName: displayName)
        var updated = entry
        updated.meeting = meeting
        if (try? historyStore.replace(updated)) != nil {
            reloadHistory()
        }
        return updated
    }

    /// Answers a grounded follow-up question for a `HistoryArtifact` using its summary and
    /// any surviving source recordings.
    public func askArtifactFollowUp(
        for artifact: HistoryArtifact,
        question: String,
        history: [MeetingFollowUpMessage] = []
    ) async throws -> MeetingFollowUpResult {
        guard let resolved = settings.resolvedLLMForSummary(keys: keys) else {
            throw CoreError(code: CoreError.config, message: L("No language model is configured."))
        }
        let surviving = artifact.sourceRecordingIDs.compactMap { historyStore.entry(id: $0) }
        let single = surviving.count == 1 ? surviving[0] : nil
        let segments = single?.meeting?.segments ?? []
        let fallback = surviving.map { rec -> String in
            let text = rec.result.trimmingCharacters(in: .whitespacesAndNewlines)
            return text.isEmpty ? rec.speech : text
        }.filter { !$0.isEmpty }.joined(separator: "\n\n")
        let req = MeetingFollowUpRequest(
            segments: segments.isEmpty ? nil : segments,
            transcript: segments.isEmpty ? (fallback.isEmpty ? nil : fallback) : nil,
            speakerNames: single?.meeting?.roster.confirmedNames,
            summaryTitle: artifact.summary.title,
            summaryBody: artifact.summary.body,
            takeaways: artifact.summary.takeaways,
            todos: artifact.summary.todos,
            history: history.isEmpty ? nil : history,
            question: question,
            mainLanguage: settings.mainLanguage(),
            provider: resolved.provider
        )
        let res = try await core.followUpMeeting(req)
        if let rotated = res.rotatedKey, !rotated.isEmpty {
            try? keys.setKey(rotated, for: resolved.keyAccount)
        }
        return res
    }

    /// Answers a grounded follow-up question for a saved recording using the summary LLM role.
    public func askMeetingFollowUp(
        for entry: HistoryEntry,
        summary: KotoMeetingSummary? = nil,
        question: String,
        history: [MeetingFollowUpMessage] = []
    ) async throws -> MeetingFollowUpResult {
        guard let resolved = settings.resolvedLLMForSummary(keys: keys) else {
            throw CoreError(code: CoreError.config, message: L("No language model is configured."))
        }
        let segments = entry.meeting?.segments ?? []
        let fallback = entry.result.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? entry.speech
            : entry.result
        let activeSummary = summary ?? entry.meeting
        let req = MeetingFollowUpRequest(
            segments: segments.isEmpty ? nil : segments,
            transcript: segments.isEmpty ? fallback : nil,
            speakerNames: entry.meeting?.roster.confirmedNames,
            summaryTitle: activeSummary?.title,
            summaryBody: activeSummary?.body,
            takeaways: activeSummary?.takeaways,
            todos: activeSummary?.todos,
            history: history.isEmpty ? nil : history,
            question: question,
            mainLanguage: settings.mainLanguage(),
            provider: resolved.provider
        )
        let res = try await core.followUpMeeting(req)
        if let rotated = res.rotatedKey, !rotated.isEmpty {
            try? keys.setKey(rotated, for: resolved.keyAccount)
        }
        return res
    }

    /// Synthesizes a first-class combined `HistoryArtifact` (`kind = .summary`) across 2..N selected
    /// recordings in chronological order, persisting N:M links in `artifact_sources` without adding
    /// any fake row to `history`.
    public func combineHistorySummaries(
        _ entries: [HistoryEntry],
        options: SummaryRegenerateOptions = SummaryRegenerateOptions(),
        onDraft: (@MainActor (KotoMeetingSummary) -> Void)? = nil
    ) async throws -> HistoryArtifact {
        let chronological = entries.sorted { $0.date < $1.date }
        let sources = buildSummarySources(from: chronological)
        guard !sources.isEmpty else {
            throw CoreError(code: CoreError.noText, message: L("No transcripts selected."))
        }
        let resolved: (provider: CoreProvider, keyAccount: String, modelLabel: String)
        if let slotID = options.overrideSlotID,
           let custom = settings.resolvedLanguageProvider(
               slotID: slotID,
               accountID: options.overrideAccountID,
               modelOverride: options.overrideModel,
               keys: keys
           ) {
            resolved = custom
        } else if let fallback = settings.resolvedLLMForSummary(keys: keys) {
            resolved = fallback
        } else {
            throw CoreError(code: CoreError.config, message: L("No language model is configured."))
        }
        let totalSeconds = chronological.reduce(0.0) { $0 + max(0, $1.seconds) }
        let cleanTemplate = options.templateID.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanInstruction = options.instruction.trimmingCharacters(in: .whitespacesAndNewlines)
        let req = MeetingSummaryRequest(
            durationMS: Int64(max(0, totalSeconds) * 1000),
            mainLanguage: settings.mainLanguage(),
            templateID: cleanTemplate.isEmpty || cleanTemplate == "default" ? nil : cleanTemplate,
            instruction: cleanInstruction.isEmpty ? nil : cleanInstruction,
            sources: sources,
            provider: resolved.provider
        )
        var working = KotoMeetingSummary()
        var finalResult: MeetingSummaryResult?
        for try await event in core.streamMeetingSummary(req) {
            switch event {
            case .draft(let draft):
                if let t = draft.title, !t.isEmpty { working.title = t }
                if let b = draft.body, !b.isEmpty { working.body = b }
                if let tk = draft.takeaways, !tk.isEmpty { working.takeaways = tk }
                if let td = draft.todos, !td.isEmpty { working.todos = td }
                onDraft?(working)
            case .completed(let res):
                finalResult = res
            }
        }
        guard let res = finalResult else {
            throw CoreError(code: CoreError.empty, message: L("Summary response was empty."))
        }
        if let rotated = res.rotatedKey, !rotated.isEmpty {
            try? keys.setKey(rotated, for: resolved.keyAccount)
        }
        var summary = KotoMeetingSummary()
        summary.recordVersion(
            title: res.title,
            body: res.body,
            takeaways: res.takeaways ?? [],
            todos: res.todos ?? [],
            templateID: cleanTemplate.isEmpty ? "default" : cleanTemplate,
            modelLabel: resolved.modelLabel,
            instruction: cleanInstruction
        )
        let artifact = HistoryArtifact(
            kind: .summary,
            sourceRecordingIDs: chronological.map(\.id),
            seconds: totalSeconds,
            summary: summary
        )
        try historyStore.saveArtifact(artifact)
        markFeatureUsed(.multiRecordingSummaries)
        refreshSummaryState(resetPagination: false)
        if !settings.autoSendConnectorIDs.isEmpty {
            let created = artifact
            Task { @MainActor [weak self] in
                _ = await self?.autoSendArtifactToEnabledConnectors(created)
            }
        }
        return artifact
    }

    /// Combines 2..N selected `HistoryArtifact` summaries by taking the chronological union of their
    /// surviving source recordings (falling back to the artifacts' markdown if all sources were removed).
    public func combineArtifacts(
        _ artifacts: [HistoryArtifact],
        options: SummaryRegenerateOptions = SummaryRegenerateOptions(),
        onDraft: (@MainActor (KotoMeetingSummary) -> Void)? = nil
    ) async throws -> HistoryArtifact {
        var seenRecs = Set<UUID>()
        var surviving: [HistoryEntry] = []
        for art in artifacts {
            for rid in art.sourceRecordingIDs where seenRecs.insert(rid).inserted {
                if let rec = historyStore.entry(id: rid) {
                    surviving.append(rec)
                }
            }
        }
        if surviving.count >= 2 {
            return try await combineHistorySummaries(surviving, options: options, onDraft: onDraft)
        }
        let formatter = DateFormatter()
        formatter.dateStyle = .short
        formatter.timeStyle = .short
        let sorted = artifacts.sorted { $0.createdAt < $1.createdAt }
        let sources: [MeetingSummarySource] = sorted.compactMap { art in
            let md = art.summary.markdownSummary().trimmingCharacters(in: .whitespacesAndNewlines)
            guard !md.isEmpty else { return nil }
            return MeetingSummarySource(
                id: art.id.uuidString,
                title: art.displayTitle.isEmpty ? nil : art.displayTitle,
                dateLabel: formatter.string(from: art.createdAt),
                durationMS: Int64(max(0, art.seconds) * 1000),
                transcript: md
            )
        }
        guard !sources.isEmpty else {
            throw CoreError(code: CoreError.noText, message: L("No summaries selected."))
        }
        let resolved: (provider: CoreProvider, keyAccount: String, modelLabel: String)
        if let slotID = options.overrideSlotID,
           let custom = settings.resolvedLanguageProvider(
               slotID: slotID,
               accountID: options.overrideAccountID,
               modelOverride: options.overrideModel,
               keys: keys
           ) {
            resolved = custom
        } else if let fallback = settings.resolvedLLMForSummary(keys: keys) {
            resolved = fallback
        } else {
            throw CoreError(code: CoreError.config, message: L("No language model is configured."))
        }
        let hasOverlap: Bool = {
            var seen = Set<UUID>()
            for art in sorted {
                for rid in art.sourceRecordingIDs {
                    if !seen.insert(rid).inserted { return true }
                }
            }
            return false
        }()
        let totalSeconds: Double
        if let only = surviving.first, surviving.count == 1, sorted.allSatisfy({ $0.sourceRecordingIDs.contains(only.id) }) {
            totalSeconds = max(0, only.seconds)
        } else if hasOverlap {
            let uniqueRecSeconds = surviving.reduce(0.0) { $0 + max(0, $1.seconds) }
            totalSeconds = max(uniqueRecSeconds, sorted.map { max(0, $0.seconds) }.max() ?? 0)
        } else {
            totalSeconds = sorted.reduce(0.0) { $0 + max(0, $1.seconds) }
        }
        let cleanTemplate = options.templateID.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanInstruction = options.instruction.trimmingCharacters(in: .whitespacesAndNewlines)
        let req = MeetingSummaryRequest(
            durationMS: Int64(max(0, totalSeconds) * 1000),
            mainLanguage: settings.mainLanguage(),
            templateID: cleanTemplate.isEmpty || cleanTemplate == "default" ? nil : cleanTemplate,
            instruction: cleanInstruction.isEmpty ? nil : cleanInstruction,
            sources: sources,
            provider: resolved.provider
        )
        var working = KotoMeetingSummary()
        var finalResult: MeetingSummaryResult?
        for try await event in core.streamMeetingSummary(req) {
            switch event {
            case .draft(let draft):
                if let t = draft.title, !t.isEmpty { working.title = t }
                if let b = draft.body, !b.isEmpty { working.body = b }
                if let tk = draft.takeaways, !tk.isEmpty { working.takeaways = tk }
                if let td = draft.todos, !td.isEmpty { working.todos = td }
                onDraft?(working)
            case .completed(let res):
                finalResult = res
            }
        }
        guard let res = finalResult else {
            throw CoreError(code: CoreError.empty, message: L("Summary response was empty."))
        }
        if let rotated = res.rotatedKey, !rotated.isEmpty {
            try? keys.setKey(rotated, for: resolved.keyAccount)
        }
        var summary = KotoMeetingSummary()
        summary.recordVersion(
            title: res.title,
            body: res.body,
            takeaways: res.takeaways ?? [],
            todos: res.todos ?? [],
            templateID: cleanTemplate.isEmpty ? "default" : cleanTemplate,
            modelLabel: resolved.modelLabel,
            instruction: cleanInstruction
        )
        let combined = HistoryArtifact(
            kind: .summary,
            sourceRecordingIDs: surviving.map(\.id),
            seconds: totalSeconds,
            summary: summary
        )
        try historyStore.saveArtifact(combined)
        markFeatureUsed(.multiRecordingSummaries)
        refreshSummaryState(resetPagination: false)
        return await autoSendArtifactToEnabledConnectors(combined)
    }

    private func buildSummarySources(from entries: [HistoryEntry]) -> [MeetingSummarySource] {
        let formatter = DateFormatter()
        formatter.dateStyle = .short
        formatter.timeStyle = .short
        return entries.compactMap { item in
            let segments = item.meeting?.segments ?? []
            let fallback = item.result.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? item.speech
                : item.result
            let trimmedFallback = fallback.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !segments.isEmpty || !trimmedFallback.isEmpty else { return nil }
            let notes = (item.meeting?.notes ?? []).map(CoreSessionNote.init(from:))
            let names = item.meeting?.roster.confirmedNames ?? [:]
            return MeetingSummarySource(
                id: item.id.uuidString,
                title: item.title.isEmpty ? nil : item.title,
                dateLabel: formatter.string(from: item.date),
                durationMS: Int64(max(0, item.seconds) * 1000),
                segments: segments.isEmpty ? nil : segments,
                transcript: segments.isEmpty ? trimmedFallback : nil,
                speakerNames: names.isEmpty ? nil : names,
                notes: notes.isEmpty ? nil : notes
            )
        }
    }

    /// Summary of a batch history re-transcribe or re-process operation.
    public struct BatchHistoryResult: Equatable, Sendable {
        public let total: Int
        public let succeeded: Int
        public let skipped: Int
        public let failed: Int
        public let firstError: String?
    }

    public func dismissHistoryFeedbackNotice() {
        historyFeedbackNotice = nil
    }

    public func cancelHistoryBatchJob() {
        historyBatchTask?.cancel()
        historyBatchTask = nil
        historyBatchTaskID = nil
        activeHistoryBatchJob = nil
    }

    public func startHistoryBatchCombine(entries: [HistoryEntry]) {
        guard !entries.isEmpty else {
            historyFeedbackNotice = HistoryFeedbackNotice(tone: .warning, message: L("No transcripts selected."))
            return
        }
        historyBatchTask?.cancel()
        historyFeedbackNotice = nil
        let isSingle = entries.count == 1
        let token = UUID()
        historyBatchTaskID = token
        activeHistoryBatchJob = HistoryBatchJobState(
            kind: .combine,
            title: isSingle ? L("Generating summary…") : L("Combining %d items…", entries.count),
            completed: 0,
            total: entries.count
        )
        let beginBG = SessionEnvironment.defaultBeginBackgroundTask
        historyBatchTask = Task { @MainActor [weak self] in
            var endBG: (() -> Void)?
            endBG = beginBG?("voxt.history.combine") { [weak self] in
                Task { @MainActor in self?.historyBatchTask?.cancel() }
            }
            defer {
                endBG?()
                if self?.historyBatchTaskID == token {
                    self?.activeHistoryBatchJob = nil
                    self?.historyBatchTask = nil
                    self?.historyBatchTaskID = nil
                }
            }
            guard let self else { return }
            do {
                let created: HistoryArtifact
                if isSingle {
                    created = try await self.generateMeetingSummary(for: entries[0], existingArtifact: nil)
                } else {
                    created = try await self.combineHistorySummaries(entries)
                }
                guard !Task.isCancelled, self.historyBatchTaskID == token else { return }
                self.pendingCombinedArtifact = created
                self.historyFeedbackNotice = HistoryFeedbackNotice(
                    tone: .success,
                    message: isSingle ? L("Summary created") : L("Combined summary created")
                )
            } catch is CancellationError {
                return
            } catch {
                guard !Task.isCancelled, self.historyBatchTaskID == token else { return }
                let msg = VoxtErrorDisplay.message(for: error)
                let tone: VoxtNoticeTone = Self.isWarningLikeError(error) ? .warning : .error
                self.historyFeedbackNotice = HistoryFeedbackNotice(tone: tone, message: msg)
            }
        }
    }

    public func startHistoryBatchCombine(artifacts: [HistoryArtifact]) {
        guard !artifacts.isEmpty else {
            historyFeedbackNotice = HistoryFeedbackNotice(tone: .warning, message: L("No summaries selected."))
            return
        }
        historyBatchTask?.cancel()
        historyFeedbackNotice = nil
        let token = UUID()
        historyBatchTaskID = token
        activeHistoryBatchJob = HistoryBatchJobState(
            kind: .combine,
            title: L("Combining %d items…", artifacts.count),
            completed: 0,
            total: artifacts.count
        )
        let beginBG = SessionEnvironment.defaultBeginBackgroundTask
        historyBatchTask = Task { @MainActor [weak self] in
            var endBG: (() -> Void)?
            endBG = beginBG?("voxt.history.combineArtifacts") { [weak self] in
                Task { @MainActor in self?.historyBatchTask?.cancel() }
            }
            defer {
                endBG?()
                if self?.historyBatchTaskID == token {
                    self?.activeHistoryBatchJob = nil
                    self?.historyBatchTask = nil
                    self?.historyBatchTaskID = nil
                }
            }
            guard let self else { return }
            do {
                let created = try await self.combineArtifacts(artifacts)
                guard !Task.isCancelled, self.historyBatchTaskID == token else { return }
                self.pendingCombinedArtifact = created
                self.historyFeedbackNotice = HistoryFeedbackNotice(tone: .success, message: L("Combined summary created"))
            } catch is CancellationError {
                return
            } catch {
                guard !Task.isCancelled, self.historyBatchTaskID == token else { return }
                let msg = VoxtErrorDisplay.message(for: error)
                let tone: VoxtNoticeTone = Self.isWarningLikeError(error) ? .warning : .error
                self.historyFeedbackNotice = HistoryFeedbackNotice(tone: tone, message: msg)
            }
        }
    }

    public func startHistoryBatchRetranscribe(entries: [HistoryEntry], unsentTakes: [Take]) {
        let total = entries.count + unsentTakes.count
        guard total > 0 else { return }
        historyBatchTask?.cancel()
        historyFeedbackNotice = nil
        let token = UUID()
        historyBatchTaskID = token
        activeHistoryBatchJob = HistoryBatchJobState(
            kind: .retranscribe,
            title: L("Re-transcribing %d/%d…", 1, total),
            completed: 0,
            total: total
        )
        let beginBG = SessionEnvironment.defaultBeginBackgroundTask
        historyBatchTask = Task { @MainActor [weak self] in
            var endBG: (() -> Void)?
            endBG = beginBG?("voxt.history.retranscribe") { [weak self] in
                Task { @MainActor in self?.historyBatchTask?.cancel() }
            }
            defer {
                endBG?()
                if self?.historyBatchTaskID == token {
                    self?.activeHistoryBatchJob = nil
                    self?.historyBatchTask = nil
                    self?.historyBatchTaskID = nil
                }
            }
            guard let self else { return }
            let result = await self.batchRetranscribeSelection(entries: entries, unsentTakes: unsentTakes) { current, count in
                guard self.historyBatchTaskID == token else { return }
                self.activeHistoryBatchJob?.completed = max(0, current - 1)
                self.activeHistoryBatchJob?.total = count
                self.activeHistoryBatchJob?.title = L("Re-transcribing %d/%d…", current, count)
            }
            guard !Task.isCancelled, self.historyBatchTaskID == token else { return }
            self.historyFeedbackNotice = self.feedbackNotice(for: result, skipIsAudio: true)
        }
    }

    public func startHistoryBatchReprocess(entries: [HistoryEntry]) {
        let total = entries.count
        guard total > 0 else { return }
        historyBatchTask?.cancel()
        historyFeedbackNotice = nil
        let token = UUID()
        historyBatchTaskID = token
        activeHistoryBatchJob = HistoryBatchJobState(
            kind: .reprocess,
            title: L("Re-processing %d/%d…", 1, total),
            completed: 0,
            total: total
        )
        let beginBG = SessionEnvironment.defaultBeginBackgroundTask
        historyBatchTask = Task { @MainActor [weak self] in
            var endBG: (() -> Void)?
            endBG = beginBG?("voxt.history.reprocess") { [weak self] in
                Task { @MainActor in self?.historyBatchTask?.cancel() }
            }
            defer {
                endBG?()
                if self?.historyBatchTaskID == token {
                    self?.activeHistoryBatchJob = nil
                    self?.historyBatchTask = nil
                    self?.historyBatchTaskID = nil
                }
            }
            guard let self else { return }
            let result = await self.batchReprocessHistoryText(entries) { current, count in
                guard self.historyBatchTaskID == token else { return }
                self.activeHistoryBatchJob?.completed = max(0, current - 1)
                self.activeHistoryBatchJob?.total = count
                self.activeHistoryBatchJob?.title = L("Re-processing %d/%d…", current, count)
            }
            guard !Task.isCancelled, self.historyBatchTaskID == token else { return }
            self.historyFeedbackNotice = self.feedbackNotice(for: result, skipIsAudio: false)
        }
    }

    private func feedbackNotice(for result: BatchHistoryResult, skipIsAudio: Bool) -> HistoryFeedbackNotice {
        if result.failed > 0, let err = result.firstError {
            let tone: VoxtNoticeTone = result.succeeded == 0 ? .error : .warning
            return HistoryFeedbackNotice(
                tone: tone,
                message: L("Updated %d, failed %d: %@", result.succeeded, result.failed, err)
            )
        }
        if result.skipped > 0 {
            let msg = skipIsAudio
                ? L("Updated %d (%d skipped without audio)", result.succeeded, result.skipped)
                : L("Updated %d items (%d skipped)", result.succeeded, result.skipped)
            return HistoryFeedbackNotice(tone: .neutral, message: msg)
        }
        return HistoryFeedbackNotice(tone: .success, message: L("Updated %d items", result.succeeded))
    }

    private static func isWarningLikeError(_ error: Error) -> Bool {
        if let core = error as? CoreError, core.code == CoreError.config, core.field == "sign_in" {
            return true
        }
        let lower = error.localizedDescription.lowercased()
        return lower.contains("llm.sign_in") || lower.contains("sign-in expired")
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

    /// Exports selected history entries off `@MainActor` so large WAV exports never stall UI responsiveness.
    public func exportHistoryAsync(_ entries: [HistoryEntry], options: HistoryExportOptions) async throws -> HistoryExportBundle {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-exports", isDirectory: true)
        let labels = HistoryExportLabels(
            cleaned: L("Cleaned text"),
            rawTranscript: L("Raw transcript"),
            audio: L("Audio recordings")
        )
        let takesStore = takes
        return try await Task.detached(priority: .userInitiated) {
            Self.pruneOldExportsStatic(in: root)
            return try HistoryExporter.export(
                entries: entries,
                options: options,
                rootDirectory: root,
                labels: labels,
                audioURLFor: { entry in
                    guard let audioID = entry.audioID else { return nil }
                    return try? takesStore.exportWAV(audioID)
                }
            )
        }.value
    }

    private func pruneOldExports(in root: URL) {
        Self.pruneOldExportsStatic(in: root)
    }

    private nonisolated static func pruneOldExportsStatic(in root: URL) {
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
        persistRotatedLanguageModelKey(answer.rotatedKey, preset: snapshot.languageModel.preset)
        let retryLLMRan = (targetFeature != .transcribe || snapshot.transcribe.cleanup)
        let llmMs: Int? = retryLLMRan ? Int(llmStart.duration(to: ContinuousClock.now).components.seconds * 1000
                        + llmStart.duration(to: ContinuousClock.now).components.attoseconds / 1_000_000_000_000_000) : nil
        let speechLabel: String = {
            if snapshot.speech.engine == .onDevice {
                return snapshot.speech.effectiveLocalModel == .qwen3ASR17BANE ? L("Qwen3-ASR 1.7B (ANE)") : L("Apple Speech")
            }
            if snapshot.speech.engine == .local { return snapshot.speech.localRecognition.name }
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
        let retryLLMModel: String? = {
            guard retryLLMRan else { return nil }
            let configured = snapshot.languageModel.model.trimmingCharacters(in: .whitespacesAndNewlines)
            return configured.isEmpty ? llmLabel : configured
        }()
        let metrics = HistoryPerformanceMetrics(
            totalMs: asrMs + (llmMs ?? 0),
            asrMs: asrMs,
            llmMs: llmMs,
            speechEngine: speechLabel,
            llmProvider: retryLLMRan ? llmLabel : "",
            llmModel: retryLLMModel,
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
        let usesLocalANE = snapshot.speech.engine == .localANE
            || (snapshot.speech.engine == .onDevice && snapshot.speech.effectiveLocalModel == .qwen3ASR17BANE)
        let effectiveMaxConcurrency = min(maxConcurrency, usesLocalANE ? 1 : 2)
        let limit = max(1, min(effectiveMaxConcurrency, total))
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
                            let display = VoxtErrorDisplay.message(for: error)
                            let msg = display.isEmpty ? L("Transcription failed.") : display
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
                            let display = VoxtErrorDisplay.message(for: error)
                            let msg = display.isEmpty ? L("Transcription failed.") : display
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
                        return .failed(VoxtErrorDisplay.message(for: error))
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
        let answer = try await LocalSwitchCore.$speech.withValue(snapshot.speech) {
            try await core.process(request)
        }
        persistRotatedLanguageModelKey(answer.rotatedKey, preset: snapshot.languageModel.preset)
        let rerunLLMRan = (feature != .transcribe || snapshot.transcribe.cleanup)
        let llmMs: Int? = rerunLLMRan ? Int(llmStart.duration(to: ContinuousClock.now).components.seconds * 1000
                        + llmStart.duration(to: ContinuousClock.now).components.attoseconds / 1_000_000_000_000_000) : nil
        let speechLabel: String = {
            if snapshot.speech.engine == .onDevice {
                return snapshot.speech.effectiveLocalModel == .qwen3ASR17BANE ? L("Qwen3-ASR 1.7B (ANE)") : L("Apple Speech")
            }
            if snapshot.speech.engine == .local { return snapshot.speech.localRecognition.name }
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
        let rerunLLMModel: String? = {
            guard rerunLLMRan else { return nil }
            let configured = snapshot.languageModel.model.trimmingCharacters(in: .whitespacesAndNewlines)
            return configured.isEmpty ? llmLabel : configured
        }()
        let metrics = HistoryPerformanceMetrics(
            totalMs: (asrMs ?? 0) + (llmMs ?? 0),
            asrMs: asrMs,
            llmMs: llmMs,
            speechEngine: asrMs != nil ? speechLabel : entry.metrics?.speechEngine,
            llmProvider: rerunLLMRan ? llmLabel : "",
            llmModel: rerunLLMModel,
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
        let activeIDs = Set([session.activeTakeID, dictation?.activeTakeID, retrying.activeTakeID].compactMap { $0 })
        _ = takes.recoverStaleRecordings(excluding: activeIDs)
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
                TelemetryAnalytics.recordPendingKeyboardRun(entry.item, failedError: failedErr)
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
            TelemetryAnalytics.recordPendingKeyboardRun(entry.item)
            let entryMetrics: HistoryPerformanceMetrics? = entry.item.totalMs.map { totalMs in
                let speechLabel: String = {
                    if let model = entry.item.speechModel?.trimmingCharacters(in: .whitespacesAndNewlines), !model.isEmpty {
                        return model
                    }
                    return entry.item.speechProvider ?? ""
                }()
                let llmModel: String? = {
                    let trimmed = entry.item.llmModel?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                    return trimmed.isEmpty ? nil : trimmed
                }()
                return HistoryPerformanceMetrics(
                    totalMs: totalMs,
                    dspMs: entry.item.dspMs,
                    asrMs: entry.item.asrMs,
                    llmMs: entry.item.llmMs,
                    speechEngine: speechLabel,
                    llmProvider: entry.item.llmProvider ?? "",
                    llmModel: llmModel,
                    path: "keyboard_direct",
                    breakdown: entry.item.breakdown
                )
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
                speechLevelDB: entry.item.speechLevelDB,
                metrics: entryMetrics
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
        if keyboardWokenForNoiseCancel { return true }
        return !experimentalMicSupportsStandaloneCapture
    }

    /// True when the active remote speech service supports standalone in-keyboard recording
    /// (independent of whether the user has turned the experimental toggle on yet).
    public var canSupportInKeyboardMic: Bool {
        guard settings.speech.engine == .remote, isActiveSpeechModelConfigured else { return false }
        let sp = speechPreset
        let resolvedEndpoint = settings.speech.endpoint.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? (sp?.endpoint ?? "")
            : settings.speech.endpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        let probe = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: settings.speech.engine.rawValue,
            speechPreset: settings.speech.preset,
            speechEndpoint: resolvedEndpoint
        )
        return probe.supportsStandaloneCapture
    }

    /// Actionable explanation shown in an alert when a user taps "Record right in the keyboard"
    /// while using a speech engine that cannot run directly inside the iOS keyboard extension.
    public var inKeyboardMicUnavailableMessage: String {
        switch settings.speech.engine {
        case .local, .localANE:
            return L("You are using %@ on this iPhone. iOS limits keyboard extensions to about 60 MB of memory, so on-device models can only run in the main app's background mic. Switch to a remote speech service to record directly in the keyboard.", speechDisplayName)
        case .onDevice:
            return L("You are using Apple Speech. Direct in-keyboard recording currently only supports remote speech services, so Voxt uses the main app's background mic instead. Switch to a remote speech service to turn this on.")
        case .remote:
            return L("Your current speech service (%@) does not support direct in-keyboard recording. Switch to a supported remote speech service to turn this on.", speechDisplayName)
        }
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

    /// True when the remote update feed requires updating past `minSupportedBuild`.
    public var isAppUpdateMandatory: Bool {
        appUpdateState.availability?.isMandatory == true
    }

    /// True when the non-intrusive Voice home update card should be shown.
    /// Never interrupts active recording or transcribing.
    public var shouldShowUpdateBanner: Bool {
        session.state == .idle && (appUpdateState.availability?.shouldShowBanner == true)
    }

    private func persistUpdateBackoff() async {
        let snapshot = await updateChecker.backoffSnapshot()
        if snapshot.consecutiveFailures > 0 {
            defaults.set(snapshot.consecutiveFailures, forKey: AppUpdateChecker.failureCountDefaultsKey)
        } else {
            defaults.removeObject(forKey: AppUpdateChecker.failureCountDefaultsKey)
        }
        if let nextRetry = snapshot.nextAllowedAutoAttemptAt {
            defaults.set(nextRetry, forKey: AppUpdateChecker.nextAutoRetryDefaultsKey)
        } else {
            defaults.removeObject(forKey: AppUpdateChecker.nextAutoRetryDefaultsKey)
        }
    }

    /// Throttled silent update check triggered when the Main App enters foreground.
    /// Offline or transient network failures are ignored silently with exponential backoff.
    public func checkForAppUpdatesIfNeeded(now: Date = Date()) async {
        guard AppReleasePolicy.allowsExternalUpdateFeed, session.state == .idle else { return }
        let dismissed = defaults.object(forKey: AppUpdateChecker.dismissedBuildDefaultsKey) as? Int
        let result = await updateChecker.check(manual: false, now: now, dismissedBuild: dismissed)
        switch result {
        case .checked(let availability, let checkedAt):
            defaults.set(checkedAt, forKey: AppUpdateChecker.lastCheckedDefaultsKey)
            await persistUpdateBackoff()
            syncUpdateHintStore(availability: availability, checkedAt: checkedAt)
            appUpdateState = result
            if availability.isMandatory {
                showAppUpdateSheet = true
            }
        case .failed:
            await persistUpdateBackoff()
        case .idle, .checking:
            break
        }
    }

    /// Explicit user-triggered update check from Settings → About (bypasses throttle).
    public func checkForAppUpdatesNow(now: Date = Date(), presentSheetIfAvailable: Bool = true) async {
        guard AppReleasePolicy.allowsExternalUpdateFeed else { return }
        appUpdateState = .checking
        let dismissed = defaults.object(forKey: AppUpdateChecker.dismissedBuildDefaultsKey) as? Int
        let result = await updateChecker.check(manual: true, now: now, dismissedBuild: dismissed)
        appUpdateState = result
        if case .checked(let availability, let checkedAt) = result {
            defaults.set(checkedAt, forKey: AppUpdateChecker.lastCheckedDefaultsKey)
            await persistUpdateBackoff()
            syncUpdateHintStore(availability: availability, checkedAt: checkedAt)
            if presentSheetIfAvailable && availability.availableRelease != nil {
                showAppUpdateSheet = true
            }
        }
    }

    /// Snoozes the Home update card for the currently offered build number until a newer build ships.
    public func dismissAppUpdateBanner() {
        guard !isAppUpdateMandatory else {
            showAppUpdateSheet = true
            return
        }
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

    private var keyboardMicSyncTask: Task<Void, Never>?
    /// The load a keyboard appearance asked for, and its one retry.
    var keyboardRestore: Task<Void, Never>?

    /// Syncs the non-secret Developer Option snapshot (including pre-rendered Go
    /// `internal/compose` system prompts) for optional experimental in-keyboard capture.
    /// API keys stay strictly in shared Keychain.
    func syncExperimentalKeyboardMicConfig() {
        guard let channel else { return }
        let sp = speechPreset
        let lp = preset
        let speechConfigured = isActiveSpeechModelConfigured
        let llmConfigured = isActiveLanguageModelConfigured
        let speechCanonical = SavedProviderProfile.canonicalPreset(for: settings.speech.preset)
        let llmCanonical = SavedProviderProfile.canonicalPreset(for: settings.languageModel.preset)
        let resolvedSpeechEndpoint: String = speechConfigured
            ? (settings.speech.endpoint.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? (sp?.endpoint ?? "")
                : settings.speech.endpoint.trimmingCharacters(in: .whitespacesAndNewlines))
            : ""
        let resolvedSpeechModel: String = speechConfigured
            ? settings.speech.model.trimmingCharacters(in: .whitespacesAndNewlines)
            : ""
        let resolvedLLMBase: String = llmConfigured
            ? (settings.languageModel.baseURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? (lp?.baseURL ?? "")
                : settings.languageModel.baseURL.trimmingCharacters(in: .whitespacesAndNewlines))
            : ""
        let resolvedLLMModel: String = llmConfigured
            ? settings.languageModel.model.trimmingCharacters(in: .whitespacesAndNewlines)
            : ""
        let speechLang: String? = settings.general.otherLanguages.isEmpty ? settings.mainLanguage() : nil
        let terms = settings.activeTerms.map(\.term)
        let aliases = settings.activeTerms.compactMap { entry -> DictionaryAliasEntry? in
            let cleaned = entry.aliases.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
            return cleaned.isEmpty ? nil : DictionaryAliasEntry(term: entry.term, aliases: cleaned)
        }
        let transcribeOverride = settings.developer.transcribeSystemPromptOverride.trimmingCharacters(in: .whitespacesAndNewlines)
        let translateOverride = settings.developer.translateSystemPromptOverride.trimmingCharacters(in: .whitespacesAndNewlines)
        let existing = channel.experimentalMicConfig()
        let keepExistingASRPlan: ResolvedASRPlan? = {
            guard speechConfigured, let plan = existing?.asrPlan else { return nil }
            guard plan.preset == speechCanonical, plan.model == resolvedSpeechModel else { return nil }
            if !resolvedSpeechEndpoint.isEmpty && plan.endpoint != resolvedSpeechEndpoint {
                return nil
            }
            return plan
        }()
        let keepExistingLLMPlan: ResolvedLLMPlan? = {
            guard llmConfigured, let plan = existing?.llmPlan else { return nil }
            guard plan.preset == llmCanonical, plan.model == resolvedLLMModel else { return nil }
            return plan
        }()

        let cfg = ExperimentalKeyboardMicConfig(
            enabled: settings.developer.experimentalInKeyboardMic && speechConfigured,
            speechEngine: settings.speech.engine.rawValue,
            speechPreset: speechConfigured ? settings.speech.preset : "",
            speechEndpoint: resolvedSpeechEndpoint,
            speechModel: resolvedSpeechModel,
            speechKeyAccount: speechConfigured ? KeyAccount.speech(settings.speech.preset) : "",
            speechKeyOptional: sp?.keyOptional ?? false,
            speechLanguage: speechLang,
            llmPreset: llmConfigured ? settings.languageModel.preset : "",
            llmBaseURL: resolvedLLMBase,
            llmModel: resolvedLLMModel,
            llmKeyAccount: llmConfigured ? KeyAccount.languageModel(settings.languageModel.preset) : "",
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
            speechTransport: settings.savedSpeechTransport(forSlotID: settings.speech.preset),
            speculativeHeadStartEnabled: settings.developer.speculativeHeadStartEnabled,
            predictedOutputsEnabled: settings.developer.predictedOutputsEnabled,
            archiveAudio: true,
            includeDiagnosticsText: DiagnosticsLog.shared.currentConfig().enabled && DiagnosticsLog.shared.currentConfig().includeTextContent,
            transcribeSystemPromptZH: transcribeOverride.isEmpty ? (existing?.transcribeSystemPromptZH ?? "") : transcribeOverride,
            transcribeSystemPromptEN: transcribeOverride.isEmpty ? (existing?.transcribeSystemPromptEN ?? "") : transcribeOverride,
            translateSystemPromptZH: translateOverride.isEmpty ? (existing?.translateSystemPromptZH ?? "") : translateOverride,
            translateSystemPromptEN: translateOverride.isEmpty ? (existing?.translateSystemPromptEN ?? "") : translateOverride,
            asrPlan: keepExistingASRPlan,
            llmPlan: keepExistingLLMPlan
        )
        try? channel.setExperimentalMicConfig(cfg)

        // Refresh exact Go-rendered prompts + declarative ResolvedASRPlan & ResolvedLLMPlan asynchronously
        // (<1 ms local cgo calls) so the zero-Go keyboard stays 100% byte-for-byte identical
        // to desktop/Route A templates and wire protocols.
        let snapshotCfg = cfg
        let savedTransport = settings.savedSpeechTransport(forSlotID: settings.speech.preset).wireValue
        let planRequest: SpeechPlanRequest? = (settings.speech.engine == .remote && speechConfigured && !speechCanonical.isEmpty)
            ? SpeechPlanRequest(
                preset: speechCanonical,
                endpoint: resolvedSpeechEndpoint,
                model: resolvedSpeechModel,
                appID: settings.speech.appID.isEmpty ? nil : settings.speech.appID,
                language: speechLang,
                languageHints: VoiceSession.speechLanguageHints(for: settings),
                prompt: VoiceSession.speechPrompt(for: settings, resolvedLanguage: speechLang),
                terms: settings.activeTerms,
                speechTransport: savedTransport,
                liveStreaming: settings.developer.liveStreamingEnabled
            )
            : nil
        let llmPlanRequest: LLMPlanRequest? = (llmConfigured && !llmCanonical.isEmpty)
            ? LLMPlanRequest(
                preset: llmCanonical,
                baseURL: resolvedLLMBase.isEmpty ? nil : resolvedLLMBase,
                model: resolvedLLMModel.isEmpty ? nil : resolvedLLMModel
            )
            : nil
        keyboardMicSyncTask?.cancel()
        keyboardMicSyncTask = Task { [weak self] in
            guard let self else { return }
            let rendered = await self.loadDefaultComposePrompts()
            guard !Task.isCancelled else { return }
            let resolvedPlan: ResolvedASRPlan?
            if let planRequest {
                resolvedPlan = try? await self.core.resolveASRPlan(planRequest)
            } else {
                resolvedPlan = nil
            }
            guard !Task.isCancelled else { return }
            let resolvedLLMPlan: ResolvedLLMPlan?
            if let llmPlanRequest {
                resolvedLLMPlan = try? await self.core.resolveLLMPlan(llmPlanRequest)
            } else {
                resolvedLLMPlan = nil
            }
            guard !Task.isCancelled else { return }
            let hasPrompts = !rendered.transcribeZH.isEmpty || !rendered.transcribeEN.isEmpty
            guard hasPrompts || resolvedPlan != nil || resolvedLLMPlan != nil else { return }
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
            if let resolvedLLMPlan {
                updated.llmPlan = resolvedLLMPlan
            }
            try? channel.setExperimentalMicConfig(updated)
        }
    }

    /// Short display label for the currently selected language model service.
    var llmDisplayName: String {
        let raw = settings.languageModel.preset.trimmingCharacters(in: .whitespacesAndNewlines)
        if raw.isEmpty || (settings.transcribe.cleanup && !settings.speech.hasLocalCleanupActive && !isActiveLanguageModelConfigured) {
            return L("Not configured")
        }
        let activeLabel = settings.activeLanguageModelProfile.label.trimmingCharacters(in: .whitespacesAndNewlines)
        if !activeLabel.isEmpty { return activeLabel }
        if let name = preset?.name, !name.isEmpty {
            if SavedProviderProfile.isCustomID(raw) && raw != "custom" {
                let suffix = raw.replacingOccurrences(of: "custom-", with: "")
                return "\(name) #\(suffix)"
            }
            return name
        }
        return raw.prefix(1).uppercased() + raw.dropFirst()
    }

    /// True when the active language model either needs no key or has one saved in Keychain.
    var llmReady: Bool {
        let raw = settings.languageModel.preset.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !raw.isEmpty else { return false }
        if preset?.keyOptional == true { return true }
        let key = keys.key(KeyAccount.languageModel(raw)) ?? ""
        return !key.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    /// The model that turns the recognised text into the result. On-device dictation sends nothing to the chosen
    /// language model (LocalSwitchCore), so it is not named there.
    func pipelineLanguageName(_ feature: Feature) -> String {
        if feature == .transcribe {
            if !settings.transcribe.cleanup { return L("Raw") }
            if settings.speech.engine == .local {
                return settings.speech.localCleanup ? settings.speech.localCleanupModel.name : L("Raw")
            }
            if settings.speech.hasLocalCleanupActive {
                return settings.speech.localCleanupModel.name
            }
            if settings.speech.engine == .localANE {
                guard isActiveLanguageModelConfigured else { return L("Not configured") }
                let id = settings.languageModel.model.trimmingCharacters(in: .whitespacesAndNewlines)
                return id.isEmpty ? L("Not configured") : id
            }
        }
        guard isActiveLanguageModelConfigured else { return L("Not configured") }
        let id = settings.languageModel.model.trimmingCharacters(in: .whitespacesAndNewlines)
        return id.isEmpty ? L("Not configured") : id
    }

    /// Concrete model ID for Settings rows (zero fallback to preset defaultModel or provider name).
    public var speechModelShortValue: String {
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
        case .local:
            return settings.speech.localRecognition.name
        case .remote:
            guard isActiveSpeechModelConfigured else { return L("Not configured") }
            let id = settings.speech.model.trimmingCharacters(in: .whitespacesAndNewlines)
            return id.isEmpty ? L("Not configured") : id
        }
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
        case .local:
            return settings.speech.localRecognition.name
        case .remote:
            if !isActiveSpeechModelConfigured {
                return L("Not configured")
            }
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
            syncProviderStore()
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
        public var hasPersonalDictionaryNotes: Bool
        public var hasSpeechContext: Bool
        public var dictionarySummary: String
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
        guard !isScopeLocked(.importExport) else {
            libraryMessage = L("Disabled by your organization's policy.")
            return
        }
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
                self.libraryMessage = L("Could not import the settings: %@", VoxtErrorDisplay.message(for: error))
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
        var protectedLLMSlots = Set<String>()
        var protectedSpeechSlots = Set<String>()

        func effectiveLLMEndpoint(for preset: String) -> String {
            if let saved = previewSettings.savedLanguageModels.first(where: { $0.id == preset }) {
                return saved.endpoint
            }
            return preset == previewSettings.languageModel.preset ? previewSettings.languageModel.baseURL : ""
        }
        func effectiveSpeechEndpoint(for preset: String) -> String {
            if let saved = previewSettings.savedSpeechServices.first(where: { $0.id == preset }) {
                return saved.endpoint
            }
            return (previewSettings.speech.engine == .remote && preset == previewSettings.speech.preset)
                ? previewSettings.speech.endpoint
                : ""
        }

        for m in library.languageModels ?? [] where !m.preset.isEmpty {
            let incomingBaseURL = m.baseURL ?? ""
            if !incomingBaseURL.isEmpty && effectiveLLMEndpoint(for: m.preset) != incomingBaseURL {
                protectedLLMSlots.insert(m.preset)
            }
        }
        if let m = library.languageModel {
            llmName = presets.first { $0.id == m.preset }?.name ?? m.preset
            let endpoint = effectiveLLMEndpoint(for: m.preset)
            let incomingBaseURL = m.baseURL ?? ""
            if !incomingBaseURL.isEmpty && endpoint != incomingBaseURL {
                protectedLLMSlots.insert(m.preset)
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
        for s in library.speechProviders ?? [] where !s.preset.isEmpty {
            let incomingEndpoint = s.endpoint ?? ""
            if !incomingEndpoint.isEmpty && effectiveSpeechEndpoint(for: s.preset) != incomingEndpoint {
                protectedSpeechSlots.insert(s.preset)
            }
        }
        if let s = library.speech {
            speechName = speechPresets.first { $0.id == s.preset }?.name ?? s.preset
            let endpoint = effectiveSpeechEndpoint(for: s.preset)
            let incomingEndpoint = s.endpoint ?? ""
            if !incomingEndpoint.isEmpty && endpoint != incomingEndpoint {
                protectedSpeechSlots.insert(s.preset)
            }
            let addr = endpoint.isEmpty ? L("default address") : endpoint
            let modelName = s.model ?? ""
            speechDetail = modelName.isEmpty ? addr : "\(modelName)\n\(addr)"
        } else if library.skipped?.contains(Library.localSpeechModel) == true {
            speechSkipped = L("Mac uses an on-device speech model (kept your current setting)")
        }
        let protectedEndpoints = protectedLLMSlots.count + protectedSpeechSlots.count

        let allowedAccounts = Set(Self.libraryAccounts(previewSettings))
        let fileKeys = (library.keys ?? [:]).filter { !$0.value.isEmpty && allowedAccounts.contains($0.key) }
        let newKeys = fileKeys.filter { !hasKey($0.key) }.count
        let preservedKeys = fileKeys.count - newKeys

        let termCount = library.dictionary.terms?.count ?? 0
        let snippetCount = library.snippets?.count ?? 0
        let hasPersonalDictionaryNotes = !(library.dictionary.notes ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let hasSpeechContext = !(library.dictionary.speechContext ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        var summaryParts: [String] = []
        if termCount > 0 {
            summaryParts.append(termCount == 1 ? L("1 term") : L("%d terms", termCount))
        }
        if hasPersonalDictionaryNotes {
            summaryParts.append(L("Personal dictionary"))
        }
        if hasSpeechContext {
            summaryParts.append(L("Speech context"))
        }
        if snippetCount > 0 {
            summaryParts.append(snippetCount == 1 ? L("1 snippet") : L("%d snippets", snippetCount))
        }
        let dictionarySummary: String = summaryParts.isEmpty
            ? L("%@, %@", L("%d terms", 0), L("%d snippets", 0))
            : summaryParts.joined(separator: ", ")

        return LibraryPreview(
            languageModelName: llmName,
            languageModelDetail: llmDetail,
            languageModelSkippedNote: llmSkipped,
            speechName: speechName,
            speechDetail: speechDetail,
            speechSkippedNote: speechSkipped,
            termCount: termCount,
            snippetCount: snippetCount,
            hasPersonalDictionaryNotes: hasPersonalDictionaryNotes,
            hasSpeechContext: hasSpeechContext,
            dictionarySummary: dictionarySummary,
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
        guard !isScopeLocked(.importExport) else {
            throw CoreError(code: CoreError.config, message: L("Disabled by your organization's policy."))
        }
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
        syncProviderStore()
        syncExperimentalKeyboardMicConfig()
        applyManagedConfigurationIfPresent()
        objectWillChange.send()
        return result
    }

    /// Confirms and applies the pending `.voxtlibrary` file.
    public func confirmLibrary() {
        if isScopeLocked(.importExport) {
            pendingLibrary = nil
            pendingLibraryFilename = nil
            libraryMessage = L("Disabled by your organization's policy.")
            return
        }
        guard let library = pendingLibrary else { return }
        pendingLibrary = nil
        pendingLibraryFilename = nil
        do {
            let result = try applyLibrary(library)
            libraryMessage = libraryImportSummary(result)
        } catch {
            libraryMessage = L("Could not save the imported settings: %@", VoxtErrorDisplay.message(for: error))
        }
    }

    /// Dismisses the pending `.voxtlibrary` import without making changes.
    public func cancelLibrary() {
        pendingLibrary = nil
        pendingLibraryFilename = nil
    }

    /// Builds a non-secret `voxt://setup?data=...` link capturing shareable team settings.
    public func generateShareableSetupURL() -> URL? {
        let llmURL = settings.languageModel.baseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        let llmModel = settings.languageModel.model.trimmingCharacters(in: .whitespacesAndNewlines)
        let speechURL = settings.speech.endpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        let speechModel = settings.speech.model.trimmingCharacters(in: .whitespacesAndNewlines)
        let terms = settings.dictionary.terms.map { $0.term.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        let oauthServers: [ProvisionedMCPServer] = settings.connectors.compactMap { conn in
            guard conn.kind == "custom", conn.authMode == .oauth, !conn.endpoint.isEmpty else { return nil }
            return ProvisionedMCPServer(name: conn.name, url: conn.endpoint, authMode: "oauth")
        }
        let profile = VoxtProvisioningProfile(
            llmBaseURL: llmURL.isEmpty ? nil : llmURL,
            llmModel: llmModel.isEmpty ? nil : llmModel,
            llmPreset: isActiveLanguageModelConfigured ? settings.languageModel.preset : nil,
            speechPreset: (settings.speech.engine == .remote && isActiveSpeechModelConfigured) ? settings.speech.preset : nil,
            speechBaseURL: speechURL.isEmpty ? nil : speechURL,
            speechModel: speechModel.isEmpty ? nil : speechModel,
            dictionaryTerms: terms.isEmpty ? nil : terms,
            mcpServers: oauthServers.isEmpty ? nil : oauthServers
        )
        return profile.encodeSetupURL()
    }

    /// Exports this device's settings, dictionary, snippets (and optionally API keys) as a
    /// `.voxtlibrary` file that can set up Voxt on a Mac or another iPhone.
    public func exportLibrary(includeKeys: Bool = false) async throws -> URL {
        guard !isScopeLocked(.importExport) else {
            throw CoreError(code: CoreError.config, message: L("Disabled by your organization's policy."))
        }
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
        let effectiveIncludeKeys = includeKeys && !isScopeLocked(.providers)
        if effectiveIncludeKeys {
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
            // OAuth refresh tokens (`codex`, `codex-*`) stay strictly device-local and never export to `.voxtlibrary`.
            if account == "llm.codex" || account.hasPrefix("llm.codex-") { return }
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
            if iCloudSyncEnabled && !isScopeLocked(.iCloudSync) {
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
