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
    /// Shown briefly when woken from the keyboard extension so the user knows to swipe back.
    @Published public var keyboardJustWoken = false
    /// Persisted first-open walkthrough progress.
    @Published public private(set) var onboarding: OnboardingProgress
    @Published public private(set) var history: [HistoryEntry] = []
    /// Takes whose text has not been delivered.
    @Published public private(set) var unsent: [Take] = []
    /// The take being retried, if any.
    @Published public private(set) var retryingID: UUID?

    public let session: VoiceSession
    /// The keyboard's session, when the app has its App Group.
    public let dictation: DictationHost?
    let core: CoreService
    let keys: KeyStore
    private let channel: DictationChannel?
    private let settingsStore: SettingsStore
    private let historyStore: HistoryStore
    private let defaults: UserDefaults
    let takes: TakeStore
    /// The session that retries takes from History.
    private let retrying: VoiceSession
    private var pendingSave: Task<Void, Never>?
    private let saveDelay: Duration

    public init(core: CoreService, keys: KeyStore, recorder: AudioRecorder & MicrophoneHolder, directory: URL,
                saveDelay: Duration = .milliseconds(500), channel: DictationChannel? = nil,
                syncProvider: SettingsSyncProvider? = nil,
                defaults: UserDefaults = .standard,
                microphoneAllowed: @escaping @Sendable () async -> Bool) {
        self.saveDelay = saveDelay
        self.core = core
        self.keys = keys
        self.channel = channel
        self.syncProvider = syncProvider
        self.defaults = defaults
        self.syncStatus = syncProvider == nil ? .localOnly : .idle(lastSynced: nil)
        settingsStore = SettingsStore(directory: directory)
        historyStore = HistoryStore(directory: directory)
        takes = TakeStore(directory: directory.appendingPathComponent("Takes", isDirectory: true))
        takes.recover()
        let loaded = settingsStore.load()
        UILanguage.current = loaded.general.language
        try? channel?.setLanguage(loaded.general.language)
        settings = loaded
        let initialHistory = historyStore.entries()
        let initialKeyboardAdded = Self.detectKeyboardInSystem()
        isKeyboardAddedInSystem = initialKeyboardAdded
        onboarding = OnboardingProgress.load(
            from: defaults,
            alreadySetUp: !initialHistory.isEmpty || initialKeyboardAdded || loaded.keyboard.ready
        )
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("recordings")
        var env = SessionEnvironment(core: core, recorder: recorder, keys: keys, history: historyStore,
                                     speech: SessionEnvironment.speechEngine(core: core, scratch: scratch),
                                     microphoneAllowed: microphoneAllowed)
        env.takes = takes
        session = VoiceSession(environment: env, feature: loaded.lastFeature, settings: { loaded })
        retrying = VoiceSession(environment: env, settings: { loaded })
        history = initialHistory
        unsent = takes.takes()
        // The keyboard has a session of its own so its state is independent of the
        // Voice screen, while both share one MicRecorder (recording is exclusive).
        let keyboard = VoiceSession(environment: env, settings: { loaded })
        dictation = channel.map {
            DictationHost(channel: $0, session: keyboard, microphone: recorder, microphoneAllowed: microphoneAllowed,
                          describe: { $0.message })
        }
        session.settings = { [weak self] in self?.settings ?? loaded }
        keyboard.settings = session.settings
        retrying.settings = session.settings
        session.onHistoryChange = { [weak self] in self?.reloadHistory() }
        keyboard.onHistoryChange = session.onHistoryChange
        session.microphoneBusy = { [weak keyboard] in keyboard?.isUsingMicrophone ?? false }
        keyboard.microphoneBusy = { [weak session] in session?.isUsingMicrophone ?? false }
    }

    /// The app on this device: the Go core, the Keychain, the microphone
    /// and Application Support.
    public static func live() -> AppModel {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Voxt", isDirectory: true)
        return AppModel(core: VoxtCore(), keys: KeychainStore(), recorder: MicRecorder(), directory: support,
                        channel: DictationChannel.shared(), microphoneAllowed: { await MicRecorder.requestPermission() })
    }

    /// The app came to the screen: refreshes system keyboard detection and turns
    /// the keyboard's session on when opted into Ready when Voxt opens.
    public func readyKeyboard() async {
        refreshKeyboardInstallation()
        guard settings.keyboard.ready else { return }
        await dictation?.activate()
    }

    /// Handles a deep link from the keyboard extension (`voxt://dictation`).
    /// Activates the background session and remembers `keyboard.ready = true`
    /// so future launches keep the keyboard ready automatically.
    public func handleExternalURL(_ url: URL) async {
        if DictationChannel.isStart(url) {
            if !settings.keyboard.ready {
                settings.keyboard.ready = true
            }
            await dictation?.open(url)
            keyboardJustWoken = true
        }
    }

    /// Activates the background keyboard dictation session now and remembers
    /// the opt-in for future foreground launches.
    public func activateKeyboardNow() async {
        settings.keyboard.ready = true
        saveNow()
        await dictation?.activate()
    }

    /// Checks whether the Voxt keyboard extension is listed in iOS's active keyboard list.
    public func refreshKeyboardInstallation() {
        isKeyboardAddedInSystem = Self.detectKeyboardInSystem()
    }

    private static func detectKeyboardInSystem() -> Bool {
        #if os(iOS)
        let bundlePrefix = (Bundle.main.bundleIdentifier ?? "io.jingtao.voxtmobile") + "."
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
    }

    func reloadHistory() {
        history = historyStore.entries()
        unsent = takes.takes()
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
        let audioIDs = history.filter { ids.contains($0.id) }.compactMap(\.audioID)
        history = (try? historyStore.delete(ids)) ?? historyStore.entries()
        for audioID in audioIDs {
            takes.delete(audioID)
        }
    }

    func clearHistory() {
        let audioIDs = history.compactMap(\.audioID)
        history = (try? historyStore.clear()) ?? historyStore.entries()
        for audioID in audioIDs {
            takes.delete(audioID)
        }
        dictation?.clearResult()
    }

    func hasAudio(for entry: HistoryEntry) -> Bool {
        guard let audioID = entry.audioID else { return false }
        return takes.hasAudio(audioID)
    }

    func exportAudioWAV(for entry: HistoryEntry) -> URL? {
        guard let audioID = entry.audioID else { return nil }
        return try? takes.exportWAV(audioID)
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
        let language: String?
        if snapshot.speech.engine == .onDevice {
            language = snapshot.general.mainLanguage.isEmpty ? nil : snapshot.general.mainLanguage
        } else {
            language = targetFeature == .rewrite || snapshot.general.otherLanguages.isEmpty ? snapshot.mainLanguage() : nil
        }
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("recordings")
        let engine = SessionEnvironment.speechEngine(core: core, scratch: scratch)(snapshot, keys)
        let speechText = try await engine.transcribe(SpeechInput(recording: recording, language: language, terms: snapshot.activeTerms))
        return try await reprocessHistory(entry, speech: speechText, feature: targetFeature, snapshot: snapshot)
    }

    /// Re-runs only the language model step on a history entry's existing transcript text
    /// using the currently configured LLM settings.
    public func reprocessHistoryText(_ entry: HistoryEntry, feature: Feature? = nil) async throws -> HistoryEntry {
        let speechText = entry.speech.isEmpty ? entry.result : entry.speech
        return try await reprocessHistory(entry, speech: speechText, feature: feature ?? entry.feature, snapshot: settings)
    }

    private func reprocessHistory(_ entry: HistoryEntry, speech: String, feature: Feature, snapshot: AppSettings) async throws -> HistoryEntry {
        let request = VoiceSession.request(
            feature: feature,
            speech: speech,
            source: entry.source,
            turns: [],
            settings: snapshot,
            keys: keys
        )
        let answer = try await core.process(request)
        var updated = entry
        updated.feature = feature
        updated.speech = speech
        updated.result = answer.text
        updated.title = answer.title ?? ""
        updated.warning = answer.degraded == true ? (answer.warning ?? "") : ""
        history = (try? historyStore.replace(updated)) ?? historyStore.entries()
        return updated
    }

    var preset: Preset? { presets.first { $0.id == settings.languageModel.preset } }
    var speechPreset: SpeechPreset? { speechPresets.first { $0.id == settings.speech.preset } }

    /// Short display label for the currently selected language model service.
    var llmDisplayName: String {
        if let name = preset?.name, !name.isEmpty { return name }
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
            return L("On this iPhone")
        case .remote:
            if let name = speechPreset?.name, !name.isEmpty { return name }
            let raw = settings.speech.preset
            return raw.isEmpty ? L("Remote speech service") : raw.prefix(1).uppercased() + raw.dropFirst()
        }
    }

    /// True while the background keyboard dictation host is holding the microphone.
    var keyboardActive: Bool {
        dictation?.active == true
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
}
