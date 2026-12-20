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
            snapshot.current = settings
            if settings.speech != oldValue.speech { LocalEngines.preload(settings.speech, busy: dictating) }
            if settings.general.language != oldValue.general.language {
                try? channel?.setLanguage(settings.general.language)
                languages.sort { $0.displayName(chinese: showsChinese) < $1.displayName(chinese: showsChinese) }
            }
            scheduleSave()
        }
    }
    @Published public private(set) var presets: [Preset] = []
    @Published public private(set) var speechPresets: [SpeechPreset] = []
    @Published public private(set) var languages: [Language] = []
    @Published public private(set) var history: [HistoryEntry] = []
    /// Takes whose text has not been delivered.
    @Published public private(set) var unsent: [Take] = []
    /// The take being retried, if any.
    @Published public private(set) var retryingID: UUID?
    /// What the local models can do now, as their loader last said (LocalEngines.readiness).
    @Published public private(set) var localReadiness = LocalEngines.readiness

    public let session: VoiceSession
    /// The keyboard's session, when the app has its App Group.
    public let dictation: DictationHost?
    let core: CoreService
    let keys: KeyStore
    private let channel: DictationChannel?
    private let settingsStore: SettingsStore
    private let historyStore: HistoryStore
    let takes: TakeStore
    /// The session that retries takes from History.
    private let retrying: VoiceSession
    private var pendingSave: Task<Void, Never>?
    private let saveDelay: Duration
    /// The settings for LocalSwitchCore, which answers off the main actor.
    private let snapshot: SettingsSnapshot

    public init(core: CoreService, keys: KeyStore, recorder: AudioRecorder & MicrophoneHolder, directory: URL,
                saveDelay: Duration = .milliseconds(500), channel: DictationChannel? = nil,
                microphoneAllowed: @escaping @Sendable () async -> Bool) {
        self.saveDelay = saveDelay
        self.core = core
        self.keys = keys
        self.channel = channel
        settingsStore = SettingsStore(directory: directory)
        historyStore = HistoryStore(directory: directory)
        takes = TakeStore(directory: directory.appendingPathComponent("Takes", isDirectory: true))
        takes.recover()
        let loaded = settingsStore.load()
        UILanguage.current = loaded.general.language
        try? channel?.setLanguage(loaded.general.language)
        settings = loaded
        let snapshot = SettingsSnapshot(loaded)
        self.snapshot = snapshot
        // Dictation runs on the local models only while the settings choose them (engine .local).
        let routed: CoreService = (core as? CoreService & LocalProcessing)
            .map { LocalSwitchCore(base: $0, settings: { snapshot.current }) } ?? core
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("recordings")
        var env = SessionEnvironment(core: routed, recorder: recorder, keys: keys, history: historyStore,
                                     speech: SessionEnvironment.speechEngine(core: core, scratch: scratch),
                                     microphoneAllowed: microphoneAllowed)
        env.takes = takes
        session = VoiceSession(environment: env, feature: loaded.lastFeature, settings: { loaded })
        retrying = VoiceSession(environment: env, settings: { loaded })
        history = historyStore.entries()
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
        LocalEngines.dictating = { [weak self] in self?.dictating ?? false }
        // the latest state, read on the main actor: hops from several loader threads may arrive out of order
        dictation?.restoringMessage = L("Restoring the cleanup")
        LocalEngines.readinessChanged = { [weak self] _ in
            Task { @MainActor in
                self?.localReadiness = LocalEngines.readiness
                self?.dictation?.localReadinessChanged(LocalEngines.readiness)
            }
        }
    }

    /// The app on this device: the Go core, the Keychain, the microphone
    /// and Application Support.
    public static func live() -> AppModel {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Voxt", isDirectory: true)
        #if DEBUG
        if let testAudioPath = ProcessInfo.processInfo.environment["VOXT_TEST_AUDIO_FILE"], !testAudioPath.isEmpty {
            return AppModel(
                core: VoxtCore(),
                keys: KeychainStore(),
                recorder: FileAudioRecorder(paths: testAudioPath),
                directory: support,
                channel: DictationChannel.shared(),
                microphoneAllowed: { true }
            )
        }
        #endif
        return AppModel(core: VoxtCore(), keys: KeychainStore(), recorder: MicRecorder(), directory: support,
                        channel: DictationChannel.shared(), microphoneAllowed: { await MicRecorder.requestPermission() })
    }

    /// The app came to the screen: turns the keyboard's session on when the
    /// user opted into Ready when Voxt opens in Settings → Voxt keyboard.
    /// Back in the foreground: load the local models a memory warning let go, so the first dictation after it does not
    /// pay the load, and ready the keyboard.
    public func cameToForeground() async {
        LocalEngines.preload(settings.speech, busy: dictating)
        await readyKeyboard()
    }

    /// A take is recording or being processed, in the app or from the keyboard.
    /// M2: the system warned of low memory: the local models let go of the 4B first, never under a take.
    public func memoryWarning() { LocalEngines.memoryWarning(busy: dictating) }

    var dictating: Bool { session.isBusy || retrying.isBusy || dictation?.isBusy == true }

    public func readyKeyboard() async {
        guard settings.keyboard.ready else { return }
        await dictation?.activate()
    }

    /// The settings page's prepare, repair and try-again entry for the local models.
    func retryLocalModels() { LocalEngines.retry(settings.speech, busy: dictating) }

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
            languages = list.sorted { $0.displayName(chinese: showsChinese) < $1.displayName(chinese: showsChinese) }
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
        history = (try? historyStore.delete(ids)) ?? historyStore.entries()
    }

    func clearHistory() {
        history = (try? historyStore.clear()) ?? historyStore.entries()
        dictation?.clearResult()
    }

    var preset: Preset? { presets.first { $0.id == settings.languageModel.preset } }
    var speechPreset: SpeechPreset? { speechPresets.first { $0.id == settings.speech.preset } }

    /// Locale for SwiftUI's environment, matching settings.general.language.
    var uiLocale: Locale { AppLocalization.locale(for: settings.general.language) }

    func languageName(_ code: String) -> String {
        languages.first { $0.code == code }?.displayName(chinese: showsChinese) ?? code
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
