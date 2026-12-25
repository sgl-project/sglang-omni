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
            snapshot.current = settings
            if settings.speech.engine != oldValue.speech.engine {
                wantsLocal = false  // an engine chosen, or the switch made: nothing waits to switch any more
                if settings.speech.engine != .local, downloader?.wasStarted == true, !modelsInstalled {
                    // another engine chosen while the local models download: their choice; the pause keeps it across a relaunch
                    downloader?.pause()
                }
            }
            if settings.speech != oldValue.speech { LocalEngines.preload(preparedSpeech, busy: dictating) }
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
    /// P0 UI: the in-app download of the local models, as its downloader last said; nil when this build has none.
    @Published public private(set) var download: DownloadState?
    private(set) var downloader: ModelDownloader?
    /// The download's version is in Models already: listed, and each file there with its size (read at launch and on a retry).
    private var modelsInstalled = false
    private var models: URL?
    /// The user asked for the local models and chose no other engine since: the engine they use stays until the local
    /// ASR is ready, then becomes .local (switchWhenReady). Saved with the download's settings: a relaunch goes on
    /// waiting only for this choice, never because an earlier download is on disk.
    /// The user tapped Done on the card's ready state (this run only).
    @Published private var setupAcknowledged = false
    @Published private(set) var wantsLocal = false {
        didSet { if wantsLocal != oldValue { downloader?.switchWhenReady(wantsLocal) } }
    }
    /// The speech settings the local models load for: the user's, with engine .local while they wait for them.
    private var preparedSpeech: AppSettings.Speech {
        var s = settings.speech
        if wantsLocal { s.engine = .local }
        return s
    }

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
        dictation?.loadingMessage = L("Preparing recognition")
        LocalEngines.readinessChanged = { [weak self] _ in
            Task { @MainActor in
                self?.localReadiness = LocalEngines.readiness
                self?.dictation?.localReadinessChanged(LocalEngines.readiness)
                self?.switchWhenReady()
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
        LocalEngines.preload(preparedSpeech, busy: dictating)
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

    /// The settings page's prepare, repair and try-again entry for the local models. A file gone from Models since
    /// launch, or since this run downloaded it, is downloaded again (the files still there are cloned, not fetched), and
    /// so is one the loader found damaged with its size intact (its SHA-256): only its bad chunks are fetched.
    func retryLocalModels() {
        let r = LocalEngines.readiness
        func isDamaged(_ model: LocalReadiness.Model) -> Bool { if case .damaged = model { true } else { false } }
        if let downloader, let models, modelsInstalled || downloader.wasStarted {
            // the loader's check: the ASR is the first part, the 4B every other
            let damaged = Set(downloader.catalog.files.map(\.part)).filter { isDamaged($0 == ModelCatalog.firstPart ? r.asr : r.cleanup) }
            if !damaged.isEmpty || !downloader.catalog.isInstalled(in: models) {
                modelsInstalled = false
                downloader.repair(damaged: damaged)
            }
        }
        LocalEngines.retry(preparedSpeech, busy: dictating)
    }

    /// Set once at launch by a build with the local models and a download source (`models`: the installed Models). A
    /// download the user asked for goes on at launch, unless its version is in Models already (a file missing or cut
    /// short there is fetched again) or the user paused it or chose another engine; nothing else changes their choices.
    public func attach(_ downloader: ModelDownloader, models: URL) {
        guard self.downloader == nil else { return }  // the launch task may run again
        self.downloader = downloader
        self.models = models
        modelsInstalled = downloader.catalog.isInstalled(in: models)
        download = downloader.state
        Task { [weak self] in
            for await state in downloader.$state.values {
                guard let self else { return }
                let arrived = state.readyParts != self.download?.readyParts
                self.download = state
                // P0 LOAD: a part that arrived installs now, the ASR first; a load waits for the take in progress
                if arrived { LocalEngines.preload(self.preparedSpeech, busy: self.dictating) }
            }
        }
        // the user's pending choice, whether or not its files are all in Models: prepare them, switch if the ASR is ready
        wantsLocal = downloader.switchesWhenReady && settings.speech.engine != .local && !downloader.isPaused
        if wantsLocal { LocalEngines.preload(preparedSpeech, busy: dictating) }
        switchWhenReady()
        guard downloader.wasStarted, !modelsInstalled else { return }
        // a paused download opens too, so the card can say how far it got and offer Resume
        downloader.start()
    }

    /// "Use Voxt on this iPhone": downloaded and prepared without another tap; the engine in use stays until the local
    /// ASR is ready, so a download that waits for room, the network or a resume never leaves the user without one.
    func useLocalModels() {
        wantsLocal = settings.speech.engine != .local
        downloader?.resume()
        LocalEngines.preload(preparedSpeech, busy: dictating)
        switchWhenReady()
    }

    private func switchWhenReady() {
        guard wantsLocal, localReadiness.asr == .ready else { return }
        wantsLocal = false
        settings.speech.engine = .local
    }

    /// What the Voice screen's "Use Voxt on this iPhone" card shows; nil: nothing (or no local models in this build).
    var localSetup: LocalSetup? {
        guard LocalEngines.available else { return nil }
        var speech = preparedSpeech
        if download?.phase == .paused, !modelsInstalled { speech.engine = .local }  // a paused download offers Resume
        return LocalSetup.make(download: download, installed: modelsInstalled, started: downloader?.wasStarted ?? false,
                               shortfall: downloader?.shortfall ?? 0, readiness: localReadiness, speech: speech,
                               acknowledged: setupAcknowledged)
    }

    /// The 4B's offer in Speech models, whichever cleanup is chosen: declining it once is not for good.
    var cleanupOffer: LocalSetup? {
        guard settings.speech.engine == .local, let download else { return nil }
        return LocalSetup.cleanupOffer(download, installed: modelsInstalled, readiness: localReadiness)
    }

    func perform(_ action: LocalSetup.Action) {
        switch action {
        case .prepare:
            // the 4B's own offer (LocalSetup.make) comes after recognition; a first tap accepted recognition alone
            if modelsInstalled || download?.phase == .ready, downloader?.addCleanup() == true { modelsInstalled = false }
            useLocalModels()
        case .pause: downloader?.pause()
        case .resume, .retryDownload: useLocalModels()
        case .retryModels: retryLocalModels()
        case .dismiss: setupAcknowledged = true
        }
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
    var uiLocale: Locale {
        AppLocalization.locale(for: settings.general.language, supported: AppLocalization.supportedLocales(in: Bundle.module))
    }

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
