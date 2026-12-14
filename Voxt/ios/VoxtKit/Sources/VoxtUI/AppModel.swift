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
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("recordings")
        var env = SessionEnvironment(core: core, recorder: recorder, keys: keys, history: historyStore,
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
                recorder: FileAudioRecorder(url: URL(fileURLWithPath: testAudioPath)),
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
    public func readyKeyboard() async {
        guard settings.keyboard.ready else { return }
        await dictation?.activate()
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
    var uiLocale: Locale { AppLocalization.locale(for: settings.general.language) }

    func languageName(_ code: String) -> String {
        languages.first { $0.code == code }?.displayName(chinese: showsChinese) ?? code
    }

    /// Takes the settings of a library file: the Mac's Settings → Storage →
    /// Export settings (or Export library), or this app's export, opened
    /// from AirDrop, Files or the import button. A copy is read: the file
    /// may sit where the app may only read.
    public func importLibrary(from url: URL) async throws -> LibraryImport {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let copy = dir.appendingPathComponent("import.voxtlibrary")
        try FileManager.default.copyItem(at: url, to: copy)
        let library = try await core.readLibrary(at: copy.path)
        var next = settings
        var result = next.apply(library)
        for (account, key) in (library.keys ?? [:]).sorted(by: { $0.key < $1.key })
        where !key.isEmpty && (keys.key(account) ?? "").isEmpty { // a key set here stays
            try keys.setKey(key, for: account)
            result.keys += 1
        }
        settings = next
        saveNow()
        return result
    }

    /// Writes these settings as a library file for the Mac (Settings →
    /// Storage → Import settings) or another iPhone; API keys stay here
    /// unless includeKeys.
    public func exportLibrary(includeKeys: Bool = false) async throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("export", isDirectory: true)
        try? FileManager.default.removeItem(at: dir)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let day = ISO8601DateFormatter.string(from: Date(), timeZone: .current, formatOptions: [.withFullDate])
        let url = dir.appendingPathComponent("Voxt-iPhone-settings-\(day).voxtlibrary")
        var library = settings.library
        if includeKeys {
            var accounts = [KeyAccount.languageModel(settings.languageModel.preset)]
            if settings.speech.engine == .remote { accounts.append(KeyAccount.speech(settings.speech.preset)) }
            library.keys = Dictionary(uniqueKeysWithValues: accounts.compactMap { a in keys.key(a).flatMap { $0.isEmpty ? nil : (a, $0) } })
        }
        try await core.writeLibrary(library, to: url.path)
        return url
    }

    /// The message after a library file was opened (RootView shows it).
    @Published public var libraryMessage: String?

    /// Imports the library file at url and says what came in, and what is
    /// still to do here: the API key never travels.
    public func openLibrary(_ url: URL) async {
        do {
            let r = try await importLibrary(from: url)
            var lines = [L("Imported the settings: %d terms and %d snippets new or updated.", r.terms, r.snippets)]
            if r.keys > 0 {
                lines.append(L("Added %d API keys from the file. Delete the file now: it holds them in plain text.", r.keys))
            }
            if r.keptSpeech {
                lines.append(L("The Mac recognises speech with a model of its own, so speech recognition stays as set on this iPhone."))
            }
            if languageModelNeedsKey, let name = preset?.name {
                lines.append(L("Enter the API key for %@ in Settings → Language models: keys stay on each device.", name))
            }
            libraryMessage = lines.joined(separator: "\n\n")
        } catch {
            libraryMessage = L("Could not import the settings: %@", error.localizedDescription)
        }
    }

    /// Whether the language model service set up needs a key this iPhone has not got.
    var languageModelNeedsKey: Bool {
        guard let preset, preset.keyOptional != true else { return false }
        return (keys.key("llm.\(preset.id)") ?? "").isEmpty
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
