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

    /// Reads a library file: the Mac's Settings → Storage → Export settings
    /// (or Export library), or this app's export, opened from AirDrop, Files
    /// or the import button. A copy is read: the file may sit where the app
    /// may only read.
    func readLibraryFile(_ url: URL) async throws -> Library {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let copy = dir.appendingPathComponent("import.voxtlibrary")
        try FileManager.default.copyItem(at: url, to: copy)
        return try await core.readLibrary(at: copy.path, snippets: settings.snippets)
    }

    /// Takes library's settings, and the API keys in it this iPhone has
    /// none for.
    func applyLibrary(_ library: Library) throws -> LibraryImport {
        var next = settings
        var result = next.apply(library, hasKey: hasKey) // before the file's keys go in
        pendingSave?.cancel()
        pendingSave = nil
        try settingsStore.save(next) // an import says whether it reached the disk
        settings = next // what is on disk is on screen, whatever the Keychain says next
        for (account, key) in (library.keys ?? [:]).sorted(by: { $0.key < $1.key })
        where !key.isEmpty && (keys.key(account) ?? "").isEmpty && Self.libraryAccounts(next).contains(account) { // a key set here stays
            do {
                try keys.setKey(key, for: account)
                result.keys += 1
            } catch {
                result.keyError = result.keyError ?? error.localizedDescription
            }
        }
        return result
    }

    private func hasKey(_ account: String) -> Bool { !(keys.key(account) ?? "").isEmpty }

    /// The Keychain accounts of the services s uses: the only keys a file may bring.
    static func libraryAccounts(_ s: AppSettings) -> [String] {
        var accounts = [KeyAccount.languageModel(s.languageModel.preset)]
        if s.speech.engine == .remote { accounts.append(KeyAccount.speech(s.speech.preset)) }
        return accounts
    }

    /// Writes these settings as a library file for the Mac (Settings →
    /// Storage → Import settings) or another iPhone; API keys stay here
    /// unless includeKeys.
    public func exportLibrary(includeKeys: Bool = false) async throws -> URL {
        // One at a time: each writes the same file in the same folder.
        guard !exportingLibrary else { throw CoreError(code: CoreError.config, message: "an export is already running") }
        exportingLibrary = true
        defer { exportingLibrary = false }
        Self.removeExports()
        let dir = Self.exportDirectory
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let day = ISO8601DateFormatter.string(from: Date(), timeZone: .current, formatOptions: [.withFullDate])
        let url = dir.appendingPathComponent("Voxt-iPhone-settings-\(day).voxtlibrary")
        var library = settings.library
        if includeKeys {
            library.keys = Dictionary(uniqueKeysWithValues: Self.libraryAccounts(settings).compactMap { a in keys.key(a).flatMap { $0.isEmpty ? nil : (a, $0) } })
        }
        try await core.writeLibrary(library, to: url.path)
        return url
    }

    /// An export is being written: the settings screen holds its buttons.
    @Published public private(set) var exportingLibrary = false

    static let exportDirectory = FileManager.default.temporaryDirectory.appendingPathComponent("export", isDirectory: true)

    /// Deletes the files exportLibrary made: one may hold API keys in plain
    /// text. Called before each export, when the settings screen goes and
    /// when the app starts.
    public static func removeExports() {
        try? FileManager.default.removeItem(at: exportDirectory)
    }

    /// The message after a library file was opened (RootView shows it).
    @Published public var libraryMessage: String?
    /// The file picker for a library file is up (RootView shows it: a
    /// picker on a row inside a Form never appears).
    @Published public var choosingLibrary = false
    /// A library file read and waiting for the user's yes (RootView asks).
    @Published public internal(set) var pendingLibrary: Library?

    /// Reads the library file at url and asks before taking it: a file
    /// from AirDrop must not change the settings unseen.
    public func openLibrary(_ url: URL) async {
        do {
            pendingLibrary = try await readLibraryFile(url)
        } catch {
            libraryMessage = L("Could not import the settings: %@", error.localizedDescription)
        }
    }

    /// What taking the pending file changes, for the question.
    var pendingLibrarySummary: String {
        guard let l = pendingLibrary else { return "" }
        var next = settings
        _ = next.apply(l, hasKey: hasKey) // the addresses the import will use
        var lines = [L("These settings replace this iPhone's languages, prompts and models; dictionary terms and snippets are added.")]
        if l.languageModel != nil {
            let name = presets.first { $0.id == next.languageModel.preset }?.name ?? next.languageModel.preset
            let address = next.languageModel.baseURL.isEmpty ? L("its usual address") : next.languageModel.baseURL
            lines.append(L("Language model: %@, at %@", name, address))
        }
        if l.speech != nil {
            let address = next.speech.endpoint.isEmpty ? L("its usual address") : next.speech.endpoint
            lines.append(L("Speech recognition: %@, at %@", next.speech.preset, address))
        }
        if let n = l.keys?.count, n > 0 {
            lines.append(L("The file holds API keys; only those this iPhone has not got are saved."))
        }
        return lines.joined(separator: "\n\n")
    }

    public func cancelLibrary() { pendingLibrary = nil }

    /// Takes the pending file and says what came in, and what is still to
    /// do here.
    public func confirmLibrary() {
        guard let library = pendingLibrary else { return }
        pendingLibrary = nil
        do {
            let r = try applyLibrary(library)
            var lines = [L("Imported the settings: %d terms and %d snippets new or updated.", r.terms, r.snippets)]
            if r.keys == 1 {
                lines.append(L("Added 1 API key from the file. Delete the file now: it holds it in plain text."))
            } else if r.keys > 1 {
                lines.append(L("Added %d API keys from the file. Delete the file now: it holds them in plain text.", r.keys))
            }
            if let e = r.keyError {
                lines.append(L("Could not save an API key in the Keychain: %@", e))
            }
            if r.keptLanguageModel {
                lines.append(L("The Mac's language model needs a ChatGPT sign-in, which this iPhone does not offer yet, so the language model stays as set on this iPhone."))
            }
            if r.keptSpeech {
                lines.append(L("The Mac recognises speech with a model of its own, so speech recognition stays as set on this iPhone."))
            }
            if languageModelNeedsKey, let name = preset?.name {
                lines.append(L("Enter the API key for %@ in Settings → Language models: keys stay on each device.", name))
            }
            if speechNeedsKey, let name = speechPreset?.name {
                lines.append(L("Enter the API key for %@ in Settings → Speech models: keys stay on each device.", name))
            }
            libraryMessage = lines.joined(separator: "\n\n")
        } catch {
            libraryMessage = L("Could not import the settings: %@", error.localizedDescription)
        }
    }

    /// Whether the remote speech service set up needs a key this iPhone has
    /// not got. A preset's key is optional only for a server on this device
    /// (providers.SpeechKeyOptional): at its usual cloud address it needs one.
    var speechNeedsKey: Bool {
        guard settings.speech.engine == .remote, let p = speechPreset else { return false }
        if p.keyOptional == true && Self.isLoopback(settings.speech.endpoint) { return false }
        return (keys.key(KeyAccount.speech(p.id)) ?? "").isEmpty
    }

    /// Whether endpoint's host is this device, as core.IsLoopback.
    static func isLoopback(_ endpoint: String) -> Bool {
        guard var host = URL(string: endpoint.trimmingCharacters(in: .whitespaces))?.host?.lowercased() else { return false }
        host = host.trimmingCharacters(in: CharacterSet(charactersIn: "[]."))
        if host == "localhost" || host.hasSuffix(".localhost") { return true }
        var v4 = in_addr(), v6 = in6_addr()
        if inet_pton(AF_INET, host, &v4) == 1 { return UInt32(bigEndian: v4.s_addr) >> 24 == 127 }
        if inet_pton(AF_INET6, host, &v6) == 1 { return withUnsafeBytes(of: v6) { Array($0) } == [UInt8](repeating: 0, count: 15) + [1] }
        return false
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
