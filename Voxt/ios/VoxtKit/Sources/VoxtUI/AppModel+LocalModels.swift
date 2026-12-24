import Foundation
import VoxtBridge
import VoxtKit

/// The local models: their download, their preparation and the switch to them.
extension AppModel {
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

    /// A suspended app's idle timers stand still, so its models would stay in memory. The keyboard has to open the app
    /// for its next take anyway, and that loads them again.
    func releaseModelsBeforeSuspension() {
        guard VoxtProcessLifecycle.shared.isBackground, !dictating else { return }
        LocalEngines.makeRoom()
        aneModelManager.unloadWeightsNow()
    }

    /// The keyboard came on screen: the models a release let go load now, so the press that follows overlaps the load.
    /// Not right after a memory warning: the press loads them then, if one comes. A 4B inside its short memory backoff
    /// is asked for once more when that ends, since the keyboard may stay up with no other trigger.
    func keyboardAppeared(retry: Bool = false) {
        keyboardRestore?.cancel()
        keyboardRestore = nil
        guard !dictating, !LocalEngines.asrReleasedForMemoryLately else { return }
        if settings.speech.uses17B {
            prewarmANEModelIfActive()
        }
        guard let load = LocalEngines.preload(preparedSpeech), !retry else { return }
        keyboardRestore = Task { [weak self] in
            _ = try? await load.value
            let r = LocalEngines.readiness
            guard r.cleanup == .released(.memory), let at = r.cleanupRetryAt, at.timeIntervalSinceNow <= 30 else { return }
            try? await Task.sleep(for: .seconds(max(0, at.timeIntervalSinceNow)))
            guard !Task.isCancelled, let self, self.dictation?.active == true else { return }
            self.keyboardAppeared(retry: true)
        }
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
        downloader.choose(settings.speech.localCleanupModel)
        downloader.selectSource(index: aneModelManager.mirror == .huggingFace ? 0 : 1)
        modelsInstalled = downloader.catalog.isInstalled(in: models)
        download = downloader.state
        Task { [weak self] in
            for await state in downloader.$state.values {
                guard let self else { return }
                let arrived = state.readyParts != self.download?.readyParts
                self.download = state
                // a locked screen would move it to the slower background session
                self.screenAwakeCoordinator.setDownloading([.downloading, .verifying].contains(state.phase))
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

    /// nil: recognition only; the model chosen before stays chosen for when cleanup is turned on again.
    func chooseLocalCleanup(_ choice: LocalCleanupChoice?) {
        guard !isScopeLocked(.languageModel) else { return }
        var speech = settings.speech
        speech.localCleanup = choice != nil
        if let choice { speech.localCleanupModel = choice }
        settings.speech = speech
        settings.transcribe.cleanup = (choice != nil)
    }

    /// The language model picker's on-device rows: they also turn cleanup on again after Off.
    func cleanUpDictation(with choice: LocalCleanupChoice) {
        guard !isScopeLocked(.languageModel) else { return }
        settings.transcribe.cleanup = true
        chooseLocalCleanup(choice)
        saveNow()
    }

    /// The on-device model that cleans up dictation now, nil when none does.
    var activeLocalCleanup: LocalCleanupChoice? {
        let speech = settings.speech
        return speech.engine == .local && settings.transcribe.cleanup && speech.localCleanup ? speech.localCleanupModel : nil
    }

    /// Another clean-up model was chosen: a download the user accepted before goes on, a new one waits for their tap.
    func cleanupModelChanged() {
        guard let downloader, let models else { return }
        downloader.choose(settings.speech.localCleanupModel)
        downloader.selectSource(index: aneModelManager.mirror == .huggingFace ? 0 : 1)
        modelsInstalled = downloader.catalog.isInstalled(in: models)
        if downloader.wasStarted, !modelsInstalled { downloader.start() }
    }

    /// "Use Voxt on this iPhone": downloaded and prepared without another tap; the engine in use stays until the local
    /// ASR is ready, so a download that waits for room, the network or a resume never leaves the user without one.
    func useLocalModels() {
        guard !isScopeLocked(.speechModel) else { return }
        wantsLocal = settings.speech.engine != .local
        downloader?.resume()
        LocalEngines.preload(preparedSpeech, busy: dictating)
        switchWhenReady()
    }

    func switchWhenReady() {
        guard !isScopeLocked(.speechModel) else { return }
        guard wantsLocal, localReadiness.asr == .ready else { return }
        wantsLocal = false
        settings.speech.engine = .local
    }

    /// What the "Use Voxt on this iPhone" card shows; nil: nothing (or no local models in this build).
    var localSetup: LocalSetup? {
        guard LocalEngines.available else { return nil }
        var speech = preparedSpeech
        if download?.phase == .paused, !modelsInstalled { speech.engine = .local }  // a paused download offers Resume
        return LocalSetup.make(download: download, installed: modelsInstalled, started: downloader?.wasStarted ?? false,
                               shortfall: downloader?.shortfall ?? 0, readiness: localReadiness, speech: speech,
                               acknowledged: setupAcknowledged)
    }

    /// Unified disk-backed on-device speech model descriptor (prevents duplicate 1.7B rows and idle-unload disappearance).
    public struct InstalledOnDeviceSpeechModel: Identifiable, Equatable, Sendable {
        public let id: String
        public let title: String
        public let subtitle: String
        public let engine: SpeechEngineKind
        public let recognitionChoice: LocalRecognitionChoice?
    }

    /// Unified decimal file size formatter (`860 MB`, `2.3 GB`, `904 MB`, `3.3 GB`).
    public static func decimalSize(_ bytes: Int64) -> String {
        let formatter = ByteCountFormatter()
        formatter.countStyle = .file
        formatter.allowsNonnumericFormatting = false
        return formatter.string(fromByteCount: bytes)
    }

    public func isLocalModelFolderInstalled(_ folder: String) -> Bool {
        if let models {
            let dir = models.appendingPathComponent(folder, isDirectory: true)
            if FileManager.default.fileExists(atPath: dir.path) { return true }
        }
        return false
    }

    public var isLocal06BInstalled: Bool {
        isLocalModelFolderInstalled("qasr06am")
            || (settings.speech.localRecognition == .qwen3_06B && localReadiness.asr == .ready)
            || (settings.speech.engine == .local && settings.speech.localRecognition == .qwen3_06B)
    }

    public var isLocal17BInstalled: Bool {
        aneModelManager.store.isDownloaded
            || isQwenANEReady
            || settings.speech.engine == .localANE
            || (settings.speech.engine == .local && settings.speech.localRecognition == .qwen3_17B)
    }

    public func isLocalCleanupModelInstalled(_ choice: LocalCleanupChoice) -> Bool {
        isLocalModelFolderInstalled(choice.folder)
            || (settings.speech.localCleanupModel == choice && localReadiness.cleanup == .ready)
    }

    /// Disk-backed speech models belonging strictly to the peer `On-Device ANE` provider (excludes Apple Speech).
    public var installedLocalANESpeechModels: [InstalledOnDeviceSpeechModel] {
        var list: [InstalledOnDeviceSpeechModel] = []
        if LocalEngines.available && isLocal06BInstalled {
            list.append(
                InstalledOnDeviceSpeechModel(
                    id: "qwen3-asr-0.6b",
                    title: LocalRecognitionChoice.qwen3_06B.name,
                    subtitle: L("Offline multilingual"),
                    engine: .local,
                    recognitionChoice: .qwen3_06B
                )
            )
        }
        if isLocal17BInstalled {
            let targetEngine: SpeechEngineKind = LocalEngines.available && settings.speech.engine == .local && settings.speech.localRecognition == .qwen3_17B
                ? .local
                : .localANE
            list.append(
                InstalledOnDeviceSpeechModel(
                    id: "qwen3-asr-1.7b",
                    title: LocalRecognitionChoice.qwen3_17B.name,
                    subtitle: L("Offline multilingual"),
                    engine: targetEngine,
                    recognitionChoice: .qwen3_17B
                )
            )
        }
        return list
    }

    /// Disk-backed cleanup models belonging strictly to the peer `On-Device ANE` provider.
    public var installedLocalANECleanupModels: [LocalCleanupChoice] {
        guard LocalEngines.available else { return [] }
        return LocalCleanupChoice.allCases.filter { isLocalCleanupModelInstalled($0) }
    }

    /// Total installed models (speech + cleanup) owned by the peer `On-Device ANE` provider.
    public var installedLocalANEModelCount: Int {
        installedLocalANESpeechModels.count + installedLocalANECleanupModels.count
    }

    /// Whether the peer `On-Device ANE` provider should appear in `Providers` (hidden for cloud-only users until added or installed).
    public var isLocalANEProviderActive: Bool {
        settings.speech.localANEProviderAdded
            || installedLocalANEModelCount > 0
            || settings.speech.engine == .local
            || settings.speech.engine == .localANE
            || settings.speech.effectiveLocalModel == .qwen3ASR17BANE
            || downloader?.wasStarted == true
    }

    /// Explicitly adds the peer `On-Device ANE` provider from the provider catalog.
    public func addLocalANEProvider() {
        guard !isScopeLocked(.providers) else { return }
        settings.speech.localANEProviderAdded = true
        saveNow()
        objectWillChange.send()
    }

    /// Removes the peer `On-Device ANE` provider, clears downloaded weights, and falls back to Apple Speech if active.
    public func removeLocalANEProvider() {
        guard !isScopeLocked(.providers) else { return }
        aneModelManager.deleteDownloadedModel()
        downloader?.pause()
        if settings.speech.engine == .local
            || settings.speech.engine == .localANE
            || settings.speech.effectiveLocalModel == .qwen3ASR17BANE {
            settings.speech.engine = .onDevice
            settings.speech.localModel = .appleSpeech
        }
        settings.speech.localANEProviderAdded = false
        LocalEngines.makeRoom()
        saveNow()
        syncExperimentalKeyboardMicConfig()
        objectWillChange.send()
    }

    /// Starts downloading an individual speech model inside `On-Device ANE → Manage models`.
    public func downloadLocalSpeechModel(_ choice: LocalRecognitionChoice) {
        guard !isScopeLocked(.speechModel) else { return }
        settings.speech.localANEProviderAdded = true
        settings.speech.localRecognition = choice
        switch choice {
        case .qwen3_17B:
            aneModelManager.startDownload()
        case .qwen3_06B:
            useLocalModels()
        }
        saveNow()
        objectWillChange.send()
    }

    /// Starts downloading an individual cleanup model inside `On-Device ANE → Manage models`.
    public func downloadLocalCleanupModel(_ choice: LocalCleanupChoice) {
        guard !isScopeLocked(.languageModel) else { return }
        settings.speech.localANEProviderAdded = true
        settings.speech.localCleanupModel = choice
        downloader?.choose(choice)
        _ = downloader?.addCleanup()
        useLocalModels()
        saveNow()
        objectWillChange.send()
    }

    /// Activates a speech model owned by the peer `On-Device ANE` provider while keeping recognition choice aligned.
    public func activateLocalANESpeech(_ item: InstalledOnDeviceSpeechModel) {
        guard !isScopeLocked(.speechModel) else { return }
        if let choice = item.recognitionChoice {
            settings.speech.localRecognition = choice
        }
        activateLocalSpeech(item.engine)
    }

    /// Explicitly updates the manual download source for all local model downloaders (never auto-switched).
    public func applyLocalDownloadMirror(_ mirror: Qwen3ASRANEMirror) {
        aneModelManager.mirror = mirror
        downloader?.selectSource(index: mirror == .huggingFace ? 0 : 1)
    }

    /// Single source of truth for combined on-device speech model list (Apple Speech + `On-Device ANE`).
    public var installedOnDeviceSpeechModels: [InstalledOnDeviceSpeechModel] {
        var list: [InstalledOnDeviceSpeechModel] = [
            InstalledOnDeviceSpeechModel(
                id: "apple-speech",
                title: L("Apple Speech"),
                subtitle: L("Fast streaming"),
                engine: .onDevice,
                recognitionChoice: nil
            ),
        ]
        list.append(contentsOf: installedLocalANESpeechModels)
        return list
    }

    /// Safe manual precompile entry point: evicts idle local cleanup models first to avoid Jetsam OOM.
    public func prepareANEModelSafely() {
        guard !isScopeLocked(.speechModel) else { return }
        if !dictating {
            LocalEngines.makeRoom()
        }
        aneModelManager.precompile()
    }

    /// The same on the Voice screen, shown ONLY while a download or preparation is actively running, paused, or failed.
    /// Never pins a permanent un-dismissable offer or dead-end "not available" banner over the Voice canvas.
    var voiceSetup: LocalSetup? {
        guard !setupAcknowledged else { return nil }
        guard preparedSpeech.engine == .local || downloader?.wasStarted == true else { return nil }
        guard let setup = localSetup else { return nil }
        let isActiveOrError = setup.fraction != nil
            || setup.actions.contains(.pause)
            || setup.actions.contains(.resume)
            || setup.actions.contains(.retryDownload)
            || setup.actions.contains(.retryModels)
        return isActiveOrError ? setup : nil
    }

    /// The clean-up's offer in Speech models, whichever cleanup is chosen: declining it once is not for good.
    var cleanupOffer: LocalSetup? {
        guard settings.speech.engine == .local, let download else { return nil }
        return LocalSetup.cleanupOffer(download, installed: modelsInstalled, readiness: localReadiness)
    }

    func perform(_ action: LocalSetup.Action) {
        switch action {
        case .prepare:
            // the clean-up's own offer (LocalSetup.make) comes after recognition; a first tap accepted recognition alone
            if modelsInstalled || download?.phase == .ready, downloader?.addCleanup() == true { modelsInstalled = false }
            useLocalModels()
        case .pause: downloader?.pause()
        case .resume, .retryDownload: useLocalModels()
        case .retryModels: retryLocalModels()
        case .dismiss: setupAcknowledged = true
        }
    }
}
