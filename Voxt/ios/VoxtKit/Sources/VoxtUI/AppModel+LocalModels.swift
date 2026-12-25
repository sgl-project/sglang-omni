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
                if arrived {
                    self.objectWillChange.send()
                    LocalEngines.preload(self.preparedSpeech, busy: self.dictating)
                }
            }
        }
        guard downloader.wasStarted, downloader.hasExplicitParts, !downloader.isPaused, !modelsInstalled else { return }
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
        if downloader.wasStarted, downloader.hasExplicitParts, !downloader.isPaused, !modelsInstalled { downloader.start() }
    }

    /// Unified disk-backed on-device speech model descriptor (prevents duplicate 1.7B rows and idle-unload disappearance).
    public struct InstalledOnDeviceSpeechModel: Identifiable, Equatable, Sendable {
        public let id: String
        public let title: String
        public let subtitle: String
        public let engine: SpeechEngineKind
        public let recognitionChoice: LocalRecognitionChoice?
    }

    private static let decimalSizeLock = NSLock()
    nonisolated(unsafe) private static let decimalSizeFormatter: ByteCountFormatter = {
        let formatter = ByteCountFormatter()
        formatter.countStyle = .file
        formatter.allowsNonnumericFormatting = false
        return formatter
    }()

    /// Unified decimal file size formatter (`860 MB`, `2.3 GB`, `904 MB`, `3.3 GB`).
    public static func decimalSize(_ bytes: Int64) -> String {
        decimalSizeLock.withLock {
            decimalSizeFormatter.string(fromByteCount: bytes)
        }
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
            || (downloader?.isPartReadyOnDisk(ModelCatalog.firstPart) == true)
    }

    public var isLocal17BInstalled: Bool {
        aneModelManager.store.isDownloaded
            || isQwenANEReady
    }

    public func isLocalCleanupModelInstalled(_ choice: LocalCleanupChoice) -> Bool {
        isLocalModelFolderInstalled(choice.folder)
            || choice.parts.allSatisfy { downloader?.isPartReadyOnDisk($0) == true }
    }

    /// Two-dimension on-device runtime state per model: whether it is compiled for ANE and whether it is currently in RAM.
    public enum LocalModelRuntimeState: Equatable {
        case notDownloaded
        case installing(Double?)
        case compiling(elapsedSeconds: Int?, fraction: Double?)
        case loading
        case inRAM
        case onDisk(compiled: Bool)
        case failed(String)
    }

    public func localSpeechRuntimeState(_ choice: LocalRecognitionChoice) -> LocalModelRuntimeState {
        switch choice {
        case .qwen3_17B:
            guard isLocal17BInstalled else { return .notDownloaded }
            switch aneModelManager.phase {
            case .compiling(let secs):
                return .compiling(elapsedSeconds: secs, fraction: nil)
            case .failed(let why):
                return .failed(why)
            case .downloaded:
                return .onDisk(compiled: false)
            default:
                return aneModelManager.isLoadedInMemory ? .inRAM : .onDisk(compiled: aneModelManager.store.isCompiled)
            }
        case .qwen3_06B:
            guard isLocal06BInstalled else { return .notDownloaded }
            if localReadiness.loadedASR == .qwen3_06B {
                switch localReadiness.asr {
                case .installing(let frac):
                    return .installing(frac)
                case .loading:
                    return (!ModelLoad.isCompiled(LocalRecognitionChoice.qwen3_06B) || localReadiness.preparingAgain)
                        ? .compiling(elapsedSeconds: nil, fraction: nil)
                        : .loading
                case .ready:
                    return .inRAM
                case .failed(let why, _), .damaged(let why):
                    return .failed(why)
                default:
                    break
                }
            }
            return .onDisk(compiled: ModelLoad.isCompiled(LocalRecognitionChoice.qwen3_06B))
        }
    }

    public func localCleanupRuntimeState(_ choice: LocalCleanupChoice) -> LocalModelRuntimeState {
        guard isLocalCleanupModelInstalled(choice) else { return .notDownloaded }
        if localReadiness.loadedCleanup == choice {
            switch localReadiness.cleanup {
            case .installing(let frac):
                return .installing(frac)
            case .loading:
                return (!ModelLoad.isCompiled(choice) || localReadiness.preparingAgain)
                    ? .compiling(elapsedSeconds: nil, fraction: localReadiness.cleanupLoaded)
                    : .loading
            case .ready:
                return .inRAM
            case .failed(let why, _), .damaged(let why):
                return .failed(why)
            default:
                break
            }
        }
        return .onDisk(compiled: ModelLoad.isCompiled(choice))
    }

    public var activeUncompiledLocalModelName: String? {
        if (settings.speech.engine == .localANE || (settings.speech.engine == .local && settings.speech.localRecognition == .qwen3_17B))
            && isLocal17BInstalled && !aneModelManager.store.isCompiled {
            return LocalRecognitionChoice.qwen3_17B.name
        }
        if settings.speech.engine == .local && settings.speech.localRecognition == .qwen3_06B
            && isLocal06BInstalled && !ModelLoad.isCompiled(LocalRecognitionChoice.qwen3_06B) {
            return LocalRecognitionChoice.qwen3_06B.name
        }
        if settings.speech.engine == .local && settings.speech.localCleanup
            && isLocalCleanupModelInstalled(settings.speech.localCleanupModel)
            && !ModelLoad.isCompiled(settings.speech.localCleanupModel) {
            return settings.speech.localCleanupModel.name
        }
        return nil
    }

    public func compileActiveUncompiledLocalModelIfNeeded() {
        if (settings.speech.engine == .localANE || (settings.speech.engine == .local && settings.speech.localRecognition == .qwen3_17B))
            && isLocal17BInstalled && !aneModelManager.store.isCompiled {
            loadLocalSpeechModelIntoRAM(.qwen3_17B)
            return
        }
        if settings.speech.engine == .local && settings.speech.localRecognition == .qwen3_06B
            && isLocal06BInstalled && !ModelLoad.isCompiled(LocalRecognitionChoice.qwen3_06B) {
            loadLocalSpeechModelIntoRAM(.qwen3_06B)
            return
        }
        if settings.speech.engine == .local && settings.speech.localCleanup
            && isLocalCleanupModelInstalled(settings.speech.localCleanupModel)
            && !ModelLoad.isCompiled(settings.speech.localCleanupModel) {
            loadLocalCleanupModelIntoRAM(settings.speech.localCleanupModel)
        }
    }

    public func openLocalModelsAndCompile(speech: LocalRecognitionChoice? = nil, cleanup: LocalCleanupChoice? = nil) {
        requestedRootTab = 2
        openLocalModelsRequested = true
        if let speech {
            loadLocalSpeechModelIntoRAM(speech)
        } else if let cleanup {
            loadLocalCleanupModelIntoRAM(cleanup)
        } else {
            compileActiveUncompiledLocalModelIfNeeded()
        }
    }

    public func localRuntimeSubtitle(for state: LocalModelRuntimeState) -> String {
        switch state {
        case .inRAM:
            return L("In RAM")
        case .installing, .compiling, .loading:
            return L("Preparing…")
        case .onDisk(let compiled):
            return compiled ? L("Compiled, ready to load") : L("Not compiled, compile in app first")
        case .failed:
            return L("Needs setup")
        case .notDownloaded:
            return L("On-Device ANE")
        }
    }

    public func localSpeechPickerSubtitle(_ item: InstalledOnDeviceSpeechModel) -> String {
        guard let choice = item.recognitionChoice else { return L("On-Device ANE") }
        return localRuntimeSubtitle(for: localSpeechRuntimeState(choice))
    }

    public func localCleanupPickerSubtitle(_ choice: LocalCleanupChoice) -> String {
        localRuntimeSubtitle(for: localCleanupRuntimeState(choice))
    }

    public var activeLocalPrepareModelName: String? {
        activeLocalPrepareModelName(readiness: localReadiness, anePhase: aneModelManager.phase)
    }

    func activeLocalPrepareModelName(readiness: LocalReadiness, anePhase: Qwen3ASRANEModelManager.Phase) -> String? {
        if case .compiling = anePhase {
            return LocalRecognitionChoice.qwen3_17B.name
        }
        switch readiness.asr {
        case .installing, .loading:
            return readiness.loadedASR?.name ?? settings.speech.localRecognition.name
        default:
            break
        }
        switch readiness.cleanup {
        case .installing, .loading:
            return readiness.loadedCleanup?.name ?? settings.speech.localCleanupModel.name
        default:
            break
        }
        return nil
    }

    public var activeLocalDownloadModelName: String? {
        if case .downloading = aneModelManager.phase {
            return LocalRecognitionChoice.qwen3_17B.name
        }
        if isDownloadingLocalParts([ModelCatalog.firstPart]) {
            return LocalRecognitionChoice.qwen3_06B.name
        }
        if isDownloadingLocalParts(LocalCleanupChoice.qwen35_08B.parts) {
            return LocalCleanupChoice.qwen35_08B.name
        }
        if isDownloadingLocalParts(LocalCleanupChoice.qwen3_4B.parts) {
            return LocalCleanupChoice.qwen3_4B.name
        }
        if isAnyLocalPackageDownloading {
            return L("Another local model")
        }
        return nil
    }

    public func localPrepareBlockedReason(for modelName: String) -> String? {
        localPrepareBlockedReason(for: modelName, readiness: localReadiness, anePhase: aneModelManager.phase, isDictating: dictating)
    }

    func localPrepareBlockedReason(for modelName: String, readiness: LocalReadiness, anePhase: Qwen3ASRANEModelManager.Phase, isDictating: Bool) -> String? {
        if isDictating {
            return L("Finish the current recording before preparing %@.", modelName)
        }
        if let active = activeLocalPrepareModelName(readiness: readiness, anePhase: anePhase), active != modelName {
            return L("%@ is currently preparing. Wait for it to finish before preparing %@ so iOS does not run out of memory.", active, modelName)
        }
        return nil
    }

    public func localDownloadBlockedReason(for modelName: String, parts: [String]?) -> String? {
        if let parts {
            if downloader == nil {
                return L("Model downloads are not available in this build.")
            }
            if isAnyLocalPackageDownloading && !isDownloadingLocalParts(parts) {
                let active = activeLocalDownloadModelName ?? L("Another local model")
                return L("%@ is currently downloading. Wait for it to finish or pause it before downloading %@.", active, modelName)
            }
        } else if let active = activeLocalDownloadModelName, active != modelName {
            return L("%@ is currently downloading. Wait for it to finish or pause it before downloading %@.", active, modelName)
        }
        return nil
    }

    /// Explicitly compiles (if needed) and loads a downloaded local speech model into RAM without hijacking the active engine or selection.
    public func loadLocalSpeechModelIntoRAM(_ choice: LocalRecognitionChoice) {
        guard !isScopeLocked(.speechModel) else { return }
        guard localPrepareBlockedReason(for: choice.name) == nil else { return }
        switch choice {
        case .qwen3_17B:
            if !dictating { LocalEngines.makeRoom() }
            aneModelManager.precompile()
        case .qwen3_06B:
            if !dictating { aneModelManager.unloadWeightsNow() }
            var s = settings.speech
            s.engine = .local
            s.localRecognition = .qwen3_06B
            s.localCleanup = false
            LocalEngines.retry(s, busy: dictating, cleanup: false)
            objectWillChange.send()
        }
    }

    /// Explicitly compiles (if needed) and loads a downloaded local cleanup model into RAM without hijacking the user's selection.
    public func loadLocalCleanupModelIntoRAM(_ choice: LocalCleanupChoice) {
        guard !isScopeLocked(.languageModel) else { return }
        guard localPrepareBlockedReason(for: choice.name) == nil else { return }
        if !dictating { aneModelManager.unloadWeightsNow() }
        LocalEngines.preloadCleanupOnly(choice, busy: dictating)
        objectWillChange.send()
    }

    /// Explicitly releases a local speech model from RAM while keeping its files and compiled cache on disk.
    public func unloadLocalSpeechModelFromRAM(_ choice: LocalRecognitionChoice) {
        switch choice {
        case .qwen3_17B:
            aneModelManager.unloadWeightsNow()
        case .qwen3_06B:
            LocalEngines.makeRoom()
        }
        objectWillChange.send()
    }

    /// Explicitly releases only the local cleanup model from RAM while keeping recognition resident and compiled caches on disk.
    public func unloadLocalCleanupModelFromRAM(_ choice: LocalCleanupChoice) {
        LocalEngines.unloadCleanup()
        objectWillChange.send()
    }

    /// Stage-aware status label shown on History retry spinners so users know whether Voxt is installing,
    /// compiling, loading into RAM, transcribing, or cleaning up.
    public var retryStatusMessage: String {
        retryStatusMessage(retryingState: retrying.state, asrReadiness: localReadiness.asr)
    }

    func retryStatusMessage(retryingState: SessionState, asrReadiness: LocalReadiness.Model) -> String {
        if retryingState == .composing {
            return L("Cleaning up with %@…", pipelineLanguageName(retrying.feature))
        }
        switch settings.speech.engine {
        case .local:
            switch asrReadiness {
            case .installing(let frac):
                if let frac {
                    return L("Installing %@ (%d%%)…", speechDisplayName, Int(frac * 100))
                }
                return L("Installing %@…", speechDisplayName)
            case .loading:
                if !ModelLoad.isCompiled(settings.speech.localRecognition) || localReadiness.preparingAgain {
                    return L("Compiling %@ for ANE (first time takes ~1 min)…", speechDisplayName)
                }
                return L("Loading %@ into RAM…", speechDisplayName)
            default:
                return L("Transcribing with %@…", speechDisplayName)
            }
        case .localANE:
            if case .compiling(let secs) = aneModelManager.phase {
                return L("Compiling %@ for ANE… (%d s)", speechDisplayName, secs)
            }
            if !aneModelManager.store.isCompiled {
                return L("Compiling %@ for ANE (first time takes ~1 min)…", speechDisplayName)
            }
            if !aneModelManager.isLoadedInMemory {
                return L("Loading %@ into RAM…", speechDisplayName)
            }
            return L("Transcribing with %@…", speechDisplayName)
        case .onDevice, .remote:
            return L("Transcribing with %@…", speechDisplayName)
        }
    }

    public func isDownloadingLocalParts(_ parts: [String]) -> Bool {
        guard let dl = download else { return false }
        let activePhases: [DownloadState.Phase] = [.downloading, .verifying, .waitingForWiFi, .waitingForNetwork]
        return activePhases.contains(dl.phase) && dl.activeParts == Set(parts)
    }

    public var isAnyLocalPackageDownloading: Bool {
        guard let dl = download else { return false }
        let activePhases: [DownloadState.Phase] = [.downloading, .verifying, .waitingForWiFi, .waitingForNetwork]
        return activePhases.contains(dl.phase)
    }

    public func isLocalPartsPaused(_ parts: [String]) -> Bool {
        download?.phase == .paused && download?.activeParts == Set(parts)
    }

    public func isLocalPartsFailed(_ parts: [String]) -> Bool {
        guard let dl = download, case .failed = dl.phase else { return false }
        return dl.activeParts == Set(parts)
    }

    public func deleteLocalModelParts(_ parts: [String]) {
        guard !isScopeLocked(.speechModel) && !isScopeLocked(.languageModel) else { return }
        downloader?.deleteParts(parts)
        let deleted = Set(parts)
        var changed = false
        if deleted.contains(ModelCatalog.firstPart),
           settings.speech.engine == .local,
           settings.speech.localRecognition == .qwen3_06B {
            settings.speech.engine = .onDevice
            settings.speech.localModel = .appleSpeech
            changed = true
            syncExperimentalKeyboardMicConfig()
        }
        for choice in LocalCleanupChoice.allCases where !Set(choice.parts).isDisjoint(with: deleted) && settings.speech.localCleanupModel == choice {
            settings.speech.localCleanup = false
            changed = true
        }
        pruneStaleModelRefs()
        if changed { saveNow() }
        LocalEngines.makeRoom()
        objectWillChange.send()
    }

    /// Deletes the downloaded Qwen3-ASR 1.7B ANE weights and safely falls back to Apple Speech when active.
    public func deleteLocal17BModel() {
        guard !isScopeLocked(.speechModel) else { return }
        aneModelManager.deleteDownloadedModel()
        if settings.speech.uses17B {
            settings.speech.engine = .onDevice
            settings.speech.localModel = .appleSpeech
            saveNow()
            syncExperimentalKeyboardMicConfig()
        }
        pruneStaleModelRefs()
        saveNow()
        objectWillChange.send()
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
            let targetEngine: SpeechEngineKind = LocalEngines.available ? .local : .onDevice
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
        downloader?.deleteParts([ModelCatalog.firstPart] + LocalCleanupChoice.allCases.flatMap(\.parts))
        downloader?.pause()
        if settings.speech.engine == .local
            || settings.speech.engine == .localANE
            || settings.speech.effectiveLocalModel == .qwen3ASR17BANE {
            settings.speech.engine = .onDevice
            settings.speech.localModel = .appleSpeech
        }
        settings.speech.localANEProviderAdded = false
        pruneStaleModelRefs()
        LocalEngines.makeRoom()
        saveNow()
        syncExperimentalKeyboardMicConfig()
        objectWillChange.send()
    }

    /// Starts downloading ONLY the requested speech model inside `On-Device ANE → Manage models`
    /// without bundling unrelated models or switching the user's active engine.
    public func downloadLocalSpeechModel(_ choice: LocalRecognitionChoice) {
        guard !isScopeLocked(.speechModel) else { return }
        settings.speech.localANEProviderAdded = true
        switch choice {
        case .qwen3_17B:
            aneModelManager.startDownload()
        case .qwen3_06B:
            if let next = downloader?.downloadParts([ModelCatalog.firstPart]) {
                download = next
            }
        }
        saveNow()
        objectWillChange.send()
    }

    /// Starts downloading ONLY the requested cleanup model inside `On-Device ANE → Manage models`
    /// without bundling speech models or switching the user's active cleanup model.
    public func downloadLocalCleanupModel(_ choice: LocalCleanupChoice) {
        guard !isScopeLocked(.languageModel) else { return }
        settings.speech.localANEProviderAdded = true
        if let next = downloader?.downloadParts(choice.parts) {
            download = next
        }
        saveNow()
        objectWillChange.send()
    }

    /// Activates a speech model owned by the peer `On-Device ANE` provider while keeping recognition choice aligned
    /// and preserving any configured cloud LLM when no local cleanup model is installed.
    public func activateLocalANESpeech(_ item: InstalledOnDeviceSpeechModel) {
        guard !isScopeLocked(.speechModel) else { return }
        if item.recognitionChoice == .qwen3_17B && !LocalEngines.available {
            activateLocalSpeech(.localANE)
            return
        }
        if let choice = item.recognitionChoice {
            settings.speech.localRecognition = choice
        }
        if item.engine == .local, settings.speech.engine != .local {
            let hasCloudLLM = !configuredLanguageAccounts.isEmpty || !settings.languageModel.preset.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            let hasLocalCleanup = isLocalCleanupModelInstalled(settings.speech.localCleanupModel)
            if hasCloudLLM && !hasLocalCleanup {
                settings.speech.localCleanup = false
                settings.speech.useCloudCleanupWithLocalASR = true
            }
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
}
