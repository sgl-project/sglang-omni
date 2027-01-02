import Foundation
import os
import Testing
@testable import VoxtKit
@testable import VoxtUI

/// P0 UI: button contrast and model metadata checks.
@Suite struct LocalSetupTests {
    /// The tint is the theme's ink, white in dark mode: the system's prominent button writes white on it.
    @Test func noButtonIsWhiteOnWhiteInDarkMode() throws {
        for file in try FileManager.default.contentsOfDirectory(at: LocalizationTests.ui, includingPropertiesForKeys: nil) where file.pathExtension == "swift" {
            #expect(!(try String(contentsOf: file, encoding: .utf8)).contains(".borderedProminent"), "\(file.lastPathComponent)")
        }
    }

    /// Each local model has a line and one or two positive tags. Model management lives in `LocalANEModelsView`,
    /// while pickers keep clean 1-line subtitles without marketing tags or download sizes.
    @Test func everyModelSaysWhatItIsGoodAt() throws {
        let models = LocalRecognitionChoice.allCases.map { ($0.name, $0.facts, LocalModelStatus.note($0)) }
            + LocalCleanupChoice.allCases.map { ($0.name, $0.facts, LocalModelStatus.note($0)) }
        #expect(models.count == 4)
        for (name, facts, note) in models {
            #expect((1...2).contains(facts.tags.count), "\(name)")
            #expect(note.contains(LocalModelStatus.rounded(facts.downloadBytes)), "\(name)")
        }
        #expect(Set(models.map { $0.2.split(separator: "\n")[0] }).count == 4)
        #expect(Set(LocalModelFacts.Tag.allCases.map(LocalModelStatus.label)).count == LocalModelFacts.Tag.allCases.count)
        let settingsSource = try String(contentsOf: LocalizationTests.ui.appendingPathComponent("SettingsView.swift"), encoding: .utf8)
        #expect(settingsSource.components(separatedBy: "LocalModelRow(").count >= 4, "LocalANEModelsView uses compact LocalModelRow entries without LocalFactsText walls")
    }
}

extension ModelDownloaderTests {
    /// The card needs the size, the cellular choice and the room before anything starts; a choice made then is kept,
    /// and only start() counts as the user having asked for the download.
    @Test func theDownloadIsDescribedBeforeItStarts() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels), root = dir.appendingPathComponent("staging")
        let downloader = makeDownloader(fixture, root: root, freeBytes: { _ in 40 })
        #expect(downloader.state.bytesTotal == 37 && !downloader.state.cellularAllowed)
        #expect(downloader.shortfall == 37 + 3 * 4 - 40)
        downloader.allowCellular(true)
        await waitFor(downloader) { $0.cellularAllowed }
        #expect(makeDownloader(fixture, root: root).state.cellularAllowed, "read back before a start")
        #expect(!downloader.wasStarted && fixture.site.requests.isEmpty)
        let roomy = makeDownloader(fixture, root: root)
        roomy.start()
        await waitFor(roomy) { $0.phase == .ready }
        #expect(roomy.wasStarted && roomy.shortfall == 0)
    }

    /// A version whose every file Models/manifest.json lists with its size and SHA-256 is installed; one file of
    /// another version is not.
    @Test func aVersionIsInstalledWhenModelsListsEveryFile() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels), downloader = makeDownloader(fixture, root: dir.appendingPathComponent("staging"))
        #expect(!fixture.catalog.isInstalled(in: downloader.readyFolder))
        downloader.start()
        await waitFor(downloader) { $0.phase == .ready }
        #expect(fixture.catalog.isInstalled(in: downloader.readyFolder))
        var changed = sampleModels
        changed["q4b.gguf"] = Data("GGUFvocab2".utf8)
        #expect(!(try makeModelsFixture(dir.appendingPathComponent("new"), files: changed)).catalog.isInstalled(in: downloader.readyFolder))
    }

    /// The app's downloader: none without a catalog and an HTTPS base; with them it takes the installed Models' files
    /// instead of fetching them.
    @Test func theBuildsDownloaderReusesTheInstalledModels() async throws {
        let dir = scratchDirectory(), models = dir.appendingPathComponent("Models")
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels), base = fixture.base.absoluteString
        #expect(ModelDownloader.forBuild(catalog: fixture.catalogData, baseURL: nil, models: models) == nil)
        #expect(ModelDownloader.forBuild(catalog: nil, baseURL: base, models: models) == nil)
        #expect(ModelDownloader.forBuild(catalog: Data("{}".utf8), baseURL: base, models: models) == nil)
        #expect(ModelDownloader.forBuild(catalog: fixture.catalogData, baseURL: "http" + base.dropFirst(5), models: models) == nil)
        for (path, content) in sampleModels {
            let url = models.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try content.write(to: url)
        }
        try ModelCatalog.manifest(fixture.catalog.files).write(to: models.appendingPathComponent("manifest.json"))
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [ChunkServer.self]
        let downloader = try #require(ModelDownloader.forBuild(catalog: fixture.catalogData, baseURL: base, models: models,
                                                               root: dir.appendingPathComponent("staging"), configuration: configuration,
                                                               freeBytes: unlimitedFreeBytes))
        downloader.start()
        await waitFor(downloader) { $0.phase == .ready }
        #expect(downloader.snapshot.phase == .ready && fixture.site.requests.isEmpty, "every file came from Models")
    }

    @Test func theBuildDownloaderUsesItsInjectedFreeSpace() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels)
        func downloader(freeBytes: Int64) throws -> ModelDownloader {
            let configuration = URLSessionConfiguration.ephemeral
            configuration.protocolClasses = [ChunkServer.self]
            let provider: @Sendable (URL) -> Int64 = { _ in freeBytes }
            return try #require(ModelDownloader.forBuild(catalog: fixture.catalogData, baseURL: fixture.base.absoluteString,
                                                         models: dir.appendingPathComponent("Models"), root: dir.appendingPathComponent("staging"),
                                                         configuration: configuration, freeBytes: provider))
        }
        let empty = try downloader(freeBytes: 0), roomy = try downloader(freeBytes: .max)
        defer { empty.invalidate(); roomy.invalidate() }
        #expect(empty.shortfall > roomy.shortfall)
        #expect(roomy.shortfall == 0)
    }

    #if os(macOS)
    /// project.local.yml's build step, run against one build folder as incremental builds reuse it: the catalog of the
    /// last build only, none when unset, and a base URL or a catalog alone fails the build before signing.
    @Test func theBuildBundlesOnlyTheCatalogItIsGiven() throws {
        let dir = scratchDirectory(), fm = FileManager.default
        defer { try? fm.removeItem(at: dir) }
        let ios = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../..").standardized
        let step = ios.appendingPathComponent("scripts/bundle-model-catalog.sh")
        let project = try String(contentsOf: ios.appendingPathComponent("App/project.local.yml"), encoding: .utf8)
        #expect(project.contains("script: exec \"$SRCROOT/../scripts/bundle-model-catalog.sh\""))
        let resources = dir.appendingPathComponent("Voxt.app"), bundled = resources.appendingPathComponent("catalog.json")
        try fm.createDirectory(at: resources, withIntermediateDirectories: true)
        let a = dir.appendingPathComponent("a.json"), b = dir.appendingPathComponent("b.json")
        try Data("A".utf8).write(to: a)
        try Data("B".utf8).write(to: b)
        func build(base: String, catalog: String) throws -> Int32 {
            let process = Process()
            process.executableURL = step
            process.environment = ["PATH": "/usr/bin:/bin", "TARGET_BUILD_DIR": dir.path,
                                   "UNLOCALIZED_RESOURCES_FOLDER_PATH": "Voxt.app",
                                   "VOXT_MODEL_BASE_URL": base, "VOXT_MODEL_CATALOG": catalog]
            process.standardError = FileHandle.nullDevice
            try process.run()
            process.waitUntilExit()
            return process.terminationStatus
        }
        let host = "https://models.example/releases/v1"
        #expect(try build(base: host, catalog: a.path) == 0 && (try Data(contentsOf: bundled)) == Data("A".utf8))
        #expect(try build(base: "", catalog: "") == 0 && !fm.fileExists(atPath: bundled.path), "A -> unset: removed")
        #expect(try build(base: host, catalog: a.path) == 0)
        #expect(try build(base: host, catalog: b.path) == 0 && (try Data(contentsOf: bundled)) == Data("B".utf8), "A -> B")
        for (base, catalog) in [(host, ""), ("", b.path), (host, dir.appendingPathComponent("gone.json").path)] {
            #expect(try build(base: base, catalog: catalog) != 0, "incomplete: \(base) \(catalog)")
            #expect(!fm.fileExists(atPath: bundled.path), "no catalog left from the build before")
            #expect(try build(base: host, catalog: b.path) == 0)
        }
    }
    #endif
}

extension LocalEnginesTests {
    /// The memory of a model let go comes back late: the next one waits for it, but not when it never comes or when the
    /// system has no limit.
    @Test func theNextModelWaitsForTheMemoryOfTheLast() {
        func waits(_ megabytes: [Int]) -> (count: Int, memory: Int) {
            var left = megabytes, now = left.removeFirst(), count = 0, gone = false
            LocalEngines.release({ gone = true }, available: { now << 20 }, sleep: { _ in
                #expect(gone)
                count += 1
                if !left.isEmpty { now = left.removeFirst() }
            })
            #expect(gone)
            return (count, now)
        }
        #expect(waits([888, 888, 888, 1700, 3058]).memory == 3058, "not while it still rises")
        #expect(waits([888, 888, 888, 1700, 3058]).count == 5)
        #expect(waits([888, 890]).count == 50, "a second at most")
        #expect(waits([0, 0]).count == 0)
    }

    /// Models fit check helper remains accurate.
    @Test func aPhoneWithLittleMemoryKnowsWhenBothModelsFit() {
        #expect(!LocalEngines.fitsBoth(3400 << 20) && !LocalEngines.fitsBoth(0) && LocalEngines.fitsBoth(5800 << 20))
    }
}

extension LocalEnginesTests {
    /// P0 LOAD: a part that arrives while a take runs or a load is in flight installs at once (it only moves files in);
    /// the load waits for the next press.
    @Test func aPartThatArrivesInstallsUnderATakeOrALoad() async throws {
        final class Count: @unchecked Sendable { let lock = NSLock(); var prepared = 0, loads = 0; let gate = DispatchSemaphore(value: 0) }
        let count = Count()
        LocalEngines.factory = { _ in
            count.lock.withLock { count.loads += 1 }
            count.gate.wait()
            return LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil)
        }
        LocalEngines.prepare = { _ in count.lock.withLock { count.prepared += 1 }; return false }
        defer { LocalEngines.factory = nil; LocalEngines.prepare = nil }
        let s = settings(.local).speech
        LocalEngines.preload(s, busy: true)
        #expect(count.lock.withLock { (count.prepared, count.loads) } == (1, 0), "under a take: installs, loads nothing")
        LocalEngines.preload(s)
        for _ in 0..<500 where count.lock.withLock({ count.loads }) == 0 { try await Task.sleep(nanoseconds: 10_000_000) }
        LocalEngines.preload(s)
        #expect(count.lock.withLock { (count.prepared, count.loads) } == (3, 1), "under a load: installs, no second load")
        count.gate.signal()
        for _ in 0..<500 where LocalEngines.loading { try await Task.sleep(nanoseconds: 10_000_000) }
    }

    /// A locked screen would move the download to iOS's slower background session: the screen stays on until it is done.
    @MainActor @Test func theScreenStaysOnDuringTheDownload() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir); LocalEngines.factory = nil }
        LocalEngines.factory = fakeLoader(cleanup: nil)
        let fixture = try makeModelsFixture(dir, files: sampleModels)
        fixture.site.lock.withLock { fixture.site.held = Set(fixture.catalog.files.flatMap(\.chunks)) }
        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: scratchDirectory(),
                           saveDelay: .zero, microphoneAllowed: { true })
        let downloader = makeDownloader(fixture, root: dir.appendingPathComponent("staging"))
        defer { downloader.invalidate() }
        app.attach(downloader, models: dir.appendingPathComponent("Models"))
        #expect(!app.keepsScreenAwake)
        downloader.start()
        try await require { app.keepsScreenAwake }
        downloader.pause()
        try await require { !app.keepsScreenAwake }
    }

    /// Old users keep their choices: a launch neither switches the engine nor continues a download the user left for
    /// another engine (it only offers Resume), nor one whose version Models has; a download the user began goes on.
    @MainActor @Test func aLaunchKeepsTheUsersChoices() async throws {
        let dir = scratchDirectory(), models = dir.appendingPathComponent("Models")
        defer { try? FileManager.default.removeItem(at: dir); LocalEngines.factory = nil }
        LocalEngines.factory = fakeLoader(cleanup: nil)
        let fixture = try makeModelsFixture(dir, files: sampleModels), root = dir.appendingPathComponent("staging")
        try FileManager.default.createDirectory(at: root.appendingPathComponent(fixture.catalog.version), withIntermediateDirectories: true)
        func app(_ change: (inout AppSettings) -> Void) -> AppModel {
            let m = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: scratchDirectory(),
                             saveDelay: .zero, microphoneAllowed: { true })
            change(&m.settings)
            return m
        }
        let left = dir.appendingPathComponent("left"), leaving = makeDownloader(fixture, root: left)
        try FileManager.default.createDirectory(at: leaving.readyFolder, withIntermediateDirectories: true)
        leaving.pause()  // what choosing another engine during the download leaves
        #expect(leaving.isPaused)
        let remote = app { $0.speech.engine = .remote }, first = makeDownloader(fixture, root: left)
        remote.attach(first, models: models)
        first.start()
        await waitFor(first) { $0.phase == .paused }
        #expect(remote.settings.speech.engine == .remote)
        #expect(fixture.site.requests.isEmpty)

        let never = makeDownloader(fixture, root: dir.appendingPathComponent("never"))
        app { $0.speech.engine = .local }.attach(never, models: models)
        try await Task.sleep(nanoseconds: 100_000_000)
        #expect(never.snapshot.phase == .idle && fixture.site.requests.isEmpty, "local, never asked for: not started")

        let recognitionOnly = app { $0.speech.engine = .local; $0.speech.localCleanup = false }, second = makeDownloader(fixture, root: root)
        recognitionOnly.attach(second, models: models)
        second.start()
        await waitFor(second) { $0.phase == .ready }
        #expect(!recognitionOnly.settings.speech.localCleanup)

        try FileManager.default.copyItem(at: second.readyFolder, to: models)
        let requests = fixture.site.requests.count, installed = makeDownloader(fixture, root: dir.appendingPathComponent("other"))
        try FileManager.default.createDirectory(at: installed.readyFolder, withIntermediateDirectories: true)
        app { $0.speech.engine = .local }.attach(installed, models: models)
        try await Task.sleep(nanoseconds: 100_000_000)
        #expect(installed.snapshot.phase == .idle && fixture.site.requests.count == requests, "installed: not started again")
    }

    /// Models/manifest.json still lists the version but one installed file is gone: retryLocalModels fetches that file again
    /// (the others are cloned from Models) in the process that downloaded it and after a relaunch.
    @MainActor @Test func aFileGoneFromModelsIsFetchedAgain() async throws {
        let fm = FileManager.default, dir = scratchDirectory(), models = dir.appendingPathComponent("Models")
        defer { try? fm.removeItem(at: dir); LocalEngines.factory = nil }
        LocalEngines.factory = fakeLoader(cleanup: nil)
        let fixture = try makeModelsFixture(dir, files: sampleModels), root = dir.appendingPathComponent("staging")
        func launch() -> (AppModel, ModelDownloader) {
            let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: scratchDirectory(),
                               saveDelay: .zero, microphoneAllowed: { true })
            app.settings.speech.engine = .local
            let downloader = makeDownloader(fixture, root: root, reuseFolders: [models])
            app.attach(downloader, models: models)
            return (app, downloader)
        }
        /// What the install does: every file moves into Models, the downloader keeps its manifest.json.
        func install(_ downloader: ModelDownloader) throws {
            try fm.createDirectory(at: models, withIntermediateDirectories: true)
            if !fm.fileExists(atPath: models.appendingPathComponent("manifest.json").path) {
                try fm.copyItem(at: downloader.readyFolder.appendingPathComponent("manifest.json"), to: models.appendingPathComponent("manifest.json"))
            }
            for path in sampleModels.keys {
                let installed = models.appendingPathComponent(path)
                try? fm.removeItem(at: installed)
                try fm.createDirectory(at: installed.deletingLastPathComponent(), withIntermediateDirectories: true)
                try fm.moveItem(at: downloader.readyFolder.appendingPathComponent(path), to: installed)
            }
        }

        // the first download, installed, then a file gone in the same process: no relaunch needed
        let (first, firstDownload) = launch()
        firstDownload.start()
        await waitFor(firstDownload) { $0.phase == .ready }
        try install(firstDownload)
        let lost = "coreml-4b-am/dec.mlmodelc/weight.bin"
        try fm.removeItem(at: models.appendingPathComponent(lost))
        #expect(!fixture.catalog.isInstalled(in: models), "listed but not there")
        var requests = fixture.site.requests.count
        first.retryLocalModels()
        await waitFor(firstDownload) { $0.phase == .ready }
        #expect(Array(fixture.site.requests.dropFirst(requests)) == fixture.chunks(lost), "the same downloader fetches only the lost file")
        #expect(try Data(contentsOf: firstDownload.readyFolder.appendingPathComponent(lost)) == sampleModels[lost])
        firstDownload.invalidate()
        try install(firstDownload)

        try fm.removeItem(at: models.appendingPathComponent(lost))
        requests = fixture.site.requests.count
        let (_, relaunched) = launch()
        relaunched.start()
        await waitFor(relaunched) { $0.phase == .ready }
        #expect(Array(fixture.site.requests.dropFirst(requests)) == fixture.chunks(lost), "only the lost file")
        #expect(try Data(contentsOf: relaunched.readyFolder.appendingPathComponent(lost)) == sampleModels[lost])
        relaunched.invalidate()

        try install(relaunched)  // installed again
        #expect(fixture.catalog.isInstalled(in: models))
        requests = fixture.site.requests.count
        let (app, running) = launch()
        try await Task.sleep(nanoseconds: 100_000_000)
        #expect(running.snapshot.phase == .idle && fixture.site.requests.count == requests, "installed: not started")
        let cut = "q4b.gguf"
        try Data(sampleModels[cut]!.prefix(3)).write(to: models.appendingPathComponent(cut))  // cut short while the app runs
        app.retryLocalModels()
        await waitFor(running) { $0.phase == .ready }
        #expect(Array(fixture.site.requests.dropFirst(requests)) == fixture.chunks(cut), "Try again fetches the damaged file")
    }

    /// A file in Models whose bytes changed and size did not passes the size check, but the loader's SHA-256 check
    /// (LocalInstall.problem) calls its part damaged: retryLocalModels takes it back from Models and fetches only its bad chunk.
    @MainActor @Test func tryAgainRepairsAFileDamagedWithItsSizeIntact() async throws {
        let fm = FileManager.default, dir = scratchDirectory(), models = dir.appendingPathComponent("Models")
        defer { try? fm.removeItem(at: dir); LocalEngines.factory = nil; LocalEngines.update { $0.cleanup = .released(.idle) } }
        LocalEngines.factory = fakeLoader(cleanup: nil)
        let fixture = try makeModelsFixture(dir, files: sampleModels), root = dir.appendingPathComponent("staging")
        let first = makeDownloader(fixture, root: root)
        first.start()
        await waitFor(first) { $0.phase == .ready }
        first.invalidate()
        // the install moved every file into Models and left the downloader its manifest.json
        try fm.copyItem(at: first.readyFolder, to: models)
        for path in sampleModels.keys { try fm.removeItem(at: first.readyFolder.appendingPathComponent(path)) }
        let damaged = "coreml-4b-am/dec.mlmodelc/weight.bin", installed = models.appendingPathComponent(damaged)
        var bytes = sampleModels[damaged]!
        bytes[bytes.startIndex + 5] ^= 0xff  // in its second chunk
        try bytes.write(to: installed)
        #expect(fixture.catalog.isInstalled(in: models), "its size proves nothing")

        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: scratchDirectory(),
                           saveDelay: .zero, microphoneAllowed: { true })
        app.settings.speech.engine = .local
        let downloader = makeDownloader(fixture, root: root, reuseFolders: [models])
        app.attach(downloader, models: models)
        LocalEngines.update {
            $0.cleanup = LocalReadiness.Model(problem: "coreml-4b-am: dec.mlmodelc/weight.bin does not match manifest.json (corrupt or another version)")
        }
        let requests = fixture.site.requests.count
        app.retryLocalModels()
        await waitFor(downloader) { $0.phase == .ready }
        #expect(Array(fixture.site.requests.dropFirst(requests)) == [fixture.chunks(damaged)[1]], "only the bad chunk")
        #expect(try Data(contentsOf: downloader.readyFolder.appendingPathComponent(damaged)) == sampleModels[damaged])
        #expect(!fm.fileExists(atPath: installed.path), "no longer installed: the repaired file installs in its place")
    }
}

#if canImport(VoxtLocal)
@testable import VoxtLocal

/// Every file of a stand-in ASR and 4B (a weight file in each weights/, as a release has), path -> bytes.
func makeDownloadableModels(_ dir: URL) throws -> [String: Data] {
    try makeSplitPackage(dir)
    try makeCleanupPackage(dir)
    // bytes of their own, so the 4B shares no chunk with the ASR and can be held back alone
    try Data("embed-f16".utf8).write(to: dir.appendingPathComponent("coreml-4b-am/embed.f16"))
    try Data("q4b-tokenizer".utf8).write(to: dir.appendingPathComponent("q4b.gguf"))
    try FileManager.default.removeItem(at: dir.appendingPathComponent("manifest.json"))
    var files: [String: Data] = [:]
    for path in try FileManager.default.subpathsOfDirectory(atPath: dir.path) {
        let url = dir.appendingPathComponent(path)
        if url.lastPathComponent == "weights" {
            let weight = url.appendingPathComponent("weight.bin")
            if !FileManager.default.fileExists(atPath: weight.path) { try Data([7]).write(to: weight) }
            files[path + "/weight.bin"] = try Data(contentsOf: weight)
        } else if (try url.resourceValues(forKeys: [.isRegularFileKey])).isRegularFile == true {
            files[path] = try Data(contentsOf: url)
        }
    }
    return files
}

extension LocalEnginesTests {
    /// P0 LOAD: the download's ready folder installs the ASR as soon as its manifest.json lists it, the 4B only together
    /// with its tokenizer, and the folder stays for the downloader.
    @Test func theDownloadInstallsTheASRFirstAndThe4BWithItsTokenizer() async throws {
        let fm = FileManager.default, dir = scratchDirectory(), ready = dir.appendingPathComponent("ready"), models = dir.appendingPathComponent("Models")
        let strain = LocalEngines.deviceStrain
        defer { try? fm.removeItem(at: dir); LocalEngines.deviceStrain = strain; LocalEngines.factory = nil; LocalEngines.prepare = nil }
        LocalEngines.deviceStrain = { nil }
        let files = try makeDownloadableModels(ready)
        func list(_ parts: [String]) throws {
            let listed = files.filter { f in parts.contains { f.key == $0 || f.key.hasPrefix($0 + "/") } }
            try JSONSerialization.data(withJSONObject: listed.mapValues { [$0.count, sha256Hex($0)] }).write(to: ready.appendingPathComponent("manifest.json"))
        }
        LocalInstall.register(models: models, downloaded: ready)
        let s = AppSettings().speech  // not local: the install loads nothing
        #expect(LocalEngines.prepare?(s) == false, "nothing listed yet")
        try list([LocalInstall.asr])
        #expect(LocalEngines.prepare?(s) == true)
        for _ in 0..<500 where LocalEngines.readiness.asr != .released(.idle) { try await Task.sleep(nanoseconds: 10_000_000) }
        #expect(LocalInstall.problem(models, [LocalInstall.asr]) == nil && LocalInstall.missing(models) == LocalInstall.cleanParts)

        try list([LocalInstall.asr, LocalInstall.cleanFolder])
        #expect(LocalEngines.prepare?(s) == false)
        try await Task.sleep(nanoseconds: 200_000_000)
        #expect(!fm.fileExists(atPath: models.appendingPathComponent(LocalInstall.cleanFolder).path), "not without its tokenizer")

        try list(LocalInstall.parts)
        #expect(LocalEngines.prepare?(s) == false)  // the ASR is ready: it loads at once
        for _ in 0..<500 where !LocalInstall.missing(models).isEmpty { try await Task.sleep(nanoseconds: 10_000_000) }
        #expect(LocalInstall.problem(models, LocalInstall.parts) == nil)
        #expect(fm.fileExists(atPath: ready.appendingPathComponent("manifest.json").path), "the downloader's folder stays")
    }

    /// P0 end to end over a local server: one tap downloads, the ASR installs and is ready for dictation while the 4B is
    /// still on its way, then the 4B installs and is ready without another tap. A relaunch fetches nothing again.
    /// shortcut: the loader is a stand-in that passes LocalInstall's file checks; the real Core ML load of the same
    /// layout is the VOXT_STAGED tests'.
    @MainActor @Test func oneTapDownloadsAndPreparesTheASRThenThe4B() async throws {
        let fm = FileManager.default, dir = scratchDirectory(), models = dir.appendingPathComponent("Models"), root = dir.appendingPathComponent("staging")
        let strain = LocalEngines.deviceStrain
        defer { try? fm.removeItem(at: dir); LocalEngines.deviceStrain = strain; LocalEngines.factory = nil; LocalEngines.prepare = nil }
        LocalEngines.deviceStrain = { nil }
        let fixture = try makeModelsFixture(dir, files: try makeDownloadableModels(dir.appendingPathComponent("package")))
        let asrChunks = Set(fixture.catalog.files.filter { $0.part == LocalInstall.asr }.flatMap(\.chunks))
        let cleanupChunks = Set(fixture.catalog.files.flatMap(\.chunks)).subtracting(asrChunks)
        fixture.site.lock.withLock { fixture.site.held = cleanupChunks }
        let downloader = makeDownloader(fixture, root: root, reuseFolders: [models])
        LocalInstall.register(models: models, downloaded: downloader.readyFolder)
        LocalEngines.factory = { _ in
            if let why = LocalInstall.problem(models, [LocalInstall.asr]) { throw LocalEngineError.unavailable(why) }
            let clean = LocalInstall.problem(models, LocalInstall.cleanParts) == nil
            LocalEngines.update { $0.cleanup = clean ? .ready : .notInstalled }
            return LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: clean ? FixedAnswer(answer: LocalAnswer(text: "ok", finishReason: "stop")) : nil)
        }
        let settingsDir = scratchDirectory()
        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: settingsDir, saveDelay: .zero, microphoneAllowed: { true })
        app.settings.speech.engine = .local
        app.attach(downloader, models: models)
        downloader.start()
        await waitUntil(seconds: 10) { LocalEngines.readiness.asr == .ready }
        #expect(LocalEngines.readiness.asr == .ready && LocalEngines.readiness.cleanup == .notInstalled, "dictation before the 4B")
        #expect(LocalInstall.missing(models) == LocalInstall.cleanParts)

        fixture.site.lock.withLock { fixture.site.held = [] }
        downloader.pause()  // the held requests never answer: start them again
        downloader.resume()
        await waitUntil(seconds: 10) { app.localReadiness.cleanup == .ready }
        #expect(LocalEngines.readiness.cleanup == .ready && LocalInstall.problem(models, LocalInstall.parts) == nil)
        #expect(fixture.site.requests.filter(asrChunks.contains).count == asrChunks.count, "each ASR chunk once")

        downloader.invalidate()
        await app.waitForSave()
        let requests = fixture.site.requests.count, relaunched = makeDownloader(fixture, root: root, reuseFolders: [models])
        #expect(fixture.catalog.isInstalled(in: models))
        AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: settingsDir, microphoneAllowed: { true })
            .attach(relaunched, models: models)
        relaunched.start()  // even started, the installed files come from Models
        await waitFor(relaunched) { $0.phase == .ready }
        #expect(fixture.site.requests.count == requests, "no download again")
    }
}
extension LocalEnginesTests {
    /// Phone run 3 of 12-20: a phone on a charger sat at the serious thermal state and the 4B never installed. The
    /// install is one-time: heat or Low Power Mode at the end of the download holds nothing back, and the 4B installs
    /// and becomes ready with no other event.
    @MainActor @Test(arguments: [LocalEngines.Strain.hot, .lowPower])
    func the4BInstallsWhateverTheHeatOrPowerMode(_ now: LocalEngines.Strain) async throws {
        let fm = FileManager.default, dir = scratchDirectory(), models = dir.appendingPathComponent("Models"), root = dir.appendingPathComponent("staging")
        let strain = LocalEngines.deviceStrain
        defer { try? fm.removeItem(at: dir); LocalEngines.deviceStrain = strain; LocalEngines.factory = nil; LocalEngines.prepare = nil }
        LocalEngines.deviceStrain = { now }
        let fixture = try makeModelsFixture(dir, files: try makeDownloadableModels(dir.appendingPathComponent("package")))
        let downloader = makeDownloader(fixture, root: root, reuseFolders: [models])
        LocalInstall.register(models: models, downloaded: downloader.readyFolder)
        LocalEngines.factory = { _ in
            if let why = LocalInstall.problem(models, [LocalInstall.asr]) { throw LocalEngineError.unavailable(why) }
            let clean = LocalInstall.problem(models, LocalInstall.cleanParts) == nil
            LocalEngines.update { $0.cleanup = clean ? .ready : .notInstalled }
            return LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: clean ? FixedAnswer(answer: LocalAnswer(text: "ok", finishReason: "stop")) : nil)
        }
        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: scratchDirectory(), saveDelay: .zero, microphoneAllowed: { true })
        app.settings.speech.engine = .local
        app.attach(downloader, models: models)
        downloader.start()
        await waitUntil(seconds: 10) { LocalEngines.readiness.cleanup == .ready }
        #expect(downloader.state.phase == .ready && LocalEngines.readiness.asr == .ready)
        #expect(LocalEngines.readiness.cleanup == .ready && LocalInstall.problem(models, LocalInstall.parts) == nil, "\(now)")
        downloader.invalidate()
    }

    /// P1 on the real beta pack (env VOXT_PACK=<catalog.json and chunks/>, env VOXT_PACK_WORK=<a folder on a roomy
    /// volume>): a first launch downloads, installs and loads the ASR and the 4B; a second launch (a new loader over the
    /// same folders, as a relaunch has) loads both again.
    @MainActor @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_PACK"] != nil))
    func aDownloadedPackLoadsThe4BAfterARelaunch() async throws {
        let env = ProcessInfo.processInfo.environment, fm = FileManager.default
        let pack = URL(fileURLWithPath: env["VOXT_PACK"]!)
        let dir = URL(fileURLWithPath: env["VOXT_PACK_WORK"] ?? fm.temporaryDirectory.path).appendingPathComponent("relaunch-\(UUID())")
        let models = dir.appendingPathComponent("Models"), root = dir.appendingPathComponent("ModelDownload")
        let strain = LocalEngines.deviceStrain
        final class Lines: @unchecked Sendable { let lock = NSLock(); var all: [String] = [] }
        let lines = Lines(), t0 = Date()
        CoreMLDecoder.trace = { line in lines.lock.withLock { lines.all.append(String(format: "%.1f ", Date().timeIntervalSince(t0)) + line) } }
        defer {
            try? fm.removeItem(at: dir); LocalEngines.deviceStrain = strain; CoreMLDecoder.trace = nil
            LocalEngines.factory = nil; LocalEngines.prepare = nil; LocalEngines.forgetFailures = nil; LocalEngines.relieveMemory = nil
            print(lines.lock.withLock { lines.all }.map { "PACK trace " + $0 }.joined(separator: "\n"))
        }
        LocalEngines.deviceStrain = { nil }
        let catalog = try ModelCatalog(data: Data(contentsOf: pack.appendingPathComponent("catalog.json")))
        let (base, _) = ChunkServer.open(pack.appendingPathComponent("chunks"))
        func launch() -> (ModelDownloader, AppModel) {
            let configuration = URLSessionConfiguration.ephemeral
            configuration.protocolClasses = [ChunkServer.self]
            let downloader = ModelDownloader(catalog: catalog, baseURL: base, root: root, configuration: configuration,
                                             reuseFolders: [models], freeBytes: unlimitedFreeBytes)
            LocalInstall.register(models: models, downloaded: downloader.readyFolder)
            let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir.appendingPathComponent("settings"),
                               saveDelay: .zero, microphoneAllowed: { true })
            app.attach(downloader, models: models)
            return (downloader, app)
        }
        let (first, app) = launch()
        first.start()
        await waitUntil(seconds: 1800) { LocalEngines.readiness.cleanup == .ready || { if case .failed = LocalEngines.readiness.cleanup { true } else { false } }() }
        print("PACK first_launch_4b_s", Date().timeIntervalSince(t0), LocalEngines.readiness.cleanup)
        #expect(LocalEngines.readiness.cleanup == .ready)
        first.invalidate()
        await app.waitForSave()
        LocalEngines.relieveMemory?(); LocalEngines.relieveMemory?()  // the first launch's models go with its process

        let t1 = Date(), (second, again) = launch()
        defer { second.invalidate() }
        #expect(again.settings.speech.engine == .local)
        LocalEngines.preload(again.settings.speech)
        await waitUntil(seconds: 1800) { LocalEngines.readiness.cleanup == .ready || { if case .failed = LocalEngines.readiness.cleanup { true } else { false } }() }
        print("PACK relaunch_4b_s", Date().timeIntervalSince(t1), LocalEngines.readiness.cleanup)
        #expect(LocalEngines.readiness.cleanup == .ready)

        guard catalog.files.contains(where: { $0.part == LocalCleanupChoice.qwen35_08B.folder }) else { return }
        again.settings.speech.localCleanupModel = .qwen35_08B
        let t2 = Date()
        again.downloadLocalCleanupModel(.qwen35_08B)
        await waitUntil(seconds: 60) { second.snapshot.readyParts.contains(LocalCleanupChoice.qwen35_08B.folder) }
        await waitUntil(seconds: 600) { LocalEngines.readiness.cleanup == .ready || { if case .failed = LocalEngines.readiness.cleanup { true } else { false } }() }
        print("PACK switch_08b_s", Date().timeIntervalSince(t2), LocalEngines.readiness.cleanup)
        #expect(LocalEngines.readiness.cleanup == .ready && LocalInstall.problem(models, LocalInstall.parts(.qwen35_08B)) == nil)
    }
}

/// Writes `parts` of `files` into `dir` with a manifest.json listing them, as a Files import or the download has them.
func writeSet(_ dir: URL, _ files: [String: Data], _ parts: [String]) throws {
    let listed = files.filter { f in parts.contains { f.key == $0 || f.key.hasPrefix($0 + "/") } }
    for (path, data) in listed {
        let url = dir.appendingPathComponent(path)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url)
    }
    try JSONSerialization.data(withJSONObject: listed.mapValues { [$0.count, sha256Hex($0)] }).write(to: dir.appendingPathComponent("manifest.json"))
}

/// Another release of the same models: its ASR, 4B and tokenizer each differ in one file.
func olderRelease(_ files: [String: Data]) -> [String: Data] {
    var old = files
    old["qasr06am/vocab.bin"] = Data("old vocab".utf8)
    old["coreml-4b-am/embed.f16"] = Data("old embed".utf8)
    old["q4b.gguf"] = Data("old tokenizer".utf8)
    return old
}

/// The ASR, 4B and tokenizer installed from two releases: none of them may run beside a part of another release.
extension LocalEnginesTests {
    struct Releases {
        let dir = scratchDirectory()
        var models: URL { dir.appendingPathComponent("Models") }
        var ready: URL { dir.appendingPathComponent("v2") }  // the download's ready folder, named by its version
        var incoming: URL { dir.appendingPathComponent("Import") }
        let new: [String: Data], old: [String: Data]
        init() throws {
            new = try makeDownloadableModels(dir.appendingPathComponent("package"))
            old = olderRelease(new)
        }
        func installed(_ path: String) -> Data? { try? Data(contentsOf: models.appendingPathComponent(path)) }
        var vocab: Data? { installed("qasr06am/vocab.bin") }
        var embed: Data? { installed("coreml-4b-am/embed.f16") }
        func prepare() { _ = LocalEngines.prepare?(AppSettings().speech) }  // not local: an install loads nothing
    }

    func withReleases(_ body: (Releases) async throws -> Void) async throws {
        let r = try Releases(), strain = LocalEngines.deviceStrain
        defer { try? FileManager.default.removeItem(at: r.dir); LocalEngines.deviceStrain = strain; LocalEngines.factory = nil; LocalEngines.prepare = nil }
        LocalEngines.deviceStrain = { nil }
        try await body(r)
    }

    /// The known gap: an older ASR copied in with the Files app, then the download. The download's ASR replaces it
    /// before its 4B installs, so the set that runs is the download's.
    @Test func aDownloadReplacesAnASROfAnotherRelease() async throws {
        try await withReleases { r in
            try writeSet(r.models, r.old, [LocalInstall.asr])
            try writeSet(r.ready, r.new, [LocalInstall.asr])
            LocalInstall.register(models: r.models, downloaded: r.ready)
            r.prepare()
            await waitUntil(seconds: 5) { r.vocab == r.new["qasr06am/vocab.bin"] }
            #expect(r.vocab == r.new["qasr06am/vocab.bin"])
            try writeSet(r.ready, r.new, LocalInstall.parts)
            r.prepare()
            await waitUntil(seconds: 5) { LocalInstall.problem(r.models, LocalInstall.parts) == nil }
            #expect(r.embed == r.new["coreml-4b-am/embed.f16"])
            #expect(LocalInstall.problem(r.models, LocalInstall.parts) == nil)
        }
    }

    /// A working ASR and 4B of one release stay until the download has its whole 4B, then all three are replaced.
    @Test func aWorkingSetStaysUntilTheDownloadHasItsWhole4B() async throws {
        try await withReleases { r in
            try writeSet(r.models, r.old, LocalInstall.parts)
            try writeSet(r.ready, r.new, [LocalInstall.asr])
            LocalInstall.register(models: r.models, downloaded: r.ready)
            r.prepare()
            try await Task.sleep(nanoseconds: 200_000_000)
            #expect(r.vocab == r.old["qasr06am/vocab.bin"], "not split")
            #expect(LocalInstall.problem(r.models, LocalInstall.parts) == nil, "an old set keeps working")
            try writeSet(r.ready, r.new, LocalInstall.parts)
            r.prepare()
            await waitUntil(seconds: 5) { r.installed("q4b.gguf") == r.new["q4b.gguf"] && LocalInstall.problem(r.models, LocalInstall.parts) == nil }
            #expect(r.vocab == r.new["qasr06am/vocab.bin"] && r.embed == r.new["coreml-4b-am/embed.f16"] && r.installed("q4b.gguf") == r.new["q4b.gguf"])
            #expect(LocalInstall.problem(r.models, LocalInstall.parts) == nil, "\(LocalInstall.problem(r.models, LocalInstall.parts) ?? "")")
        }
    }

    /// An older 4B copied into Import beside the download's ASR installs but does not load; recognition goes on, and
    /// the download's 4B replaces it.
    @Test func a4BOfAnotherReleaseDoesNotLoadBesideTheASR() async throws {
        try await withReleases { r in
            try writeSet(r.ready, r.new, [LocalInstall.asr])
            LocalInstall.register(models: r.models, incoming: r.incoming, downloaded: r.ready)
            r.prepare()
            await waitUntil(seconds: 5) { LocalInstall.problem(r.models, [LocalInstall.asr]) == nil }
            try writeSet(r.incoming, r.old, LocalInstall.parts)  // models_manifest.py lists the whole set
            try FileManager.default.removeItem(at: r.incoming.appendingPathComponent(LocalInstall.asr))  // only the 4B copied
            r.prepare()
            await waitUntil(seconds: 5) { !FileManager.default.fileExists(atPath: r.incoming.path) }
            #expect(!FileManager.default.fileExists(atPath: r.incoming.path), "nothing left to install")
            #expect(LocalInstall.missing(r.models).isEmpty && LocalInstall.problem(r.models, [LocalInstall.asr]) == nil)
            #expect(LocalInstall.problem(r.models, LocalInstall.cleanParts) == LocalInstall.mixedRelease)
            #expect(PackageProblem(LocalInstall.mixedRelease) == .versionMismatch)
            try writeSet(r.ready, r.new, LocalInstall.parts)
            r.prepare()
            await waitUntil(seconds: 5) { LocalInstall.problem(r.models, LocalInstall.cleanParts) == nil }
            #expect(r.embed == r.new["coreml-4b-am/embed.f16"] && LocalInstall.problem(r.models, LocalInstall.parts) == nil)
        }
    }

    /// A whole set copied into Import replaces the download's ASR with its own, and the download, whose ASR has moved
    /// out, does not split it.
    @Test func aWholeSetFromFilesReplacesTheDownloadsASR() async throws {
        try await withReleases { r in
            try writeSet(r.ready, r.new, [LocalInstall.asr])
            LocalInstall.register(models: r.models, incoming: r.incoming, downloaded: r.ready)
            r.prepare()
            await waitUntil(seconds: 5) { LocalInstall.problem(r.models, [LocalInstall.asr]) == nil }
            try writeSet(r.incoming, r.old, LocalInstall.parts)
            r.prepare()
            await waitUntil(seconds: 5) { r.embed == r.old["coreml-4b-am/embed.f16"] && LocalInstall.problem(r.models, LocalInstall.parts) == nil }
            #expect(r.vocab == r.old["qasr06am/vocab.bin"] && r.embed == r.old["coreml-4b-am/embed.f16"])
            #expect(LocalInstall.problem(r.models, LocalInstall.parts) == nil)
            try writeSet(r.ready, r.new, LocalInstall.parts)
            try FileManager.default.removeItem(at: r.ready.appendingPathComponent(LocalInstall.asr))
            r.prepare()
            try await Task.sleep(nanoseconds: 200_000_000)
            #expect(r.vocab == r.old["qasr06am/vocab.bin"] && r.embed == r.old["coreml-4b-am/embed.f16"])
            #expect(LocalInstall.problem(r.models, LocalInstall.parts) == nil && LocalEngines.readiness.asr == .released(.idle))
        }
    }

    /// An import whose ASR cannot install (a file wrong) while its 4B moved in: the 4B does not load beside the old
    /// ASR, though Models' manifest.json does not list it yet.
    @Test func aHalfInstalledSetRunsNo4B() async throws {
        try await withReleases { r in
            try writeSet(r.models, r.old, [LocalInstall.asr])
            try writeSet(r.incoming, r.new, LocalInstall.parts)
            try Data("cut".utf8).write(to: r.incoming.appendingPathComponent("qasr06am/vocab.bin"))
            LocalInstall.register(models: r.models, incoming: r.incoming)
            r.prepare()
            func asrDamaged() -> Bool { if case .damaged = LocalEngines.readiness.asr { true } else { false } }
            await waitUntil(seconds: 5) { asrDamaged() }
            #expect(asrDamaged() && LocalInstall.missing(r.models).isEmpty, "the 4B moved in, the ASR did not")
            #expect(LocalInstall.problem(r.models, LocalInstall.cleanParts) == LocalInstall.mixedRelease)
        }
    }

    @Test func standalone08BPassesProblemCheckWithout06BInstalled() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let pkg = dir.appendingPathComponent("coreai-08b", isDirectory: true)
        try FileManager.default.createDirectory(at: pkg.appendingPathComponent("head.aimodel"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: pkg.appendingPathComponent("chunk_L00-07.aimodel"), withIntermediateDirectories: true)
        for name in ["embed.f16", "vocab.gguf"] {
            try Data("x".utf8).write(to: pkg.appendingPathComponent(name))
        }
        for sub in ["head.aimodel", "chunk_L00-07.aimodel"] {
            for f in ["main.hash", "main.mlirb", "metadata.json"] {
                try Data("x".utf8).write(to: pkg.appendingPathComponent("\(sub)/\(f)"))
            }
        }
        try "v2".write(to: dir.appendingPathComponent(".coreai-08b.release"), atomically: true, encoding: .utf8)
        #expect(LocalInstall.problem(dir, LocalCleanupChoice.qwen35_08B.parts, .qwen35_08B, .qwen3_06B) == nil)
    }
}
#endif

@MainActor @Test func theVoiceScreenNamesTheModelThatGetsTheText() {
    let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: scratchDirectory(), saveDelay: .zero, microphoneAllowed: { true })
    app.settings.languageModel.preset = "openai"
    app.settings.languageModel.model = "cloud-model"
    _ = app.saveKey("sk-test", for: KeyAccount.languageModel("openai"))
    #expect(app.pipelineLanguageName(.transcribe) == "cloud-model")
    app.settings.speech.engine = .local
    app.settings.speech.localCleanupModel = .qwen35_08B
    #expect(app.pipelineLanguageName(.transcribe) == "Qwen3.5-0.8B")
    #expect(app.pipelineLanguageName(.translate) == "cloud-model", "translation still goes to the cloud")
    app.settings.speech.localCleanup = false
    #expect(app.pipelineLanguageName(.transcribe) == L("Raw"))
}

@MainActor @Test func theLanguagePickersOnDeviceRowsTurnCleanupOnWithThatModel() {
    let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: scratchDirectory(), saveDelay: .zero, microphoneAllowed: { true })
    app.settings.languageModel.model = "cloud-model"
    #expect(app.activeLocalCleanup == nil, "another engine's dictation goes to the cloud model")
    app.settings.speech.engine = .local
    app.settings.speech.localCleanup = false
    app.settings.transcribe.cleanup = false
    #expect(app.activeLocalCleanup == nil)
    for choice in LocalCleanupChoice.allCases {
        app.cleanUpDictation(with: choice)
        #expect(app.activeLocalCleanup == choice)
        #expect(app.pipelineLanguageName(.transcribe) == choice.name)
    }
    #expect(app.settings.languageModel.model == "cloud-model", "the other features keep theirs")
    app.settings.transcribe.cleanup = false
    #expect(app.activeLocalCleanup == nil, "Off ticks no on-device row")
}

@Test func anEmptyDownloadIsShownAsANumber() { #expect(LocalSetup.bytes(0).hasPrefix("0")) }
