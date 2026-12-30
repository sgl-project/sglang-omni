import Foundation
import os
import Testing
@testable import VoxtKit
@testable import VoxtUI

/// P0 UI: what the "Use Voxt on this iPhone" card says and offers.
@Suite struct LocalSetupTests {
    typealias R = LocalReadiness
    let total: Int64 = 7_164_920_065

    func speech(_ engine: SpeechEngineKind, cleanup: Bool = true) -> AppSettings.Speech {
        var s = AppSettings().speech
        s.engine = engine
        s.localCleanup = cleanup
        return s
    }

    func download(_ phase: DownloadState.Phase, done: Int64 = 0, parts: Set<String> = []) -> DownloadState {
        var d = DownloadState()
        d.phase = phase
        d.bytesTotal = total
        d.bytesDone = done
        d.readyParts = parts
        return d
    }

    func make(_ d: DownloadState?, installed: Bool = false, started: Bool = false, shortfall: Int64 = 0,
              _ r: R? = nil, _ s: AppSettings.Speech? = nil) -> LocalSetup? {
        LocalSetup.make(download: d, installed: installed, started: started, shortfall: shortfall,
                        readiness: r ?? R(asr: .notInstalled, cleanup: .notInstalled), speech: s ?? speech(.onDevice))
    }

    /// The tint is the theme's ink, white in dark mode: the system's prominent button writes white on it.
    @Test func noButtonIsWhiteOnWhiteInDarkMode() throws {
        for file in try FileManager.default.contentsOfDirectory(at: LocalizationTests.ui, includingPropertiesForKeys: nil) where file.pathExtension == "swift" {
            #expect(!(try String(contentsOf: file, encoding: .utf8)).contains(".borderedProminent"), "\(file.lastPathComponent)")
        }
    }

    /// Each local model has a line and one or two tags about what it is good at, and its download. No language says what a
    /// model does badly or how often it is wrong. Both screens read the same definition.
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

        let source = try String(contentsOf: LocalizationTests.ui.appendingPathComponent("LocalModelStatus.swift"), encoding: .utf8)
        let from = try #require(source.range(of: "static func label(")), to = try #require(source.range(of: "private static func download("))
        let keys = source[from.lowerBound..<to.lowerBound].components(separatedBy: "L(\"").dropFirst().map { String($0.prefix { $0 != "\"" }) }
        #expect(keys.count == 8, "four tags and four lines")
        let words = ["en": ["not", "no", "rarely", "wrong", "only", "less", "low", "poor", "slow", "but", "some"], "zh-Hans": ["不", "错", "少", "仅", "只", "无法", "差", "慢", "但"]]
        for (locale, refused) in words {
            let table = try LocalizationTests.table(locale)
            for key in keys {
                let text = try #require(table[key]).lowercased(), parts = Set(text.split { !$0.isLetter }.map(String.init))
                #expect(!refused.contains { locale == "en" ? parts.contains($0) : text.contains($0) } && !text.contains("%"), "\(text)")
            }
        }
        for (file, row) in [("ModelPickerSheet.swift", "facts: choice.facts"), ("LocalModelStatus.swift", "facts: $0.facts")] {
            let source = try String(contentsOf: LocalizationTests.ui.appendingPathComponent(file), encoding: .utf8)
            #expect(source.components(separatedBy: row).count == 3, "\(file): one row each for recognition and cleanup")
        }
    }

    /// Before the first tap: the exact size from the catalog, the room (with the shortfall when short), the network
    /// choice and one button. No API key, no Files app.
    @Test func theOfferSaysTheSizeTheRoomAndTheNetwork() {
        let size = LocalSetup.bytes(total)
        let offer = make(download(.idle))
        #expect(offer == LocalSetup(lines: [L("Voxt's speech recognition and cleanup run on this iPhone, with no API key. Download: %@.", size),
                                            L("Enough free space.")], network: true, actions: [.prepare]))
        #expect(make(download(.idle), shortfall: 2_000_000_000)?.lines.last == L("Not enough space: free up %@ more.", LocalSetup.bytes(2_000_000_000)))
        #expect(make(nil) == LocalSetup(lines: [L("Downloads are not available in this build.")]), "no base URL: no invented host")
        #expect(PackageProblem.missing.message.contains(L("Use Voxt on this iPhone")), "a take before the models arrive points at the download")
    }

    /// The user's own choices stay: after taking the offer once, another engine is not offered the download again;
    /// with the models installed and ready nothing shows; recognition only does not wait for the 4B.
    @Test func theCardKeepsToTheUsersChoices() {
        #expect(make(download(.idle), started: true) == nil, "chose another engine after the download")
        #expect(make(download(.idle), installed: true) == nil)
        #expect(make(download(.idle), installed: true, R(asr: .ready, cleanup: .ready), speech(.local)) == nil)
        #expect(make(download(.idle), installed: true, R(asr: .ready, cleanup: .released(.idle)), speech(.local, cleanup: false)) == nil)
        #expect(make(nil, R(asr: .ready, cleanup: .ready), speech(.local)) == nil)
    }

    /// Phone run 12-20: the card vanished when setup finished. A download that ended in this run, with the models the
    /// user chose ready, says so and offers Done; after Done, or at a later launch (no download ran), nothing shows.
    @Test func aFinishedSetupSaysItIsReadyUntilDone() {
        let finished = LocalSetup(lines: [L("Ready: use the Voxt keyboard in any app.")], actions: [.dismiss])
        #expect(make(download(.ready), R(asr: .ready, cleanup: .ready), speech(.local)) == finished)
        #expect(make(download(.ready), R(asr: .ready, cleanup: .released(.idle)), speech(.local, cleanup: false)) == finished, "recognition only")
        #expect(make(download(.ready), R(asr: .ready, cleanup: .loading), speech(.local)) != finished, "not before the 4B")
        #expect(LocalSetup.make(download: download(.ready), installed: true, started: true, shortfall: 0, readiness: R(asr: .ready, cleanup: .ready),
                                speech: speech(.local), acknowledged: true) == nil)
        #expect(make(download(.idle), installed: true, R(asr: .ready, cleanup: .ready), speech(.local)) == nil, "a later launch")
    }

    /// Phone run 3 of 12-20: every file downloaded, the 4B never installed and the card said nothing. A 4B that the
    /// download brought and that has not started installing says so and offers
    /// Try again; with recognition only chosen it is not asked for.
    @Test func a4BThatDoesNotInstallAfterTheDownloadSaysWhyAndRetries() {
        let r = R(asr: .ready, cleanup: .notInstalled)
        #expect(make(download(.ready), r, speech(.local))?.lines.last == L("The cleanup has not started installing."))
        #expect(make(download(.ready), r, speech(.local))?.actions == [.retryModels])
        #expect(make(download(.ready), r, speech(.local, cleanup: false))?.actions.contains(.retryModels) != true, "recognition only")
        #expect(make(download(.downloading, done: 1), R(asr: .ready, cleanup: .notInstalled), speech(.local))?.actions == [.pause], "still on its way")
        #expect(make(download(.ready), R(asr: .ready, cleanup: .installing(nil)), speech(.local))?.actions == [], "installing")
    }

    /// Phone run 12-20: VoiceOver read only the card's title. The status is one element whose label has every line and
    /// the progress (the bar itself is hidden from VoiceOver, so it is not read twice).
    @Test func voiceOverReadsTheStatusWithItsProgress() {
        let quarter = make(download(.downloading, done: total / 4), nil, speech(.local))
        #expect(quarter?.spoken == [L("Downloading"), L("%@ of %@", LocalSetup.bytes(total / 4), LocalSetup.bytes(total)), L("Progress") + " 25%"].joined(separator: ", "))
        #expect(make(download(.idle))?.spoken == make(download(.idle))?.lines.joined(separator: ", "), "no progress: the lines")
    }

    /// While it downloads: the bytes, the phase, pause or resume, and the network choice.
    @Test func theDownloadShowsItsBytesAndCanPause() {
        let half = total / 2, of = L("%@ of %@", LocalSetup.bytes(half), LocalSetup.bytes(total))
        let running = make(download(.downloading, done: half), nil, speech(.local))
        #expect(running == LocalSetup(lines: [L("Downloading"), of], fraction: Double(half) / Double(total), network: true, actions: [.pause]))
        #expect(make(download(.paused, done: half), nil, speech(.local))?.actions == [.resume])
        #expect(make(download(.paused, done: half), nil, speech(.local))?.lines.first == L("Paused"))
        #expect(make(download(.waitingForWiFi), nil, speech(.local))?.lines.first == L("Waiting for Wi-Fi"))
        #expect(make(download(.waitingForNetwork), nil, speech(.local))?.lines.first == L("Waiting for the network"))
        #expect(make(download(.verifying), nil, speech(.local))?.lines.first == L("Verifying the download"))
    }

    /// A stopped download says why and offers Try again (which keeps what was verified).
    @Test func aStoppedDownloadSaysWhyAndRetries() {
        let short = make(download(.failed(.insufficientSpace(neededBytes: 9_000, availableBytes: 4_000))), nil, speech(.local))
        #expect(short == LocalSetup(lines: [L("Not enough space: free up %@ more, then try again.", LocalSetup.bytes(5_000))], network: true, actions: [.retryDownload]))
        #expect(make(download(.failed(.server(statusCode: 403))), nil, speech(.local))?.lines == [L("The download server answered with error %d. Try again later.", 403)])
        #expect(make(download(.failed(.corruptChunk("x"))), nil, speech(.local))?.lines == [L("Part of the download kept arriving damaged. Try again.")])
    }

    /// Once a part is on the iPhone: checking the files, preparing recognition, then the 4B; dictation works before the
    /// 4B; a failure names its stage and offers a retry. A step taken while the rest still downloads says so (phone
    /// run 12-20: "Step 2 of 4" at 25% downloaded read as if the download were over) and keeps the download's bar.
    @Test func thePartsOnTheIPhoneSayTheirStage() {
        let asr: Set<String> = [ModelCatalog.firstPart], d = download(.downloading, done: total / 4, parts: asr)
        #expect(make(d, R(asr: .installing(0.5), cleanup: .notInstalled), speech(.local))?.lines.last == L("Step %d of 4: %@, while the download continues", 1, L("Checking the model files")))
        let recognition = make(d, R(asr: .loading, cleanup: .notInstalled), speech(.local))
        #expect(recognition?.lines == [L("Downloading"), L("%@ of %@", LocalSetup.bytes(total / 4), LocalSetup.bytes(total)),
                                       L("Step %d of 4: %@, while the download continues", 2, L("Preparing recognition"))])
        #expect(recognition?.fraction == Double(total / 4) / Double(total), "the download's bar")
        let dictating = make(d, R(asr: .ready, cleanup: .notInstalled), speech(.local))
        #expect(dictating?.lines.last == L("You can dictate; recordings are typed as recognised until the cleanup is ready."))
        #expect(dictating?.actions == [.pause])
        let cleanup = make(download(.ready), R(asr: .ready, cleanup: .loading), speech(.local))
        #expect(cleanup?.lines.first == L("Step %d of 4: %@", 3, L("Preparing the cleanup")))
        let failed = make(download(.ready), R(asr: .ready, cleanup: .failed("load failed: x", retryAt: nil)), speech(.local))
        #expect(failed?.lines.first == L("%@ could not be prepared: %@", L("Cleanup"), PackageProblem.loadFailed.label))
        #expect(failed?.actions == [.retryModels])
        let damaged = make(download(.ready), R(asr: .damaged("incomplete qasr06am"), cleanup: .notInstalled), speech(.local))
        #expect(damaged?.lines.first == L("%@ could not be prepared: %@", L("Recognition"), PackageProblem.incomplete.label))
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

        // the 0.8B: only the files coreai-08b.sha256 pins, those of Luoke Labs' build
        let pins = try String(contentsOf: ios.appendingPathComponent("scripts/coreai-08b.sha256"), encoding: .utf8)
        var files: [String: [String: String]] = [:]
        for line in pins.split(separator: "\n") where !line.hasPrefix("#") {
            let parts = line.split(separator: " ")
            files[String(parts[1])] = ["sha256": String(parts[0])]
        }
        let head = "coreai-08b/head.aimodel/main.mlirb"
        #expect(files.count == 15 && files[head]?["sha256"] == "72d583ed570e3cb2c9140f39ce0dbc67c55842e012227becdd24c8050f90f379")
        func bundles(_ files: [String: [String: String]]) throws -> Bool {
            try JSONSerialization.data(withJSONObject: ["files": files], options: .withoutEscapingSlashes).write(to: a)
            return try build(base: host, catalog: a.path) == 0 && fm.fileExists(atPath: bundled.path)
        }
        #expect(try bundles(files))
        var other = files
        other[head] = ["sha256": String(repeating: "0", count: 64)]
        #expect(try !bundles(other), "another 0.8B")
        other = files
        other[head] = nil
        #expect(try !bundles(other), "a file short")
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

    /// A 12 GB iPhone gives 3.4 GB to a build signed without increased-memory-limit, 5.8 GB or more to one with it: with
    /// the first, or an unknown amount, the models take turns, the first download asks for recognition alone, and the
    /// 4B is offered after it with its size and its risk. The user's choice of the 4B applies on every phone.
    @MainActor @Test func aPhoneWithLittleMemoryAsksBeforeThe4B() async throws {
        #expect(!LocalEngines.fitsBoth(3400 << 20) && !LocalEngines.fitsBoth(0) && LocalEngines.fitsBoth(5800 << 20))
        let dir = scratchDirectory(), fixture = try makeModelsFixture(dir, files: sampleModels)
        defer {
            LocalEngines.littleMemory = false
            LocalEngines.update { $0 = LocalReadiness() }
            try? FileManager.default.removeItem(at: dir)
        }
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [ChunkServer.self]
        func card(_ little: Bool, _ readiness: LocalReadiness) throws -> LocalSetup? {
            LocalEngines.littleMemory = little
            let downloader = try #require(ModelDownloader.forBuild(catalog: fixture.catalogData, baseURL: "https://models.example/m",
                                                                   models: dir.appendingPathComponent("Models"),
                                                                   root: dir.appendingPathComponent("staging"), configuration: configuration,
                                                                   freeBytes: unlimitedFreeBytes))
            defer { downloader.invalidate() }
            var speech = AppSettings().speech
            speech.engine = .local
            return LocalSetup.make(download: downloader.snapshot, installed: readiness.asr == .ready, started: false, shortfall: 0,
                                   readiness: readiness, speech: speech)
        }
        let none = LocalReadiness(asr: .notInstalled), recognition = LocalReadiness(asr: .ready, cleanup: .notInstalled)
        #expect(try card(false, none)?.lines.first == L("Voxt's speech recognition and cleanup run on this iPhone, with no API key. Download: %@.", LocalSetup.bytes(37)))
        #expect(try card(true, none)?.lines.first == L("Voxt's speech recognition runs on this iPhone, with no API key. Download: %@.", LocalSetup.bytes(16)))
        let offer = try card(true, recognition)
        #expect(offer?.lines == [L("You can add cleanup with %@. Download: %@.", "Qwen3-4B", LocalSetup.bytes(21)),
                                 L("This iPhone gives Voxt little memory, so the cleanup is a trial here: iOS may close Voxt while it runs.")])
        #expect(offer?.actions == [.prepare])
        LocalEngines.update { $0.cleanup = .notInstalled }
        #expect(LocalEngines.readiness.cleanup == .notInstalled, "not refused for its memory")
    }
}

extension LocalEnginesTests {
    /// Models downloaded without the 4B, then a launch with more memory: nothing of the 4B is fetched until the
    /// user accepts its size, and a pause made before the update holds. The next launch goes on with the whole download.
    @MainActor @Test(arguments: [false, true]) func the4BIsNotDownloadedUntilTheUserAcceptsIt(paused: Bool) async throws {
        let dir = scratchDirectory(), models = dir.appendingPathComponent("Models"), root = dir.appendingPathComponent("staging")
        let fixture = try makeModelsFixture(dir, files: sampleModels)
        LocalEngines.factory = { _ in LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil) }
        defer {
            LocalEngines.littleMemory = false
            LocalEngines.factory = nil
            LocalEngines.update { $0 = LocalReadiness() }
            try? FileManager.default.removeItem(at: dir)
        }
        let asr = Set(fixture.catalog.recognitionOnly.files.flatMap(\.chunks)), all = Set(fixture.catalog.files.flatMap(\.chunks))
        func launch(littleMemory: Bool) throws -> (AppModel, ModelDownloader) {
            LocalEngines.littleMemory = littleMemory
            let configuration = URLSessionConfiguration.ephemeral
            configuration.protocolClasses = [ChunkServer.self]
            let downloader = try #require(ModelDownloader.forBuild(catalog: fixture.catalogData, baseURL: fixture.base.absoluteString,
                                                                   models: models, root: root, configuration: configuration,
                                                                   freeBytes: unlimitedFreeBytes))
            let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir,
                               saveDelay: .zero, channel: nil, microphoneAllowed: { true })
            app.settings.speech.engine = .local
            app.attach(downloader, models: models)
            return (app, downloader)
        }
        let (small, first) = try launch(littleMemory: true)
        if paused { first.pause() }
        if paused { first.start() } else { small.perform(.prepare) }
        await waitFor(first) { $0.phase == (paused ? .paused : .ready) }
        first.invalidate()

        let (app, second) = try launch(littleMemory: false)
        #expect(second.catalog.files == fixture.catalog.recognitionOnly.files)
        await waitFor(second) { $0.phase == (paused ? .paused : .ready) }
        #expect(Set(fixture.site.requests) == (paused ? [] : asr))
        if paused {
            app.perform(.resume)  // goes on with what was asked for, not with the 4B
            await waitFor(second) { $0.phase == .ready }
        }
        #expect(Set(fixture.site.requests) == asr)
        LocalEngines.update { $0 = LocalReadiness(asr: .ready, cleanup: .notInstalled) }
        await waitUntil(seconds: 5) { app.download == second.snapshot }
        #expect(app.download?.cleanupBytes == 21)
        let offer = LocalSetup.make(download: app.download, installed: false, started: true, shortfall: 0,
                                    readiness: LocalReadiness(asr: .ready, cleanup: .notInstalled), speech: app.settings.speech)
        #expect(offer?.lines == [L("You can add cleanup with %@. Download: %@.", "Qwen3-4B", LocalSetup.bytes(21))])
        #expect(offer?.actions == [.prepare])

        // accepted, and the app ends before the 4B arrives: the next launch goes on without asking again
        fixture.site.lock.withLock { fixture.site.held = all.subtracting(asr) }
        app.perform(.prepare)
        await waitFor(second) { $0.phase == .downloading && $0.bytesTotal == 37 }
        second.invalidate()
        fixture.site.lock.withLock { fixture.site.held = [] }
        let (_, third) = try launch(littleMemory: false)
        await waitFor(third) { $0.phase == .ready }
        #expect(third.snapshot.phase == .ready && Set(fixture.site.requests) == all && third.snapshot.cleanupBytes == 0)
        third.invalidate()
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

    /// The Speech models page shows the Voice screen's card (localSetup), so with Apple's recognition chosen it offers
    /// the download, and its footer no longer says Voxt's models come later; a build without them still says so.
    @MainActor @Test func theSpeechModelsPageOffersTheDownloadTheVoiceScreenDoes() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir); LocalEngines.factory = nil }
        LocalEngines.factory = fakeLoader(cleanup: nil)
        let fixture = try makeModelsFixture(dir, files: sampleModels)
        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: scratchDirectory(),
                           saveDelay: .zero, microphoneAllowed: { true })
        app.attach(makeDownloader(fixture, root: dir.appendingPathComponent("staging")), models: dir.appendingPathComponent("Models"))
        #expect(app.settings.speech.engine == .onDevice && app.localSetup?.actions == [.prepare])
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

    /// "Recognition only" chosen before the first download: neither the offer nor the download has the clean-up; turned on
    /// later, it is offered with its own size.
    @MainActor @Test func recognitionOnlyDownloadsRecognitionOnly() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir); LocalEngines.factory = nil }
        LocalEngines.factory = fakeLoader(cleanup: nil)
        let fixture = try makeModelsFixture(dir, files: sampleModels), whole = fixture.catalog.files.reduce(0) { $0 + $1.bytes }
        let recognition = fixture.catalog.recognitionOnly.files.reduce(0) { $0 + $1.bytes }
        let m = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: scratchDirectory(),
                         saveDelay: .zero, microphoneAllowed: { true })
        let downloader = makeDownloader(fixture, root: dir.appendingPathComponent("staging"))
        m.attach(downloader, models: dir.appendingPathComponent("Models"))
        #expect(downloader.snapshot.bytesTotal == whole)
        m.chooseLocalCleanup(nil)
        #expect(downloader.snapshot.bytesTotal == recognition)
        m.chooseLocalCleanup(.qwen3_4B)
        #expect(downloader.snapshot.bytesTotal == whole, "changed their mind before the download")
        m.chooseLocalCleanup(nil)
        downloader.start()
        await waitFor(downloader) { $0.phase == .ready }
        #expect(downloader.snapshot.phase == .ready && downloader.snapshot.bytesDone == recognition)
        #expect(!FileManager.default.fileExists(atPath: downloader.readyFolder.appendingPathComponent("coreml-4b-am").path))
        m.chooseLocalCleanup(.qwen3_4B)
        #expect(downloader.snapshot.bytesTotal == recognition && downloader.snapshot.cleanupBytes == whole - recognition, "offered, not started")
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
        await waitFor(first) { $0.phase == .paused }
        #expect(remote.settings.speech.engine == .remote && remote.localSetup?.actions == [.resume], "the offer was taken once")
        #expect(fixture.site.requests.isEmpty)

        let never = makeDownloader(fixture, root: dir.appendingPathComponent("never"))
        app { $0.speech.engine = .local }.attach(never, models: models)
        try await Task.sleep(nanoseconds: 100_000_000)
        #expect(never.snapshot.phase == .idle && fixture.site.requests.isEmpty, "local, never asked for: not started")

        let recognitionOnly = app { $0.speech.engine = .local; $0.speech.localCleanup = false }, second = makeDownloader(fixture, root: root)
        recognitionOnly.attach(second, models: models)
        await waitFor(second) { $0.phase == .ready }
        #expect(!recognitionOnly.settings.speech.localCleanup)

        try FileManager.default.copyItem(at: second.readyFolder, to: models)
        let requests = fixture.site.requests.count, installed = makeDownloader(fixture, root: dir.appendingPathComponent("other"))
        try FileManager.default.createDirectory(at: installed.readyFolder, withIntermediateDirectories: true)
        app { $0.speech.engine = .local }.attach(installed, models: models)
        try await Task.sleep(nanoseconds: 100_000_000)
        #expect(installed.snapshot.phase == .idle && fixture.site.requests.count == requests, "installed: not started again")
    }

    /// The engine the user has stays until the local ASR is ready: too little room, a pause and a relaunch, or another
    /// engine chosen during the download never leave them on local models that cannot answer yet.
    @MainActor @Test func theEngineInUseStaysUntilTheLocalASRIsReady() async throws {
        let fm = FileManager.default, dir = scratchDirectory(), models = dir.appendingPathComponent("Models")
        let fixture = try makeModelsFixture(dir, files: sampleModels), asr = "qasr06am/model/weights.bin"
        func staging(_ name: String) -> URL { dir.appendingPathComponent(name) }
        let readyASRs = ["short", "paused", "changed"].map { staging($0).appendingPathComponent(fixture.catalog.version).appendingPathComponent(asr) }
        // the stand-in loader answers once the download's ASR is there
        LocalEngines.factory = { _ in
            guard readyASRs.contains(where: { fm.fileExists(atPath: $0.path) }) else { throw LocalEngineError.unavailable("missing qasr06am") }
            return LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil)
        }
        LocalEngines.update { $0.asr = .notInstalled }
        defer { try? fm.removeItem(at: dir); LocalEngines.factory = nil }
        func launch(_ root: URL, settings: URL, freeBytes: @escaping @Sendable (URL) -> Int64 = { _ in .max }) -> (AppModel, ModelDownloader) {
            let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: settings,
                               saveDelay: .zero, microphoneAllowed: { true })
            let downloader = makeDownloader(fixture, root: root, freeBytes: freeBytes)
            app.attach(downloader, models: models)
            return (app, downloader)
        }
        let asrChunks = Set(fixture.catalog.files.filter { $0.part == ModelCatalog.firstPart }.flatMap(\.chunks))

        // too little room: the download stops before any transfer, Apple's recognition stays
        let (short, shortDownload) = launch(staging("short"), settings: scratchDirectory(), freeBytes: { _ in 0 })
        short.perform(.prepare)
        await waitFor(shortDownload) { if case .failed = $0.phase { true } else { false } }
        await waitUntil(seconds: 2 * ciSlack) { short.localSetup?.actions == [.retryDownload] }
        #expect(short.settings.speech.engine == .onDevice && short.localSetup?.actions == [.retryDownload])
        shortDownload.invalidate()

        // paused before the ASR arrives, then relaunched: still Apple's, Resume offered; resuming switches once it is ready
        fixture.site.lock.withLock { fixture.site.held = asrChunks }
        let pausedSettings = scratchDirectory()
        let (app, downloader) = launch(staging("paused"), settings: pausedSettings)
        app.perform(.prepare)
        await waitFor(downloader) { $0.phase == .downloading }
        app.perform(.pause)
        await waitFor(downloader) { $0.phase == .paused }
        downloader.invalidate()
        await app.waitForSave()
        #expect(app.settings.speech.engine == .onDevice)
        fixture.site.lock.withLock { fixture.site.held = [] }
        let (relaunched, again) = launch(staging("paused"), settings: pausedSettings)
        await waitFor(again) { $0.phase == .paused }
        await waitUntil(seconds: 1) { relaunched.localSetup?.actions == [.resume] }
        #expect(relaunched.settings.speech.engine == .onDevice && relaunched.localSetup?.actions == [.resume])
        relaunched.perform(.resume)
        #expect(relaunched.settings.speech.engine == .onDevice, "not before the ASR is ready")
        await waitUntil(seconds: 10) { relaunched.settings.speech.engine == .local }
        #expect(relaunched.settings.speech.engine == .local && LocalEngines.readiness.asr == .ready)
        again.invalidate()

        // another engine chosen during the download: kept, also across a relaunch
        LocalEngines.update { $0.asr = .notInstalled }
        fixture.site.lock.withLock { fixture.site.held = asrChunks }
        let changedSettings = scratchDirectory()
        let (changing, changingDownload) = launch(staging("changed"), settings: changedSettings)
        changing.perform(.prepare)
        await waitFor(changingDownload) { $0.phase == .downloading }
        changing.settings.speech.engine = .remote
        await waitFor(changingDownload) { $0.phase == .paused }
        fixture.site.lock.withLock { fixture.site.held = [] }
        changingDownload.invalidate()
        await changing.waitForSave()
        let (later, laterDownload) = launch(staging("changed"), settings: changedSettings)
        await waitFor(laterDownload) { $0.phase == .paused }
        try await Task.sleep(nanoseconds: 100_000_000)
        #expect(later.settings.speech.engine == .remote && !later.wantsLocal)
        laterDownload.invalidate()
    }

    /// Models/manifest.json still lists the version but one installed file is gone: Try again fetches that file again
    /// (the others are cloned from Models) in the process that downloaded it, a relaunch does too, and so does the
    /// retry entry when a file goes while the app runs.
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
        first.perform(.prepare)
        await waitFor(firstDownload) { $0.phase == .ready }
        try install(firstDownload)
        let lost = "coreml-4b-am/dec.mlmodelc/weight.bin"
        try fm.removeItem(at: models.appendingPathComponent(lost))
        #expect(!fixture.catalog.isInstalled(in: models), "listed but not there")
        var requests = fixture.site.requests.count
        first.perform(.retryModels)
        await waitFor(firstDownload) { $0.phase == .ready }
        #expect(Array(fixture.site.requests.dropFirst(requests)) == fixture.chunks(lost), "the same downloader fetches only the lost file")
        #expect(try Data(contentsOf: firstDownload.readyFolder.appendingPathComponent(lost)) == sampleModels[lost])
        firstDownload.invalidate()
        try install(firstDownload)

        try fm.removeItem(at: models.appendingPathComponent(lost))
        requests = fixture.site.requests.count
        let (_, relaunched) = launch()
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
        app.perform(.retryModels)
        await waitFor(running) { $0.phase == .ready }
        #expect(Array(fixture.site.requests.dropFirst(requests)) == fixture.chunks(cut), "Try again fetches the damaged file")
    }

    /// A file in Models whose bytes changed and size did not passes the size check, but the loader's SHA-256 check
    /// (LocalInstall.problem) calls its part damaged: Try again takes it back from Models and fetches only its bad chunk.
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
        app.perform(.retryModels)
        await waitFor(downloader) { $0.phase == .ready }
        #expect(Array(fixture.site.requests.dropFirst(requests)) == [fixture.chunks(damaged)[1]], "only the bad chunk")
        #expect(try Data(contentsOf: downloader.readyFolder.appendingPathComponent(damaged)) == sampleModels[damaged])
        #expect(!fm.fileExists(atPath: installed.path), "no longer installed: the repaired file installs in its place")
    }

    /// A download on disk is not a pending switch: after the switch, an install and the user's own choice of another
    /// engine, a 4B file gone from Models is fetched again on a relaunch and the engine stays theirs. A relaunch while a
    /// first "Use Voxt on this iPhone" still waits for the ASR switches once it is ready, also when every file reached
    /// Models before the ASR loaded (the relaunch loads it, or finds it ready); with no opt-in a full pack switches nothing.
    @MainActor @Test func onlyAPendingOptInSwitchesTheEngineAfterARelaunch() async throws {
        let fm = FileManager.default, dir = scratchDirectory(), models = dir.appendingPathComponent("Models")
        let fixture = try makeModelsFixture(dir, files: sampleModels), asr = "qasr06am/model/weights.bin"
        let roots = ["finished", "pending", "complete", "never"].map { dir.appendingPathComponent($0) }
        // the stand-in loader answers once a download's ASR is there
        LocalEngines.factory = { _ in
            guard roots.contains(where: { fm.fileExists(atPath: $0.appendingPathComponent(fixture.catalog.version).appendingPathComponent(asr).path) })
                || fm.fileExists(atPath: models.appendingPathComponent(asr).path) else { throw LocalEngineError.unavailable("missing qasr06am") }
            return LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil)
        }
        LocalEngines.update { $0.asr = .notInstalled }
        defer { try? fm.removeItem(at: dir); LocalEngines.factory = nil }
        var launched: [(AppModel, ModelDownloader)] = []
        func launch(_ root: URL, settings: URL) -> (AppModel, ModelDownloader) {
            let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: settings,
                               saveDelay: .zero, microphoneAllowed: { true })
            let downloader = makeDownloader(fixture, root: root, reuseFolders: [models])
            app.attach(downloader, models: models)
            launched.append((app, downloader))
            return (app, downloader)
        }
        // an earlier launch still takes its download's last states and preloads for them: once that load ends it marks
        // the ASR ready, so a section resets readiness only after every launch so far has seen its last state
        func settle() async {
            for (app, d) in launched { await waitUntil(seconds: 10) { d.state == d.snapshot && app.download == d.state } }
            await waitUntil(seconds: 10) { !LocalEngines.loading }
            LocalEngines.update { $0.asr = .notInstalled }
        }

        // opted in with Apple's recognition: switched once the ASR was ready, then installed
        let finishedSettings = scratchDirectory()
        let (app, download) = launch(roots[0], settings: finishedSettings)
        app.perform(.prepare)
        await waitFor(download) { $0.phase == .ready }
        await waitUntil(seconds: 10) { app.settings.speech.engine == .local }
        #expect(app.settings.speech.engine == .local)
        await app.waitForSave()  // else it can land after the next launch's and undo the choice made there
        download.invalidate()
        try fm.copyItem(at: download.readyFolder, to: models)
        for path in sampleModels.keys { try fm.removeItem(at: download.readyFolder.appendingPathComponent(path)) }
        // a later launch: the user chooses another engine
        let (choosing, idle) = launch(roots[0], settings: finishedSettings)
        choosing.settings.speech.engine = .remote
        await choosing.waitForSave()
        idle.invalidate()
        let lost = "coreml-4b-am/dec.mlmodelc/weight.bin"
        try fm.removeItem(at: models.appendingPathComponent(lost))
        let requests = fixture.site.requests.count
        let (later, repairing) = launch(roots[0], settings: finishedSettings)
        await waitFor(repairing) { $0.phase == .ready }
        #expect(Array(fixture.site.requests.dropFirst(requests)) == fixture.chunks(lost), "the repair runs")
        later.retryLocalModels()  // the ASR loads: nothing may switch now
        await waitUntil(seconds: 1) { LocalEngines.readiness.asr == .ready }
        try await Task.sleep(nanoseconds: 100_000_000)
        #expect(LocalEngines.readiness.asr == .ready && later.settings.speech.engine == .remote && !later.wantsLocal)
        repairing.invalidate()

        // a first opt-in that waits for the ASR when the app ends: the relaunch still switches once it is ready
        await settle()
        for installed in [models, roots[0]] { try fm.removeItem(at: installed) }
        let asrChunks = Set(fixture.catalog.files.filter { $0.part == ModelCatalog.firstPart }.flatMap(\.chunks))
        fixture.site.lock.withLock { fixture.site.held = asrChunks }
        let pendingSettings = scratchDirectory()
        let (opting, waiting) = launch(roots[1], settings: pendingSettings)
        opting.perform(.prepare)
        await waitFor(waiting) { $0.phase == .downloading }
        waiting.invalidate()
        #expect(opting.settings.speech.engine == .onDevice)
        fixture.site.lock.withLock { fixture.site.held = [] }
        let (relaunched, again) = launch(roots[1], settings: pendingSettings)
        #expect(relaunched.wantsLocal)
        await waitUntil(seconds: 10) { relaunched.settings.speech.engine == .local }
        #expect(relaunched.settings.speech.engine == .local)
        again.invalidate()

        // the whole pack reached Models, the app ended before the ASR loaded: the relaunch loads it and switches, or
        // switches at once when the ASR is already ready
        await settle()
        // the ended download's last write can still add a file while this deletes
        try await require { (try? fm.removeItem(at: roots[1])) != nil || !fm.fileExists(atPath: roots[1].path) }
        let completeSettings = scratchDirectory()
        let chooser = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: completeSettings,
                               saveDelay: .zero, microphoneAllowed: { true })
        chooser.settings.speech.engine = .remote
        await chooser.waitForSave()
        // "Use Voxt on this iPhone" as useLocalModels asks it; no app runs the load before the end
        let full = makeDownloader(fixture, root: roots[2], reuseFolders: [models])
        full.switchWhenReady(true)
        full.start()
        await waitFor(full) { $0.phase == .ready }
        full.invalidate()
        try fm.copyItem(at: full.readyFolder, to: models)
        for path in sampleModels.keys { try fm.removeItem(at: full.readyFolder.appendingPathComponent(path)) }
        #expect(fixture.catalog.isInstalled(in: models))
        let readyRoot = dir.appendingPathComponent("complete-ready"), readySettings = scratchDirectory()
        try fm.removeItem(at: readySettings)
        try fm.copyItem(at: roots[2], to: readyRoot)
        try fm.copyItem(at: completeSettings, to: readySettings)
        let (loading, installed) = launch(roots[2], settings: completeSettings)
        #expect(loading.wantsLocal, "the pending choice is restored with nothing to fetch")
        await waitUntil(seconds: 10) { loading.settings.speech.engine == .local }
        #expect(loading.settings.speech.engine == .local)
        installed.invalidate()
        #expect(LocalEngines.readiness.asr == .ready)
        let (readyAtLaunch, readyDownload) = launch(readyRoot, settings: readySettings)
        #expect(readyAtLaunch.settings.speech.engine == .local && !readyAtLaunch.wantsLocal, "already ready: switched in attach")
        readyDownload.invalidate()

        // control: the same full pack and a ready ASR, but no opt-in waits: the engine stays theirs
        let neverSettings = scratchDirectory()
        let (chosen, untouched) = launch(roots[3], settings: neverSettings)
        chosen.settings.speech.engine = .remote
        await chosen.waitForSave()
        untouched.invalidate()
        let (control, controlDownload) = launch(roots[3], settings: neverSettings)
        try await Task.sleep(nanoseconds: 100_000_000)
        #expect(control.settings.speech.engine == .remote && !control.wantsLocal)
        controlDownload.invalidate()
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
        app.attach(downloader, models: models)
        #expect(app.localSetup?.actions == [.prepare])

        app.perform(.prepare)
        #expect(app.settings.speech.engine == .onDevice, "Apple's recognition until the local ASR is ready")
        await waitUntil(seconds: 10) { LocalEngines.readiness.asr == .ready && app.settings.speech.engine == .local }
        #expect(app.settings.speech.engine == .local)
        #expect(LocalEngines.readiness.asr == .ready && LocalEngines.readiness.cleanup == .notInstalled, "dictation before the 4B")
        #expect(LocalInstall.missing(models) == LocalInstall.cleanParts)
        #expect(app.localSetup?.lines.last == L("You can dictate; recordings are typed as recognised until the cleanup is ready."))

        fixture.site.lock.withLock { fixture.site.held = [] }
        downloader.pause()  // the held requests never answer: start them again
        downloader.resume()
        await waitUntil(seconds: 10) { app.localReadiness.cleanup == .ready }
        #expect(LocalEngines.readiness.cleanup == .ready && LocalInstall.problem(models, LocalInstall.parts) == nil)
        #expect(app.localSetup?.actions == [.dismiss], "ready: says so until Done")
        app.perform(.dismiss)
        #expect(app.localSetup == nil)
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
        app.attach(downloader, models: models)
        app.perform(.prepare)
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
        app.perform(.prepare)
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
        await waitUntil(seconds: 60) { again.cleanupOffer != nil }
        print("PACK offer", again.cleanupOffer?.lines.first ?? "none")
        let t2 = Date()
        again.perform(.prepare)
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
}
#endif

extension LocalEnginesTests {
    /// Recognition only is not for good: after declining the 4B and a relaunch, Speech models still offers it with its size.
    /// Nothing of it is fetched before that tap, and the choice stays Recognition only until the user changes it.
    @MainActor @Test func the4BCanBeAddedAfterChoosingRecognitionOnly() async throws {
        let dir = scratchDirectory(), models = dir.appendingPathComponent("Models"), root = dir.appendingPathComponent("staging")
        let fixture = try makeModelsFixture(dir, files: sampleModels)
        LocalEngines.factory = { _ in LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil) }
        LocalEngines.littleMemory = true
        defer {
            LocalEngines.littleMemory = false
            LocalEngines.factory = nil
            LocalEngines.update { $0 = LocalReadiness() }
            try? FileManager.default.removeItem(at: dir)
        }
        let asr = Set(fixture.catalog.recognitionOnly.files.flatMap(\.chunks)), all = Set(fixture.catalog.files.flatMap(\.chunks))
        func launch() throws -> (AppModel, ModelDownloader) {
            let configuration = URLSessionConfiguration.ephemeral
            configuration.protocolClasses = [ChunkServer.self]
            let downloader = try #require(ModelDownloader.forBuild(catalog: fixture.catalogData,
                                                                   baseURL: fixture.base.absoluteString, models: models, root: root, configuration: configuration,
                                                                   freeBytes: unlimitedFreeBytes))
            let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir,
                               saveDelay: .zero, channel: nil, microphoneAllowed: { true })
            app.settings.speech.engine = .local
            app.settings.speech.localCleanup = false  // declined
            app.attach(downloader, models: models)
            return (app, downloader)
        }
        let (first, one) = try launch()
        #expect(first.cleanupOffer == nil, "the recognition comes first")
        first.perform(.prepare)
        await waitFor(one) { $0.phase == .ready }
        one.invalidate()

        let (app, two) = try launch()
        await waitFor(two) { $0.phase == .ready }
        LocalEngines.update { $0 = LocalReadiness(asr: .ready, cleanup: .notInstalled) }
        await waitUntil(seconds: 5) { app.download == two.snapshot && app.cleanupOffer != nil }
        #expect(app.cleanupOffer?.lines.first == L("You can add cleanup with %@. Download: %@.", "Qwen3-4B", LocalSetup.bytes(21)))
        #expect(app.cleanupOffer?.actions == [.prepare])
        #expect(app.localSetup?.actions != [.prepare], "the Voice screen does not ask again")
        #expect(Set(fixture.site.requests) == asr, "nothing of the 4B yet")

        app.perform(.prepare)
        await waitFor(two) { $0.phase == .ready && $0.bytesTotal == 37 }
        #expect(Set(fixture.site.requests) == all && !app.settings.speech.localCleanup)
        await waitUntil(seconds: 5) { app.cleanupOffer == nil }
        #expect(app.cleanupOffer == nil)
        two.invalidate()
    }
}

extension LocalEnginesTests {
    /// A catalog with both clean-up models: only the chosen one is fetched. The other waits for the user's tap, stays
    /// installed beside it, and a half-finished one goes on when it is chosen again, also after a relaunch.
    @MainActor @Test func theOtherCleanupModelIsDownloadedOnlyWhenAccepted() async throws {
        let dir = scratchDirectory(), models = dir.appendingPathComponent("Models"), root = dir.appendingPathComponent("staging")
        var files = sampleModels
        files["coreai-08b/head.aimodel/main.bin"] = Data("small-model!".utf8)
        files["coreai-08b/vocab.gguf"] = Data("SMALLGGUF".utf8)
        let fixture = try makeModelsFixture(dir, files: files)
        LocalEngines.factory = { _ in LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil) }
        defer {
            LocalEngines.factory = nil
            LocalEngines.update { $0 = LocalReadiness() }
            try? FileManager.default.removeItem(at: dir)
        }
        func chunks(_ part: LocalCleanupChoice) -> Set<String> {
            Set(fixture.catalog.files.filter { part.parts.contains($0.part) }.flatMap(\.chunks))
        }
        func launch(_ choice: LocalCleanupChoice) -> (AppModel, ModelDownloader) {
            let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir,
                               saveDelay: .zero, channel: nil, microphoneAllowed: { true })
            app.settings.speech.engine = .local
            app.settings.speech.localCleanupModel = choice
            let downloader = makeDownloader(fixture, root: root, reuseFolders: [models])
            app.attach(downloader, models: models)
            return (app, downloader)
        }
        // the 4B's download is cut off after its first chunk
        let big = fixture.catalog.files.first { $0.path == "coreml-4b-am/dec.mlmodelc/weight.bin" }!.chunks
        fixture.site.lock.withLock { fixture.site.held = chunks(.qwen3_4B).subtracting([big[0]]) }
        let (app, first) = launch(.qwen3_4B)
        #expect(app.download?.bytesTotal == 37, "one clean-up model, not both")
        app.perform(.prepare)
        await waitUntil(seconds: 5) { first.snapshot.readyParts == ["qasr06am"] && fixture.site.requests.contains(big[0]) && first.snapshot.bytesDone >= 20 }

        app.settings.speech.localCleanupModel = .qwen35_08B
        await waitFor(first) { $0.phase == .ready }
        #expect(Set(fixture.site.requests).isDisjoint(with: chunks(.qwen35_08B)), "nothing of the 0.8B before the tap")
        LocalEngines.update { $0 = LocalReadiness(asr: .ready, cleanup: .notInstalled) }
        await waitUntil(seconds: 5) { app.cleanupOffer != nil }
        #expect(app.cleanupOffer?.lines.first == L("You can add cleanup with %@. Download: %@.", "Qwen3.5-0.8B", LocalSetup.bytes(21)))

        // back to the 4B: accepted before, so it goes on, and its first chunk is not fetched again
        fixture.site.lock.withLock { fixture.site.held = [] }
        app.settings.speech.localCleanupModel = .qwen3_4B
        await waitFor(first) { $0.phase == .ready && $0.bytesTotal == 37 }
        #expect(fixture.site.requests.filter { $0 == big[0] }.count == 1)
        first.invalidate()

        let (again, second) = launch(.qwen35_08B)
        await waitFor(second) { $0.phase == .ready }
        #expect(second.snapshot.cleanupBytes == 21, "still asked for after a relaunch")
        await waitUntil(seconds: 5) { again.download == second.snapshot }
        again.perform(.prepare)
        await waitFor(second) { $0.phase == .ready && $0.bytesTotal == 37 }
        #expect(second.snapshot.readyParts == ["qasr06am", "coreai-08b"] && chunks(.qwen35_08B).isSubset(of: Set(fixture.site.requests)))
        second.invalidate()
        #expect(makeDownloader(fixture, root: root).snapshot.cleanupBytes == 0, "the 4B stays accepted")
    }
}

@MainActor @Test func theVoiceScreenNamesTheModelThatGetsTheText() {
    let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: scratchDirectory(), saveDelay: .zero, microphoneAllowed: { true })
    app.settings.languageModel.model = "cloud-model"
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

extension LocalEnginesTests {
    @MainActor @Test func theVoiceScreenOffersTheDownloadOnlyToThoseWhoChoseIt() async throws {
        let dir = scratchDirectory(), models = dir.appendingPathComponent("Models")
        let fixture = try makeModelsFixture(dir, files: sampleModels)
        LocalEngines.factory = { _ in LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil) }
        defer {
            LocalEngines.factory = nil
            LocalEngines.update { $0 = LocalReadiness() }
            try? FileManager.default.removeItem(at: dir)
        }
        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir,
                           saveDelay: .zero, channel: nil, microphoneAllowed: { true })
        app.settings.speech.engine = .onDevice
        let downloader = makeDownloader(fixture, root: dir.appendingPathComponent("staging"))
        defer { downloader.invalidate() }
        app.attach(downloader, models: models)
        #expect(app.voiceSetup == nil && app.localSetup?.actions == [.prepare], "Settings has the offer")
        app.settings.speech.engine = .local
        #expect(app.voiceSetup?.actions == [.prepare])
        app.settings.speech.engine = .onDevice
        fixture.site.lock.withLock { fixture.site.held = Set(fixture.catalog.files.flatMap(\.chunks)) }
        app.perform(.prepare)
        await waitUntil(seconds: 5) { app.voiceSetup?.actions == [.pause] }
        #expect(app.voiceSetup?.actions == [.pause], "the download the user began")
    }
}

@Test func anEmptyDownloadIsShownAsANumber() { #expect(LocalSetup.bytes(0).hasPrefix("0")) }
