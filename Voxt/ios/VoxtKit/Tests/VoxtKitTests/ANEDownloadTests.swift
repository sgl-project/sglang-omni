import Foundation
import Testing
@testable import VoxtKit
@testable import VoxtUI

/// The 1.7B's repository serves its files whole: ModelDownloader fetches them range by range.
@MainActor @Suite struct ANEDownloadTests {
    private let files = ["cai/main.bin": Data("abcdefghij".utf8), "vocab.json": Data("{}".utf8)]

    private func make(_ dir: URL, older: [String: Data] = [:]) throws -> (Qwen3ASRANEModelStore, ModelsFixture) {
        let fixture = try makeModelsFixture(dir, files: files)
        for (path, data) in files { try data.write(to: dir.appendingPathComponent("served").appendingPathComponent(URL(fileURLWithPath: path).lastPathComponent)) }
        let text = String(decoding: fixture.catalogData, as: UTF8.self).replacingOccurrences(of: "\"version\": 1", with: "\"version\": 1, \"wholeFiles\": true")
        let whole = ModelsFixture(files: files, catalogData: Data(text.utf8), catalog: try ModelCatalog(data: Data(text.utf8)), base: fixture.base, site: fixture.site)
        let manifest = whole.catalog.files.map { Qwen3ASRANEModelStore.FileEntry(path: $0.path, bytes: $0.bytes) }
        let store = Qwen3ASRANEModelStore(rootDirectory: dir.appendingPathComponent("asr17"), manifest: manifest,
                                          older: older.map { Qwen3ASRANEModelStore.FileEntry(path: $0.key, bytes: Int64($0.value.count)) })
        for (path, data) in older {
            try FileManager.default.createDirectory(at: store.fileURL(for: path).deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: store.fileURL(for: path))
        }
        return (store, whole)
    }

    private func manager(_ store: Qwen3ASRANEModelStore, _ fixture: ModelsFixture, _ device: Qwen3ASRANEDeviceCapability = .supported, free: Int64 = .max) -> Qwen3ASRANEModelManager {
        let manager = Qwen3ASRANEModelManager(engine: Qwen3ASRANESpeechEngine(store: store, capabilityProvider: { device })) {
            func configuration(_ name: String) -> URLSessionConfiguration {
                let c = URLSessionConfiguration.ephemeral
                c.protocolClasses = [ChunkServer.self]
                c.httpAdditionalHeaders = ["Session": name]
                return c
            }
            return ModelDownloader(catalog: fixture.catalog, baseURL: fixture.base, root: $0.stagingDirectory, configuration: configuration("background"),
                                   foreground: configuration("front"), maximumConcurrentChunks: 4, reserveBytes: 0,
                                   reuseFolders: [$0.rootDirectory], freeBytes: { _ in free })
        }
        manager.busy = { true }  // no compile: the files are not a model
        return manager
    }

    private func wait(_ what: Comment, _ condition: () -> Bool) async {
        for _ in 0..<1000 where !condition() { try? await Task.sleep(for: .milliseconds(10)) }
        #expect(condition(), what)
    }

    /// Leaving the app in the middle: what was on its way goes on in the background session, and every file is checked.
    @Test func leavingTheAppDoesNotEndTheDownload() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let (store, fixture) = try make(dir), site = fixture.site
        site.lock.withLock { site.held = ["main.bin"] }
        let manager = manager(store, fixture)
        manager.setForeground(true)
        manager.startDownload()
        await wait("three ranges on their way") { site.requests.filter { $0 == "main.bin" }.count == 3 }
        #expect(site.lock.withLock { Set(site.sessions) } == ["front"])

        site.lock.withLock { site.held = [] }
        manager.setForeground(false)
        await wait("downloaded") { manager.phase == .downloaded }
        #expect(site.lock.withLock { site.sessions.contains("background") })
        for (path, data) in files { #expect(try Data(contentsOf: store.fileURL(for: path)) == data) }
        #expect(!FileManager.default.fileExists(atPath: store.stagingDirectory.path))
    }

    /// iOS ended the app in the middle: the next launch goes on without a tap and keeps what had arrived. A cancelled one waits for the tap.
    @Test func aLaunchGoesOnWithTheDownload() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let (store, fixture) = try make(dir), site = fixture.site
        site.lock.withLock { site.held = ["main.bin"] }
        let first = manager(store, fixture)
        first.startDownload()
        await wait("the small file is there") { if case .downloading(let s) = first.phase { s.bytesDone == 2 } else { false } }
        first.downloader?.invalidate()

        let second = manager(store, fixture)
        await wait("goes on") { if case .downloading = second.phase { true } else { false } }
        second.cancelActiveOperation()
        await wait("cancelled") { second.phase == .notDownloaded }
        second.downloader?.invalidate()

        site.lock.withLock { site.held = [] }
        let third = manager(store, fixture)
        await wait("stays cancelled") { third.downloader?.state.phase == .paused }
        #expect(third.phase == .notDownloaded)
        third.startDownload()
        await wait("downloaded") { third.phase == .downloaded }
        #expect(site.requests.filter { $0 == "vocab.json" }.count == 1, "kept from the first launch")

        third.deleteDownloadedModel()
        await wait("deleted") { third.phase == .notDownloaded }
        third.startDownload()
        await wait("downloaded again") { store.isDownloaded && third.phase == .downloaded }
        // the install took the staging away: another pass over a finished download is not a failure
        third.downloader?.start()
        #expect(third.downloader?.snapshot.phase == .ready)
    }

    /// A damaged range never becomes part of a file.
    @Test func aDamagedRangeIsFetchedAgain() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let (store, fixture) = try make(dir), site = fixture.site
        site.lock.withLock { site.corruptOnce = ["main.bin"] }
        let manager = manager(store, fixture)
        manager.startDownload()
        await wait("downloaded") { manager.phase == .downloaded }
        #expect(try Data(contentsOf: store.fileURL(for: "cai/main.bin")) == files["cai/main.bin"])
        #expect(site.requests.filter { $0 == "main.bin" }.count == 4)
    }

    /// The version before stays usable until the new one is checked and no dictation runs; then its files go.
    @Test func theOlderVersionWorksUntilTheNewOneReplacesIt() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let older = ["cai/main.bin": Data("old".utf8), "enc.bin": Data("gone".utf8), "vocab.json": Data("{}".utf8)]
        let (store, fixture) = try make(dir, older: older), site = fixture.site
        site.lock.withLock { site.held = ["main.bin"] }
        // half a download of the version before, from an app before this one
        let stale = store.stagingDirectory.appendingPathComponent(String(repeating: "a", count: 64) + ".partial")
        try FileManager.default.createDirectory(at: stale, withIntermediateDirectories: true)
        let manager = manager(store, fixture)
        await wait("goes on") { !site.requests.isEmpty }
        #expect(store.isDownloaded && store.isOlder)
        #expect(!FileManager.default.fileExists(atPath: stale.path))
        manager.cancelActiveOperation()
        await wait("cancelled: the older one is ready to use") { manager.phase == .downloaded }
        #expect(store.isDownloaded && store.isOlder)

        site.lock.withLock { site.held = [] }
        manager.startDownload()
        await wait("checked") { manager.downloader?.state.phase == .ready }
        try await Task.sleep(for: .milliseconds(700))
        #expect(store.isDownloaded && store.isOlder, "a dictation runs")
        #expect(site.requests.filter { $0 == "vocab.json" }.isEmpty, "cloned from the older version")

        manager.busy = { store.isCurrent }  // idle until the new one is in: its compile would fail and bring the older one back
        await wait("replaced") { store.isCurrent }
        #expect(!FileManager.default.fileExists(atPath: store.fileURL(for: "enc.bin").path))
        for (path, data) in files { #expect(try Data(contentsOf: store.fileURL(for: path)) == data) }
        #expect(!FileManager.default.fileExists(atPath: store.stagingDirectory.path))
        let kept = store.rootDirectory.appendingPathExtension("older")
        #expect(FileManager.default.fileExists(atPath: kept.path), "kept until the new one has compiled")
        store.markCompiled()
        #expect(!FileManager.default.fileExists(atPath: kept.path))
    }

    /// The new version does not compile: the older one is back, and the new one is offered again.
    @Test func aNewVersionThatDoesNotCompileGivesTheOlderOneBack() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let older = ["cai/main.bin": Data("old".utf8), "enc.bin": Data("kept".utf8), "vocab.json": Data("{}".utf8)]
        let (store, fixture) = try make(dir, older: older)
        let manager = manager(store, fixture, .unsupportedOS)  // its compile fails before it reads a file
        manager.busy = { false }
        manager.startDownload()
        await wait("failed") { if case .failed = manager.phase { true } else { false } }
        #expect(store.isDownloaded && store.isOlder)
        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir.appendingPathComponent("app"),
                           aneModelManager: manager, microphoneAllowed: { true })
        #expect(!app.isQwenANEReady)
        store.markCompiled()
        #expect(app.isQwenANEReady, "the older one, compiled before, can still be chosen")
        for (path, data) in older { #expect(try Data(contentsOf: store.fileURL(for: path)) == data) }
        #expect(!FileManager.default.fileExists(atPath: store.rootDirectory.appendingPathExtension("older").path))
    }

    /// The update failed and the user deletes the model: what had arrived goes too, and the next launch fetches nothing.
    @Test func deletingTheModelEndsItsFailedUpdate() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let (store, fixture) = try make(dir, older: ["cai/main.bin": Data("old".utf8), "vocab.json": Data("{}".utf8)])
        let served = dir.appendingPathComponent("served/main.bin"), away = dir.appendingPathComponent("main.bin")
        try FileManager.default.moveItem(at: served, to: away)
        let first = manager(store, fixture)
        first.startDownload()
        await wait("failed") { if case .downloadFailed = first.phase { true } else { false } }
        #expect(store.isDownloaded && store.isOlder)
        first.deleteDownloadedModel()
        await wait("deleted") { !store.isDownloaded && !FileManager.default.fileExists(atPath: store.stagingDirectory.path) }

        try FileManager.default.moveItem(at: away, to: served)
        #expect(manager(store, fixture).downloader == nil, "a launch has nothing to go on with")
        first.startDownload()
        await wait("downloaded again on a tap") { store.isCurrent && first.phase == .downloaded }
    }

    /// An update that cannot finish says why, and the version before goes on working.
    @Test(arguments: [true, false]) func anUpdateThatCannotFinishLeavesTheOlderVersion(full: Bool) async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let (store, fixture) = try make(dir, older: ["cai/main.bin": Data("old".utf8), "vocab.json": Data("{}".utf8)])
        try Data("abcdefghiX".utf8).write(to: dir.appendingPathComponent("served/main.bin"))  // damaged on the server
        let manager = manager(store, fixture, free: full ? 5 : .max)
        manager.startDownload()
        await wait("failed") { if case .downloadFailed = manager.phase { true } else { false } }
        switch manager.phase {
        case .downloadFailed(.insufficientSpace(_, availableBytes: 5)): #expect(full && !fixture.site.requests.contains("main.bin"))
        case .downloadFailed(.corruptChunk): #expect(!full && fixture.site.requests.filter { $0 == "main.bin" }.count <= 5)
        default: Issue.record("\(manager.phase)")
        }
        #expect(store.isDownloaded && store.isOlder)
        #expect(try Data(contentsOf: store.fileURL(for: "cai/main.bin")) == Data("old".utf8))
    }
}
