import Foundation
import Testing
@testable import VoxtKit

/// The 1.7B's repository serves its files whole: ModelDownloader fetches them range by range.
@MainActor @Suite struct ANEDownloadTests {
    private let files = ["cai/main.bin": Data("abcdefghij".utf8), "vocab.json": Data("{}".utf8)]

    private func make(_ dir: URL) throws -> (Qwen3ASRANEModelStore, ModelsFixture) {
        let fixture = try makeModelsFixture(dir, files: files)
        for (path, data) in files { try data.write(to: dir.appendingPathComponent("served").appendingPathComponent(URL(fileURLWithPath: path).lastPathComponent)) }
        let text = String(decoding: fixture.catalogData, as: UTF8.self).replacingOccurrences(of: "\"version\": 1", with: "\"version\": 1, \"wholeFiles\": true")
        let whole = ModelsFixture(files: files, catalogData: Data(text.utf8), catalog: try ModelCatalog(data: Data(text.utf8)), base: fixture.base, site: fixture.site)
        let manifest = whole.catalog.files.map { Qwen3ASRANEModelStore.FileEntry(path: $0.path, bytes: $0.bytes) }
        return (Qwen3ASRANEModelStore(rootDirectory: dir.appendingPathComponent("asr17"), manifest: manifest), whole)
    }

    private func manager(_ store: Qwen3ASRANEModelStore, _ fixture: ModelsFixture) -> Qwen3ASRANEModelManager {
        let manager = Qwen3ASRANEModelManager(engine: Qwen3ASRANESpeechEngine(store: store, capabilityProvider: { .supported })) {
            func configuration(_ name: String) -> URLSessionConfiguration {
                let c = URLSessionConfiguration.ephemeral
                c.protocolClasses = [ChunkServer.self]
                c.httpAdditionalHeaders = ["Session": name]
                return c
            }
            return ModelDownloader(catalog: fixture.catalog, baseURL: fixture.base, root: $0.stagingDirectory, configuration: configuration("background"),
                                   foreground: configuration("front"), maximumConcurrentChunks: 4, reserveBytes: 0, freeBytes: { _ in .max })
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
}
