import CryptoKit
import Foundation
import Testing
@testable import VoxtKeyboard
@testable import VoxtKit

let unlimitedFreeBytes: @Sendable (URL) -> Int64 = { _ in .max }

/// Serves a fixture's chunks under its own host, so that parallel tests never share a site.
final class ChunkServer: URLProtocol, @unchecked Sendable {
    final class Site: @unchecked Sendable {
        let objects: URL
        let lock = NSLock()
        var paths: [String] = []
        var cellularAllowed: [Bool] = []
        var sessions: [String] = []
        var held: Set<String> = []
        var corruptOnce: Set<String> = []
        var offline = false
        init(objects: URL) { self.objects = objects }
        /// The chunk names requested so far, in order.
        var requests: [String] { lock.withLock { paths.map { URL(fileURLWithPath: $0).lastPathComponent } } }
    }

    nonisolated(unsafe) static var sites: [String: Site] = [:]
    static let sitesLock = NSLock()

    /// A release-style base URL (<base>/<chunk sha256>) for the chunks in `objects`.
    static func open(_ objects: URL) -> (URL, Site) {
        let host = "models-\(UUID().uuidString.lowercased()).test", site = Site(objects: objects)
        sitesLock.withLock { sites[host] = site }
        return (URL(string: "https://\(host)/releases/v1")!, site)
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}

    override func startLoading() {
        let url = request.url!, chunk = url.lastPathComponent
        let site = Self.sitesLock.withLock { Self.sites[url.host!]! }
        let (offline, held, corrupt) = site.lock.withLock {
            site.paths.append(url.path)
            site.cellularAllowed.append(request.allowsCellularAccess)
            site.sessions.append(request.value(forHTTPHeaderField: "Session") ?? "")
            return (site.offline, site.held.contains(chunk), site.corruptOnce.remove(chunk) != nil)
        }
        if offline {
            client?.urlProtocol(self, didFailWithError: URLError(.notConnectedToInternet))
            return
        }
        if held { return }
        var data = try? Data(contentsOf: site.objects.appendingPathComponent(chunk))
        let range = request.value(forHTTPHeaderField: "Range")?.split { "=-".contains($0) }.dropFirst().compactMap { Int($0) }
        if let range { data = data?.subdata(in: range[0]..<range[1] + 1) }
        let response = HTTPURLResponse(url: url, statusCode: data == nil ? 404 : range == nil ? 200 : 206, httpVersion: "HTTP/1.1", headerFields: nil)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        if var data {
            if corrupt { data[data.startIndex] ^= 0xff }
            client?.urlProtocol(self, didLoad: data)
        }
        client?.urlProtocolDidFinishLoading(self)
    }
}

/// Records the downloader's backoff delays; a retry runs only when the test fires it.
final class ManualBackoff: @unchecked Sendable {
    private let lock = NSLock()
    private var works: [@Sendable () -> Void] = []
    private(set) var delays: [TimeInterval] = []
    func schedule(_ delay: TimeInterval, _ work: @escaping @Sendable () -> Void) { lock.withLock { delays.append(delay); works.append(work) } }
    func fire() { lock.withLock { let due = works; works = []; return due }.forEach { $0() } }
}

struct ModelsFixture {
    let files: [String: Data]
    let catalogData: Data
    let catalog: ModelCatalog
    let base: URL
    let site: ChunkServer.Site
    func chunks(_ path: String) -> [String] { catalog.files.first { $0.path == path }!.chunks }
}

func sha256Hex(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }

/// The catalog and chunks pack_beta.py writes for these files, byte for byte: json.dumps(sort_keys=True, indent=2) + "\n".
func makeModelsFixture(_ dir: URL, files: [String: Data], chunkBytes: Int = 4) throws -> ModelsFixture {
    let objects = dir.appendingPathComponent("served", isDirectory: true)
    try FileManager.default.createDirectory(at: objects, withIntermediateDirectories: true)
    var entries: [String] = []
    for (path, content) in files.sorted(by: { $0.key < $1.key }) {
        let chunks = stride(from: 0, to: content.count, by: chunkBytes).map { content.subdata(in: $0..<min($0 + chunkBytes, content.count)) }
        for chunk in chunks { try chunk.write(to: objects.appendingPathComponent(sha256Hex(chunk))) }
        let list = chunks.isEmpty ? "[]" : "[\n" + chunks.map { "        \"\(sha256Hex($0))\"" }.joined(separator: ",\n") + "\n      ]"
        entries.append("    \"\(path)\": {\n      \"bytes\": \(content.count),\n      \"chunks\": \(list),\n      \"sha256\": \"\(sha256Hex(content))\"\n    }")
    }
    let text = "{\n  \"chunkBytes\": \(chunkBytes),\n  \"files\": {\n" + entries.joined(separator: ",\n") + "\n  },\n  \"version\": 1\n}\n"
    let data = Data(text.utf8), (base, site) = ChunkServer.open(objects)
    return ModelsFixture(files: files, catalogData: data, catalog: try ModelCatalog(data: data), base: base, site: site)
}

/// Three parts as the release has them; copy.bin's first chunk is weights.bin's, served once for both.
let sampleModels: [String: Data] = [
    "qasr06am/model/weights.bin": Data("abcdefghij".utf8),
    "qasr06am/model/copy.bin": Data("abcdZZ".utf8),
    "qasr06am/empty.txt": Data(),
    "coreml-4b-am/dec.mlmodelc/weight.bin": Data("klmnopqrstuv".utf8),
    "q4b.gguf": Data("GGUFvocab".utf8),
]

func makeDownloader(_ fixture: ModelsFixture, root: URL, concurrency: Int = 3, backoff: ManualBackoff = ManualBackoff(),
                    reuseFolders: [URL] = [], mirrors: [URL] = [], autoFailoverMirrors: Bool = false,
                    freeBytes: @escaping @Sendable (URL) -> Int64 = { _ in .max }) -> ModelDownloader {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [ChunkServer.self]
    return ModelDownloader(catalog: fixture.catalog, baseURL: fixture.base, mirrors: mirrors,
                           autoFailoverMirrors: autoFailoverMirrors, root: root, configuration: configuration,
                           maximumConcurrentChunks: concurrency, reserveBytes: 0, reuseFolders: reuseFolders,
                           freeBytes: freeBytes, after: { delay, work in backoff.schedule(delay, work) })
}

@discardableResult
func waitFor(_ downloader: ModelDownloader, _ condition: (DownloadState) -> Bool) async -> DownloadState {
    for _ in 0..<1000 {
        let state = downloader.snapshot
        if condition(state) { return state }
        try? await Task.sleep(nanoseconds: 10_000_000)
    }
    Issue.record("timed out in \(downloader.snapshot)")
    return downloader.snapshot
}

func readyManifest(_ downloader: ModelDownloader) -> [String: [String]] {
    guard let data = try? Data(contentsOf: downloader.readyFolder.appendingPathComponent("manifest.json")),
          let listed = (try? JSONSerialization.jsonObject(with: data)) as? [String: [Any]] else { return [:] }
    return listed.mapValues { $0.map { "\($0)" } }
}

@Suite struct ModelDownloaderTests {
    /// 12-21, a phone: adding the 4B hashed the installed recognition first and kept all of it, 1.6 GB, in memory, so iOS
    /// warned and the loaded recognition was let go. Measured inside the queue's work, before its own pool is emptied.
    @Test func hashingALargeFileKeepsNoneOfItInMemory() throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: file) }
        #expect(FileManager.default.createFile(atPath: file.path, contents: nil))
        let handle = try FileHandle(forWritingTo: file)
        try handle.truncate(atOffset: 2 << 30)  // sparse: no disk used
        try handle.close()
        let grown = try DispatchQueue(label: "hash").sync {
            let before = try #require(memoryFootprintMB())
            _ = try ModelDownloader.sha256(file)
            return try #require(memoryFootprintMB()) - before
        }
        #expect(grown < 1000, "\(grown) MB")
    }

    /// A new install: every file arrives whole, each chunk is fetched once however many files share it, the ASR part
    /// first, over Wi-Fi only, at <base>/<chunk>; manifest.json is today's Models format and the staging is cleaned.
    @Test func aFreshDownloadAssemblesEveryFileFromEachChunkOnce() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels), root = dir.appendingPathComponent("staging")
        let downloader = makeDownloader(fixture, root: root, concurrency: 1)
        downloader.start()
        let state = await waitFor(downloader) { $0.phase == .ready }
        #expect(state.bytesDone == state.bytesTotal && state.bytesTotal == 37)
        for (path, content) in sampleModels {
            #expect(try Data(contentsOf: downloader.readyFolder.appendingPathComponent(path)) == content, "\(path)")
        }
        let requests = fixture.site.requests, unique = Set(fixture.catalog.files.flatMap(\.chunks))
        #expect(requests.count == unique.count && Set(requests) == unique)
        let asrChunks = Set(fixture.catalog.files.filter { $0.part == ModelCatalog.firstPart }.flatMap(\.chunks))
        #expect(requests.prefix(asrChunks.count).allSatisfy(asrChunks.contains))
        #expect(fixture.site.lock.withLock { fixture.site.paths }.allSatisfy { $0.hasPrefix("/releases/v1/") && $0.split(separator: "/").count == 3 })
        #expect(fixture.site.lock.withLock { fixture.site.cellularAllowed }.allSatisfy { !$0 })
        #expect(readyManifest(downloader) == sampleModels.mapValues { ["\($0.count)", sha256Hex($0)] })
        #expect(try FileManager.default.contentsOfDirectory(atPath: root.appendingPathComponent("chunks").path).isEmpty)
        #expect(!FileManager.default.fileExists(atPath: root.appendingPathComponent(fixture.catalog.version + ".partial").path))
        #expect(try root.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup == true)
    }

    /// The app ends mid-download: the ASR part is already usable (and alone in manifest.json), and the next launch
    /// fetches only the chunks that never arrived, keeping verified chunks and partly assembled files.
    @Test func aRestartResumesFromVerifiedChunks() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels), root = dir.appendingPathComponent("staging")
        let held = [fixture.chunks("coreml-4b-am/dec.mlmodelc/weight.bin")[0], fixture.chunks("q4b.gguf")[2]]
        fixture.site.lock.withLock { fixture.site.held = Set(held) }
        let first = makeDownloader(fixture, root: root)
        first.start()
        let partway = await waitFor(first) { $0.bytesDone == $0.bytesTotal - 5 && Set(fixture.site.requests).isSuperset(of: held) }
        #expect(partway.readyParts == [ModelCatalog.firstPart])
        #expect(Set(readyManifest(first).keys) == Set(sampleModels.keys.filter { $0.hasPrefix("qasr06am/") }))
        first.invalidate()
        let before = fixture.site.requests.count
        fixture.site.lock.withLock { fixture.site.held = [] }

        let second = makeDownloader(fixture, root: root)
        second.start()
        await waitFor(second) { $0.phase == .ready }
        #expect(Set(fixture.site.requests.dropFirst(before)) == Set(held) && fixture.site.requests.count == before + 2)
        for (path, content) in sampleModels {
            #expect(try Data(contentsOf: second.readyFolder.appendingPathComponent(path)) == content, "\(path)")
        }
    }

    /// A byte of a ready file changes on disk and its size stays: a restart does not count the file complete or list its
    /// part, fetches only the damaged chunk (the chunks after it are kept), and the repaired file is whole again.
    @Test func aRestartRepairsASameLengthDamagedFile() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels), root = dir.appendingPathComponent("staging")
        let first = makeDownloader(fixture, root: root)
        first.start()
        await waitFor(first) { $0.phase == .ready }
        first.invalidate()
        let path = "coreml-4b-am/dec.mlmodelc/weight.bin", url = first.readyFolder.appendingPathComponent(path)
        var bytes = try Data(contentsOf: url)
        bytes[5] ^= 0xff  // in the second of its three chunks
        try bytes.write(to: url)
        let damaged = fixture.chunks(path)[1], before = fixture.site.requests.count
        fixture.site.lock.withLock { fixture.site.held = [damaged] }

        let second = makeDownloader(fixture, root: root)
        second.start()
        let repairing = await waitFor(second) { _ in fixture.site.requests.dropFirst(before).contains(damaged) }
        #expect(repairing.phase != .ready && !repairing.readyParts.contains("coreml-4b-am"))
        #expect(readyManifest(second)[path] == nil, "not listed for LocalInstall while damaged")
        fixture.site.lock.withLock { fixture.site.held = [] }
        second.pause()  // the held request never answers: start it again
        second.resume()
        await waitFor(second) { $0.phase == .ready }
        #expect(Set(fixture.site.requests.dropFirst(before)) == [damaged], "only the damaged chunk")
        for (path, content) in sampleModels {
            #expect(try Data(contentsOf: second.readyFolder.appendingPathComponent(path)) == content, "\(path)")
        }
        #expect(readyManifest(second)[path] == ["\(bytes.count)", sha256Hex(sampleModels[path]!)])
    }

    /// A staged file in the ready folder is cut short or grows before it is installed: a relaunch or Retry keeps its
    /// good chunks (or a partial already there), fetches only what is missing and stages the file whole again.
    @Test(arguments: [(-1, false, false), (-1, true, false), (1, false, false), (1, true, false), (-1, false, true)])
    func aWrongLengthStagedFileIsStagedAgain(change: Int, retry: Bool, partialThere: Bool) async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels), root = dir.appendingPathComponent("staging")
        let first = makeDownloader(fixture, root: root)
        first.start()
        await waitFor(first) { $0.phase == .ready }
        let path = "coreml-4b-am/dec.mlmodelc/weight.bin", url = first.readyFolder.appendingPathComponent(path)
        let content = sampleModels[path]!
        // the last two chunks can arrive together: .ready comes with the first, and the second still clears the partials
        if !retry { first.invalidate() }
        try (change < 0 ? content.dropLast() : content + Data("x".utf8)).write(to: url)
        if partialThere {
            let partial = root.appendingPathComponent(fixture.catalog.version + ".partial/" + path)
            try FileManager.default.createDirectory(at: partial.deletingLastPathComponent(), withIntermediateDirectories: true)
            try content.prefix(4).write(to: partial)
        }
        let before = fixture.site.requests.count
        let downloader: ModelDownloader
        if retry {
            downloader = first
            first.repair()
        } else {
            downloader = makeDownloader(fixture, root: root)
            downloader.start()
        }
        let state = await waitFor(downloader) { state in
            if case .failed = state.phase { return true }
            return state.phase == .ready && (try? Data(contentsOf: url)) == content
        }
        #expect(state.phase == .ready)
        let fetched = Set(fixture.site.requests.dropFirst(before)), chunks = fixture.chunks(path)
        #expect(fetched == (partialThere ? Set(chunks.dropFirst()) : change < 0 ? [chunks[2]] : []))
        #expect(readyManifest(downloader)[path] == ["\(content.count)", sha256Hex(content)])
    }

    /// A crash cut the last append of a .partial file in the middle of a chunk: a restart keeps the whole chunks before
    /// the cut, fetches the rest from the cut chunk on, and the file is whole.
    @Test func aPartialCutInsideAChunkResumesFromItsLastWholeChunk() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels), root = dir.appendingPathComponent("staging")
        let path = "q4b.gguf", partial = root.appendingPathComponent(fixture.catalog.version + ".partial/" + path)
        try FileManager.default.createDirectory(at: partial.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("GGUFvo".utf8).write(to: partial)  // chunk 0 whole, then 2 of chunk 1's 4 bytes
        let downloader = makeDownloader(fixture, root: root)
        downloader.start()
        await waitFor(downloader) { $0.phase == .ready }
        #expect(Set(fixture.site.requests).intersection(fixture.chunks(path)) == Set(fixture.chunks(path).dropFirst()))
        #expect(try Data(contentsOf: downloader.readyFolder.appendingPathComponent(path)) == sampleModels[path])
    }

    /// Every chunk checks out but the assembled file does not match the catalog's SHA-256: the download fails with
    /// fileMismatch, and the file never reaches the ready folder.
    @Test func aFileThatDoesNotMatchTheCatalogFails() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let good = try makeModelsFixture(dir, files: sampleModels), path = "q4b.gguf"
        let text = String(decoding: good.catalogData, as: UTF8.self)
            .replacingOccurrences(of: sha256Hex(sampleModels[path]!), with: sha256Hex(Data("other".utf8)))
        let data = Data(text.utf8)
        let fixture = ModelsFixture(files: sampleModels, catalogData: data, catalog: try ModelCatalog(data: data), base: good.base, site: good.site)
        let downloader = makeDownloader(fixture, root: dir.appendingPathComponent("staging"))
        downloader.start()
        let state = await waitFor(downloader) { if case .failed = $0.phase { return true } else { return false } }
        #expect(state.phase == .failed(.fileMismatch(path)))
        #expect(!FileManager.default.fileExists(atPath: downloader.readyFolder.appendingPathComponent(path).path))
    }

    /// A chunk that arrives damaged is fetched again, and no other chunk is.
    @Test func aCorruptChunkIsFetchedAgainAlone() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels)
        let damaged = fixture.chunks("coreml-4b-am/dec.mlmodelc/weight.bin")[1]
        fixture.site.lock.withLock { fixture.site.corruptOnce = [damaged] }
        let downloader = makeDownloader(fixture, root: dir.appendingPathComponent("staging"))
        downloader.start()
        await waitFor(downloader) { $0.phase == .ready }
        let requests = fixture.site.requests
        #expect(requests.filter { $0 == damaged }.count == 2)
        #expect(requests.count == Set(fixture.catalog.files.flatMap(\.chunks)).count + 1)
        #expect(try Data(contentsOf: downloader.readyFolder.appendingPathComponent("coreml-4b-am/dec.mlmodelc/weight.bin")) == sampleModels["coreml-4b-am/dec.mlmodelc/weight.bin"])
    }

    /// A pause holds through the network coming back, a due retry and a relaunch; only resume() continues.
    @Test func aPauseStaysPausedUntilResume() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels), root = dir.appendingPathComponent("staging")
        fixture.site.lock.withLock { fixture.site.held = Set(fixture.catalog.files.flatMap(\.chunks)) }
        let backoff = ManualBackoff(), first = makeDownloader(fixture, root: root, backoff: backoff)
        first.start()
        await waitFor(first) { _ in fixture.site.requests.count == 3 }
        first.pause()
        first.networkChanged(.offline)
        first.networkChanged(.wifi)
        backoff.fire()
        #expect(first.snapshot.phase == .paused)
        #expect(fixture.site.requests.count == 3)
        first.invalidate()
        fixture.site.lock.withLock { fixture.site.held = [] }

        let second = makeDownloader(fixture, root: root, backoff: backoff)
        second.start()
        await waitFor(second) { $0.phase == .paused }
        #expect(fixture.site.requests.count == 3)
        second.resume()
        await waitFor(second) { $0.phase == .ready }
    }

    /// Offline, retries back off (1 s, then longer); when the network returns the download continues at once.
    @Test func aLostNetworkBacksOffAndContinuesWhenItReturns() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels)
        fixture.site.lock.withLock { fixture.site.offline = true }
        let backoff = ManualBackoff(), downloader = makeDownloader(fixture, root: dir.appendingPathComponent("staging"), concurrency: 1, backoff: backoff)
        downloader.start()
        await waitFor(downloader) { $0.phase == .waitingForNetwork && backoff.delays.count == 1 }
        backoff.fire()
        await waitFor(downloader) { _ in backoff.delays.count == 2 }
        #expect(backoff.delays == [1, 2])
        fixture.site.lock.withLock { fixture.site.offline = false }
        downloader.networkChanged(.offline)
        downloader.networkChanged(.wifi)
        await waitFor(downloader) { $0.phase == .ready }
        #expect(backoff.delays.count == 2)
    }

    /// Opt-in failover: when `autoFailoverMirrors` is enabled, an unreachable host falls back to its mirror.
    @Test func anUnreachableHostFallsBackToItsMirror() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels)
        fixture.site.lock.withLock { fixture.site.offline = true }
        let (mirrorBase, mirror) = ChunkServer.open(fixture.site.objects)
        let backoff = ManualBackoff()
        let downloader = makeDownloader(fixture, root: dir.appendingPathComponent("staging"), concurrency: 1, backoff: backoff,
                                        mirrors: [mirrorBase], autoFailoverMirrors: true)
        downloader.start()
        await waitFor(downloader) { $0.phase == .waitingForNetwork && backoff.delays.count == 1 }
        backoff.fire()
        await waitFor(downloader) { $0.phase == .ready }
        #expect(fixture.site.requests.count == 1)
        #expect(Set(mirror.requests) == Set(fixture.catalog.files.flatMap(\.chunks)))
    }

    /// Two transfers that fail together move on to the mirror once when `autoFailoverMirrors` is enabled.
    @Test func transfersThatFailTogetherMoveOnOnce() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels)
        fixture.site.lock.withLock { fixture.site.offline = true }
        let (mirrorBase, mirror) = ChunkServer.open(fixture.site.objects)
        let backoff = ManualBackoff()
        let downloader = makeDownloader(fixture, root: dir.appendingPathComponent("staging"), concurrency: 2, backoff: backoff,
                                        mirrors: [mirrorBase], autoFailoverMirrors: true)
        downloader.start()
        await waitFor(downloader) { _ in fixture.site.requests.count == 2 && downloader.queue.sync { downloader.inflight.isEmpty } }
        backoff.fire()
        await waitFor(downloader) { $0.phase == .ready }
        #expect(fixture.site.requests.count == 2)
        #expect(Set(mirror.requests) == Set(fixture.catalog.files.flatMap(\.chunks)))
    }

    /// With opt-in failover, a background stall moves to the mirror and the next launch resumes there.
    @Test func aHostThatNeverAnswersFallsBackToItsMirror() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels), all = Set(fixture.catalog.files.flatMap(\.chunks))
        fixture.site.lock.withLock { fixture.site.held = all }
        let (mirrorBase, mirror) = ChunkServer.open(fixture.site.objects)
        mirror.lock.withLock { mirror.held = all }
        let root = dir.appendingPathComponent("staging")
        let first = makeDownloader(fixture, root: root, concurrency: 1, mirrors: [mirrorBase], autoFailoverMirrors: true)
        first.start()
        await waitFor(first) { _ in fixture.site.requests.count == 1 }
        for _ in 0..<3 { first.queue.sync { first.checkStall() } }
        #expect(mirror.requests.isEmpty)
        first.queue.sync { first.checkStall() }
        await waitFor(first) { _ in mirror.requests.count == 1 }
        first.invalidate()

        mirror.lock.withLock { mirror.held = [] }
        let second = makeDownloader(fixture, root: root, concurrency: 1, mirrors: [mirrorBase], autoFailoverMirrors: true)
        second.start()
        await waitFor(second) { $0.phase == .ready }
        #expect(fixture.site.requests.count == 1)
    }

    /// Default behavior: never silently redirect to a mirror on failure or stall.
    @Test func defaultDownloaderNeverAutoSwitchesToMirror() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels)
        fixture.site.lock.withLock { fixture.site.offline = true }
        let (mirrorBase, mirror) = ChunkServer.open(fixture.site.objects)
        let backoff = ManualBackoff()
        let downloader = makeDownloader(fixture, root: dir.appendingPathComponent("staging"), concurrency: 1, backoff: backoff,
                                        mirrors: [mirrorBase])
        #expect(downloader.autoFailoverMirrors == false)
        downloader.start()
        await waitFor(downloader) { $0.phase == .waitingForNetwork && backoff.delays.count == 1 }
        backoff.fire()
        await waitFor(downloader) { _ in fixture.site.requests.count == 2 }
        #expect(mirror.requests.isEmpty, "Default downloader must never silently switch to mirror")
    }

    /// Per-model downloads must fetch ONLY the requested model, preserve previously installed parts in manifest.json,
    /// and delete ONLY the specified parts.
    @Test func downloadPartsFetchesOnlyRequestedModelAndPreservesPreviousParts() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        var files = sampleModels
        files["coreai-08b/model.bin"] = Data("08bweight".utf8)
        let fixture = try makeModelsFixture(dir, files: files)
        let downloader = makeDownloader(fixture, root: dir.appendingPathComponent("staging"))
        defer { downloader.invalidate() }

        let state06 = downloader.downloadParts(["qasr06am"])
        #expect(state06?.activeParts == ["qasr06am"])
        #expect(state06?.phase == .downloading)
        await waitFor(downloader) { $0.phase == .ready }
        #expect(downloader.isPartReadyOnDisk("qasr06am"))
        #expect(!downloader.isPartReadyOnDisk("coreai-08b"))
        #expect(!downloader.isPartReadyOnDisk("coreml-4b-am"))
        #expect(downloader.snapshot.activeParts == ["qasr06am"])

        let state08 = downloader.downloadParts(["coreai-08b"])
        #expect(state08?.activeParts == ["coreai-08b"])
        #expect(state08?.phase == .downloading)
        await waitFor(downloader) { $0.phase == .ready }
        #expect(downloader.isPartReadyOnDisk("qasr06am"), "Previously installed 0.6B must be preserved")
        #expect(downloader.isPartReadyOnDisk("coreai-08b"))
        #expect(!downloader.isPartReadyOnDisk("coreml-4b-am"))
        let manifestBoth = try #require(ModelCatalog.listed(downloader.readyFolder))
        #expect(manifestBoth.keys.contains { $0.hasPrefix("qasr06am/") })
        #expect(manifestBoth.keys.contains { $0.hasPrefix("coreai-08b/") })
        #expect(!manifestBoth.keys.contains { $0.hasPrefix("coreml-4b-am/") })

        downloader.deleteParts(["coreai-08b"])
        #expect(!downloader.isPartReadyOnDisk("coreai-08b"))
        #expect(downloader.isPartReadyOnDisk("qasr06am"), "Deleting 0.8B must leave 0.6B intact")
        let manifestAfterDelete = try #require(ModelCatalog.listed(downloader.readyFolder))
        #expect(manifestAfterDelete.keys.contains { $0.hasPrefix("qasr06am/") })
        #expect(!manifestAfterDelete.keys.contains { $0.hasPrefix("coreai-08b/") })
    }

    /// Explicit manual selection switches cleanly to the chosen mirror and completes.
    @Test func manualSelectSourceSwitchesToMirror() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels)
        fixture.site.lock.withLock { fixture.site.offline = true }
        let (mirrorBase, mirror) = ChunkServer.open(fixture.site.objects)
        let backoff = ManualBackoff()
        let downloader = makeDownloader(fixture, root: dir.appendingPathComponent("staging"), concurrency: 1, backoff: backoff,
                                        mirrors: [mirrorBase])
        downloader.selectSource(index: 1)
        downloader.start()
        await waitFor(downloader) { $0.phase == .ready }
        #expect(fixture.site.requests.isEmpty)
        #expect(Set(mirror.requests) == Set(fixture.catalog.files.flatMap(\.chunks)))
    }

    /// A build that downloads from Hugging Face gets hf-mirror.com as its mirror, same path; any other host gets none.
    @Test func onlyAHuggingFaceBaseHasAMirror() {
        let base = URL(string: "https://huggingface.co/someone/models/resolve/0123abcd")!
        #expect(ModelDownloader.mirrors(of: base) == [URL(string: "https://hf-mirror.com/someone/models/resolve/0123abcd")!])
        #expect(ModelDownloader.mirrors(of: URL(string: "https://github.com/someone/models/releases/download/v2")!) == [])
        #expect(ModelDownloader.mirrors(of: URL(string: "https://huggingface.co.example.com/x")!) == [])
    }

    /// A relaunch while a chunk still transfers in the background, and a network change before the session has listed
    /// its tasks: nothing is scheduled until adoption, so that transfer is neither fetched again nor cancelled, and only
    /// the free slots fill.
    @Test func aNetworkChangeBeforeAdoptionNeitherDuplicatesNorCancelsATransfer() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels)
        fixture.site.lock.withLock { fixture.site.held = Set(fixture.catalog.files.flatMap(\.chunks)) }
        let downloader = makeDownloader(fixture, root: dir.appendingPathComponent("staging"))
        defer { downloader.invalidate() }
        final class Listing: @unchecked Sendable {
            let lock = NSLock()
            var deliver: (@Sendable ([URLSessionTask]) -> Void)?
        }
        let listing = Listing()
        downloader.listTasks = { _, deliver in listing.lock.withLock { listing.deliver = deliver } }
        downloader.start()
        await waitFor(downloader) { _ in listing.lock.withLock { listing.deliver != nil } }
        let chunk = try #require(fixture.catalog.files.flatMap(\.chunks).first)  // the first one a schedule would fetch
        let running = downloader.session.downloadTask(with: fixture.base.appendingPathComponent(chunk))
        running.taskDescription = chunk
        running.resume()
        await waitFor(downloader) { _ in fixture.site.requests.contains(chunk) }
        downloader.networkChanged(.wifi)
        _ = downloader.snapshot  // the change has run
        let deliver = try #require(listing.lock.withLock { listing.deliver })
        deliver([running])
        await waitFor(downloader) { _ in fixture.site.requests.count >= 3 }
        try await Task.sleep(for: .milliseconds(50))
        #expect(fixture.site.requests.count == 3 && fixture.site.requests.filter { $0 == chunk }.count == 1, "\(fixture.site.requests)")
        #expect(running.state == .running)
    }

    /// In front, chunks come through the fast session; when the app leaves, the ones on their way start again in the
    /// background session, and a chunk already verified is not fetched twice.
    @Test func theAppInFrontDownloadsInTheForegroundSession() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels), all = Set(fixture.catalog.files.flatMap(\.chunks))
        let last = try #require(fixture.catalog.files.flatMap(\.chunks).last)
        fixture.site.lock.withLock { fixture.site.held = [last] }
        func configuration(_ session: String) -> URLSessionConfiguration {
            let c = URLSessionConfiguration.ephemeral
            c.protocolClasses = [ChunkServer.self]
            c.httpAdditionalHeaders = ["Session": session]
            return c
        }
        let downloader = ModelDownloader(catalog: fixture.catalog, baseURL: fixture.base, root: dir.appendingPathComponent("staging"),
                                         configuration: configuration("background"), foreground: configuration("front"), reserveBytes: 0,
                                         freeBytes: { _ in .max })
        defer { downloader.invalidate() }
        let sessions = { fixture.site.lock.withLock { fixture.site.sessions } }
        downloader.setForeground(true)
        downloader.start()
        await waitFor(downloader) { _ in fixture.site.requests.count == all.count && downloader.queue.sync { downloader.inflight.count == 1 } }
        #expect(sessions() == Array(repeating: "front", count: all.count))
        fixture.site.lock.withLock { fixture.site.held = [] }
        downloader.setForeground(false)
        await waitFor(downloader) { $0.phase == .ready }
        #expect(sessions().dropFirst(all.count) == ["background"] && fixture.site.requests.last == last)
        for (path, content) in sampleModels {
            #expect(try Data(contentsOf: downloader.readyFolder.appendingPathComponent(path)) == content, "\(path)")
        }
    }

    /// On cellular nothing is fetched until the user allows it; then requests may use cellular.
    @Test func cellularIsRefusedUntilTheUserAllowsIt() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels)
        let downloader = makeDownloader(fixture, root: dir.appendingPathComponent("staging"))
        downloader.networkChanged(.cellular)
        downloader.start()
        await waitFor(downloader) { $0.phase == .waitingForWiFi }
        #expect(fixture.site.requests.isEmpty)
        downloader.allowCellular(true)
        await waitFor(downloader) { $0.phase == .ready }
        #expect(fixture.site.lock.withLock { fixture.site.cellularAllowed }.allSatisfy { $0 })
    }

    /// A catalog path that leaves the staging folder is refused when parsed, and a symlink planted on disk is refused
    /// before anything is written through it.
    @Test func pathsThatLeaveTheFolderAreRefused() async throws {
        for path in ["../x", "/abs", "qasr06am/../../x", "qasr06am//x", "qasr06am/.hidden", "manifest.json"] {
            let catalog = #"{"version":1,"chunkBytes":4,"files":{"\#(path)":{"bytes":0,"sha256":"\#(sha256Hex(Data()))","chunks":[]}}}"#
            #expect(throws: DownloadFailure.unsafePath(path), "\(path)") { try ModelCatalog(data: Data(catalog.utf8)) }
        }
        let dir = scratchDirectory(), outside = dir.appendingPathComponent("outside")
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels), root = dir.appendingPathComponent("staging")
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: root.appendingPathComponent(fixture.catalog.version + ".partial"), withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent(fixture.catalog.version + ".partial/qasr06am"), withDestinationURL: outside)
        let downloader = makeDownloader(fixture, root: root)
        downloader.start()
        let state = await waitFor(downloader) { if case .failed = $0.phase { return true } else { return false } }
        #expect(state.phase == .failed(.unsafePath("qasr06am/empty.txt")))
        #expect(try FileManager.default.contentsOfDirectory(atPath: outside.path).isEmpty)
    }

    /// Too little room (the download, a chunk per transfer and the reserve) stops before any transfer and names the
    /// shortfall; after space is freed, resume() continues.
    @Test func tooLittleSpaceStopsBeforeAnyTransfer() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels)
        final class Space: @unchecked Sendable { var bytes: Int64 = 40 }
        let space = Space(), downloader = makeDownloader(fixture, root: dir.appendingPathComponent("staging"), freeBytes: { _ in space.bytes })
        downloader.start()
        let state = await waitFor(downloader) { if case .failed = $0.phase { return true } else { return false } }
        #expect(state.phase == .failed(.insufficientSpace(neededBytes: 37 + 3 * 4, availableBytes: 40)))
        #expect(fixture.site.requests.isEmpty)
        space.bytes = 1 << 30
        downloader.resume()
        await waitFor(downloader) { $0.phase == .ready }
    }

    /// The room asked for before a download covers what each model takes when it compiles, with 2 GB left; one that is
    /// there took its part already, so its compile does not stop the rest of the download.
    @Test func theReserveCoversTheCompile() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try makeModelsFixture(dir, files: sampleModels)
        func shortfall(_ catalog: ModelCatalog) -> Int64 {
            ModelDownloader(catalog: catalog, baseURL: fixture.base, root: dir.appendingPathComponent("staging"), configuration: .ephemeral,
                            maximumConcurrentChunks: 0, freeBytes: { _ in 0 }).shortfall
        }
        #expect(shortfall(fixture.catalog) == 37 + (3200 + 3400 + 2048) << 20)
        #expect(shortfall(fixture.catalog.recognitionOnly) == 16 + (3200 + 2048) << 20)
        #expect(ModelDownloader.defaultReserveBytes(["coreml-4b-am", "q4b.gguf"]) == (3400 + 2048) << 20)
        #expect(ModelDownloader.defaultReserveBytes(["coreai-08b"]) == (800 + 2048) << 20)

        final class Space: @unchecked Sendable { var bytes: Int64 = (3200 + 3400 + 2048) << 20 + 64 }
        let space = Space(), configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [ChunkServer.self]
        fixture.site.lock.withLock { fixture.site.held = Set(fixture.chunks("coreml-4b-am/dec.mlmodelc/weight.bin")) }
        let downloader = ModelDownloader(catalog: fixture.catalog, baseURL: fixture.base, root: dir.appendingPathComponent("staging"),
                                         configuration: configuration, freeBytes: { _ in space.bytes })
        downloader.start()
        await waitFor(downloader) { $0.readyParts.contains("qasr06am") }
        space.bytes -= 3200 << 20  // it compiled
        fixture.site.lock.withLock { fixture.site.held = [] }
        downloader.pause()
        await waitFor(downloader) { $0.phase == .paused }
        downloader.resume()
        await waitFor(downloader) { $0.phase == .ready }
    }

    /// A new catalog fetches only the files that changed: the others come from the previous version's ready folder. Once
    /// it is ready, the folders of other versions are removed.
    @Test func anUpgradeReusesUnchangedFilesAndDropsOtherVersions() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let root = dir.appendingPathComponent("staging")
        let old = try makeModelsFixture(dir.appendingPathComponent("old"), files: sampleModels)
        let first = makeDownloader(old, root: root)
        first.start()
        await waitFor(first) { $0.phase == .ready }
        let stale = root.appendingPathComponent(String(repeating: "0", count: 64))
        try FileManager.default.createDirectory(at: stale, withIntermediateDirectories: true)

        var changed = sampleModels
        changed["q4b.gguf"] = Data("GGUFvocab2".utf8)
        let new = try makeModelsFixture(dir.appendingPathComponent("new"), files: changed)
        let second = makeDownloader(new, root: root)
        second.start()
        await waitFor(second) { $0.phase == .ready }
        #expect(Set(new.site.requests) == Set(new.chunks("q4b.gguf")))
        #expect(try Data(contentsOf: second.readyFolder.appendingPathComponent("q4b.gguf")) == changed["q4b.gguf"])
        #expect(!FileManager.default.fileExists(atPath: first.readyFolder.path))
        #expect(!FileManager.default.fileExists(atPath: stale.path))
    }
}

#if canImport(VoxtLocal)
@testable import VoxtLocal

extension ModelDownloaderTests {
    /// The ready folder is what LocalInstall takes: its manifest.json reads as today's Models manifest, and the
    /// downloaded ASR package installs and passes the checks a package from the Files app passes.
    @Test func theReadyFolderInstallsThroughLocalInstall() async throws {
        let dir = scratchDirectory(), package = dir.appendingPathComponent("package")
        defer { try? FileManager.default.removeItem(at: dir) }
        try makeSplitPackage(package)
        // a release's models have a weight file in every weights/ folder; a catalog lists files, not empty folders
        for model in ["enc.mlmodelc", "dec_0-14.mlmodelc"] {
            try Data([7]).write(to: package.appendingPathComponent("qasr06am/\(model)/weights/weight.bin"))
        }
        var files: [String: Data] = [:]
        for path in try FileManager.default.subpathsOfDirectory(atPath: package.path) where path != "manifest.json" {
            var isFolder: ObjCBool = false
            if FileManager.default.fileExists(atPath: package.appendingPathComponent(path).path, isDirectory: &isFolder), !isFolder.boolValue {
                files[path] = try Data(contentsOf: package.appendingPathComponent(path))
            }
        }
        let fixture = try makeModelsFixture(dir, files: files), downloader = makeDownloader(fixture, root: dir.appendingPathComponent("staging"))
        downloader.start()
        await waitFor(downloader) { $0.phase == .ready }
        let listed = try #require(try LocalInstall.manifest(downloader.readyFolder))
        #expect(listed.mapValues { "\($0.0) \($0.1)" } == files.mapValues { "\($0.count) \(sha256Hex($0))" })
        let models = dir.appendingPathComponent("Models")
        #expect(try LocalInstall.prepare(from: downloader.readyFolder, to: models).isEmpty)
        #expect(LocalInstall.problem(models, [LocalInstall.asr]) == nil)
    }

    /// An install that ended halfway (the app was closed) has moved files into Models that its manifest does not list yet,
    /// of a new model or of a new version of one: the next launch fetches only what neither folder has.
    @Test(arguments: [false, true]) func anInstallCutShortIsNotDownloadedAgain(replaces: Bool) async throws {
        let dir = scratchDirectory(), models = dir.appendingPathComponent("Models"), root = dir.appendingPathComponent("staging")
        defer { try? FileManager.default.removeItem(at: dir) }
        let moved = "coreml-4b-am/a.bin", lost = "coreml-4b-am/b.bin", old = Data("an old one".utf8)
        try FileManager.default.createDirectory(at: models.appendingPathComponent("coreml-4b-am"), withIntermediateDirectories: true)
        var listed: [String: [Any]] = ["qasr06am/vocab.bin": [3, "00"]]
        if replaces {
            try old.write(to: models.appendingPathComponent(moved))
            listed[moved] = [old.count, sha256Hex(old)]
        }
        try JSONSerialization.data(withJSONObject: listed).write(to: models.appendingPathComponent("manifest.json"))
        let fixture = try makeModelsFixture(dir, files: [moved: Data("moved in".utf8), lost: Data("not moved yet".utf8)])
        let first = makeDownloader(fixture, root: root, reuseFolders: [models])
        first.start()
        await waitFor(first) { $0.phase == .ready }
        try FileManager.default.removeItem(at: first.readyFolder.appendingPathComponent(lost))
        #expect(try LocalInstall.prepare(from: first.readyFolder, to: models, keepSource: true) == [lost])
        let before = fixture.site.requests.count

        let second = makeDownloader(fixture, root: root, reuseFolders: [models])
        second.start()
        await waitFor(second) { $0.phase == .ready }
        #expect(Set(fixture.site.requests.dropFirst(before)) == Set(fixture.chunks(lost)))
        #expect(try LocalInstall.prepare(from: second.readyFolder, to: models, keepSource: true).isEmpty)
        #expect(try Data(contentsOf: models.appendingPathComponent(moved)) == fixture.files[moved])
    }
}
#endif
