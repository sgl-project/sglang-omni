#if canImport(VoxtLocal)
import Foundation
import Testing
@testable import VoxtLocal

@Suite struct EmbedTableTests {
    /// Two rows of three: 0.5 * [1, -2, 127] and 0.25 * [0, 4, -127].
    static let rows: [[Float16]] = [[0.5, -1, 63.5], [0, 1, -31.75]]

    static func q8() -> Data {
        var d = Data()
        for (scale, ints) in [(Float16(0.5), [Int8(1), -2, 127]), (0.25, [0, 4, -127])] {
            withUnsafeBytes(of: scale) { d.append(contentsOf: $0) }
            d.append(contentsOf: ints.map { UInt8(bitPattern: $0) })
        }
        return d
    }

    @Test func bothFilesGiveTheSameRows() throws {
        let dir = scratchDirectory()
        try Self.rows.flatMap { $0 }.withUnsafeBytes { try Data($0).write(to: dir.appendingPathComponent("embed.f16")) }
        let wide = try EmbedTable(dir, hidden: 3)
        #expect(wide.count == 2 && (0..<2).map(wide.row) == Self.rows)
        // The small file is read first, so the wide one may still lie there after an update.
        try Data([9]).write(to: dir.appendingPathComponent("embed.f16"))
        try Self.q8().write(to: dir.appendingPathComponent("embed.q8"))
        let small = try EmbedTable(dir, hidden: 3)
        #expect(small.count == 2 && (0..<2).map(small.row) == Self.rows)
    }

    @Test func aCutFileIsRefused() throws {
        let dir = scratchDirectory()
        #expect(throws: (any Error).self) { try EmbedTable(dir, hidden: 3) }
        for d in [Data(), Self.q8().dropLast()] {
            try d.write(to: dir.appendingPathComponent("embed.q8"))
            #expect(throws: (any Error).self) { try EmbedTable(dir, hidden: 3) }
        }
    }

    @Test func aFolderWithTheSmallTableIsReady() throws {
        let at = scratchDirectory().appendingPathComponent("coreml-4b-am")
        try FileManager.default.createDirectory(at: at.deletingLastPathComponent(), withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: CoreAIDecoderTests.folder, to: at)
        try FileManager.default.moveItem(at: at.appendingPathComponent("embed.f16"), to: at.appendingPathComponent("embed.q8"))
        CoreMLClean.$coreAI4B.withValue(true) { #expect(LocalInstall.check(at) == "ready") }
    }
}
#endif
