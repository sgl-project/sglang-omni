import AppKit
@testable import VoxtNewHelper
import VoxtNewHelperKit
import XCTest

final class PasteClipboardTests: XCTestCase {
    /// A second paste can start before the first restore runs. Neither transcript should become the user's clipboard.
    @MainActor func testOverlappingPastesRestoreOriginalCopy() async {
        let board = NSPasteboard.withUniqueName()
        defer { board.releaseGlobally() }
        board.setString("original", forType: .string)
        let clipboard = PasteClipboard(board)
        let restores = PendingRestores()
        let gate = AsyncStream<Void>.makeStream()
        let first = clipboard.write("first", restore: true)
        let pending = clipboard.schedule(first, in: restores) {
            for await _ in gate.stream {}
        }
        XCTAssertEqual(board.string(forType: .string), "first")
        let second = clipboard.write("second", restore: true)
        gate.continuation.finish()
        await pending.value
        XCTAssertEqual(board.string(forType: .string), "second")
        XCTAssertTrue(clipboard.restore(second))
        XCTAssertEqual(board.string(forType: .string), "original")
    }

    /// Shutdown can run immediately after the reply. The delayed task must leave the next copy alone.
    @MainActor func testExitBeforeRestoreDelay() async {
        let board = NSPasteboard.withUniqueName()
        defer { board.releaseGlobally() }
        board.setString("original", forType: .string)
        let clipboard = PasteClipboard(board)
        let restores = PendingRestores()
        let gate = AsyncStream<Void>.makeStream()
        let count = clipboard.write("dictated", restore: true)
        let pending = clipboard.schedule(count, in: restores) {
            for await _ in gate.stream {}
        }
        restores.finish(within: 0)
        XCTAssertEqual(board.string(forType: .string), "original")
        board.clearContents()
        board.setString("new copy", forType: .string)
        gate.continuation.finish()
        await pending.value
        XCTAssertEqual(board.string(forType: .string), "new copy")
    }

    /// Rewrite reads the copied picture without disturbing a delayed editor read.
    @MainActor func testPictureDuringPendingPaste() async throws {
        let board = NSPasteboard.withUniqueName()
        defer { board.releaseGlobally() }
        let clipboard = PasteClipboard(board)
        let bitmap = try XCTUnwrap(NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 2, pixelsHigh: 2,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
            bytesPerRow: 0, bitsPerPixel: 0))
        let png = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
        board.setData(png, forType: .png)
        let original = await ClipboardImage.read(ClipboardImageParams(), from: clipboard)
        XCTAssertNotNil(original.jpeg)
        let count = clipboard.write("dictation", restore: true)
        let picture = await ClipboardImage.read(ClipboardImageParams(), from: clipboard)
        XCTAssertEqual(picture.jpeg, original.jpeg)
        XCTAssertEqual(board.string(forType: .string), "dictation")
        XCTAssertEqual(board.changeCount, count)

        board.clearContents()
        board.setString("new copy", forType: .string)
        let newer = await ClipboardImage.read(ClipboardImageParams(), from: clipboard)
        XCTAssertNil(newer.jpeg)
        XCTAssertFalse(clipboard.restore(count))
        XCTAssertEqual(board.string(forType: .string), "new copy")

        // Finder also advertises a file name as text. The file takes precedence.
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".png")
        try png.write(to: file)
        defer { try? FileManager.default.removeItem(at: file) }
        board.clearContents()
        let item = NSPasteboardItem()
        item.setString(file.absoluteString, forType: .fileURL)
        item.setString(file.lastPathComponent, forType: .string)
        XCTAssertTrue(board.writeObjects([item]))
        let next = clipboard.write("next", restore: true)
        let copiedFile = await ClipboardImage.read(ClipboardImageParams(), from: clipboard)
        XCTAssertEqual(copiedFile.jpeg, original.jpeg)
        XCTAssertTrue(clipboard.restore(next))
    }

    @MainActor func testUnreadableFileFallsBackToSameItemTIFF() async throws {
        let board = NSPasteboard.withUniqueName()
        defer { board.releaseGlobally() }
        let bitmap = try XCTUnwrap(NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 3, pixelsHigh: 5,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
            bytesPerRow: 0, bitsPerPixel: 0))
        let tiff = try XCTUnwrap(bitmap.representation(using: .tiff, properties: [:]))
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".tiff")
        try tiff.write(to: file)
        try FileManager.default.setAttributes([.posixPermissions: 0], ofItemAtPath: file.path)
        defer { try? FileManager.default.removeItem(at: file) }
        XCTAssertThrowsError(try Data(contentsOf: file), "the fixture must really be unreadable")

        let item = NSPasteboardItem()
        item.setString(file.absoluteString, forType: .fileURL)
        item.setData(tiff, forType: .tiff)
        XCTAssertTrue(board.writeObjects([item]))
        let clipboard = PasteClipboard(board)
        let result = await ClipboardImage.read(ClipboardImageParams(), from: clipboard)
        XCTAssertNotNil(result.jpeg, "an unreadable image file falls back to the same item's TIFF")

        board.clearContents()
        let textual = NSPasteboardItem()
        textual.setString(file.absoluteString, forType: .fileURL)
        textual.setData(tiff, forType: .tiff)
        textual.setString("caption", forType: .string)
        XCTAssertTrue(board.writeObjects([textual]))
        let text = await ClipboardImage.read(ClipboardImageParams(), from: clipboard)
        XCTAssertNil(text.jpeg, "text on the clipboard keeps its text-only behavior")
    }

    @MainActor func testCopyDuringPendingRestoreWins() async {
        let board = NSPasteboard.withUniqueName()
        defer { board.releaseGlobally() }
        let clipboard = PasteClipboard(board)
        let count = clipboard.write("transcript", restore: true)
        board.clearContents()
        board.setString("new copy", forType: .string)
        XCTAssertFalse(clipboard.restore(count))
        XCTAssertEqual(board.string(forType: .string), "new copy")
    }
}
