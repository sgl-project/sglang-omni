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

    /// The checks before a task's ⌘V take a while. What another app copied meanwhile must not be pasted.
    @MainActor func testHookSendsOnlyItsOwnText() async {
        let board = NSPasteboard.withUniqueName()
        defer { board.releaseGlobally() }
        let clipboard = PasteClipboard(board)
        for copied in [false, true] {
            board.clearContents()
            board.setString("original", forType: .string)
            let write = clipboard.writeChecked("typed", restore: true)
            let hook = PasteHook(goOn: { true }, post: { ours in
                if copied {
                    onMainSync {
                        clipboard.board.clearContents()
                        clipboard.board.setString("private", forType: .string)
                    }
                }
                return ours()
            })
            let refused = await hook.send(write.count, wrote: write.wrote, from: clipboard, start: 0)
            XCTAssertEqual(refused?.posted, copied ? false : nil)
            XCTAssertEqual(board.string(forType: .string), copied ? "private" : "typed")
        }
    }

    /// A stopped act can still run while the next one pastes.
    @MainActor func testStoppedPasteLeavesTheClipboardAlone() async {
        let board = NSPasteboard.withUniqueName()
        defer { board.releaseGlobally() }
        board.setString("original", forType: .string)
        let clipboard = PasteClipboard(board)
        let next = clipboard.write("next", restore: true)
        let write = clipboard.writeChecked("stopped", restore: true, goOn: { false })
        let hook = PasteHook(goOn: { false }, post: { _ in XCTFail("posted"); return true })
        let refused = await hook.send(write.count, wrote: write.wrote, from: clipboard, start: 0)
        XCTAssertEqual(refused?.posted, false)
        XCTAssertEqual(board.string(forType: .string), "next")
        XCTAssertTrue(clipboard.restore(next))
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
