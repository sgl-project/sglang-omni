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
