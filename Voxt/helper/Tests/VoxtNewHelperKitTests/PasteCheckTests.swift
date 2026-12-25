import XCTest
@testable import VoxtNewHelperKit

/// textio.paste's check: a change in what both readings tell is an
/// insert; nothing to compare is unknown, never unchanged.
final class PasteCheckTests: XCTestCase {
    private let caret0 = TextRange(location: 0, length: 0)

    func testCompare() {
        let empty = FieldReading(length: 0, digest: PasteChecker.digest(""), selection: caret0)
        let typed = FieldReading(length: 2, digest: PasteChecker.digest("Hi"), selection: TextRange(location: 2, length: 0))
        XCTAssertEqual(PasteChecker.compare(empty, typed), .changed)
        XCTAssertEqual(PasteChecker.compare(empty, empty), .same)

        // A selection replaced by text of the same length: the value's digest.
        let ab = FieldReading(length: 2, digest: PasteChecker.digest("ab"), selection: TextRange(location: 0, length: 2))
        let cd = FieldReading(length: 2, digest: PasteChecker.digest("cd"), selection: TextRange(location: 0, length: 2))
        XCTAssertEqual(PasteChecker.compare(ab, cd), .changed)

        // A web editor with a caret and no value: the caret moves.
        let caret = FieldReading(length: nil, selection: TextRange(location: 5, length: 0))
        XCTAssertEqual(PasteChecker.compare(caret, FieldReading(length: nil, selection: TextRange(location: 9, length: 0))), .changed)
        XCTAssertEqual(PasteChecker.compare(caret, caret), .same)

        // A web area: only the caret's text marker.
        let page = FieldReading(length: nil, selection: nil, marker: 11)
        XCTAssertTrue(page.readable)
        XCTAssertEqual(PasteChecker.compare(page, FieldReading(length: nil, selection: nil, marker: 12)), .changed)
        XCTAssertEqual(PasteChecker.compare(page, page), .same, "a page that ignored ⌘V")
        XCTAssertEqual(page.state, FieldState(length: 0, selection: nil, marker: true))

        // Nothing to compare.
        let blank = FieldReading(length: nil, selection: nil)
        XCTAssertEqual(PasteChecker.compare(blank, blank), .unreadable)
        XCTAssertEqual(PasteChecker.compare(empty, nil), .unreadable, "the element is gone")
        XCTAssertEqual(PasteChecker.compare(FieldReading(length: 3, selection: nil), FieldReading(length: nil, selection: caret0)), .unreadable,
                       "no reading in common")
    }

    func testOutcome() {
        let empty = FieldReading(length: 0, selection: caret0)
        XCTAssertEqual(PasteChecker.outcome(sawChange: true, before: empty, last: empty, focusMoved: false), PasteCheck.inserted)
        XCTAssertEqual(PasteChecker.outcome(sawChange: false, before: empty, last: empty, focusMoved: false), PasteCheck.unchanged)
        XCTAssertEqual(PasteChecker.outcome(sawChange: false, before: empty, last: empty, focusMoved: true), PasteCheck.unknown,
                       "another element has the focus: the text may be there")
        XCTAssertEqual(PasteChecker.outcome(sawChange: false, before: FieldReading(length: nil, selection: nil), last: nil, focusMoved: false),
                       PasteCheck.unknown, "the element tells nothing")
    }

    /// A delayed editor read used to paste the previous clipboard after an early caret change or no AX reading.
    func testLatePasteboardRead() {
        let initial = FieldReading(length: 2, digest: PasteChecker.digest("ab"), selection: caret0, marker: 1)
        func restoreTime(_ after: FieldReading?, at elapsedMs: Double, verifyMs: Double = 1000) -> Double {
            elapsedMs + PasteChecker.restoreWaitMs(before: initial, after: after, elapsedMs: elapsedMs,
                                                 verifyMs: verifyMs, restoreDelayMs: 500)
        }

        var marker = initial
        marker.marker = 2
        XCTAssertEqual(PasteChecker.compare(initial, marker), .changed)
        XCTAssertEqual(restoreTime(marker, at: 25), 1000)
        let caret = FieldReading(length: nil, selection: TextRange(location: 1, length: 0))
        XCTAssertEqual(restoreTime(caret, at: 25), 1000)
        XCTAssertEqual(restoreTime(nil, at: 0), 1000)
        XCTAssertEqual(restoreTime(nil, at: 0, verifyMs: 0), 500)
        XCTAssertEqual(restoreTime(nil, at: 1000), 1500, "preserve the fallback delay after a full check")

        let replacement = FieldReading(length: 2, digest: PasteChecker.digest("cd"), selection: caret0)
        XCTAssertEqual(restoreTime(replacement, at: 25), 150)
        XCTAssertEqual(restoreTime(FieldReading(length: 4, selection: nil), at: 240), 240)
    }

    /// A task's words used to stay on the clipboard when the field ignored them, and the user's copy was lost.
    func testOnlyTheUsersWordsStayOnTheClipboard() {
        for check in [PasteCheck.unchanged, PasteCheck.unknown, PasteCheck.inserted, nil] {
            XCTAssertEqual(PasteChecker.keepsText(check, typing: false), check == PasteCheck.unchanged)
            XCTAssertFalse(PasteChecker.keepsText(check, typing: true))
        }
        // The user's copy comes back no sooner than after a dictation.
        let same = FieldReading(length: 2, digest: PasteChecker.digest("ab"), selection: caret0)
        func restoreTime(_ p: PasteParams) -> Double {
            let verify = Double(p.verifyMs ?? 0)
            return verify + PasteChecker.restoreWaitMs(before: same, after: same, elapsedMs: verify, verifyMs: verify,
                                                       restoreDelayMs: Double(p.restoreDelayMs ?? 500))
        }
        var dictation = PasteParams(typing: "hello", verifyMs: 1000)
        dictation.restoreDelayMs = nil
        XCTAssertEqual(restoreTime(PasteParams(typing: "hello", verifyMs: 500)), restoreTime(dictation))
    }

    func testState() {
        XCTAssertNil(FieldReading(length: nil, selection: nil).state)
        XCTAssertEqual(FieldReading(length: nil, selection: caret0).state, FieldState(length: 0, selection: caret0))
        XCTAssertEqual(FieldReading(length: 7, digest: 1, selection: nil).state, FieldState(length: 7, selection: nil))
    }

    /// textio.paste's targetPid: the app in front, or the process of the
    /// focused element when that is a non-activating panel of another app
    /// (Raycast, Tinycast: they take the keyboard without coming to the
    /// front, and ⌘V at the HID level goes to them).
    func testTargetReached() {
        XCTAssertTrue(PasteChecker.targetReached(812, front: 812, focusOwner: nil))
        XCTAssertTrue(PasteChecker.targetReached(900, front: 812, focusOwner: 900), "a panel over the app in front")
        XCTAssertFalse(PasteChecker.targetReached(900, front: 812, focusOwner: 812), "focus moved back to the app in front")
        XCTAssertFalse(PasteChecker.targetReached(900, front: 812, focusOwner: nil))
    }
}
