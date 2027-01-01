// A paste's check (textio.paste's verifyMs): what the focused element
// showed before ⌘V and after it, and whether that changed. The reading
// itself is Accessibility's (the helper's TextIO); the rules are here,
// pure, so that they are tested.

/// One reading of the focused element: its value's length (UTF-16) and a
/// digest of the value, its selection, and a digest of its selected text
/// marker range (WebKit's and Chromium's caret, also on a web area that
/// has neither value nor selection); nil where Accessibility gave nothing.
public struct FieldReading: Equatable, Sendable {
    public var length: Int?
    public var digest: Int?
    public var selection: TextRange?
    public var marker: Int?

    public init(length: Int?, digest: Int? = nil, selection: TextRange?, marker: Int? = nil) {
        self.length = length
        self.digest = digest
        self.selection = selection
        self.marker = marker
    }

    /// The element tells something a paste would change.
    public var readable: Bool { length != nil || selection != nil || marker != nil }

    /// The reading as the result shows it (nil: nothing readable).
    public var state: FieldState? {
        readable ? FieldState(length: length ?? 0, selection: selection, marker: marker != nil ? true : nil) : nil
    }
}

public enum FieldChange: Equatable, Sendable {
    /// The element shows the paste (or something else typed meanwhile).
    case changed
    /// It reads as before.
    case same
    /// Nothing to compare: the element is gone or tells nothing.
    case unreadable
}

public enum PasteChecker {
    /// Whether after differs from before in what both could read: the
    /// value's length or digest, the selection, or the text marker (a caret
    /// moves after a paste even where the value is not readable, as in
    /// some web editors and on a web area).
    public static func compare(_ before: FieldReading, _ after: FieldReading?, includeCaret: Bool = true) -> FieldChange {
        guard before.readable, let after, after.readable else { return .unreadable }
        var compared = false
        if let a = before.length, let b = after.length {
            compared = true
            if a != b { return .changed }
        }
        if let a = before.digest, let b = after.digest {
            compared = true
            if a != b { return .changed }
        }
        if includeCaret, let a = before.selection, let b = after.selection {
            compared = true
            if a != b { return .changed }
        }
        if includeCaret, let a = before.marker, let b = after.marker {
            compared = true
            if a != b { return .changed }
        }
        return compared ? .same : .unreadable
    }

    /// The check's outcome at its end: inserted once a reading changed;
    /// unknown when nothing could be compared, or another element has the
    /// focus now (focusMoved); else unchanged.
    public static func outcome(sawChange: Bool, before: FieldReading, last: FieldReading?, focusMoved: Bool) -> String {
        if sawChange { return PasteCheck.inserted }
        if focusMoved || compare(before, last) == .unreadable { return PasteCheck.unknown }
        return PasteCheck.unchanged
    }

    /// The outcome where the element tells nothing: unchanged when no app
    /// asked for the text while it was on the clipboard, else unknown.
    public static func blindOutcome(asked: Bool, ours: Bool) -> String {
        asked || !ours ? PasteCheck.unknown : PasteCheck.unchanged
    }

    public static let minimumRestoreMs = 150.0

    /// A caret can move before the editor reads ⌘V. Only a value change allows early restoration.
    public static func restoreWaitMs(before: FieldReading, after: FieldReading?, elapsedMs: Double,
                                     verifyMs: Double, restoreDelayMs: Double) -> Double {
        if compare(before, after, includeCaret: false) == .changed { return max(0, minimumRestoreMs - elapsedMs) }
        return max(restoreDelayMs, verifyMs - elapsedMs)
    }

    /// The digest of a value (stable within the process).
    public static func digest(_ value: String) -> Int {
        var h = Hasher()
        h.combine(value)
        return h.finalize()
    }

    /// Whether ⌘V would reach target: it is the app in front, or it owns
    /// the focused element (a non-activating panel never comes to the front).
    public static func targetReached(_ target: Int, front: Int, focusOwner: Int?) -> Bool {
        target == front || target == focusOwner
    }
}
