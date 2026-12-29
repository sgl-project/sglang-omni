// hotkey.pause: while the app records a shortcut, its own shortcuts fire
// nothing (HotkeyTap asks the gate before the recognizer).

public struct HotkeyPauseParams: Codable, Equatable, Sendable {
    public var paused: Bool
    /// Orders the requests, which run on tasks of their own: one older
    /// than the last applied changes nothing.
    public var sequence: Int

    public init(paused: Bool, sequence: Int) {
        self.paused = paused
        self.sequence = sequence
    }
}

/// Whether the shortcuts are paused. A request to resume only starts a
/// turn: the owner ends it, once every key is up.
public struct HotkeyPause: Sendable {
    public private(set) var paused = false
    /// Counts the requests applied.
    public private(set) var turn = 0
    private var sequence = 0

    public init() {}

    /// Whether p applies. A resume leaves paused on: see resume(_:).
    public mutating func apply(_ p: HotkeyPauseParams) -> Bool {
        guard p.sequence > sequence else { return false }
        sequence = p.sequence
        guard p.paused || paused else { return false }
        paused = true
        turn += 1
        return true
    }

    public mutating func resume(_ turn: Int) {
        if turn == self.turn { paused = false }
    }
}
