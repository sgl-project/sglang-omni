import CoreGraphics
import Foundation

/// What another process holds down with the events that it posted: keys,
/// modifiers and the left mouse button. A process that was killed releases
/// nothing itself.
public struct HeldInput: Sendable {
    /// The events that change it.
    public static let watched: CGEventMask = [CGEventType.keyDown, .keyUp, .flagsChanged, .leftMouseDown, .leftMouseUp]
        .reduce(0) { $0 | 1 << CGEventMask($1.rawValue) }

    /// The key codes of a modifier, the left one first.
    private static let modifiers: [(flag: CGEventFlags, codes: [UInt16])] = [
        (.maskCommand, [55, 54]), (.maskShift, [56, 60]), (.maskAlternate, [58, 61]), (.maskControl, [59, 62]),
    ]

    /// What to release, and the modifiers that stay down because the user
    /// holds them.
    public struct Release: Equatable, Sendable {
        public var keys: [UInt16] = []
        public var button = false
        public var flags: CGEventFlags = []

        public var count: Int { keys.count + (button ? 1 : 0) }
    }

    private let pid: Int
    // The process's, in the order they went down.
    private var keys: [UInt16] = []
    private var button = false
    private var flags: CGEventFlags = []
    // Everybody else's, the user first of all.
    private var otherKeys: Set<UInt16> = []
    private var otherButton = false

    public init(pid: Int) { self.pid = pid }

    /// One event. source is the process that posted it, 0 for the keyboard
    /// and the mouse.
    public mutating func see(_ type: CGEventType, source: Int, keyCode: UInt16, flags: CGEventFlags) {
        // The user's next event without a modifier ends one that was only left over.
        self.flags = source == pid ? flags : self.flags.intersection(flags)
        switch type {
        case .keyDown: down(keyCode, source)
        case .keyUp: up(keyCode)
        case .leftMouseDown:
            if source == pid { button = true } else { otherButton = true }
        case .leftMouseUp:
            button = false
            otherButton = false
        case .flagsChanged where source != pid:
            guard let modifier = Self.modifiers.first(where: { $0.codes.contains(keyCode) }) else { return }
            if flags.contains(modifier.flag) { otherKeys.insert(keyCode) } else { otherKeys.remove(keyCode) }
        default: break
        }
    }

    private mutating func down(_ key: UInt16, _ source: Int) {
        if source != pid {
            otherKeys.insert(key)
        } else if !keys.contains(key) {
            keys.append(key)
        }
    }

    private mutating func up(_ key: UInt16) {
        keys.removeAll { $0 == key }
        otherKeys.remove(key)
    }

    /// What the process holds and nobody else does.
    public var release: Release {
        var release = Release(keys: keys.filter { !otherKeys.contains($0) }, button: button && !otherButton)
        // Note (Jiaxin Deng): macOS takes the modifiers of the last event for held, also without a key of their own.
        for modifier in Self.modifiers {
            if !otherKeys.isDisjoint(with: modifier.codes) {
                release.flags.insert(modifier.flag)
            } else if flags.contains(modifier.flag) {
                release.keys.append(modifier.codes[0])
            }
        }
        return release
    }
}
