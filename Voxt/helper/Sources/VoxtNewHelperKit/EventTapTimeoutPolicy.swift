import Foundation

// Re-enabling a CGEventTap immediately on every kCGEventTapDisabledByTimeout
// can freeze system-wide input: WindowServer blocks while waiting on a
// stalled tap, times it out, and the helper turns it back on in a tight
// loop (Voxt's #4836, after an in-place update left a stale helper alive).
// This policy spaces re-enables and opens a circuit after too many timeouts
// in a short window so the tap stays down until a full reinstall.

/// What to do after macOS disables the event tap.
public enum EventTapTimeoutAction: Equatable, Sendable {
    /// Re-enable the tap in the callback (userInput disables, or the first
    /// quiet timeout).
    case reenableNow
    /// Leave the tap disabled and re-enable after this many milliseconds.
    case reenableAfter(ms: Double)
    /// Leave the tap disabled; the owner should uninstall and retry later.
    case giveUp
}

/// Backoff and circuit breaker for tapDisabledByTimeout / tapDisabledByUserInput.
public struct EventTapTimeoutPolicy: Sendable {
    /// Timeouts counted toward the circuit, inside the current window.
    public private(set) var consecutiveTimeouts: Int = 0
    /// Monotonic ms when the current window started; 0 before the first timeout.
    public private(set) var windowStartMs: Double = 0
    /// How many timeouts in `windowMs` open the circuit.
    public var maxConsecutive: Int
    /// Window that consecutive timeouts are counted in.
    public var windowMs: Double
    /// First backoff after a timeout (doubles each time, capped).
    public var baseBackoffMs: Double
    /// Cap on the scheduled re-enable delay.
    public var maxBackoffMs: Double

    public init(
        maxConsecutive: Int = 5,
        windowMs: Double = 60_000,
        baseBackoffMs: Double = 250,
        maxBackoffMs: Double = 10_000
    ) {
        self.maxConsecutive = maxConsecutive
        self.windowMs = windowMs
        self.baseBackoffMs = baseBackoffMs
        self.maxBackoffMs = maxBackoffMs
    }

    /// Record a disable. `byTimeout` is true for kCGEventTapDisabledByTimeout;
    /// userInput disables still re-enable immediately and do not trip the circuit.
    public mutating func decide(nowMs: Double, byTimeout: Bool) -> EventTapTimeoutAction {
        if !byTimeout {
            return .reenableNow
        }
        // Zero is a valid nowMs, so the count, not windowStartMs, says a window started.
        if consecutiveTimeouts == 0 || nowMs - windowStartMs > windowMs {
            windowStartMs = nowMs
            consecutiveTimeouts = 0
        }
        consecutiveTimeouts += 1
        if consecutiveTimeouts >= maxConsecutive {
            return .giveUp
        }
        if consecutiveTimeouts == 1 {
            return .reenableNow
        }
        let shift = min(consecutiveTimeouts - 2, 5)
        let delay = min(baseBackoffMs * pow(2.0, Double(shift)), maxBackoffMs)
        return .reenableAfter(ms: delay)
    }

    /// Clear the window after a successful stretch with the tap enabled.
    public mutating func reset() {
        consecutiveTimeouts = 0
        windowStartMs = 0
    }
}
