import Foundation

/// M3: the last gaps between dictations, in seconds from one dictation's end to the next one's, kept in the app
/// group's UserDefaults. Times only, nothing of what was said.
/// shortcut: end to end, so each gap also holds the next take's length (seconds against minutes of idle); measure from
/// the take's start if takes get long.
struct IdleGaps: @unchecked Sendable {
    static let keep = 20, enough = 5
    let defaults: UserDefaults

    var gaps: [Double] { defaults.array(forKey: "localIdleGaps") as? [Double] ?? [] }

    func record(_ at: Date) {
        let t = at.timeIntervalSince1970, last = defaults.double(forKey: "localIdleLastEnd")
        if last > 0, t > last { defaults.set(Array((gaps + [t - last]).suffix(Self.keep)), forKey: "localIdleGaps") }
        defaults.set(t, forKey: "localIdleLastEnd")
    }

    /// The idle time before the 4B goes. With fewer than `enough` gaps: `base`. When most gaps (the 75th percentile)
    /// end within base + margin, the owner is usually back just after the release would land: hold until that gap
    /// plus the margin, never less than base, at most cap. Longer gaps: the 4B would be loaded again anyway, so let
    /// go at floor.
    static func seconds(base: Double, gaps: [Double], floor: Double, cap: Double, margin: Double) -> Double {
        guard gaps.count >= enough else { return base }
        let usual = gaps.sorted()[gaps.count * 3 / 4]
        return usual <= base + margin ? min(cap, max(base, usual + margin)) : floor
    }
}
