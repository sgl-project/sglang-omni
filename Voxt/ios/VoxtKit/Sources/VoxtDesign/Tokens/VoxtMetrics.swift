import SwiftUI

/// Spacing steps aligned with desktop `Voxt/ui_tokens.go` (`sp1..sp8`),
/// plus iOS touch-target and horizontal gutter minimums.
public enum VoxtSpacing {
    /// 4 pt — micro gaps (badge padding, icon-to-label tight pairs).
    public static let sp1: CGFloat = 4
    /// 8 pt — tight intra-component spacing.
    public static let sp2: CGFloat = 8
    /// 12 pt — compact card padding, row spacing.
    public static let sp3: CGFloat = 12
    /// 16 pt — standard container padding and vertical rhythm.
    public static let sp4: CGFloat = 16
    /// 20 pt — horizontal page gutter.
    public static let sp5: CGFloat = 20
    /// 24 pt — section spacing.
    public static let sp6: CGFloat = 24
    /// 32 pt — generous breathing room around the hero voice stage.
    public static let sp8: CGFloat = 32

    /// Standard page horizontal margin.
    public static let gutter: CGFloat = sp5
    /// Minimum interactive tap target per Apple HIG.
    public static let touchTarget: CGFloat = 44
}

/// Corner radii tuned for iOS continuous curves (`RoundedRectangle(cornerRadius:style: .continuous)`).
public enum VoxtRadius {
    /// 6 pt — micro badges and tags.
    public static let micro: CGFloat = 6
    /// 10 pt — text fields, compact buttons, segmented inner items.
    public static let control: CGFloat = 10
    /// 12 pt — keyboard dock keys.
    public static let key: CGFloat = 12
    /// 14 pt — result cards, notice cards, composer panels.
    public static let card: CGFloat = 14
    /// 20 pt — sheets and prominent containers.
    public static let sheet: CGFloat = 20
    /// 999 pt — capsules and pill buttons.
    public static let pill: CGFloat = 999
}

/// Stroke widths for hairline dividers and crisp control outlines.
public enum VoxtBorder {
    /// 0.5 pt — subtle hairline dividers and translucent chrome strokes.
    public static let hairline: CGFloat = 0.5
    /// 1 pt — standard control outlines and focus rings.
    public static let standard: CGFloat = 1.0
    /// 1.5 pt — emphasized active/focused field outline.
    public static let focused: CGFloat = 1.5
}

/// Motion curves shared across `VoxtUI` and `VoxtKeyboard`.
/// Always respect `@Environment(\.accessibilityReduceMotion)` via `VoxtMotion.resolved`.
public enum VoxtMotion {
    /// Fast press/release feedback (0.12s ease-out).
    public static let press = Animation.easeOut(duration: 0.12)
    /// Audio level ring smoothing (0.10s ease-out).
    public static let level = Animation.easeOut(duration: 0.10)
    /// Segmented control thumb and micro-state transitions.
    public static let snappy = Animation.spring(response: 0.26, dampingFraction: 0.84)
    /// Stage transitions (idle <-> recording <-> processing).
    public static let stage = Animation.spring(response: 0.30, dampingFraction: 0.84)

    /// Returns `nil` when Reduce Motion is enabled, keeping state transitions instant.
    public static func resolved(_ animation: Animation, reduceMotion: Bool) -> Animation? {
        reduceMotion ? nil : animation
    }
}

public extension View {
    /// Centers content inside a comfortable readable column on iPad / regular-width
    /// viewports while spanning edge-to-edge on compact iPhones.
    func voxtReadableColumn(maxWidth: CGFloat = 680) -> some View {
        frame(maxWidth: maxWidth)
            .frame(maxWidth: .infinity)
    }
}
