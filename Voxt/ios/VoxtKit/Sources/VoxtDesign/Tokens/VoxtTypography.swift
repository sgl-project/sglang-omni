import SwiftUI

/// Dynamic-Type-scaling typography scale for Voxt iOS.
///
/// Uses the system SF Pro hierarchy so Chinese, Japanese, Korean, and Latin render
/// natively at every Accessibility size, with tight negative tracking on titles
/// and tabular digits for timers and durations.
public enum VoxtTextRole: Sendable {
    /// Large page headline (28 pt semibold, tight tracking).
    case display
    /// Navigation / sheet title (20 pt semibold, tight tracking).
    case pageTitle
    /// Section heading (13 pt semibold, uppercase-free quiet label).
    case sectionHeader
    /// Card or result title (17 pt semibold).
    case cardTitle
    /// Primary reading text (16 pt regular).
    case body
    /// Secondary instructions, hints, button labels (15 pt regular/medium).
    case callout
    /// Footnotes, banners, inline warnings (13 pt regular).
    case footnote
    /// Metadata, timestamps, relative dates (12 pt medium, tabular digits).
    case caption
    /// Monospace data only: API URLs, model ids, raw technical error details (13 pt mono).
    case mono

    public var font: Font {
        switch self {
        case .display:
            return .system(.title, design: .default).weight(.semibold)
        case .pageTitle:
            return .system(.title3, design: .default).weight(.semibold)
        case .sectionHeader:
            return .system(.footnote, design: .default).weight(.semibold)
        case .cardTitle:
            return .system(.headline, design: .default)
        case .body:
            return .system(.body, design: .default)
        case .callout:
            return .system(.callout, design: .default)
        case .footnote:
            return .system(.footnote, design: .default)
        case .caption:
            return .system(.caption, design: .default).weight(.medium).monospacedDigit()
        case .mono:
            return .system(.footnote, design: .monospaced)
        }
    }

    /// Subtle negative tracking on larger display/title sizes; zero elsewhere so CJK stays open.
    public var tracking: CGFloat {
        switch self {
        case .display: return -0.5
        case .pageTitle: return -0.3
        case .cardTitle: return -0.15
        default: return 0
        }
    }
}

public extension View {
    /// Applies a `VoxtTextRole`'s font and tracking.
    func voxtText(_ role: VoxtTextRole) -> some View {
        self
            .font(role.font)
            .tracking(role.tracking)
    }
}
