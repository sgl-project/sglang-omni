import Foundation
import SwiftUI

/// An sRGB color token with deterministic hex representation and WCAG contrast calculation.
///
/// Keeping concrete sRGB channels alongside SwiftUI `Color` lets unit tests verify
/// desktop parity (against `Voxt/ui_tokens.go`) and WCAG AA contrast ratios on both
/// light and dark appearances without launching UIKit.
public struct VoxtColorValue: Equatable, Hashable, Sendable {
    public let red: Double
    public let green: Double
    public let blue: Double
    public let alpha: Double

    public init(red: Double, green: Double, blue: Double, alpha: Double = 1.0) {
        self.red = min(max(red, 0), 1)
        self.green = min(max(green, 0), 1)
        self.blue = min(max(blue, 0), 1)
        self.alpha = min(max(alpha, 0), 1)
    }

    /// Creates a color from a 24-bit RGB hex literal (e.g. `0x111111`) and optional opacity.
    public init(hex: UInt32, alpha: Double = 1.0) {
        self.init(
            red: Double((hex >> 16) & 0xFF) / 255.0,
            green: Double((hex >> 8) & 0xFF) / 255.0,
            blue: Double(hex & 0xFF) / 255.0,
            alpha: alpha
        )
    }

    public var color: Color {
        Color(.sRGB, red: red, green: green, blue: blue, opacity: alpha)
    }

    public func opacity(_ value: Double) -> VoxtColorValue {
        VoxtColorValue(red: red, green: green, blue: blue, alpha: alpha * value)
    }

    /// Lowercase `#rrggbb` hex string for the RGB channels.
    public var hexString: String {
        let r = Int((red * 255.0).rounded())
        let g = Int((green * 255.0).rounded())
        let b = Int((blue * 255.0).rounded())
        return String(format: "#%02x%02x%02x", r, g, b)
    }

    /// True when the token sits on the neutral monochrome grey axis (`R == G == B`).
    public var isMonochrome: Bool {
        abs(red - green) < 0.004 && abs(green - blue) < 0.004
    }

    /// Composites this color over an opaque `background` in sRGB space.
    public func composited(over background: VoxtColorValue) -> VoxtColorValue {
        let a = alpha
        return VoxtColorValue(
            red: red * a + background.red * (1 - a),
            green: green * a + background.green * (1 - a),
            blue: blue * a + background.blue * (1 - a),
            alpha: 1.0
        )
    }

    /// WCAG 2.1 relative luminance in `[0, 1]`.
    public var relativeLuminance: Double {
        func linearize(_ channel: Double) -> Double {
            channel <= 0.03928 ? channel / 12.92 : pow((channel + 0.055) / 1.055, 2.4)
        }
        return 0.2126 * linearize(red) + 0.7152 * linearize(green) + 0.0722 * linearize(blue)
    }

    /// WCAG 2.1 contrast ratio against an opaque `background`, in `[1, 21]`.
    public func contrastRatio(against background: VoxtColorValue) -> Double {
        let fg = alpha < 1.0 ? composited(over: background) : self
        let l1 = max(fg.relativeLuminance, background.relativeLuminance)
        let l2 = min(fg.relativeLuminance, background.relativeLuminance)
        return (l1 + 0.05) / (l2 + 0.05)
    }
}

/// The 10-step neutral grey scale shared with desktop Voxt 2.x (`Voxt/ui_tokens.go`),
/// running from background (`gray0`) to primary ink (`gray9`).
public struct VoxtGreyScale: Equatable, Sendable {
    public let gray0: VoxtColorValue
    public let gray1: VoxtColorValue
    public let gray2: VoxtColorValue
    public let gray3: VoxtColorValue
    public let gray4: VoxtColorValue
    public let gray5: VoxtColorValue
    public let gray6: VoxtColorValue
    public let gray7: VoxtColorValue
    public let gray8: VoxtColorValue
    public let gray9: VoxtColorValue

    public var all: [VoxtColorValue] {
        [gray0, gray1, gray2, gray3, gray4, gray5, gray6, gray7, gray8, gray9]
    }

    /// Desktop `lightGreys` (`Voxt/ui_tokens.go`).
    public static let light = VoxtGreyScale(
        gray0: VoxtColorValue(hex: 0xffffff),
        gray1: VoxtColorValue(hex: 0xf7f7f7),
        gray2: VoxtColorValue(hex: 0xf2f2f2),
        gray3: VoxtColorValue(hex: 0xebebeb),
        gray4: VoxtColorValue(hex: 0xe0e0e0),
        gray5: VoxtColorValue(hex: 0xc7c7c7),
        gray6: VoxtColorValue(hex: 0xa3a3a3),
        gray7: VoxtColorValue(hex: 0x6e6e6e),
        gray8: VoxtColorValue(hex: 0x454545),
        gray9: VoxtColorValue(hex: 0x111111)
    )

    /// Desktop `darkGreys` (`Voxt/ui_tokens.go`).
    public static let dark = VoxtGreyScale(
        gray0: VoxtColorValue(hex: 0x151515),
        gray1: VoxtColorValue(hex: 0x1c1c1c),
        gray2: VoxtColorValue(hex: 0x232323),
        gray3: VoxtColorValue(hex: 0x2b2b2b),
        gray4: VoxtColorValue(hex: 0x353535),
        gray5: VoxtColorValue(hex: 0x4a4a4a),
        gray6: VoxtColorValue(hex: 0x6b6b6b),
        gray7: VoxtColorValue(hex: 0xa3a3a3),
        gray8: VoxtColorValue(hex: 0xd0d0d0),
        gray9: VoxtColorValue(hex: 0xf2f2f2)
    )
}

/// Pure monochrome semantic color roles for one appearance (light or dark, standard or increased contrast).
///
/// Aligned with Voxt 2.x desktop (`Voxt/ui_tokens.go` — where the main recording HUD and
/// `Success`/`Warning` are strictly monochrome) for a pure neutral iOS palette:
/// 1. Pure black, white, and 10-step neutral grey across all chrome, recording states, and notices.
/// 2. One filled primary `ink` action per screen; everything else steps down to Liquid Glass, hairline, or subtle grey.
/// 3. Zero decorative accent color (no default iOS blue, no orange-red recording orbs, no green/amber chrome).
public struct VoxtPalette: Equatable, Sendable {
    public let greys: VoxtGreyScale

    // MARK: Surfaces
    /// Primary page and sheet canvas (`gray0`).
    public let canvas: VoxtColorValue
    /// Grouped/inset list background (`gray1` light, `gray0` dark).
    public let groupedCanvas: VoxtColorValue
    /// Subtle filled card, banner, and composer ground (`gray1`).
    public let card: VoxtColorValue
    /// Elevated content card (`#ffffff` on light grouped canvas, `#1c1c1c` on dark).
    public let elevatedCard: VoxtColorValue
    /// Secondary control surface (`gray2`).
    public let control: VoxtColorValue
    /// Pressed state for secondary controls and rows (`gray3`).
    public let controlPressed: VoxtColorValue
    /// Hairline divider between rows and sections (`gray3`).
    public let divider: VoxtColorValue
    /// Hairline border for outlined cards, fields, and secondary buttons (`gray3` light, `gray4` dark).
    public let border: VoxtColorValue
    /// Focused field border (strictly neutral grey, `gray8` light, `gray7` dark).
    public let borderFocused: VoxtColorValue

    // MARK: Text
    /// Primary readable text (`gray9`).
    public let textPrimary: VoxtColorValue
    /// Secondary descriptions, captions, metadata (`gray7`, WCAG AA on `canvas` and `card`).
    public let textSecondary: VoxtColorValue
    /// Placeholders and disabled elements only (`gray6`).
    public let textMuted: VoxtColorValue

    // MARK: Primary action (Ink)
    /// The one primary action of a view: near-black in light, near-white in dark (`gray9`).
    public let ink: VoxtColorValue
    /// Pressed fill for the primary ink button.
    public let inkPressed: VoxtColorValue
    /// Label/glyph drawn on `ink` (`gray0`).
    public let onInk: VoxtColorValue

    // MARK: Voice stage (pure monochrome instrument, shared by Voice screen & Keyboard)
    /// Top stop of the monochrome voice orb / capture capsule.
    public let orbTop: VoxtColorValue
    /// Bottom stop of the monochrome voice orb / capture capsule.
    public let orbBottom: VoxtColorValue
    /// Subtle rim stroke around the voice orb.
    public let orbRim: VoxtColorValue
    /// Concentric audio-reactive halo ring around the voice orb.
    public let orbHalo: VoxtColorValue

    // MARK: Monochrome semantic status (pure black/white/grey — zero decorative hue)
    /// Active recording emphasis & high-contrast danger ink (`gray9` — pure monochrome).
    public let record: VoxtColorValue
    /// Soft monochrome wash behind pulse rings and error notices (10% ink).
    public let recordSoft: VoxtColorValue
    /// Foreground label/glyph drawn on a filled `record` surface (`gray0`).
    public let onRecord: VoxtColorValue
    /// Active/ready indicator dot (`gray9` monochrome ink, matching desktop).
    public let live: VoxtColorValue
    /// Non-fatal warning icon/label (`gray8` / `textSecondary`, matching desktop `ui_tokens.go`).
    public let warning: VoxtColorValue
    /// Soft neutral notice wash (`gray2`).
    public let warningSoft: VoxtColorValue
    /// Calibrated WCAG AA semantic red for destructive actions and errors (aligned with desktop `Danger`).
    public let danger: VoxtColorValue
    /// Pressed fill for destructive semantic red controls.
    public let dangerPressed: VoxtColorValue
    /// High-contrast foreground drawn on `danger`.
    public let onDanger: VoxtColorValue
    /// Soft translucent wash behind error notices.
    public let dangerSoft: VoxtColorValue

    // MARK: Translucent / Liquid Glass fallback surfaces
    /// Capsule track behind segmented controls and status pills.
    public let pillTrack: VoxtColorValue
    /// Active segment thumb inside a pill track.
    public let pillThumb: VoxtColorValue
    /// Subtle translucent hairline over system chrome and glass edges.
    public let chromeHairline: VoxtColorValue
    /// Standard dock key surface.
    public let keySurface: VoxtColorValue
    /// Prominent dock key (space bar) surface.
    public let keyProminent: VoxtColorValue

    public static func make(dark: Bool, highContrast: Bool = false) -> VoxtPalette {
        let g = dark ? VoxtGreyScale.dark : VoxtGreyScale.light
        let textSecondary = highContrast ? g.gray8 : g.gray7
        let divider = highContrast ? (dark ? g.gray5 : g.gray4) : g.gray3
        let border = highContrast ? g.gray5 : (dark ? g.gray4 : g.gray3)
        let danger = dark ? VoxtColorValue(hex: 0xff6b6b) : VoxtColorValue(hex: 0xc62828)
        let dangerPressed = dark ? VoxtColorValue(hex: 0xe85d5d) : VoxtColorValue(hex: 0xa81f1f)
        let onDanger = dark ? VoxtColorValue(hex: 0x151515) : VoxtColorValue(hex: 0xffffff)
        let dangerSoft = danger.opacity(dark ? 0.14 : 0.09)

        return VoxtPalette(
            greys: g,
            canvas: g.gray0,
            groupedCanvas: dark ? g.gray0 : g.gray1,
            card: g.gray1,
            elevatedCard: dark ? g.gray1 : g.gray0,
            control: g.gray2,
            controlPressed: g.gray3,
            divider: divider,
            border: border,
            borderFocused: dark ? g.gray7 : g.gray8,
            textPrimary: g.gray9,
            textSecondary: textSecondary,
            textMuted: g.gray6,
            ink: g.gray9,
            inkPressed: dark ? VoxtColorValue(hex: 0xc4c4c4) : VoxtColorValue(hex: 0x454545),
            onInk: g.gray0,
            orbTop: dark ? VoxtColorValue(hex: 0xfafafa) : VoxtColorValue(hex: 0x262626),
            orbBottom: dark ? VoxtColorValue(hex: 0xe0e0e0) : VoxtColorValue(hex: 0x0d0d0d),
            orbRim: dark ? VoxtColorValue(hex: 0xffffff, alpha: 0.34) : VoxtColorValue(hex: 0xffffff, alpha: 0.16),
            orbHalo: dark ? VoxtColorValue(hex: 0xffffff, alpha: 0.16) : VoxtColorValue(hex: 0x111111, alpha: 0.10),
            record: g.gray9,
            recordSoft: g.gray9.opacity(dark ? 0.14 : 0.08),
            onRecord: g.gray0,
            live: g.gray9,
            warning: highContrast ? g.gray9 : g.gray8,
            warningSoft: g.gray2,
            danger: danger,
            dangerPressed: dangerPressed,
            onDanger: onDanger,
            dangerSoft: dangerSoft,
            pillTrack: dark ? VoxtColorValue(hex: 0xffffff, alpha: 0.09) : VoxtColorValue(hex: 0x000000, alpha: 0.06),
            pillThumb: dark ? VoxtColorValue(hex: 0x474749) : VoxtColorValue(hex: 0xffffff),
            chromeHairline: dark ? VoxtColorValue(hex: 0xffffff, alpha: 0.12) : VoxtColorValue(hex: 0x000000, alpha: 0.09),
            keySurface: dark ? VoxtColorValue(hex: 0xffffff, alpha: 0.09) : VoxtColorValue(hex: 0x000000, alpha: 0.065),
            keyProminent: dark ? VoxtColorValue(hex: 0xffffff, alpha: 0.16) : VoxtColorValue(hex: 0xffffff, alpha: 0.94)
        )
    }

    public static let light = make(dark: false)
    public static let dark = make(dark: true)
}
