import SwiftUI
import Testing
@testable import VoxtDesign

/// Verifies desktop neutral grey parity (`Voxt/ui_tokens.go`), strict pure black/white/grey
/// monochrome discipline (zero decorative accent / orange-red / green / amber), and WCAG AA/AAA
/// contrast across light, dark, and high-contrast themes.
@Suite struct VoxtDesignTests {
    @Test func greyScaleMatchesDesktopUITokens() {
        let expectedLight = [
            "#ffffff", "#f7f7f7", "#f2f2f2", "#ebebeb", "#e0e0e0",
            "#c7c7c7", "#a3a3a3", "#6e6e6e", "#454545", "#111111",
        ]
        let expectedDark = [
            "#151515", "#1c1c1c", "#232323", "#2b2b2b", "#353535",
            "#4a4a4a", "#6b6b6b", "#a3a3a3", "#d0d0d0", "#f2f2f2",
        ]
        #expect(VoxtGreyScale.light.all.map(\.hexString) == expectedLight)
        #expect(VoxtGreyScale.dark.all.map(\.hexString) == expectedDark)
    }

    @Test func paletteIsStrictlyMonochromeBlackWhiteGrey() {
        for dark in [false, true] {
            for hc in [false, true] {
                let p = VoxtPalette.make(dark: dark, highContrast: hc)
                let tokens: [(String, VoxtColorValue)] = [
                    ("canvas", p.canvas),
                    ("groupedCanvas", p.groupedCanvas),
                    ("card", p.card),
                    ("elevatedCard", p.elevatedCard),
                    ("control", p.control),
                    ("border", p.border),
                    ("borderFocused", p.borderFocused),
                    ("textPrimary", p.textPrimary),
                    ("textSecondary", p.textSecondary),
                    ("ink", p.ink),
                    ("onInk", p.onInk),
                    ("orbTop", p.orbTop),
                    ("orbBottom", p.orbBottom),
                    ("record", p.record),
                    ("onRecord", p.onRecord),
                    ("live", p.live),
                    ("warning", p.warning),
                ]
                for (name, token) in tokens {
                    #expect(token.isMonochrome, "dark=\(dark) hc=\(hc) \(name)=\(token.hexString) must stay pure black/white/grey")
                }
            }
        }
        #expect(VoxtPalette.light.ink.hexString == "#111111")
        #expect(VoxtPalette.light.onInk.hexString == "#ffffff")
        #expect(VoxtPalette.dark.ink.hexString == "#f2f2f2")
        #expect(VoxtPalette.dark.onInk.hexString == "#151515")
    }

    @Test func greyScaleLuminanceIsStrictlyMonotonic() {
        let lightLums = VoxtGreyScale.light.all.map(\.relativeLuminance)
        for i in 1..<lightLums.count {
            #expect(lightLums[i] < lightLums[i - 1], "light gray\(i) must be darker than gray\(i - 1)")
        }
        let darkLums = VoxtGreyScale.dark.all.map(\.relativeLuminance)
        for i in 1..<darkLums.count {
            #expect(darkLums[i] > darkLums[i - 1], "dark gray\(i) must be lighter than gray\(i - 1)")
        }
    }

    @Test func textAndPrimaryActionsMeetWCAGContrast() {
        let palettes: [(String, VoxtPalette)] = [
            ("light", VoxtPalette.make(dark: false, highContrast: false)),
            ("light-hc", VoxtPalette.make(dark: false, highContrast: true)),
            ("dark", VoxtPalette.make(dark: true, highContrast: false)),
            ("dark-hc", VoxtPalette.make(dark: true, highContrast: true)),
        ]
        for (name, p) in palettes {
            #expect(p.textPrimary.contrastRatio(against: p.canvas) >= 12.0, "\(name) textPrimary/canvas")
            #expect(p.textPrimary.contrastRatio(against: p.card) >= 12.0, "\(name) textPrimary/card")
            #expect(p.textSecondary.contrastRatio(against: p.canvas) >= 4.5, "\(name) textSecondary/canvas")
            #expect(p.textSecondary.contrastRatio(against: p.card) >= 4.5, "\(name) textSecondary/card")
            #expect(p.onInk.contrastRatio(against: p.ink) >= 12.0, "\(name) onInk/ink")
            #expect(p.onRecord.contrastRatio(against: p.record) >= 12.0, "\(name) onRecord/record")
            #expect(p.live.contrastRatio(against: p.canvas) >= 12.0, "\(name) live/canvas")
            #expect(p.warning.contrastRatio(against: p.canvas) >= 7.0, "\(name) warning/canvas")
        }
    }

    @Test func highContrastStrengthensSecondaryTextAndBorders() {
        for dark in [false, true] {
            let std = VoxtPalette.make(dark: dark, highContrast: false)
            let hc = VoxtPalette.make(dark: dark, highContrast: true)
            #expect(hc.textSecondary.contrastRatio(against: hc.canvas) > std.textSecondary.contrastRatio(against: std.canvas))
            #expect(hc.border.contrastRatio(against: hc.canvas) > std.border.contrastRatio(against: std.canvas))
        }
    }

    @Test func themeResolvesSchemeAndContrast() {
        let light = VoxtTheme(colorScheme: .light, contrast: .standard)
        let darkHC = VoxtTheme(colorScheme: .dark, contrast: .increased)
        #expect(!light.isDark && !light.highContrast)
        #expect(darkHC.isDark && darkHC.highContrast)
        #expect(light.colors == VoxtPalette.light)
        #expect(darkHC.colors == VoxtPalette.make(dark: true, highContrast: true))
    }

    @Test func spacingAndMetricsMatchDesktopAndHIG() {
        #expect(VoxtSpacing.sp1 == 4)
        #expect(VoxtSpacing.sp2 == 8)
        #expect(VoxtSpacing.sp3 == 12)
        #expect(VoxtSpacing.sp4 == 16)
        #expect(VoxtSpacing.sp5 == 20)
        #expect(VoxtSpacing.sp6 == 24)
        #expect(VoxtSpacing.sp8 == 32)
        #expect(VoxtSpacing.touchTarget >= 44)
        #expect(VoxtMotion.resolved(VoxtMotion.snappy, reduceMotion: true) == nil)
        #expect(VoxtMotion.resolved(VoxtMotion.snappy, reduceMotion: false) != nil)
    }

    @Test func dangerTokenMeetsWCAGAAAcrossThemes() {
        let palettes: [(String, VoxtPalette)] = [
            ("light", VoxtPalette.make(dark: false, highContrast: false)),
            ("light-hc", VoxtPalette.make(dark: false, highContrast: true)),
            ("dark", VoxtPalette.make(dark: true, highContrast: false)),
            ("dark-hc", VoxtPalette.make(dark: true, highContrast: true)),
        ]
        for (name, p) in palettes {
            #expect(p.danger.contrastRatio(against: p.canvas) >= 4.5, "\(name) danger/canvas")
            #expect(p.onDanger.contrastRatio(against: p.danger) >= 4.5, "\(name) onDanger/danger")
        }
        let v2Light = VoxtTheme(colorScheme: .light, foundationV2: true)
        #expect(v2Light.foundationV2)
        #expect(v2Light.colors.danger.hexString == "#c62828")
        let v2Dark = VoxtTheme(colorScheme: .dark, foundationV2: true)
        #expect(v2Dark.foundationV2)
        #expect(v2Dark.colors.danger.hexString == "#ff6b6b")
    }
}
