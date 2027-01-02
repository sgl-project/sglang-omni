import SwiftUI

/// The resolved Voxt mobile theme for the current color scheme and contrast setting.
public struct VoxtTheme: Equatable, Sendable {
    public let isDark: Bool
    public let highContrast: Bool
    public let foundationV2: Bool
    public let colors: VoxtPalette

    public init(isDark: Bool, highContrast: Bool = false, foundationV2: Bool = false) {
        self.isDark = isDark
        self.highContrast = highContrast
        self.foundationV2 = foundationV2
        self.colors = VoxtPalette.make(dark: isDark, highContrast: highContrast)
    }

    public init(colorScheme: ColorScheme, contrast: ColorSchemeContrast = .standard, foundationV2: Bool = false) {
        self.init(isDark: colorScheme == .dark, highContrast: contrast == .increased, foundationV2: foundationV2)
    }

    public static let light = VoxtTheme(isDark: false)
    public static let dark = VoxtTheme(isDark: true)
}

private struct VoxtThemeKey: EnvironmentKey {
    static let defaultValue = VoxtTheme.light
}

public extension EnvironmentValues {
    var voxtTheme: VoxtTheme {
        get { self[VoxtThemeKey.self] }
        set { self[VoxtThemeKey.self] = newValue }
    }
}

/// Resolves `VoxtTheme` from the system `colorScheme` and `colorSchemeContrast`
/// and applies monochrome `.tint(theme.colors.ink.color)` so default system blue
/// does not leak into controls, tabs, or navigation links.
private struct VoxtThemeModifier: ViewModifier {
    let foundationV2: Bool
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.colorSchemeContrast) private var colorSchemeContrast

    func body(content: Content) -> some View {
        let theme = VoxtTheme(colorScheme: colorScheme, contrast: colorSchemeContrast, foundationV2: foundationV2)
        content
            .environment(\.voxtTheme, theme)
            .tint(theme.colors.ink.color)
    }
}

private struct VoxtGroupedSurfaceModifier: ViewModifier {
    @Environment(\.voxtTheme) private var theme

    func body(content: Content) -> some View {
        #if os(iOS)
        content
            .scrollContentBackground(.hidden)
            .listSectionSpacing(.compact)
            .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
        #else
        content
            .scrollContentBackground(.hidden)
            .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
        #endif
    }
}

public extension View {
    /// Injects the live `VoxtTheme` into the environment and enforces monochrome ink tinting.
    func voxtThemed(foundationV2: Bool = false) -> some View {
        modifier(VoxtThemeModifier(foundationV2: foundationV2))
    }

    /// Replaces the default iOS grouped Form/List chrome with VoxtDesign's paper/ink canvas
    /// so dark mode stays on `#151515` instead of dropping to pure black `#000000`.
    func voxtGroupedSurface() -> some View {
        modifier(VoxtGroupedSurfaceModifier())
    }
}
