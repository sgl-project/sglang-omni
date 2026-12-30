import SwiftUI
import VoxtBridge
import VoxtDesign
import VoxtKit

/// Private UI Lab switchboard for testing Track 2 keyboard UX and design foundation changes
/// live on device without affecting public builds.
struct UILabView: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        Form {
            Section {
                Toggle(
                    L("Enable all Track 2 experiments"),
                    isOn: Binding(
                        get: { model.uiLab.isAllDreamEnabled },
                        set: { enabled in
                            VoxtHaptics.selection()
                            model.uiLab = enabled ? .dreamPreset : .classic
                        }
                    )
                )
                .accessibilityIdentifier("uiLab.enableAll")
            } footer: {
                Text(L("Switches apply immediately across this app and the Voxt keyboard. Available only in private testing builds."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }

            Section {
                Picker(L("Keyboard recording"), selection: $model.uiLab.keyboardRecordingUX) {
                    Text(L("Original")).tag(UILabKeyboardRecordingUX.legacy)
                    Text(L("Wave orb")).tag(UILabKeyboardRecordingUX.waveOrb)
                    Text(L("Full-pad glass")).tag(UILabKeyboardRecordingUX.fullPad)
                }
                .accessibilityIdentifier("uiLab.keyboardUX")

                Picker(
                    L("Glass style"),
                    selection: Binding(
                        get: { model.uiLab.glassStyle },
                        set: { newStyle in
                            VoxtHaptics.selection()
                            model.uiLab.glassStyle = newStyle
                            model.uiLab.keyboardRecordingUX = .fullPad
                        }
                    )
                ) {
                    Text(L("Tactile press")).tag(UILabKeyboardGlassStyle.tactile)
                    Text(L("Liquid Glass")).tag(UILabKeyboardGlassStyle.liquidGlass)
                }
                .accessibilityIdentifier("uiLab.glassStyle")
            } header: {
                VoxtSectionHeader(L("Keyboard recording"))
                    .textCase(nil)
            } footer: {
                Text(L("Compare the tactile press-down glass with native iOS 26 Liquid Glass across both streaming and non-streaming recording."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }

            Section {
                Toggle(L("Slow polish raw shortcut"), isOn: $model.uiLab.slowPolishSkipEnabled)
                    .accessibilityIdentifier("uiLab.slowPolishSkip")
            } header: {
                VoxtSectionHeader(L("Polishing & recovery"))
                    .textCase(nil)
            } footer: {
                Text(L("When polishing takes over 2.5 seconds, a single shortcut offers the raw transcript. Re-polish after failure is now always enabled."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }

            Section {
                Toggle(L("Design foundation V2"), isOn: $model.uiLab.designFoundationV2)
                    .accessibilityIdentifier("uiLab.foundationV2")
            } header: {
                VoxtSectionHeader(L("Design foundation"))
                    .textCase(nil)
            } footer: {
                Text(L("Enables tabular digits, frameless icons, calibrated semantic red, high-contrast dark capsules, collision-safe top bar layout, and pure status recording pills."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }

            Section {
                Button(role: .destructive) {
                    VoxtHaptics.lightImpact()
                    model.uiLab = .classic
                } label: {
                    Text(L("Reset to defaults"))
                }
                .disabled(!model.uiLab.isAnyExperimentActive)
                .accessibilityIdentifier("uiLab.reset")
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("UI Lab"))
        .inlineTitle()
    }
}
