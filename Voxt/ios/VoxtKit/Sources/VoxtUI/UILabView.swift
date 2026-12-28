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
                    Text(L("Canvas")).tag(UILabKeyboardRecordingUX.canvas)
                    Text(L("Ribbon")).tag(UILabKeyboardRecordingUX.ribbon)
                }
                .accessibilityIdentifier("uiLab.keyboardUX")

                Picker(L("Transcript pacing"), selection: $model.uiLab.transcriptPacing) {
                    Text(L("Instant")).tag(UILabTranscriptPacing.instant)
                    Text(L("Soft pace")).tag(UILabTranscriptPacing.soft)
                }
                .accessibilityIdentifier("uiLab.pacing")
            } header: {
                VoxtSectionHeader(L("Keyboard recording"))
                    .textCase(nil)
            } footer: {
                Text(L("Canvas shrinks the record button into a slim 44 pt bar to reveal a scrollable live transcript above it. Ribbon shows a calm 2-line preview below the bar."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }

            Section {
                Toggle(L("Slow polish raw shortcut"), isOn: $model.uiLab.slowPolishSkipEnabled)
                    .accessibilityIdentifier("uiLab.slowPolishSkip")
                Toggle(L("Re-polish after failure"), isOn: $model.uiLab.polishFailRepolishEnabled)
                    .accessibilityIdentifier("uiLab.repolish")
            } header: {
                VoxtSectionHeader(L("Polishing & recovery"))
                    .textCase(nil)
            } footer: {
                Text(L("When polishing takes over 2.5 seconds, a single shortcut offers the raw transcript. If polishing fails, raw text lands safely with a non-overwriting re-polish action."))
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
