import SwiftUI
import VoxtDesign
import VoxtKit
#if os(iOS)
import UIKit
#endif

/// Above every tab while the keyboard's session is on: the app holds the
/// microphone for the keyboard in every app.
struct KeyboardBanner: View {
    @ObservedObject var host: DictationHost
    var language = ""
    var onTurnOff: () -> Void = {}

    var body: some View {
        if host.active {
            VoxtLiveStrip(
                label: L("Voxt keyboard is ready"),
                actionTitle: L("Turn off"),
                actionIdentifier: "keyboard.turnOff",
                onAction: onTurnOff
            )
        }
    }
}

/// How to turn the Voxt keyboard on, and what it does: live status card,
/// scannable numbered steps, auto-ready switch, and one primary Settings button.
struct KeyboardSettings: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        Form {
            Section {
                VStack(alignment: .leading, spacing: VoxtSpacing.sp1) {
                    HStack(spacing: 6) {
                        if model.keyboardActive {
                            VoxtStatusDot(active: true)
                        }
                        Text(model.keyboardActive ? L("Voxt keyboard is ready") : L("Voxt keyboard"))
                            .voxtText(.cardTitle)
                            .foregroundStyle(theme.colors.textPrimary.color)
                        Spacer()
                        if model.keyboardActive {
                            Button(L("Turn off")) {
                                model.turnOffKeyboard()
                            }
                            .buttonStyle(.voxt(.subtle, size: .compact))
                            .accessibilityIdentifier("keyboard.turnOff")
                        }
                    }
                    Text(L("Speak in any app: the Voxt keyboard types what you say, cleaned up or translated by your language model, like the Voice screen."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .padding(.vertical, 4)
            }

            Section {
                VoxtStepRow(
                    step: 1,
                    text: L("1. In Settings → General → Keyboard → Keyboards, add Voxt and allow Full Access (the keyboard reaches this app through it; it sends nothing elsewhere).")
                )
                VoxtStepRow(
                    step: 2,
                    text: L("2. Open Voxt once. It keeps the microphone ready in the background (the microphone indicator shows), so the keyboard then works in any app without coming back here.")
                )
                VoxtStepRow(
                    step: 3,
                    text: L("3. Turn off ends it. If iOS closes Voxt (a restart, or you close it), open Voxt once again.")
                )
            }

            Section {
                Toggle(L("Ready when Voxt opens"), isOn: $model.settings.keyboard.ready)
                    .voxtText(.body)
                    .accessibilityIdentifier("keyboard.ready")
            } footer: {
                Text(L("Off: the keyboard turns the microphone on when you first tap it, by opening Voxt."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }

            Section {
                Button(L("Set up again")) {
                    model.setUpOnboardingAgain()
                }
                .voxtText(.body)
                .foregroundStyle(theme.colors.textPrimary.color)
            }

            #if os(iOS)
            Section {
                Button {
                    if let url = URL(string: UIApplication.openSettingsURLString) {
                        UIApplication.shared.open(url)
                    }
                } label: {
                    HStack(spacing: VoxtSpacing.sp2) {
                        Text(L("Open Settings"))
                        Image(systemName: "arrow.up.right")
                            .font(.system(size: 12, weight: .semibold))
                    }
                }
                .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                .listRowInsets(EdgeInsets(top: 6, leading: 0, bottom: 6, trailing: 0))
                .listRowBackground(Color.clear)
            }
            #endif
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Voxt keyboard"))
        .inlineTitle()
    }
}
