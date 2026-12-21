import SwiftUI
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
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: "keyboard")
                    .foregroundStyle(Color.accentColor)
                Text(L("The Voxt keyboard is ready in every app: Voxt keeps the microphone on until you turn it off or after 5 minutes without use."))
                    .font(.footnote)
                Spacer(minLength: 0)
                Button(L("Turn off")) { onTurnOff() }
                    .font(.footnote)
                    .accessibilityIdentifier("keyboard.turnOff")
            }
            .padding(12)
            .background(.bar)
        }
    }
}

/// How to turn the Voxt keyboard on, and what it does.
struct KeyboardSettings: View {
    @ObservedObject var model: AppModel

    var body: some View {
        Form {
            Section {
                Text(L("Speak in any app: the Voxt keyboard types what you say, cleaned up or translated by your language model, like the Voice screen."))
                Text(L("1. In Settings → General → Keyboard → Keyboards, add Voxt and allow Full Access (the keyboard reaches this app through it; it sends nothing elsewhere)."))
                Text(L("2. Open Voxt once. It keeps the microphone ready in the background (the microphone indicator shows), so the keyboard then works in any app without coming back here."))
                Text(L("3. Turn off ends it. If iOS closes Voxt (a restart, or you close it), open Voxt once again."))
            }
            .font(.callout)
            Section {
                Toggle(L("Ready when Voxt opens"), isOn: $model.settings.keyboard.ready)
                    .accessibilityIdentifier("keyboard.ready")
            } footer: {
                Text(L("Off: the keyboard turns the microphone on when you first tap it, by opening Voxt."))
            }
            if let host = model.dictation {
                Section {
                    Toggle(L("Diagnostics log"), isOn: Binding(get: { host.diagnostics }, set: {
                        host.diagnostics = $0
                        model.objectWillChange.send()
                    }))
                    .accessibilityIdentifier("keyboard.diagnostics")
                    if host.diagnostics {
                        ShareLink(items: host.eventFiles) { Label(L("Share the diagnostics log"), systemImage: "square.and.arrow.up") }
                            .accessibilityIdentifier("keyboard.shareDiagnostics")
                    }
                } footer: {
                    Text(L("Keeps the steps of each dictation and their times on this iPhone, to find why one was lost. Never what you said or typed, and nothing is sent unless you share it."))
                }
            }
            #if os(iOS)
            Section {
                Button(L("Open Settings")) {
                    if let url = URL(string: UIApplication.openSettingsURLString) {
                        UIApplication.shared.open(url)
                    }
                }
            }
            #endif
        }
        .navigationTitle(L("Voxt keyboard"))
        .inlineTitle()
    }
}
