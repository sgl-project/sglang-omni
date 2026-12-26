import SwiftUI
import WidgetKit

/// Control Center, Lock Screen, and Action Button control that starts a background
/// Voxt recording via `StartVoxtRecordingIntent` without linking Go into the extension.
@available(iOS 18.0, *)
struct VoxtRecordControlWidget: ControlWidget {
    static let kind = "dev.hehehai.voxtnew.ios.control.record"

    var body: some ControlWidgetConfiguration {
        StaticControlConfiguration(kind: Self.kind) {
            ControlWidgetButton(action: StartVoxtRecordingIntent(toggleIfRecording: true)) {
                Label("Record", systemImage: "waveform.circle.fill")
            }
        }
        .displayName("Record with Voxt")
        .description("Start or stop a background Voxt recording from Control Center, the Lock Screen, or the Action Button.")
    }
}
