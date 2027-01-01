import SwiftUI
import WidgetKit

@available(iOS 17.0, *)
@main
struct VoxtLiveActivityBundle: WidgetBundle {
    var body: some Widget {
        VoxtLiveActivityWidget()
        if #available(iOS 18.0, *) {
            VoxtRecordControlWidget()
        }
    }
}
