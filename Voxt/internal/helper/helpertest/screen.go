package helpertest

import (
	"fmt"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// screenLook answers screen.look with the app in front and a window of
// three controls. Each look has a view id of its own.
func (f *fake) screenLook(m proto.Message) {
	f.mu.Lock()
	trusted, allowed := f.trusted, f.screen
	f.looks++
	look := f.looks
	f.mu.Unlock()
	if !trusted {
		f.failData(m.ID, proto.CodePermissionDenied, map[string]string{"permission": proto.PermissionAccessibility}, "Voxt may not use Accessibility")
		return
	}
	if !allowed {
		f.failData(m.ID, proto.CodePermissionDenied, map[string]string{"permission": proto.PermissionScreenRecording}, "Voxt may not record the screen")
		return
	}
	app := f.front()
	f.result(m.ID, proto.ScreenLookResult{
		View: fmt.Sprintf("view-%d", look), Window: fmt.Sprintf("window-%d", app.PID), App: app.Name, Title: "Form",
		Size: [2]float64{1440, 900}, ImageSize: [2]int{1280, 800},
		Controls: []proto.ScreenControl{
			{Role: "field", Name: "Note", Rect: [4]float64{100, 100, 500, 130}},
			{Role: "checkbox", Name: "Remember", State: "unchecked", Rect: [4]float64{100, 150, 120, 170}},
			{Role: "button", Name: "Send", Rect: [4]float64{100, 200, 180, 230}},
		},
		JPEG: Shot(app.PID),
	})
}
