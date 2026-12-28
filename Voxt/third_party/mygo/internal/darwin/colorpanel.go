//go:build darwin

package darwin

import (
	"math"
	"sync"

	"github.com/ebitengine/purego/objc"

	"github.com/egoist/mygo/internal/platform"
)

// NSColorPanel has one shared panel and one target/action pair. Keep the
// target alive for the life of the process; its callback reads the current
// options, so reopening the panel never installs another callback.
var colorPanelState struct {
	once    sync.Once
	target  id
	changed func(platform.Color)
}

func colorPanelTarget() id {
	colorPanelState.once.Do(func() {
		classDef("MyGoColorPanelTarget", "NSObject", nil, []objc.MethodDef{
			method("colorChanged:", func(_ id, _ objc.SEL, panel id) {
				withPool(func() {
					if colorPanelState.changed != nil {
						colorPanelState.changed(colorPanelColor(panel))
					}
				})
			}),
		})
		colorPanelState.target = alloc("MyGoColorPanelTarget")
	})
	return colorPanelState.target
}

func colorPanelColor(panel id) platform.Color {
	color := send(panel, "color")
	if color == 0 {
		return platform.Color{A: 255}
	}
	color = send(color, "colorUsingColorSpace:", uintptr(send(class("NSColorSpace"), "sRGBColorSpace")))
	if color == 0 {
		return platform.Color{A: 255}
	}
	component := func(name string) uint8 {
		v := msgFloat(color, sel(name))
		return uint8(math.Round(max(0, min(1, v)) * 255))
	}
	return platform.Color{R: component("redComponent"), G: component("greenComponent"), B: component("blueComponent"), A: 255}
}

func (a appController) ShowColorPanel(o platform.ColorPanelOptions) bool {
	withPool(func() {
		colorPanelState.changed = o.Changed
		panel := send(class("NSColorPanel"), "sharedColorPanel")
		o.Color.A = 255
		send(panel, "setColor:", uintptr(nsColor(o.Color)))
		send(panel, "setShowsAlpha:", 0)
		if respondsTo(panel, "setContinuous:") {
			send(panel, "setContinuous:", 1)
		}
		send(panel, "setTarget:", uintptr(colorPanelTarget()))
		send(panel, "setAction:", uintptr(sel("colorChanged:")))
		send(panel, "orderFront:", 0)
	})
	return true
}
