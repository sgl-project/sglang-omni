package proto

// ---- screen.look ----

// ScreenLookParams asks what the app in front shows, for a model that
// works on the screen. It needs Accessibility and Screen Recording:
// without one the request fails with permission_denied.
type ScreenLookParams struct {
	Hide int `json:"hide"` // Voxt's process: the picture leaves its windows out
}

// ScreenLookResult is one look. Its members but jpeg are named as SGLive's
// gateway gets them.
type ScreenLookResult struct {
	View      string          `json:"view"`       // this look; another one has another id
	Window    string          `json:"window"`     // equal only for the same process, window, position and display
	App       string          `json:"app"`        // at most 100 characters
	Title     string          `json:"title"`      // the window's, at most 200 characters
	Size      [2]float64      `json:"size"`       // the display's width and height in points
	ImageSize [2]int          `json:"image_size"` // the JPEG's width and height in pixels
	Controls  []ScreenControl `json:"controls"`   // at most 60; number N is entry N-1
	Cut       bool            `json:"cut"`        // the list stopped at a limit
	JPEG      []byte          `json:"jpeg"`       // base64 on the wire
}

// ScreenControl is a control of the window in front.
type ScreenControl struct {
	Role  string     `json:"role"`  // "button", "field", "link"…
	Name  string     `json:"name"`  // at most 100 characters
	State string     `json:"state"` // "checked" or "unchecked" for a checkbox or a radio button, else empty
	Rect  [4]float64 `json:"rect"`  // left, top, right, bottom in points on the display
}
