package proto

// ---- screen.look ----

// ScreenLookParams asks what the app in front shows, for a model that
// works on the screen. It needs Accessibility and Screen Recording:
// without one the request fails with permission_denied.
type ScreenLookParams struct {
	Hide  int `json:"hide"`            // Voxt's process: the picture leaves its windows out
	Front int `json:"front,omitempty"` // the process that must be in front, or nothing is looked at; 0 for any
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

// ---- screen.watch, screen.target, screen.act ----

// ScreenWatchParams turns the watch for the user's own input on or off. While
// it is off, screen.act does nothing: an agent must not act over the user.
type ScreenWatchParams struct {
	On     bool `json:"on"`               // on again starts a new watch, which forgets the input seen before
	Ignore int  `json:"ignore,omitempty"` // Voxt's process: input on its windows does not count
}

// ScreenTargetParams asks what an action would do and press. It holds all of
// the action, so that screen.act does what the user allowed. Nothing is done.
type ScreenTargetParams struct {
	View    string `json:"view"`              // the newest screen.look's; ScreenKey and ScreenOpenApp may have none
	Action  string `json:"action"`            // ScreenClick and the others below
	Control int    `json:"control,omitempty"` // of a click: its number in that look, from 1
	Text    string `json:"text,omitempty"`    // of ScreenType
	Key     string `json:"key,omitempty"`     // of ScreenKey: "Command+l", "ArrowRight+d"
	MS      int    `json:"ms,omitempty"`      // of ScreenKey: how long it is held, 1 to 3000
	Name    string `json:"name,omitempty"`    // of ScreenOpenApp
	Front   int    `json:"front,omitempty"`   // of ScreenKey without a view: the process that must be in front
}

// ScreenTargetResult is what the action would press, for the app to judge
// before it asks for screen.act. Without Target, Result says why not.
type ScreenTargetResult struct {
	Target string `json:"target,omitempty"` // for one screen.act; the next screen.look or screen.target drops it
	// The full names of the control and of what is around it. For Return and
	// Space: of the focus and of the window's default button.
	Labels   []string `json:"labels,omitempty"`
	Editable bool     `json:"editable,omitempty"` // of ScreenKey: the focus is in a text field that can be edited
	// What a click or a key presses in a web page. Absent outside a page, or if the page has no web address.
	Presses []ScreenPressed `json:"presses,omitempty"`
	Result  string          `json:"result,omitempty"`  // ScreenViewChanged or ScreenFailed
	Reason  string          `json:"reason,omitempty"`  // ScreenAnotherApp, of a key without View, or ScreenSystemPrompt
	Message string          `json:"message,omitempty"` // an English sentence, without a control's name
}

// ScreenPressed is a button in a web page that a press lands on, or the field
// of one line that Return submits.
type ScreenPressed struct {
	Control string `json:"control"` // ScreenButton or ScreenField
	Name    string `json:"name"`    // its full name, which may be empty
	// The page's address and those around it: scheme, host, path and the route after the #, never the query.
	// Note (Jiaxin Deng): they can still be private, so they stay in the app and out of its logs.
	Pages []string `json:"pages"`
}

// The controls of ScreenPressed.
const (
	ScreenButton = "button"
	ScreenField  = "field"
)

// ScreenActParams does what screen.target found, once. A job: job.cancel stops
// it, and it still answers with a ScreenActResult.
type ScreenActParams struct {
	Target string `json:"target"`
}

// ScreenActResult is what an act came to. Only ScreenDone and ScreenUnsure can
// have changed the screen.
type ScreenActResult struct {
	Result  string `json:"result"`
	Reason  string `json:"reason,omitempty"` // of ScreenRefused: ScreenCancelled or ScreenUserInput; of ScreenViewChanged and ScreenUnsure: ScreenSystemPrompt or none
	Message string `json:"message,omitempty"`
	Via     string `json:"via,omitempty"`     // of ScreenDone and ScreenUnsure: "ax" (the control's press action), "mouse", "key" or "app"
	Change  string `json:"change,omitempty"`  // of ScreenDone: ScreenSeen or ScreenNone; absent: nobody could check
	Checked string `json:"checked,omitempty"` // of ScreenSeen, what showed it: "value", "control", "near" or "window"
}

// The actions of screen.target.
const (
	ScreenClick   = "click"
	ScreenType    = "type"     // a paste at the focus
	ScreenKey     = "key"      // keys, all down together
	ScreenOpenApp = "open_app" // open an app and wait until it is in front
)

// What an act came to.
const (
	ScreenDone        = "done"         // delivered; Change says whether the screen changed
	ScreenRefused     = "refused"      // not done, for the user: see Reason
	ScreenViewChanged = "view_changed" // not done: another window, or the control moved away or is covered
	ScreenFailed      = "failed"       // not done, for another reason
	ScreenUnsure      = "unsure"       // it may have been done
)

// Whether the screen changed after an act.
const (
	ScreenSeen = "seen"
	ScreenNone = "none"
)

// Why an act was refused. ScreenAnotherApp is of screen.target, and in the data
// of the error of screen.look: the user spoke in another app than the one in
// front. So is ScreenSystemPrompt, which screen.act can answer too: macOS asks
// the user for a permission, a password or the keychain in a dialog that only
// the user may answer.
const (
	ScreenAnotherApp   = "another_app"
	ScreenSystemPrompt = "system_prompt"

	ScreenCancelled = "cancelled"  // job.cancel came first
	ScreenUserInput = "user_input" // the user clicked, typed or scrolled since screen.watch
)
