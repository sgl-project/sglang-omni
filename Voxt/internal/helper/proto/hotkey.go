package proto

// ---- hotkey.* ----

// HotkeyBinding is one shortcut the event tap watches: a modifier-only
// chord (Key and Button nil: fn, fn+⇧, right ⌘…), a key with modifiers
// (⌃⌘V) or a mouse button with modifiers (none, or ⌥ and the side
// button). The helper's recognizer decides on the tap's thread,
// synchronously, whether to swallow each event, as macOS requires.
type HotkeyBinding struct {
	ID string `json:"id"` // the app's name for it: "transcribe/0"
	// Modifiers maps each modifier family the binding needs (Mod*) to its
	// side (Side*); families not listed must be up.
	Modifiers map[string]string `json:"modifiers"`
	// Key is the virtual key code (kVK_*, 0 is A) of a key binding.
	Key *int `json:"key,omitempty"`
	// Button is the mouse button of a mouse binding, numbered as macOS's
	// events number it: 2 is the middle button, 3 and up the side buttons
	// (the left and right buttons, 0 and 1, are never bound). It is judged
	// like a key; a binding has a Key or a Button, not both.
	Button   *int   `json:"button,omitempty"`
	Behavior string `json:"behavior"` // BehaviorTap | BehaviorDoubleTap | BehaviorLongPress
	// Swallow, for a key or mouse binding, keeps its events from the app
	// in front (default true). Modifier-only chords are never swallowed, but
	// fn with HotkeyConfigureParams.SwallowFn.
	Swallow *bool `json:"swallow,omitempty"`
}

// Modifier families and sides.
const (
	ModFn      = "fn"
	ModShift   = "shift"
	ModControl = "control"
	ModOption  = "option"
	ModCommand = "command"

	SideAny   = "any"
	SideLeft  = "left"
	SideRight = "right"
)

// Hotkey behaviours and phases.
const (
	BehaviorTap       = "tap"
	BehaviorDoubleTap = "doubleTap"
	BehaviorLongPress = "longPress"

	PhaseTrigger = "trigger" // tap or doubleTap fired; a key binding's tap fires on key down
	PhaseDown    = "down"    // longPress: held long enough
	PhaseUp      = "up"      // longPress: released after down
)

// HotkeyCancel is the binding of the hotkey.event sent for the cancel
// shortcut (HotkeyConfigureParams.Cancel) while Active (a session
// records or the answer card shows); its keys are then swallowed.
const HotkeyCancel = "cancel"

// HotkeyConfigureParams replaces the bindings; an empty list removes the
// event tap. Changing only the timings or Active keeps a chord in progress:
// the app flips Active as a session starts and ends.
type HotkeyConfigureParams struct {
	// Sequence supersedes older configures. A newer close can therefore
	// remove bindings even when an older open is stalled or times out.
	Sequence uint64          `json:"sequence,omitempty"`
	Bindings []HotkeyBinding `json:"bindings"`
	// DoubleTapMS is the double-tap window: a second press starting
	// within it of the first release makes a double tap (default: the
	// system's double-click interval, at most 800, else 500). LongPressMS
	// is the hold that fires a long press (300), TapMaxMS the longest
	// press that is still a tap (1500: real ⇧+fn presses took up to 983 ms).
	DoubleTapMS float64 `json:"doubleTapMs,omitempty"`
	LongPressMS float64 `json:"longPressMs,omitempty"`
	TapMaxMS    float64 `json:"tapMaxMs,omitempty"`
	// SwallowFn suppresses the Globe action for fn shortcuts. A short tap
	// passes through when fn alone is bound only to a long press.
	SwallowFn bool `json:"swallowFn,omitempty"`
	// Active: a session records or the answer card shows. A tap fires at
	// once (no wait for a double tap), and Cancel is reported and
	// swallowed.
	Active bool `json:"active,omitempty"`
	// Cancel is the shortcut that cancels while Active (its ID is
	// HotkeyCancel, its behavior a tap). Absent: nothing cancels. It is
	// never judged while inactive, so its keys reach the app in front.
	Cancel *HotkeyBinding `json:"cancel,omitempty"`
	// Generation numbers the configuration: the app counts up each time it
	// sends one. The helper applies a configuration only above the
	// generation it already has (requests can land out of order) and
	// reports it on every hotkey.event, so the app can drop an event a
	// replaced configuration produced. 0 opts out (an old helper).
	Generation int64 `json:"generation,omitempty"`
}

// HotkeyStatus answers hotkey.configure and hotkey.status, and is
// hotkey.state's params. Without Accessibility the tap cannot be
// installed: the helper retries every 2 s and sends hotkey.state when it
// gets in; meanwhile the app falls back to MyGo's Carbon shortcuts for
// plain key combinations.
type HotkeyStatus struct {
	Installed     bool `json:"installed"`
	Accessibility bool `json:"accessibility"`
	Bindings      int  `json:"bindings"`
	Events        int  `json:"events"` // keyboard events seen
	// DisabledByTimeout counts the times macOS disabled the tap (the
	// helper enables it again); MissedEvents the modifier events found
	// missing (a release macOS did not deliver), after which the chord in
	// progress was dropped.
	DisabledByTimeout int     `json:"disabledByTimeout"`
	MissedEvents      int     `json:"missedEvents"`
	MaxCallbackMicros float64 `json:"maxCallbackMicros"` // slowest tap callback
	Error             string  `json:"error,omitempty"`
}

// HotkeyEventParams reports a binding that fired.
type HotkeyEventParams struct {
	Binding  string  `json:"binding"` // HotkeyBinding.ID, or HotkeyCancel
	Phase    string  `json:"phase"`
	Behavior string  `json:"behavior"`
	HeldMS   float64 `json:"heldMs,omitempty"` // how long the chord was held, when known
	T        float64 `json:"t"`                // when it was decided, ms of the helper's monotonic clock
	// Generation is the configuration the event was decided under
	// (HotkeyConfigureParams.Generation); the app drops events from a
	// configuration it has since replaced. 0: no generation (an old
	// helper, or a shortcut the app fired itself).
	Generation int64 `json:"generation,omitempty"`
	// Front is the app in front as the key went down: the start of the
	// session's context snapshot.
	Front *App `json:"front,omitempty"`
}
