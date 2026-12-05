package settings

import (
	"context"
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/hehehai/actnowkit/shortcuts"
)

func TestDefaultsAreNormal(t *testing.T) {
	d := Defaults()
	if !reflect.DeepEqual(normalize(clone(d)), d) {
		t.Fatalf("normalize changes the defaults:\n%+v\n%+v", normalize(d), d)
	}
}

func TestMigrate(t *testing.T) {
	s, err := Migrate(nil)
	if err != nil || !reflect.DeepEqual(s, Defaults()) {
		t.Fatalf("empty: %+v %v", s, err)
	}
	// A partial document keeps what it has and gains the defaults.
	s, err = Migrate([]byte(`{"version":1,"general":{"language":"zh-Hans","menuBar":false},"privacy":{"keepHistory":false},"unknown":1}`))
	if err != nil || s.General.Language != "zh-Hans" || s.General.MenuBar || s.Privacy.KeepHistory || s.Appearance.Scale != 1 ||
		s.Appearance.Theme != ThemeSystem || s.Appearance.Palette != DefaultPalette || s.Appearance.WindowTransparency != DefaultWindowTransparency ||
		len(s.Features.Transcribe.Hotkeys) != 1 || s.Features.Cancel.Keys != DefaultCancel {
		t.Fatalf("partial: %+v %v", s, err)
	}
	// A cancel the user turned off stays off; a chosen key stays.
	for _, tc := range []struct{ doc, keys string }{
		{`{"version":4,"features":{"cancel":{"keys":""}}}`, ""},
		{`{"version":4,"features":{"cancel":{"keys":"Control+."}}}`, "Control+."},
	} {
		s, err := Migrate([]byte(tc.doc))
		if err != nil || s.Features.Cancel.Keys != tc.keys {
			t.Errorf("%s: cancel %+v %v", tc.doc, s.Features.Cancel, err)
		}
	}
	// The dropped inputBox switch (never released: the input box is the
	// only Rewrite now) loads without a word.
	s, err = Migrate([]byte(`{"version":4,"features":{"rewrite":{"inputBox":true,"cleanup":false}}}`))
	if err != nil || s.Features.Rewrite.Cleanup {
		t.Errorf("inputBox: %+v %v", s.Features.Rewrite, err)
	}
	data, _ := json.Marshal(s)
	again, err := Migrate(data)
	if err != nil || !reflect.DeepEqual(again, s) {
		t.Fatalf("round trip: %+v %v", again, err)
	}
	if _, err := Migrate([]byte(`{`)); err == nil {
		t.Error("bad JSON accepted")
	}
}

func TestMeetingCorrectionStyleDocument(t *testing.T) {
	s, err := Migrate([]byte(`{"version":4,"features":{"meeting":{"prompt":"Summary style"}}}`))
	if err != nil || s.Features.Meeting.CorrectionStyle != "" || s.Features.Meeting.Prompt != "Summary style" {
		t.Fatalf("older document: %+v %v", s.Features.Meeting, err)
	}
	s.Features.Meeting.CorrectionStyle = "保持原语气。Keep English product names. " + strings.Repeat("Be concise. ", 100)
	data, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	back, err := Migrate(data)
	if err != nil || back.Features.Meeting.CorrectionStyle != s.Features.Meeting.CorrectionStyle || back.Features.Meeting.Prompt != "Summary style" {
		t.Fatalf("round trip: %+v %v", back.Features.Meeting, err)
	}
}

// docs is a Documents in memory that can fail.
type docs struct {
	memDocs
	fail error
}

func (d *docs) Put(ctx context.Context, key string, doc []byte) error {
	if d.fail != nil {
		return d.fail
	}
	return d.memDocs.Put(ctx, key, doc)
}

func TestStore(t *testing.T) {
	ctx := context.Background()
	d := &docs{}
	var events []Changed
	s, err := Open(ctx, d, func(c Changed) { events = append(events, c) })
	if err != nil || !reflect.DeepEqual(s.Get(), Defaults()) {
		t.Fatalf("fresh: %+v %v", s.Get(), err)
	}
	if err := s.Update(ctx, func(s *Settings) {
		s.General.Language = "zh-Hans"
		s.Appearance.Scale = 1.12
		s.Appearance.Theme = "sepia"
		s.Appearance.Palette = " #B25280 "
		s.Appearance.WindowTransparency = 25
		s.Appearance.SidebarWidth = 900
		s.Appearance.HistoryDetailWidth = 900
		s.General.OtherLanguages = []string{" en ", "en", ""}
		s.Features.Translate.Hotkeys = append(s.Features.Translate.Hotkeys, Hotkey{Keys: " "}, Hotkey{Keys: "Option+T", Trigger: "weird"})
		s.Overlay.Opacity = 0.1
	}); err != nil {
		t.Fatal(err)
	}
	got := s.Get()
	if got.General.Language != "zh-Hans" || got.Appearance.Scale != 1.1 || got.Appearance.Theme != ThemeSystem || got.Appearance.Palette != "#b25280" || got.Appearance.WindowTransparency != MaxWindowTransparency ||
		got.Appearance.SidebarWidth != MaxSidebarWidth || got.Appearance.HistoryDetailWidth != MaxHistoryDetailWidth || !reflect.DeepEqual(got.General.OtherLanguages, []string{"en"}) ||
		len(got.Features.Translate.Hotkeys) != 2 || got.Features.Translate.Hotkeys[1].Trigger != TriggerTap || got.Overlay.Opacity != 0.5 {
		t.Fatalf("normalized: %+v", got)
	}
	if len(events) != 1 || events[0].Old.General.Language != "" || events[0].New.General.Language != "zh-Hans" {
		t.Fatalf("events %+v", events)
	}
	// A copy: changing it changes nothing.
	got.General.OtherLanguages[0] = "x"
	got.Features.Translate.Hotkeys[0].Keys = "x"
	if s.Get().General.OtherLanguages[0] != "en" || s.Get().Features.Translate.Hotkeys[0].Keys != DefaultTranslate {
		t.Error("Get returned shared state")
	}
	// No change: nothing published.
	s.Update(ctx, func(s *Settings) { s.General.Language = "zh-Hans" })
	if len(events) != 1 {
		t.Errorf("no-op published: %d", len(events))
	}
	// Reopened from the documents.
	again, err := Open(ctx, d, nil)
	if err != nil || !reflect.DeepEqual(again.Get(), s.Get()) {
		t.Fatalf("reopened %+v %v", again.Get(), err)
	}
	// A failed save changes nothing.
	d.fail = context.DeadlineExceeded
	if err := s.Update(ctx, func(s *Settings) { s.General.Language = "en" }); err == nil || s.Get().General.Language != "zh-Hans" {
		t.Errorf("failed save: %v %q", err, s.Get().General.Language)
	}
	// A broken document: defaults, and an error to log.
	d.fail = nil
	d.memDocs.Put(ctx, Key, []byte("{"))
	broken, err := Open(ctx, d, nil)
	if err == nil || !reflect.DeepEqual(broken.Get(), Defaults()) {
		t.Errorf("broken: %+v %v", broken.Get(), err)
	}
}

func TestWindowTransparencyBounds(t *testing.T) {
	for _, c := range []struct{ input, want int }{{-10, MinWindowTransparency}, {0, MinWindowTransparency}, {8, 8}, {35, MaxWindowTransparency}} {
		s := Defaults()
		s.Appearance.WindowTransparency = c.input
		if got := normalize(s).Appearance.WindowTransparency; got != c.want {
			t.Errorf("transparency %d normalized to %d, want %d", c.input, got, c.want)
		}
	}
}

func TestMigrateLegacyAppearance(t *testing.T) {
	s, err := Migrate([]byte(`{"version":1,"appearance":{"theme":"system","windowTransparency":35}}`))
	if err != nil || s.Appearance.Theme != ThemeSystem || s.Appearance.WindowTransparency != MaxWindowTransparency {
		t.Fatalf("legacy appearance = %+v, %v", s.Appearance, err)
	}
}

func TestMemory(t *testing.T) {
	s := NewMemory()
	s.Update(context.Background(), func(s *Settings) { s.Audio.Sounds = false })
	if s.Get().Audio.Sounds {
		t.Error("not updated")
	}
}

func TestMigrateClipboardImageWithSelection(t *testing.T) {
	// Documents that predate the switch never chose the old
	// selected-text-plus-image behavior, which was the #4152 demo
	// configuration, so they migrate to text-only like a fresh install.
	legacy, err := Migrate([]byte(`{"version":1,"privacy":{"sendClipboardImage":true}}`))
	if err != nil {
		t.Fatal(err)
	}
	if legacy.Privacy.SendClipboardImageWithSelection {
		t.Error("an older document kept the selected-text-plus-image behavior of #4152")
	}
	versionFour, err := Migrate([]byte(`{"version":4,"privacy":{"sendClipboardImage":true}}`))
	if err != nil {
		t.Fatal(err)
	}
	if versionFour.Privacy.SendClipboardImageWithSelection {
		t.Error("a version-4 document without the new key kept the selected-text-plus-image behavior of #4152")
	}
	explicitOn, err := Migrate([]byte(`{"version":1,"privacy":{"sendClipboardImageWithSelection":true}}`))
	if err != nil {
		t.Fatal(err)
	}
	if !explicitOn.Privacy.SendClipboardImageWithSelection {
		t.Error("an explicit together choice was not preserved")
	}
	rawOn, _ := json.Marshal(explicitOn)
	reloadedOn, err := Migrate(rawOn)
	if err != nil {
		t.Fatal(err)
	}
	if !reloadedOn.Privacy.SendClipboardImageWithSelection {
		t.Error("an explicit together choice did not survive a save and reload")
	}
	explicit, err := Migrate([]byte(`{"version":1,"privacy":{"sendClipboardImageWithSelection":false}}`))
	if err != nil {
		t.Fatal(err)
	}
	if explicit.Privacy.SendClipboardImageWithSelection {
		t.Error("an explicit text-only choice was not preserved")
	}
	raw, _ := json.Marshal(explicit)
	reloaded, err := Migrate(raw)
	if err != nil {
		t.Fatal(err)
	}
	if reloaded.Privacy.SendClipboardImageWithSelection {
		t.Error("an explicit text-only choice did not survive a save and reload")
	}
	unrelated, err := Migrate([]byte(`{"version":1,"privacy":{"notes":"sendClipboardImageWithSelection"}}`))
	if err != nil {
		t.Fatal(err)
	}
	if unrelated.Privacy.SendClipboardImageWithSelection {
		t.Error("unrelated text was mistaken for an explicit together choice")
	}
	if Defaults().Privacy.SendClipboardImageWithSelection {
		t.Error("a fresh install should default to text-only")
	}
}

// TestSoundPreset: older documents have none (the family's default
// cues); a Voxt preset becomes its system sounds, Soft the defaults, and
// the preset is not written again.
func TestSoundPreset(t *testing.T) {
	s, err := Migrate([]byte(`{"version":3,"audio":{"sounds":true}}`))
	if err != nil || !s.Audio.Sounds || s.Audio.StartSound != "" || s.Audio.StopSound != "" || s.Audio.SoundVolumeOrDefault() != 70 {
		t.Fatalf("old document: %+v %v", s.Audio, err)
	}
	for preset, want := range map[string][2]string{
		"soft": {"", ""}, "nope": {"", ""}, "hero": {"system:Hero", "system:Hero"}, "glass": {"system:Ping", "system:Ping"},
	} {
		s, err := Migrate([]byte(`{"version":5,"audio":{"sounds":true,"soundPreset":"` + preset + `"}}`))
		if err != nil || s.Audio.StartSound != want[0] || s.Audio.StopSound != want[1] || s.Audio.SoundPreset != "" {
			t.Errorf("%s: %+v %v", preset, s.Audio, err)
		}
	}
	// A choice already made wins over a stale preset.
	s, _ = Migrate([]byte(`{"audio":{"soundPreset":"hero","startSound":"tally"}}`))
	if s.Audio.StartSound != "tally" || s.Audio.StopSound != "" {
		t.Errorf("chosen: %+v", s.Audio)
	}
	data, _ := json.Marshal(Defaults())
	for _, key := range []string{"soundPreset", "startSound", "soundVolume"} {
		if strings.Contains(string(data), key) {
			t.Errorf("empty %s written: %s", key, data)
		}
	}
	s.Audio.StartSound, s.Audio.StopSound, s.Audio.SoundVolume = "system:Pop", "none", 40
	data, _ = json.Marshal(s)
	back, err := Migrate(data)
	if err != nil || back.Audio.StartSound != "system:Pop" || back.Audio.StopSound != "none" || back.Audio.SoundVolumeOrDefault() != 40 {
		t.Errorf("round trip: %+v %v", back.Audio, err)
	}
}

func TestDeviceNames(t *testing.T) {
	s := Defaults()
	s.Audio.Devices = []string{"a", " a ", "b"}
	s.Audio.DeviceNames = map[string]string{"a": "Mic A", "gone": "Old mic"}
	n := normalize(clone(s))
	if !reflect.DeepEqual(n.Audio.Devices, []string{"a", "b"}) || !reflect.DeepEqual(n.Audio.DeviceNames, map[string]string{"a": "Mic A"}) {
		t.Fatalf("normalized: %+v", n.Audio)
	}
	c := clone(n)
	c.Audio.DeviceNames["a"] = "changed"
	if n.Audio.DeviceNames["a"] != "Mic A" {
		t.Error("clone shares the names")
	}
	s.Audio.Devices, s.Audio.DeviceNames = nil, map[string]string{"x": "X"}
	if n := normalize(clone(s)); n.Audio.DeviceNames != nil {
		t.Errorf("names without devices: %v", n.Audio.DeviceNames)
	}
}

// TestMigrateOverlayOpacity: version 2 makes the overlay translucent,
// version 3 0.8 and rounder (24), but each keeps a value the user chose
// (anything but an older version's default).
func TestMigrateOverlayOpacity(t *testing.T) {
	for _, tc := range []struct {
		doc            string
		opacity, round float64
	}{
		{`{"version":1,"overlay":{"position":"bottom","opacity":1,"radius":16,"margin":96}}`, DefaultOpacity, DefaultRadius},
		{`{"version":1,"overlay":{"position":"bottom","opacity":0.9,"radius":10,"margin":96}}`, 0.9, 10},
		{`{"version":2,"overlay":{"position":"bottom","opacity":0.72,"radius":16,"margin":96}}`, DefaultOpacity, DefaultRadius},
		{`{"version":2,"overlay":{"position":"bottom","opacity":1,"radius":20,"margin":96}}`, 1, 20},
		{`{"version":2,"overlay":{"position":"bottom","opacity":0.6,"radius":16,"margin":96}}`, 0.6, DefaultRadius},
		{`{"version":3,"overlay":{"position":"bottom","opacity":0.72,"radius":16,"margin":96}}`, 0.72, 16},
		{`{"version":1}`, DefaultOpacity, DefaultRadius},
	} {
		s, err := Migrate([]byte(tc.doc))
		if err != nil || s.Overlay.Opacity != tc.opacity || s.Overlay.Radius != tc.round || s.Version != Version || s.Overlay.ShowTime {
			t.Errorf("%s: %+v %v", tc.doc, s.Overlay, err)
		}
	}
	if d := Defaults().Overlay; d.Opacity != 0.8 || d.Radius != 24 {
		t.Errorf("defaults %+v", d)
	}
	// The detection's settings are all zero (the package's defaults) and
	// stay out of the document.
	data, _ := json.Marshal(Defaults())
	if strings.Contains(string(data), `"vad"`) {
		t.Errorf("vad written: %s", data)
	}
}

// TestCleanOnByDefault: the sound processing is on in a fresh install and
// in every older document (it has no field there: zero is on), stays out
// of the document while it is on, and a choice to turn it off stays.
func TestCleanOnByDefault(t *testing.T) {
	if Defaults().Audio.Clean != (Clean{}) {
		t.Errorf("defaults %+v", Defaults().Audio.Clean)
	}
	for _, doc := range []string{`{"version":1}`, `{"version":3,"audio":{"sounds":true,"vad":{"off":true}}}`} {
		s, err := Migrate([]byte(doc))
		if err != nil || s.Audio.Clean.Off || !s.Audio.VAD.Off == strings.Contains(doc, "vad") {
			t.Errorf("%s: %+v %v", doc, s.Audio, err)
		}
	}
	data, _ := json.Marshal(Defaults())
	if strings.Contains(string(data), `"clean"`) {
		t.Errorf("clean written: %s", data)
	}
	s := Defaults()
	s.Audio.Clean.Off = true
	data, _ = json.Marshal(s)
	if m, err := Migrate(data); err != nil || !m.Audio.Clean.Off {
		t.Errorf("off lost: %s", data)
	}
}

// TestDefaultShortcutsAreTheFamilys: the defaults are VoxtNew's row of
// the ActNow family's table (actnowkit shortcuts.DefaultsOf, spec
// §10.2), in its canonical spelling, so that no two family apps default
// to the same keys (Auralink has fn).
func TestDefaultShortcutsAreTheFamilys(t *testing.T) {
	f := Defaults().Features
	ours := map[string]Hotkey{
		"transcribe": f.Transcribe.Hotkeys[0],
		"translate":  f.Translate.Hotkeys[0],
		"rewrite":    f.Rewrite.Hotkeys[0],
		"pasteLast":  f.PasteLast,
	}
	family := shortcuts.DefaultsOf("voxtnew")
	if len(family) != len(ours) || len(f.Transcribe.Hotkeys)+len(f.Translate.Hotkeys)+len(f.Rewrite.Hotkeys) != 3 {
		t.Fatalf("family %+v, ours %+v", family, ours)
	}
	for _, sc := range family {
		h, ok := ours[sc.ID]
		if !ok {
			t.Errorf("family shortcut %q has no setting", sc.ID)
			continue
		}
		// A modifier-only chord is a tap; a key with modifiers fires on
		// its press, which VoxtNew writes as a tap too.
		want := shortcuts.Tap
		if sc.ID == "pasteLast" {
			want = shortcuts.Press
		}
		if h.Keys != sc.Keys || h.Trigger != TriggerTap || sc.Trigger != want || !sc.Enabled {
			t.Errorf("%s: ours %+v, the family's %+v", sc.ID, h, sc)
		}
	}
}

// TestNoteShortcut: a document saved before the note shortcut existed
// gets Voxt 1.x's right Command, tapped; one the user turned off stays
// off, and a hand-written trigger is read as the tap it always is.
func TestNoteShortcut(t *testing.T) {
	s, err := Migrate([]byte(`{"version":4,"features":{"transcribe":{"hotkeys":[{"keys":"RightOption","trigger":"tap"}]}}}`))
	if err != nil || s.Features.Note != (Hotkey{Keys: "RightCommand", Trigger: TriggerTap}) {
		t.Fatalf("older document: %+v %v", s.Features.Note, err)
	}
	s.Features.Note = Hotkey{}
	data, _ := json.Marshal(s)
	if m, err := Migrate(data); err != nil || m.Features.Note.Keys != "" {
		t.Errorf("off lost: %+v %v", m.Features.Note, err)
	}
	m, err := Migrate([]byte(`{"version":4,"features":{"note":{"keys":" F5 ","trigger":"long"}}}`))
	if err != nil || m.Features.Note != (Hotkey{Keys: "F5", Trigger: TriggerTap}) {
		t.Errorf("hand-written: %+v %v", m.Features.Note, err)
	}
}

// TestNoteShortcutYieldsToTaken: a document from before the note shortcut
// whose shortcut already taps right Command keeps the note off, rather than
// the note's keys going silently to that shortcut.
func TestNoteShortcutYieldsToTaken(t *testing.T) {
	tapNote := Hotkey{Keys: DefaultNote, Trigger: TriggerTap}
	for _, tc := range []struct {
		name string
		doc  string
		want Hotkey
	}{
		{"transcribe taps it", `{"version":4,"features":{"transcribe":{"hotkeys":[{"keys":"RightCommand","trigger":"tap"}]}}}`, Hotkey{}},
		{"rewrite taps it, no trigger", `{"version":4,"features":{"rewrite":{"hotkeys":[{"keys":"RightCommand"}]}}}`, Hotkey{}},
		{"transcribe double taps it", `{"version":4,"features":{"transcribe":{"hotkeys":[{"keys":"RightCommand","trigger":"double"}]}}}`, tapNote},
		{"the note has its own keys", `{"version":4,"features":{"transcribe":{"hotkeys":[{"keys":"RightCommand","trigger":"tap"}]},"note":{"keys":"RightCommand","trigger":"tap"}}}`, tapNote},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, err := Migrate([]byte(tc.doc))
			if err != nil || s.Features.Note != tc.want {
				t.Errorf("note %+v, want %+v (%v)", s.Features.Note, tc.want, err)
			}
		})
	}
}

// TestMigrateShortcuts: version 4 moves the old defaults (Auralink's)
// to the family's, one by one, and keeps every shortcut the user chose.
func TestMigrateShortcuts(t *testing.T) {
	old := `{"version":3,"features":{
		"transcribe":{"hotkeys":[{"keys":"Fn","trigger":"tap"}]},
		"translate":{"hotkeys":[{"keys":"Fn+Shift"}]},
		"rewrite":{"hotkeys":[{"keys":"Fn+Control","trigger":"tap"}]},
		"pasteLast":{"keys":"Control+Command+V","trigger":"tap"}}}`
	s, err := Migrate([]byte(old))
	if err != nil || !reflect.DeepEqual(s.Features, Defaults().Features) || s.Version != Version {
		t.Fatalf("old defaults: %+v %v", s.Features, err)
	}
	chosen := `{"version":3,"features":{
		"transcribe":{"hotkeys":[{"keys":"Fn","trigger":"long"}]},
		"translate":{"hotkeys":[{"keys":"Fn+Shift","trigger":"tap"},{"keys":"F5","trigger":"tap"}]},
		"rewrite":{"hotkeys":[{"keys":"RightCommand","trigger":"tap"}]},
		"pasteLast":{"keys":"Control+Command+V","trigger":"double"}}}`
	s, err = Migrate([]byte(chosen))
	f := s.Features
	if err != nil || f.Transcribe.Hotkeys[0] != (Hotkey{"Fn", TriggerLong}) || len(f.Translate.Hotkeys) != 2 ||
		f.Rewrite.Hotkeys[0].Keys != "RightCommand" || f.PasteLast != (Hotkey{"Control+Command+V", TriggerDouble}) {
		t.Fatalf("chosen: %+v %v", f, err)
	}
	// Keys a later preset may use (Voxt 1.x's Command combo) are still the
	// user's choice in version 3.
	command := `{"version":3,"features":{
		"transcribe":{"hotkeys":[{"keys":"RightCommand","trigger":"tap"}]},
		"translate":{"hotkeys":[{"keys":"RightCommand+Shift","trigger":"tap"}]},
		"rewrite":{"hotkeys":[{"keys":"RightCommand+Option","trigger":"tap"}]}}}`
	s, err = Migrate([]byte(command))
	f = s.Features
	if err != nil || f.Transcribe.Hotkeys[0].Keys != "RightCommand" || f.Translate.Hotkeys[0].Keys != "RightCommand+Shift" ||
		f.Rewrite.Hotkeys[0].Keys != "RightCommand+Option" || f.PasteLast.Keys != DefaultPasteLast {
		t.Fatalf("version 3 right Command: %+v %v", f, err)
	}
	// Version 4 documents are the user's, even with fn.
	s, err = Migrate([]byte(strings.Replace(old, `"version":3`, `"version":4`, 1)))
	if err != nil || s.Features.Transcribe.Hotkeys[0].Keys != "Fn" || s.Features.PasteLast.Keys != "Control+Command+V" {
		t.Fatalf("version 4: %+v %v", s.Features, err)
	}
	// Partly old: each shortcut on its own.
	s, err = Migrate([]byte(`{"version":3,"features":{"transcribe":{"hotkeys":[{"keys":"Fn"}]},"rewrite":{"hotkeys":[{"keys":"F6"}]}}}`))
	if err != nil || s.Features.Transcribe.Hotkeys[0].Keys != DefaultTranscribe || s.Features.Rewrite.Hotkeys[0].Keys != "F6" ||
		s.Features.Translate.Hotkeys[0].Keys != DefaultTranslate || s.Features.PasteLast.Keys != DefaultPasteLast {
		t.Fatalf("partly old: %+v %v", s.Features, err)
	}
}

// TestShortcutPresets: a preset gives its keys to each shortcut still on
// a preset's keys and keeps the ones the user changed, added or removed;
// the preset shown is the one those shortcuts follow.
func TestShortcutPresets(t *testing.T) {
	tap := func(k string) []Hotkey { return []Hotkey{{Keys: k, Trigger: TriggerTap}} }
	f := Defaults().Features
	if got := PresetOf(f); got != PresetOption {
		t.Fatalf("defaults: preset %q", got)
	}
	if !ApplyPreset(&f, PresetFn) {
		t.Fatal("fn changed nothing")
	}
	want := Defaults().Features
	want.Transcribe.Hotkeys, want.Translate.Hotkeys, want.Rewrite.Hotkeys = tap("Fn"), tap("Fn+Shift"), tap("Fn+Control")
	want.PasteLast = Hotkey{Keys: "Control+Command+V", Trigger: TriggerTap}
	if !reflect.DeepEqual(f, want) || PresetOf(f) != PresetFn {
		t.Fatalf("fn: %+v, preset %q", f, PresetOf(f))
	}
	if !ApplyPreset(&f, PresetOption) || !reflect.DeepEqual(f, Defaults().Features) {
		t.Fatalf("back to right Option: %+v", f)
	}

	// Other keys, another trigger, a second shortcut: the user's.
	f.Transcribe.Hotkeys = tap("RightCommand")
	f.Translate.Hotkeys = append(tap(DefaultTranslate), Hotkey{Keys: "F5"})
	f.Rewrite.Hotkeys = []Hotkey{{Keys: DefaultRewrite, Trigger: TriggerLong}}
	user := f
	if !ApplyPreset(&f, PresetFn) || f.PasteLast != (Hotkey{Keys: "Control+Command+V", Trigger: TriggerTap}) {
		t.Fatalf("paste last: %+v", f.PasteLast)
	}
	f.PasteLast = user.PasteLast
	if !reflect.DeepEqual(f, user) {
		t.Fatalf("the user's shortcuts changed:\n%+v\n%+v", f, user)
	}
	// Every shortcut the user's: no preset, and choosing one changes none.
	f.PasteLast = Hotkey{Keys: "F6"}
	f.Rewrite.Hotkeys = nil
	user = f
	if PresetOf(f) != "" || ApplyPreset(&f, PresetFn) || !reflect.DeepEqual(f, user) {
		t.Fatalf("all the user's: %+v, preset %q", f, PresetOf(f))
	}

	// Two presets mixed: none shows; choosing one gives it every such shortcut.
	f = Defaults().Features
	f.Transcribe.Hotkeys = []Hotkey{{Keys: "Fn"}} // an older document's tap
	if got := PresetOf(f); got != "" {
		t.Fatalf("mixed: preset %q", got)
	}
	if !ApplyPreset(&f, PresetOption) || !reflect.DeepEqual(f, Defaults().Features) {
		t.Fatalf("mixed to right Option: %+v", f)
	}
	if ApplyPreset(&f, "unknown") || !reflect.DeepEqual(f, Defaults().Features) {
		t.Fatalf("unknown preset: %+v", f)
	}
	f = Defaults().Features
	if !ApplyPreset(&f, PresetCommand) {
		t.Fatal("command changed nothing")
	}
	wantCmd := Defaults().Features
	wantCmd.Transcribe.Hotkeys, wantCmd.Translate.Hotkeys, wantCmd.Rewrite.Hotkeys = tap("RightCommand"), tap("RightCommand+Shift"), tap("RightCommand+Option")
	wantCmd.PasteLast = Hotkey{Keys: "Control+Command+V", Trigger: TriggerTap}
	if !reflect.DeepEqual(f, wantCmd) || PresetOf(f) != PresetCommand {
		t.Fatalf("command: %+v preset %q", f, PresetOf(f))
	}
	f = Defaults().Features
	if !ApplyPreset(&f, PresetMouseMiddle) {
		t.Fatal("mouse middle changed nothing")
	}
	wantMouse := Defaults().Features
	wantMouse.Transcribe.Hotkeys = tap("Mouse3")
	wantMouse.Translate.Hotkeys = tap("Fn+Shift")
	wantMouse.Rewrite.Hotkeys = []Hotkey{{Keys: "Mouse3", Trigger: TriggerDouble}}
	wantMouse.PasteLast = Hotkey{Keys: "Control+Command+V", Trigger: TriggerTap}
	if !reflect.DeepEqual(f, wantMouse) || PresetOf(f) != PresetMouseMiddle {
		t.Fatalf("mouse middle: %+v preset %q", f, PresetOf(f))
	}
}

// TestBetaUpdates: betas follow the running version until the user
// chooses, older documents have no choice, and a choice either way stays.
func TestBetaUpdates(t *testing.T) {
	s, err := Migrate([]byte(`{"version":3}`))
	if err != nil || s.Updates.Beta != nil {
		t.Fatalf("older document: %+v %v", s.Updates, err)
	}
	for v, want := range map[string]bool{"0.1.0-beta.1": true, "1.0.0-rc.2": true, "0.1.0": false, "": false} {
		if got := s.Updates.BetaOn(v); got != want {
			t.Errorf("BetaOn(%q) = %t without a choice", v, got)
		}
	}
	data, _ := json.Marshal(Defaults())
	if strings.Contains(string(data), `"updates"`) {
		t.Errorf("updates written without a choice: %s", data)
	}
	for _, on := range []bool{true, false} {
		s := Defaults()
		s.Updates.Beta = &on
		data, _ := json.Marshal(s)
		m, err := Migrate(data)
		if err != nil || m.Updates.Beta == nil || *m.Updates.Beta != on {
			t.Fatalf("choice %t lost: %s", on, data)
		}
		for _, v := range []string{"0.1.0-beta.1", "0.1.0"} {
			if m.Updates.BetaOn(v) != on {
				t.Errorf("choice %t, running %s: %t", on, v, m.Updates.BetaOn(v))
			}
		}
	}
}

// TestMuteOutput: recordings mute the output unless the user turned it
// off; older documents (none, or the P1 placeholder's false that was
// never written) read as on, and a choice either way stays.
func TestMuteOutput(t *testing.T) {
	s, err := Migrate([]byte(`{"version":4}`))
	if err != nil || s.Audio.MuteOutput != nil || !s.Audio.MuteOn() || !Defaults().Audio.MuteOn() {
		t.Fatalf("older document: %+v %v", s.Audio, err)
	}
	if data, _ := json.Marshal(Defaults()); strings.Contains(string(data), "muteOutput") {
		t.Errorf("written without a choice: %s", data)
	}
	for _, on := range []bool{true, false} {
		s := Defaults()
		s.Audio.MuteOutput = &on
		data, _ := json.Marshal(s)
		m, err := Migrate(data)
		if err != nil || m.Audio.MuteOutput == nil || m.Audio.MuteOn() != on {
			t.Fatalf("choice %t lost: %s", on, data)
		}
		c := clone(m)
		*c.Audio.MuteOutput = !on
		if m.Audio.MuteOn() != on {
			t.Fatal("clone shares the choice")
		}
	}
}

// TestMigrateShowCard: each feature has its own card switch. The one
// switch of the 2.0.3 betas (features.showCard), on, turns all three on;
// Translate's own (2.0.1's) is read as it is; Rewrite's is on unless the
// document says off.
func TestMigrateShowCard(t *testing.T) {
	type cards struct{ transcribe, translate, rewrite bool }
	for _, tc := range []struct {
		doc  string
		want cards
	}{
		{`{"version":4,"features":{"translate":{"showCard":true}}}`, cards{false, true, true}},
		{`{"version":4,"features":{"translate":{"cleanup":true}}}`, cards{false, false, true}},
		{`{"version":4,"features":{"showCard":true,"translate":{}}}`, cards{true, true, true}},
		{`{"version":4,"features":{"rewrite":{"showCard":false}}}`, cards{false, false, false}},
		{`{"version":4,"features":{"transcribe":{"showCard":true},"rewrite":{"showCard":false}}}`, cards{true, false, false}},
	} {
		s, err := Migrate([]byte(tc.doc))
		f := s.Features
		if got := (cards{f.Transcribe.ShowCard, f.Translate.ShowCard, f.Rewrite.ShowCard}); err != nil || got != tc.want {
			t.Errorf("%s: cards %+v, want %+v (%v)", tc.doc, got, tc.want, err)
		}
		if f.ShowsCard("transcribe") != f.Transcribe.ShowCard || f.ShowsCard("translate") != f.Translate.ShowCard || f.ShowsCard("rewrite") != f.Rewrite.ShowCard {
			t.Errorf("%s: ShowsCard disagrees with the fields", tc.doc)
		}
		// Saved and read again, Rewrite's off stays off.
		out, _ := json.Marshal(s)
		again, err := Migrate(out)
		if g := again.Features; err != nil || (cards{g.Transcribe.ShowCard, g.Translate.ShowCard, g.Rewrite.ShowCard}) != tc.want {
			t.Errorf("%s: saved as %s, read back %+v", tc.doc, out, g)
		}
	}
}

// TestMigrateOptionsJSON: a setup's Options JSON becomes the request
// parameters' "options"; the parameters' own "options" wins.
func TestMigrateOptionsJSON(t *testing.T) {
	doc := `{"version":4,"providers":{"llm":[
		{"id":"ollama","generation":{"optionsJSON":"{\"num_ctx\": 8192}","extraBodyJSON":"{\"user\": \"me\"}"}},
		{"id":"omlx","generation":{"optionsJSON":"{\"num_ctx\": 1}","extraBodyJSON":"{\"options\": {}}"}}]}}`
	s, err := Migrate([]byte(doc))
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]any
	if json.Unmarshal([]byte(s.Providers.LLM[0].Generation.ExtraBodyJSON), &got) != nil || got["user"] != "me" || got["options"].(map[string]any)["num_ctx"] != 8192.0 {
		t.Errorf("folded %q", s.Providers.LLM[0].Generation.ExtraBodyJSON)
	}
	if s.Providers.LLM[1].Generation.ExtraBodyJSON != `{"options": {}}` {
		t.Errorf("kept %q", s.Providers.LLM[1].Generation.ExtraBodyJSON)
	}
}

// TestLiveLinesDefault: Lines is the default live text layout (11-09),
// for a document saved before too (it had no key unless Lines was
// chosen); One line, chosen, is written and read back.
func TestLiveLinesDefault(t *testing.T) {
	for _, tc := range []struct {
		doc  string
		want bool
	}{
		{`{"version":4}`, true},
		{`{"version":4,"overlay":{"liveLines":true}}`, true},
		{`{"version":4,"overlay":{"liveLines":false}}`, false},
	} {
		s, err := Migrate([]byte(tc.doc))
		if err != nil || s.Overlay.LiveLines != tc.want {
			t.Errorf("%s: LiveLines %v, want %v (%v)", tc.doc, s.Overlay.LiveLines, tc.want, err)
		}
		out, _ := json.Marshal(s)
		if again, err := Migrate(out); err != nil || again.Overlay.LiveLines != tc.want {
			t.Errorf("%s: saved as %s, read back %v", tc.doc, out, again.Overlay.LiveLines)
		}
	}
}

// TestDictionaryNotesUpgrade: 2.0.3's settings, which have no personal
// dictionary, read with none and its switch on; notes and the switch
// round-trip.
func TestDictionaryNotesUpgrade(t *testing.T) {
	old, err := Migrate([]byte(`{"version":4,"dictionary":{"enabled":true,"asrHints":true,"glossary":true,"speechContext":"Leo"}}`))
	if d := old.Dictionary; err != nil || d.Notes != "" || d.NotesOff || !d.Enabled || !d.Glossary || d.SpeechContext != "Leo" {
		t.Fatalf("2.0.3's dictionary: %+v %v", d, err)
	}
	for _, off := range []bool{false, true} {
		s := Defaults()
		s.Dictionary.Notes, s.Dictionary.NotesOff = "| 101 | `幺零幺` → 101 |\n\n```\nx | y\n```", off
		out, _ := json.Marshal(s)
		again, err := Migrate(out)
		if err != nil || again.Dictionary != s.Dictionary {
			t.Errorf("saved as %s, read back %+v (%v)", out, again.Dictionary, err)
		}
	}
}

// TestReturnFinishesDefault: Return finishes a recording by default and
// for a document saved before the setting existed; an explicit choice
// survives. The switch was Transcribe's until it covered every feature:
// its choice carries over, and the new field wins once it is written.
func TestReturnFinishesDefault(t *testing.T) {
	if !Defaults().Features.ReturnFinishes {
		t.Fatal("Return does not finish a recording by default")
	}
	old, err := Migrate([]byte(`{"version":4,"features":{"transcribe":{"hotkeys":[{"keys":"RightOption","trigger":"tap"}]}}}`))
	if err != nil || !old.Features.ReturnFinishes {
		t.Fatalf("old document: %v %v", old.Features.ReturnFinishes, err)
	}
	for _, on := range []bool{false, true} {
		s := Defaults()
		s.Features.ReturnFinishes = on
		data, _ := json.Marshal(s)
		back, err := Migrate(data)
		if err != nil || back.Features.ReturnFinishes != on {
			t.Errorf("%v round trip: %v %v", on, back.Features.ReturnFinishes, err)
		}
	}
	off, err := Migrate([]byte(`{"version":5,"features":{"transcribe":{"returnFinishes":false}}}`))
	if err != nil || off.Features.ReturnFinishes {
		t.Errorf("Transcribe's switch turned off: %v %v", off.Features.ReturnFinishes, err)
	}
	both, err := Migrate([]byte(`{"version":5,"features":{"returnFinishes":true,"transcribe":{"returnFinishes":false}}}`))
	if err != nil || !both.Features.ReturnFinishes {
		t.Errorf("the shortcuts' switch on over Transcribe's old one: %v %v", both.Features.ReturnFinishes, err)
	}
}

// TestStrictShortcutsDefault: Strict shortcuts is off by default and for
// a document saved before it existed (Voxt 1.x's common stop); on is
// written and read back (#3823).
func TestStrictShortcutsDefault(t *testing.T) {
	if Defaults().Features.StrictShortcuts {
		t.Error("on by default")
	}
	s, err := Migrate([]byte(`{"version":4,"features":{"transcribe":{"hotkeys":[{"keys":"RightOption","trigger":"tap"}]}}}`))
	if err != nil || s.Features.StrictShortcuts {
		t.Fatalf("old document: %v %v", s.Features.StrictShortcuts, err)
	}
	s.Features.StrictShortcuts = true
	data, _ := json.Marshal(s)
	if back, err := Migrate(data); err != nil || !back.Features.StrictShortcuts {
		t.Errorf("round trip: %v %v", back.Features.StrictShortcuts, err)
	}
}

// TestLearnOnForFreshInstalls: Learn from my corrections is on for a new
// install and saved when off; a document from before version 7, which
// left it out when off, keeps it off, and one that had it on keeps it on.
func TestLearnOnForFreshInstalls(t *testing.T) {
	if s, err := Migrate(nil); err != nil || !s.Dictionary.Learn {
		t.Fatalf("fresh install: learn %t %v", s.Dictionary.Learn, err)
	}
	for doc, want := range map[string]bool{
		`{"version":6,"dictionary":{"enabled":true}}`:              false,
		`{"version":6,"dictionary":{"enabled":true,"learn":true}}`: true,
	} {
		if s, err := Migrate([]byte(doc)); err != nil || s.Dictionary.Learn != want {
			t.Errorf("%s: learn %t, want %t (%v)", doc, s.Dictionary.Learn, want, err)
		}
	}
	off := Defaults()
	off.Dictionary.Learn = false
	data, _ := json.Marshal(off)
	if s, err := Migrate(data); err != nil || s.Dictionary.Learn {
		t.Fatalf("turned off and saved: learn %t %v", s.Dictionary.Learn, err)
	}
}

// TestPolishInstructionDefault: Rewrite polishes the spoken instruction
// by default, for fresh installs and for documents saved before the
// switch; off is written and read back (wall 162).
func TestPolishInstructionDefault(t *testing.T) {
	if !Defaults().Features.Rewrite.PolishInstruction {
		t.Fatal("the spoken instruction is not polished by default")
	}
	old, err := Migrate([]byte(`{"version":5,"features":{"rewrite":{"cleanup":true,"showCard":true}}}`))
	if err != nil || !old.Features.Rewrite.PolishInstruction {
		t.Fatalf("old document: %v %v", old.Features.Rewrite.PolishInstruction, err)
	}
	for _, on := range []bool{false, true} {
		s := Defaults()
		s.Features.Rewrite.PolishInstruction = on
		data, _ := json.Marshal(s)
		back, err := Migrate(data)
		if err != nil || back.Features.Rewrite.PolishInstruction != on {
			t.Errorf("%v round trip: %v %v", on, back.Features.Rewrite.PolishInstruction, err)
		}
	}
}

// TestOverlayFace: the overlays follow the Appearance theme unless their
// colours are chosen (wall 181), and an earlier Colours → Dark is kept.
func TestOverlayFace(t *testing.T) {
	s := Defaults()
	if s.Overlay.Face != "" {
		t.Fatalf("default face %q, want the Appearance theme's", s.Overlay.Face)
	}
	for _, tc := range []struct {
		face, theme  string
		system, want bool
	}{
		{"", ThemeSystem, true, true}, {"", ThemeSystem, false, false}, {"", ThemeTransparent, true, true},
		{"", ThemeDark, false, true}, {"", ThemeLight, true, false},
		{FaceLight, ThemeDark, true, false}, {FaceDark, ThemeLight, false, true},
	} {
		s.Overlay.Face, s.Appearance.Theme = tc.face, tc.theme
		if got := OverlayDark(s, tc.system); got != tc.want {
			t.Errorf("face %q theme %q system dark %v: dark %v", tc.face, tc.theme, tc.system, got)
		}
	}
	old := Defaults()
	old.Overlay.OldDark = true
	if got := normalize(old).Overlay; got.Face != FaceDark || got.OldDark {
		t.Fatalf("an earlier Colours → Dark became face %q (old %v)", got.Face, got.OldDark)
	}
}
