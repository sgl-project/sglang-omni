package main

import (
	"slices"
	"testing"
)

// TestSpeechModelsPageOrder: the Speech models page lists what runs on
// this Mac, System dictation among it, then the remote services: #3594
// and #3598 each added theirs below the local models, and the merge put
// System dictation first.
func TestSpeechModelsPageOrder(t *testing.T) {
	a, fs, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.dictation.SetHelper(fs) // as helperChanged does for a helper with speech.*
	a.navigate(modelsPath)
	frames(tt)
	texts := tt.Texts()
	local, dictation := slices.Index(texts, "Speech models"), slices.Index(texts, "System dictation")
	online := slices.Index(texts[dictation+1:], "Online services")
	if online >= 0 {
		online += dictation + 1
	}
	if local < 0 || dictation < 0 || online < 0 || !(local < dictation && dictation < online) {
		t.Fatalf("Speech models %d, System dictation %d, Online services %d: %q", local, dictation, online, texts)
	}
}
