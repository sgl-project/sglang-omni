package home

import "testing"

// TestEraseSplitsAStroke: the eraser cuts a stroke in two where it
// crosses it and leaves a stroke it does not reach as it was.
func TestEraseSplitsAStroke(t *testing.T) {
	line := Stroke{Color: "#000", Width: 2, Points: [][2]float32{{0, 0}, {10, 0}, {20, 0}, {30, 0}, {40, 0}}}
	far := Stroke{Color: "#f00", Width: 2, Points: [][2]float32{{0, 100}, {10, 100}}}
	got := Erase([]Stroke{line, far}, 20, 0, 4)
	want := []Stroke{
		{Color: "#000", Width: 2, Points: [][2]float32{{0, 0}, {10, 0}}},
		{Color: "#000", Width: 2, Points: [][2]float32{{30, 0}, {40, 0}}},
		far,
	}
	if !StrokesEqual(got, want) {
		t.Fatalf("erased %+v, want %+v", got, want)
	}
	if StrokesEqual(got, []Stroke{line, far}) {
		t.Fatal("an erased drawing equals the one before it")
	}
}
