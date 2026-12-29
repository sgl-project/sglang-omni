//go:build windows

package main

import "testing"

func TestSelectionBinding(t *testing.T) {
	source := selectionReading{available: true, location: 2, length: 4}
	first := bindSelection(30, 41, 57, source)
	if first == "" || first != bindSelection(30, 41, 57, source) {
		t.Fatal("unchanged focus lost its binding")
	}
	other := source
	other.digest[0]++
	moved := source
	moved.location++
	for _, value := range []string{
		bindSelection(30, 42, 57, source), bindSelection(31, 41, 57, source),
		bindSelection(30, 41, 58, source), bindSelection(30, 41, 57, other), bindSelection(30, 41, 57, moved),
	} {
		if first == value {
			t.Fatal("changed control, range or text retained a binding")
		}
	}
}
