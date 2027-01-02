package sglive

import "testing"

func TestCaptionsFromBar(t *testing.T) {
	var got string
	g := Gateway{Captions: func(action string) { got += action + " " }}
	r := &Run{}
	for _, v := range []string{"show", "top", "bottom", "hide", "launch", ""} {
		r.said([]byte(`{"event":"captions","action":"`+v+`"}`), g)
	}
	r.said([]byte(`{"event":"other","action":"show"}`), g)
	if got != "show top bottom hide " {
		t.Fatal(got)
	}
}
