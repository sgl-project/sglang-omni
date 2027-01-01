package sglive

import (
	"io"
	"os"
	"testing"
)

func TestVocodePipe(t *testing.T) {
	in, out, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	r := Run{input: out}
	var got VocodeRequest
	g := Gateway{Vocode: func(req VocodeRequest) { got = req }}
	r.said([]byte(`{"event":"vocode","tool":"delegate_to_vocode","number":7,"text":"生成报告"}`), g)
	if got != (VocodeRequest{Tool: "delegate_to_vocode", Number: 7, Text: "生成报告"}) {
		t.Fatal(got)
	}
	r.VocodeNotice("Vocode #7 · Working")
	out.Close()
	data, err := io.ReadAll(in)
	if err != nil || string(data) != `{"vocode_notice":"Vocode #7 · Working"}`+"\n" {
		t.Fatalf("%q %v", data, err)
	}
}
