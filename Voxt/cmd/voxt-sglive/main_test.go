package main

import (
	"bytes"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

const recordings = "../../internal/sglive/testdata/"

func TestRunPrintsTheTask(t *testing.T) {
	url := sglivetest.Serve(t, sglivetest.Lines(t, recordings+"look.txt"))
	var out bytes.Buffer
	if err := run(t.Context(), url, strings.NewReader("write Ada in the name box\n"), &out, nil); err != nil {
		t.Fatal(err)
	}
	want := "user_text write Ada in the name box\ntask look: write Ada in the name box\naction click Full name\naction type Ada\ndone The name is Ada.\n-- ended\n"
	if out.String() != want {
		t.Errorf("printed\n%s\nwant\n%s", out.String(), want)
	}
}

// With no one left to answer, a confirmation is declined.
func TestRunDeclinesAtTheEndOfTheInput(t *testing.T) {
	url := sglivetest.Serve(t, sglivetest.Lines(t, recordings+"declined.txt"))
	var out bytes.Buffer
	if err := run(t.Context(), url, strings.NewReader("send the form\n"), &out, nil); err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(out.String(), "declined click Submit\n-- ended\n") {
		t.Errorf("printed\n%s", out.String())
	}
}
