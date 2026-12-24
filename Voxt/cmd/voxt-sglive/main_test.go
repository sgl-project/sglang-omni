package main

import (
	"bytes"
	"io"
	"strings"
	"testing"
	"time"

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

// typist types its line when the output shows the cue, and then ends the input.
type typist struct {
	bytes.Buffer
	cue, line string
	input     *io.PipeWriter
}

func (y *typist) Write(p []byte) (int, error) {
	if strings.Contains(string(p), y.cue) {
		go func() {
			_, _ = io.WriteString(y.input, y.line) // an error fails the test: the line is missing
			_ = y.input.Close()                    // always nil
		}()
	}
	return y.Buffer.Write(p)
}

// The line after a question answers it. It is a request only if it replaces the
// task, and the program then stays until that one ends.
func TestRunAnswersAQuestion(t *testing.T) {
	for recording, tc := range map[string]struct{ line, end string }{
		"question":          {"Friday\n", "question_answered Friday\ndone Booked for Friday.\n-- ended\n"},
		"question_replaced": {"new task: open the form\n", "task look: open the form\ndone The form is open.\n-- ended\n"},
	} {
		t.Run(recording, func(t *testing.T) {
			url := sglivetest.Serve(t, sglivetest.Lines(t, recordings+recording+".txt"))
			in, input := io.Pipe()
			out := typist{cue: "Which day?", line: tc.line, input: input}
			if err := run(t.Context(), url, io.MultiReader(strings.NewReader("book the workshop\n"), in), &out, nil); err != nil {
				t.Fatal(err)
			}
			if !strings.HasSuffix(out.String(), tc.end) {
				t.Errorf("printed\n%s", out.String())
			}
		})
	}
}

// Note (Jiaxin Deng): the y must not go out as a request, which would decline the other client's action.
func TestRunLeavesTheConfirmationOfAnotherClient(t *testing.T) {
	url := sglivetest.Serve(t, []string{`> {"type":"hello","pid":1}`,
		`< {"request": "other", "type":"confirm_request","action":{"action":"click","element":"Submit"},"id":1}`})
	in, input := io.Pipe()
	out := typist{cue: "confirm_request", line: "y\nn\n", input: input}
	ended := make(chan error, 1)
	go func() { ended <- run(t.Context(), url, in, &out, nil) }()
	select {
	case err := <-ended:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("y or n went out as a request, and the program waits for its end")
	}
	const refused = "no confirmation of your request is open\n"
	if want := "confirm_request click Submit\n" + refused + refused; out.String() != want {
		t.Errorf("printed\n%s\nwant\n%s", out.String(), want)
	}
}

// The hint stays on the program's own confirmation, and y approves it.
func TestRunConfirmsItsOwnRequest(t *testing.T) {
	url := sglivetest.Serve(t, sglivetest.Lines(t, recordings+"confirmed.txt"))
	in, input := io.Pipe()
	out := typist{cue: "click Submit? y or n", line: "y\n", input: input}
	if err := run(t.Context(), url, io.MultiReader(strings.NewReader("send the form\n"), in), &out, nil); err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(out.String(), "done Sent.\n-- ended\n") {
		t.Errorf("printed\n%s", out.String())
	}
}
