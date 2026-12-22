package main

import (
	"bytes"
	"image"
	"image/jpeg"
	"io"
	"net/http"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func TestTaskVideoReadPreview(t *testing.T) {
	const url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
	s := harness.Snapshot{Result: "Me at the zoo\n9.22 s → 17.12 s", Words: []string{"Play " + url}, Steps: []harness.Step{{Tool: "voxt_browser", Input: `{"action":"read","url":"` + url + `"}`, Done: true}}}
	for _, input := range []string{s.Steps[0].Input, ""} {
		s.Steps[0].Input = input
		if (readVideoCover(s) != "") != (input != "") {
			t.Fatal("only a live video read may fetch the cover")
		}
		a := taskAnswerWithVideo(s)
		if a.copyText() != s.Result || a.pasteText() != s.Result {
			t.Fatal("unexpected video copy or insert")
		}
		if a.Give != s.Result || a.Result == nil || a.Result.Previews[0].URL != url || a.Result.Previews[0].Title != "Me at the zoo" {
			t.Fatalf("%+v", a)
		}
	}
	s.Steps[0].Denied = true
	if taskAnswerWithVideo(s).Result != nil {
		t.Fatal("denied step gave a preview")
	}
}
func TestTaskVideoCoverNetwork(t *testing.T) {
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 32, 18)), nil); err != nil {
		t.Fatal(err)
	}
	calls := 0
	tr := taskCoverTransport(func(req *http.Request) (*http.Response, error) {
		calls++
		if req.URL.String() != "https://i.ytimg.com/vi/jNQXAC9IVRw/mqdefault.jpg" || len(req.Header) != 0 {
			t.Fatal(req.URL)
		}
		return &http.Response{StatusCode: 200, Body: io.NopCloser(bytes.NewReader(buf.Bytes()))}, nil
	})
	if fetchTaskCover(tr, "../unsafe").image != nil || fetchTaskCover(tr, "jNQXAC9IVRw").image == nil || calls != 1 {
		t.Fatal("unexpected thumbnail request")
	}
}

type taskCoverTransport func(*http.Request) (*http.Response, error)

func (f taskCoverTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestTaskCoverRevocation(t *testing.T) {
	const raw = "https://www.youtube.com/watch?v=jNQXAC9IVRw&token=demo#private"
	step := harness.Step{Tool: "voxt_browser", Input: `{"action":"read","url":"` + raw + `"}`, Done: true}
	s := harness.Snapshot{Result: "summary", Steps: []harness.Step{step}}
	a := taskAnswerWithVideo(s)
	if a.copyText() != "summary" || a.Result.Previews[0].URL != raw {
		t.Fatal(a.copyText())
	}
	step.Denied = true
	step.Done = false // Denial is visible before the tool result.
	s.Steps = append(s.Steps, step)
	for _, s.Result = range []string{"summary", raw} {
		if len(approvedTaskCovers(s)) != 0 {
			t.Fatal("revoked cover")
		}
	}
}

func TestTaskCoverConsentPerVideo(t *testing.T) {
	const one = "https://youtu.be/jNQXAC9IVRw"
	const two = "https://www.bilibili.com/video/BV17x411w7KC/"
	read := func(url string) harness.Step {
		return harness.Step{Tool: "voxt_browser", Done: true, Input: `{"action":"read","url":"` + url + `"}`}
	}
	denied := read("https://www.youtube.com/watch?v=jNQXAC9IVRw&t=1")
	denied.Denied = true
	s := harness.Snapshot{Result: one + "\n" + two, Steps: []harness.Step{read(one), read(two), denied}}
	if ids := approvedTaskCovers(s); len(ids) != 1 || ids[0] != "bilibili:BV17x411w7KC" {
		t.Fatal(ids)
	}
	s.Steps = append(s.Steps, read(one))
	if ids := approvedTaskCovers(s); len(ids) != 2 {
		t.Fatal(ids)
	}
}
