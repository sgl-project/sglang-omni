package main

import (
	"bytes"
	"context"
	"image/jpeg"
	"io"
	"net/http"
	"regexp"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

var taskVideoAddress = regexp.MustCompile(`https?://[^[:space:]<>()，。！？、]+`)

// Keep Copy and Insert unchanged. Only supplement short replies after a
// successful read of one video. Never infer a link from untrusted prose.
func taskAnswerWithVideo(s harness.Snapshot) taskAnswerViewState {
	a := taskAnswer(s.Result)
	if a.Code || a.Result != nil || a.Give == "" || strings.Contains(a.Give, "://") || utf8.RuneCountInString(a.Give) > 350 {
		return a
	}
	var raw, id string
	savedBrowser := false
	for _, step := range s.Steps {
		if step.Tool != "voxt_browser" || !step.Done || step.Failed || step.Denied {
			continue
		}
		if step.Input == "" {
			savedBrowser = true
			continue
		}
		args := stepArgs(step)
		if args.Action != "read" {
			continue
		}
		video := taskYouTubeID(taskSourceURL(args.URL))
		if video == "" || id != "" && id != video {
			return a
		}
		raw, id = args.URL, video
	}
	// Saved steps omit tool inputs. Keep the one explicit user URL available
	// for manual preview without requesting anything when history opens.
	if id == "" && savedBrowser {
		links := taskVideoAddress.FindAllString(strings.Join(s.Words, " "), 2)
		if len(links) == 1 {
			raw = links[0]
			id = taskYouTubeID(taskSourceURL(raw))
		}
	}
	if id == "" {
		return a
	}
	title, summary, _ := strings.Cut(a.Give, "\n")
	a.Result = &taskResult{Kind: "link", Previews: []*taskSourcePreview{taskPreview(taskSourceURL(raw), raw, title, summary)}}
	return a
}

func readVideoCover(s harness.Snapshot) string {
	answer := taskAnswerWithVideo(s)
	if answer.Result == nil || len(answer.Result.Previews) != 1 {
		return ""
	}
	id := answer.Result.Previews[0].VideoID
	if id == "" {
		return ""
	}
	for _, step := range s.Steps {
		if step.Tool != "voxt_browser" || !step.Done || step.Denied || step.Failed {
			continue
		}
		args := stepArgs(step)
		if args.Action == "read" && taskYouTubeID(taskSourceURL(args.URL)) == id {
			return id
		}
	}
	return ""
}

type taskCover struct{ image *taskCoverBitmap }

func (a *app) taskVideoCover(id string) (*taskCoverBitmap, bool) {
	cover, ok := a.covers[id]
	return cover.image, ok && cover.image == nil
}

// Loading is explicit. The thumbnail service receives only a validated video
// ID, never the query string, session cookies or the words of the task.
func (a *app) loadTaskVideoCover(id string) {
	if !taskVideoIDPattern.MatchString(id) {
		return
	}
	if _, ok := a.covers[id]; ok {
		return
	}
	if a.covers == nil {
		a.covers = make(map[string]taskCover)
	}
	if len(a.covers) >= 16 {
		for key, v := range a.covers {
			if v.image != nil {
				delete(a.covers, key)
				break
			}
		}
		if len(a.covers) >= 16 {
			return
		}
	}
	a.covers[id] = taskCover{}
	client := a.networkFor(a.prefs).Client
	a.async(func() {
		bitmap := fetchTaskCover(client.Transport, id)
		a.post(func() {
			if bitmap == nil {
				delete(a.covers, id)
				a.toast(i18n.T("Could not load the video thumbnail. You can still open the link."))
			} else {
				a.covers[id] = taskCover{image: bitmap}
			}
			if w := a.panel.win.w; w != nil {
				w.Invalidate()
			}
		})
	})
}

func fetchTaskCover(transport http.RoundTripper, id string) *taskCoverBitmap {
	if !taskVideoIDPattern.MatchString(id) {
		return nil
	}
	client := http.Client{Transport: transport, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "https://i.ytimg.com/vi/"+id+"/mqdefault.jpg", nil)
	if err != nil {
		return nil
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil
	}
	const limit = 512 << 10
	data, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
	if err != nil || len(data) > limit {
		return nil
	}
	cfg, err := jpeg.DecodeConfig(bytes.NewReader(data))
	if err != nil || cfg.Width > 640 || cfg.Height > 480 {
		return nil
	}
	img, err := jpeg.Decode(bytes.NewReader(data))
	if err != nil {
		return nil
	}
	return newTaskCoverBitmap(img)
}

func (a *app) prefetchTaskCover(item *taskItem, snap harness.Snapshot) {
	// Only an approved, successful video read can prefetch its matching cover.
	if snap.State == harness.Waiting && !item.private {
		if id := readVideoCover(snap); id != "" {
			a.loadTaskVideoCover(id)
		}
	}
}
