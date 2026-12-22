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

// Only supplement short replies after a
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
		video := taskVideoID(taskSourceURL(args.URL))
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
			id = taskVideoID(taskSourceURL(raw))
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
		if args.Action == "read" && taskVideoID(taskSourceURL(args.URL)) == id {
			return id
		}
	}
	return ""
}

type taskCover struct {
	image *taskCoverBitmap
	title string
}

func (a *app) taskVideoTitle(id string) string { return a.covers[id].title }

func (a *app) taskVideoCover(id string) (*taskCoverBitmap, bool) {
	cover, ok := a.covers[id]
	return cover.image, ok && cover.image == nil
}

// Loading is explicit. The thumbnail service receives only a validated video
// ID, never the query string, session cookies or the words of the task.
func (a *app) loadTaskVideoCover(id string) {
	if taskVideoSite(id) == "" {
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
		cover := fetchTaskCover(client.Transport, id)
		a.post(func() {
			if cover.image == nil {
				delete(a.covers, id)
				a.toast(i18n.T("Could not load the video thumbnail. You can still open the link."))
			} else {
				a.covers[id] = cover
			}
			if w := a.panel.win.w; w != nil {
				w.Invalidate()
			}
		})
	})
}

func fetchTaskCover(transport http.RoundTripper, id string) taskCover {
	if taskVideoSite(id) == "" {
		return taskCover{}
	}
	client := http.Client{Transport: transport, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
	defer cancel()
	address, title := "https://i.ytimg.com/vi/"+id+"/mqdefault.jpg", ""
	if taskVideoSite(id) == "Bilibili" {
		address, title = taskBiliMetadata(ctx, &client, id)
		if address == "" {
			return taskCover{}
		}
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, address, nil)
	if err != nil {
		return taskCover{}
	}
	resp, err := client.Do(req)
	if err != nil {
		return taskCover{}
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return taskCover{}
	}
	const limit = 512 << 10
	data, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
	if err != nil || len(data) > limit {
		return taskCover{}
	}
	cfg, err := jpeg.DecodeConfig(bytes.NewReader(data))
	if err != nil || cfg.Width > 640 || cfg.Height > 480 {
		return taskCover{}
	}
	img, err := jpeg.Decode(bytes.NewReader(data))
	if err != nil {
		return taskCover{}
	}
	return taskCover{image: newTaskCoverBitmap(img), title: title}
}

func (a *app) prefetchTaskCover(item *taskItem, snap harness.Snapshot) {
	// Only an approved, successful video read can prefetch its matching cover.
	if snap.State == harness.Waiting && !item.private {
		for _, id := range approvedTaskCovers(snap) {
			a.loadTaskVideoCover(id)
		}
	}
}

// Each ID must have its own successful read in this turn. A list does
// not grant permission to fetch unrelated videos from the same provider.
func approvedTaskCovers(s harness.Snapshot) []string {
	r := taskAnswerWithVideo(s).Result
	if r == nil {
		return nil
	}
	approved := map[string]bool{}
	for _, step := range s.Steps {
		if step.Tool != "voxt_browser" || !step.Done || step.Failed || step.Denied {
			continue
		}
		args := stepArgs(step)
		if args.Action == "read" {
			approved[taskVideoID(taskSourceURL(args.URL))] = true
		}
	}
	var ids []string
	for _, p := range r.Previews {
		if p.VideoID != "" && approved[p.VideoID] {
			ids = append(ids, p.VideoID)
			delete(approved, p.VideoID)
			if len(ids) == 5 {
				break
			}
		}
	}
	return ids
}
