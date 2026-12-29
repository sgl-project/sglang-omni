package main

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"regexp"
	"strings"
	"sync"
	"time"
	"unicode"
)

// No account, settings or audio go to the activity feeds. Only request
// public lists, and only after opening the panel. Following upstream MLX
// is deliberately separate from the MLX revision in a packaged runtime.
const (
	activityReleases = iota
	activityVoxt
	activityNative
	activitySGLive
	activityMLX
	activityCount
	activityPeriod = 5 * time.Minute
	mlxWeb         = "https://github.com/ml-explore/mlx"
)

var projectFeeds = [activityCount]string{
	releasesURL,
	projectAPI + "/commits?sha=main&path=Voxt&per_page=3",
	projectAPI + "/commits?sha=main&path=sglang_omni_mlx%2Fnative&per_page=2",
	projectAPI + "/commits?sha=main&path=examples%2Fsglive&per_page=2",
	"https://api.github.com/repos/ml-explore/mlx/commits?per_page=1",
}

type projectChange struct {
	subject, address string
	when             time.Time
}
type projectPage struct {
	etag    string
	items   []projectChange
	checked time.Time
	offline bool
}
type projectPages [activityCount]projectPage
type projectCommit struct {
	SHA    string
	Commit struct {
		Message   string
		Committer struct{ Date time.Time }
	}
}

var projectHash = regexp.MustCompile("^[a-f0-9]{40}$")

func changeSubject(message string) string {
	first, _, _ := strings.Cut(message, "\n")
	clean := strings.Map(func(r rune) rune {
		if unicode.IsControl(r) || unicode.Is(unicode.Cf, r) {
			return -1
		}
		return r
	}, first)
	words := []rune(strings.Join(strings.Fields(clean), " "))
	if len(words) > 128 {
		return string(words[:127]) + "…"
	}
	return string(words)
}

func projectReleaseItems(list []ghRelease) []projectChange {
	var result []projectChange
	for _, platform := range []string{"darwin", "windows"} {
		var entry projectChange
		if rel, _, ok := newestRelease(list, platform, true); ok {
			prefix := "voxt-v"
			if platform == "windows" {
				prefix = "voxt-win-v"
			}
			entry = projectChange{subject: rel.Version, address: projectWeb + "/releases/tag/" + prefix + rel.Version}
		}
		result = append(result, entry)
	}
	return result
}

func projectCommitItems(feed int, commits []projectCommit) []projectChange {
	web := projectWeb
	if feed == activityMLX {
		web = mlxWeb
	}
	var entries []projectChange
	for _, item := range commits {
		if !projectHash.MatchString(item.SHA) {
			continue
		}
		title := changeSubject(item.Commit.Message)
		if title == "" {
			title = item.SHA[:8]
		}
		entries = append(entries, projectChange{subject: title, address: web + "/commit/" + item.SHA, when: item.Commit.Committer.Date})
		if len(entries) >= []int{0, 3, 2, 2, 1}[feed] {
			break
		}
	}
	return entries
}

func readProjectPage(ctx context.Context, client *http.Client, agent, address string, feed int, old projectPage) (projectPage, error) {
	page := old
	page.offline = true
	var tag string
	var err error
	if feed == activityReleases {
		var list []ghRelease
		list, tag, err = fetchReleases(ctx, client, address, agent, old.etag)
		if err == nil && list != nil {
			page.items = projectReleaseItems(list)
		}
	} else {
		var commits []projectCommit
		commits, tag, err = fetchProjectList[projectCommit](ctx, client, address, agent, old.etag, 1<<20)
		if err == nil && commits != nil {
			page.items = projectCommitItems(feed, commits)
		}
	}
	if err != nil {
		return page, err
	}
	if page.items == nil {
		return page, fmt.Errorf("no valid project data for feed %d", feed)
	}
	page.etag, page.checked, page.offline = tag, time.Now(), false
	return page, nil
}

// Updating one list never drops the last successful reads of other lists.
func readProjectActivity(ctx context.Context, client *http.Client, agent string, addresses [activityCount]string, old projectPages) (projectPages, bool) {
	var next projectPages
	var limited [activityCount]bool
	var jobs sync.WaitGroup
	for i, address := range addresses {
		if address == "" {
			next[i] = old[i]
			continue
		}
		jobs.Go(func() {
			page, err := readProjectPage(ctx, client, agent, address, i, old[i])
			limited[i] = errors.Is(err, errRateLimited)
			next[i] = page
		})
	}
	jobs.Wait()
	for _, blocked := range limited {
		if blocked {
			return next, true
		}
	}
	return next, false
}

type projectActivityWatch struct {
	pages        projectPages
	open, busy   bool
	seq          uint64
	timer        *time.Timer
	cancel       context.CancelFunc
	limitedUntil time.Time
	// Test hosts use their own local feeds.
	feeds [activityCount]string
}

func (a *app) showProjectActivity(on bool) {
	w := &a.projectWatch
	if !on {
		if w.timer != nil {
			w.timer.Stop()
			w.timer = nil
		}
		if w.cancel != nil {
			w.cancel()
			w.cancel = nil
		}
		if w.open {
			w.seq++
		}
		w.open, w.busy = false, false
		return
	}
	w.open = true
	a.refreshProjectActivity()
}

func (a *app) scheduleProjectActivity() {
	w := &a.projectWatch
	if a.win == nil || !w.open || a.quitting {
		return
	}
	if w.timer != nil {
		w.timer.Stop()
	}
	seq := w.seq
	w.timer = time.AfterFunc(max(activityPeriod, time.Until(w.limitedUntil)), func() {
		a.post(func() {
			if w.seq != seq || !w.open {
				return
			}
			if a.quitting || a.shownPath() != "/settings/about" || !a.win.IsVisible() {
				a.showProjectActivity(false)
				return
			}
			a.loadProjectActivity(true)
		})
	})
}

func (a *app) refreshProjectActivity() { a.loadProjectActivity(false) }

func (a *app) loadProjectActivity(automatic bool) {
	w := &a.projectWatch
	if !w.open || w.busy || a.quitting {
		return
	}
	if time.Now().Before(w.limitedUntil) {
		a.scheduleProjectActivity()
		return
	}
	if w.timer != nil {
		w.timer.Stop()
		w.timer = nil
	}
	w.busy = true
	w.seq++
	seq, previous, feeds := w.seq, w.pages, w.feeds
	if feeds[0] == "" {
		feeds = projectFeeds
	}
	// Keep automatic requests under the public API budget. MLX commits
	// outside Voxt are checked on alternate ticks or any manual refresh.
	if automatic && time.Since(previous[activityMLX].checked) < 2*activityPeriod {
		feeds[activityMLX] = ""
	}
	client, agent := a.networkFor(a.prefs).Client, "Voxt/"+a.version
	ctx, cancel := context.WithTimeout(context.Background(), releaseTimeout)
	w.cancel = cancel
	a.async(func() {
		defer client.CloseIdleConnections()
		defer cancel()
		pages, limited := readProjectActivity(ctx, client, agent, feeds, previous)
		a.post(func() {
			if w.seq != seq || !w.open {
				return
			}
			w.busy, w.cancel, w.pages = false, nil, pages
			if limited {
				w.limitedUntil = time.Now().Add(time.Hour)
			}
			a.scheduleProjectActivity()
		})
	})
}
