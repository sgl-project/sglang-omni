package main

// Update checks without an update feed (2.0.x, docs/release.md): a
// release build whose mygo.json has no feed cannot update itself, but it
// can tell the user that a newer version is out. releaseUpdates is the
// updateService of such a build (main.go): it reads GitHub's releases of
// the repository and keeps the newest matching voxt-vX.Y.Z or voxt-win-vX.Y.Z (and voxt-vX.Y.Z-beta.N
// or Voxt Beta's voxt-vX.Y.Z-beta.YYYYMMDD.N while Beta updates is on)
// that is not a draft. The request carries
// User-Agent Voxt/<version> and the ETag of the last answer, nothing
// else, through the proxy the downloads use.
//
// Check for Updates… (the menus, ⌘K, Settings → About) opens a dialog
// that checks, then shows the new version's notes with Download (its
// platform package, else its release page), says the app is up to date, or why
// the check failed. Once a day, and a minute after launch when the last
// check is older than that, a check runs in the background: a newer
// version surfaces in the sidebar footer update button and the menu bar
// tray, never a window. A failed background check shows nothing: the log
// says it. The preferences (automatic checks, the last check, the last
// available version, legacy dismissed version) are in settings.Updates.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// releasesURL lists the repository's releases, newest first; tests use
// their server's.
const (
	projectAPI  = "https://api.github.com/repos/sgl-project/sglang-omni"
	projectWeb  = "https://github.com/sgl-project/sglang-omni"
	releasesURL = projectAPI + "/releases?per_page=100"
)

// releaseTimeout bounds a check; tests shorten it.
var releaseTimeout = 10 * time.Second

// releaseEvery is the least time between two background checks, which are
// looked for every releaseTick, the first releaseFirstWait after launch.
const (
	releaseEvery     = 24 * time.Hour
	releaseTick      = time.Hour
	releaseFirstWait = time.Minute
)

// maxReleases bounds GitHub's answer; maxNotes the notes the dialog shows.
const (
	maxReleases = 8 << 20
	maxNotes    = 8000
)

// The card of a newer version: its ID, and the prefix of its action's
// link, followed by the address to download from.
const (
	problemRelease = "update/available"
	linkDownload   = "action:download:"
)

// openExternal opens an address in the browser; tests record it.
var openExternal = func(u string) { go mygo.Shell.OpenExternal(u) }

// errRateLimited is GitHub's limit on requests without an account (60
// an hour for an address) reached.
var errRateLimited = errors.New("GitHub's rate limit reached")

var (
	installerDigest = regexp.MustCompile(`^sha256:[0-9a-f]{64}$`)
	releaseVersion  = regexp.MustCompile(`^(\d+)\.(\d+)\.(\d+)(?:-beta\.(\d+)(?:\.(\d+))?)?$`)
)

// version is X.Y.Z, X.Y.Z-beta.N or Voxt Beta's X.Y.Z-beta.YYYYMMDD.N as
// numbers: major, minor, patch, 1 for a release (0 a beta, which comes
// before its release), the beta's numbers.
type version [6]int

// parseVersion reads X.Y.Z, X.Y.Z-beta.N or X.Y.Z-beta.YYYYMMDD.N.
func parseVersion(s string) (version, bool) {
	m := releaseVersion.FindStringSubmatch(s)
	if m == nil {
		return version{}, false
	}
	var v version
	for i, p := range m[1:4] {
		n, err := strconv.Atoi(p)
		if err != nil {
			return version{}, false
		}
		v[i] = n
	}
	if m[4] == "" {
		v[3] = 1
	}
	for i, field := range m[4:] {
		if field != "" {
			n, err := strconv.Atoi(field)
			if err != nil {
				return version{}, false
			}
			v[4+i] = n
		}
	}
	return v, true
}

// Feedless builds follow their own channel. Version counters across platforms are independent.
func checksReleases(platform string, dev bool, v string) bool {
	_, valid := parseVersion(v)
	return (platform == "darwin" || platform == "windows") && !dev && valid
}

// release is a version found: its notes (Markdown) and where to get it.
type release struct {
	Version  string
	Notes    string
	Download string
	SHA256   string // Windows installer digest from the release assets
}

// ghRelease is a release as GitHub's API lists it.
type ghRelease struct {
	Tag        string `json:"tag_name"`
	Draft      bool   `json:"draft"`
	Prerelease bool   `json:"prerelease"`
	Body       string `json:"body"`
	Page       string `json:"html_url"`
	Assets     []struct {
		Name   string `json:"name"`
		URL    string `json:"browser_download_url"`
		Digest string `json:"digest"`
	} `json:"assets"`
}

// fetchReleases reads the list at address; etag is the last answer's (""
// none). An unchanged list (304) returns nil and etag.
func fetchReleases(ctx context.Context, client *http.Client, address, agent, etag string) ([]ghRelease, string, error) {
	return fetchProjectList[ghRelease](ctx, client, address, agent, etag, maxReleases)
}

// fetchProjectList shares conditional requests, size limits and rate
// handling between release checks and the user-opened activity panel.
func fetchProjectList[T any](ctx context.Context, client *http.Client, address, agent, etag string, limit int64) ([]T, string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, address, nil)
	if err != nil {
		return nil, etag, err
	}
	req.Header.Set("User-Agent", agent)
	if etag != "" {
		req.Header.Set("If-None-Match", etag)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, etag, err
	}
	defer resp.Body.Close()
	switch {
	case resp.StatusCode == http.StatusNotModified:
		return nil, etag, nil
	case resp.StatusCode == http.StatusTooManyRequests,
		resp.StatusCode == http.StatusForbidden && resp.Header.Get("X-RateLimit-Remaining") == "0":
		return nil, etag, errRateLimited
	case resp.StatusCode/100 != 2:
		return nil, etag, fmt.Errorf("GitHub answered HTTP %d", resp.StatusCode)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
	if err != nil {
		return nil, etag, err
	}
	if int64(len(body)) > limit {
		return nil, etag, fmt.Errorf("GitHub response exceeds %d bytes", limit)
	}
	var list []T
	if err := json.Unmarshal(body, &list); err != nil {
		return nil, etag, fmt.Errorf("GitHub's answer: %w", err)
	}
	if list == nil {
		list = []T{} // null: no items, still an answer
	}
	return list, resp.Header.Get("ETag"), nil
}

// A tag alone is not an installer. Require the exact setup file, checksum
// sidecar and GitHub asset digest before offering an unsigned Windows build.
func windowsInstaller(r ghRelease, number string) (release, bool) {
	name := "Voxt-" + number + "-windows-amd64-setup.exe"
	prefix := projectWeb + "/releases/download/" + r.Tag + "/"
	var digest string
	checksum := false
	for _, asset := range r.Assets {
		if asset.URL != prefix+asset.Name {
			continue
		}
		switch asset.Name {
		case name:
			if installerDigest.MatchString(asset.Digest) {
				digest = strings.TrimPrefix(asset.Digest, "sha256:")
			}
		case name + ".sha256":
			checksum = true
		}
	}
	return release{Version: number, Notes: trimNotes(r.Body), Download: prefix + name, SHA256: digest}, checksum && digest != ""
}

func newestRelease(list []ghRelease, platform string, beta bool) (release, version, bool) {
	var best release
	var bestV version
	found := false
	prefix := "voxt-v"
	if platform == "windows" {
		prefix = "voxt-win-v"
	} else if platform != "darwin" {
		return best, bestV, false
	}
	for _, r := range list {
		number, match := strings.CutPrefix(r.Tag, prefix)
		if !match || r.Draft {
			continue
		}
		v, ok := parseVersion(number)
		if !ok || (!beta && (r.Prerelease || v[3] == 0)) || (found && slices.Compare(v[:], bestV[:]) <= 0) {
			continue
		}
		candidate := release{Version: number, Notes: trimNotes(r.Body), Download: r.Page}
		if platform == "windows" {
			candidate, ok = windowsInstaller(r, number)
			if !ok {
				continue
			}
		} else {
			for _, asset := range r.Assets {
				if asset.Name == "Voxt-"+number+"-arm64.dmg" {
					candidate.Download = asset.URL
					break
				}
			}
		}
		best, bestV, found = candidate, v, true
	}
	return best, bestV, found
}

// trimNotes is a release's notes for the dialog: no surrounding space, at
// most maxNotes characters.
func trimNotes(s string) string {
	s = strings.TrimSpace(s)
	if r := []rune(s); len(r) > maxNotes {
		s = strings.TrimSpace(string(r[:maxNotes])) + "…"
	}
	return s
}

// releaseUpdates is the updateService of a release build without an
// update feed.
type releaseUpdates struct {
	platform string
	store    settings.Service
	url      string
	version  string // the running one
	open     func() // CheckNow: the app's dialog (main thread)
	bgCheck  func() // CheckBackground: non-dialog check (main thread)

	mu      sync.Mutex
	pre     bool        // SetPrereleases
	etag    string      // of list
	list    []ghRelease // the last answer; nil: none yet
	changes []*func()
}

func newReleaseUpdates(platform string, store settings.Service, url, version string, open func()) *releaseUpdates {
	return &releaseUpdates{platform: platform, store: store, url: url, version: version, open: open}
}

func (r *releaseUpdates) Prefs() updatePrefs {
	u := r.store.Get().Updates
	avail := u.Available
	if avail != "" {
		if v, ok := parseVersion(avail); !ok || !r.newer(v) || (v[3] == 0 && !u.BetaOn(r.version)) || u.Dismissed == avail {
			avail = ""
		}
	}
	return updatePrefs{
		Enabled: true, CheckOnly: true, AutoCheck: !u.NoAutoCheck, LastCheck: u.LastCheck,
		AvailableVersion: avail,
	}
}

func (r *releaseUpdates) SetAutomaticChecks(on bool) {
	r.save(func(u *settings.Updates) { u.NoAutoCheck = !on })
}

// SetAutomaticDownloads: nothing installs (About has no such switch).
func (r *releaseUpdates) SetAutomaticDownloads(bool) {}

func (r *releaseUpdates) SetPrereleases(on bool) {
	r.mu.Lock()
	r.pre = on
	r.mu.Unlock()
}

func (r *releaseUpdates) CheckNow() { r.open() }

func (r *releaseUpdates) CheckBackground() {
	if r.bgCheck != nil {
		r.bgCheck()
	}
}

func (r *releaseUpdates) clearAvailable(version string) {
	u := r.store.Get().Updates
	if u.Available == "" || (version != "" && u.Available != version) {
		return
	}
	r.save(func(u *settings.Updates) { u.Available = "" })
}

func (r *releaseUpdates) OnChange(fn func()) func() {
	p := &fn
	r.mu.Lock()
	r.changes = append(r.changes, p)
	r.mu.Unlock()
	return func() {
		r.mu.Lock()
		r.changes = slices.DeleteFunc(r.changes, func(q *func()) bool { return q == p })
		r.mu.Unlock()
	}
}

// save changes the preferences, then tells OnChange's functions.
func (r *releaseUpdates) save(fn func(*settings.Updates)) {
	if err := r.store.Update(context.Background(), func(s *settings.Settings) { fn(&s.Updates) }); err != nil {
		log.Printf("updates: %v", err)
	}
	r.mu.Lock()
	changes := slices.Clone(r.changes)
	r.mu.Unlock()
	for _, c := range changes {
		(*c)()
	}
}

// check reads the releases (any goroutine) and returns the newest one and
// whether it is newer than the running version; a success is the last
// check.
func (r *releaseUpdates) check(ctx context.Context, client *http.Client) (release, bool, error) {
	r.mu.Lock()
	etag, list, beta := r.etag, r.list, r.pre
	r.mu.Unlock()
	if list == nil {
		etag = ""
	}
	got, etag, err := fetchReleases(ctx, client, r.url, "Voxt/"+r.version, etag)
	if err != nil {
		return release{}, false, err
	}
	if got != nil {
		list = got
		r.mu.Lock()
		r.etag, r.list = etag, got
		r.mu.Unlock()
	}
	rel, v, ok := newestRelease(list, r.platform, beta)
	isNewer := ok && r.newer(v)
	avail := ""
	if isNewer {
		avail = rel.Version
	}
	r.save(func(u *settings.Updates) {
		u.LastCheck = time.Now()
		u.Available = avail
	})
	return rel, isNewer, nil
}

// newer reports whether v is newer than the running version.
func (r *releaseUpdates) newer(v version) bool {
	running, _ := parseVersion(r.version)
	return slices.Compare(v[:], running[:]) > 0
}

// releaseState is the dialog of Check for Updates… (main thread).
type releaseState struct {
	relDone  bool // the check finished: relErr or relFound
	relSeq   int  // the dialog's check: an older one's answer is late
	relErr   error
	relFound release
	relNewer bool
}

// releases is the check of GitHub's releases, nil in builds with another
// updater or none.
func (a *app) releases() *releaseUpdates {
	r, _ := a.upd.(*releaseUpdates)
	return r
}

func (a *app) releaseDialogModel() releaseViewState {
	r := a.releases()
	if !a.updUI.relOpen || r == nil {
		return releaseViewState{}
	}
	return buildReleaseViewState(i18n.CurrentTranslator(), releaseViewStateInput{
		Available: true, RunningVersion: r.version, Done: a.relDone,
		Newer: a.relNewer, Found: a.relFound, Err: a.relErr,
		MissingInstaller: r.platform == "windows" && a.relFound.Version == "",
		ReadingFont:      settings.ResolveFont(a.prefs.Appearance.Font),
	})
}

// runReleaseCheck checks in the background, then calls done on the main
// thread.
func (a *app) runReleaseCheck(done func(release, bool, error)) {
	r := a.releases()
	if r == nil {
		return
	}
	client := a.networkFor(a.prefs).Client
	a.async(func() {
		defer client.CloseIdleConnections()
		ctx, cancel := context.WithTimeout(context.Background(), releaseTimeout)
		defer cancel()
		rel, newer, err := r.check(ctx, client)
		a.post(func() { done(rel, newer, err) })
	})
}

// checkReleasesNow is Check for Updates…: the dialog, checking.
func (a *app) checkReleasesNow() {
	a.relSeq++
	seq := a.relSeq
	a.updUI.relOpen, a.relDone = true, false
	a.runReleaseCheck(func(rel release, newer bool, err error) {
		if seq != a.relSeq {
			return
		}
		a.relDone, a.relFound, a.relNewer, a.relErr = true, rel, newer, err
		if err == nil && !newer {
			a.setProblem(problemRelease, "", nil)
		}
	})
}

func (a *app) downloadRelease(address string) { openExternal(address) }

// autoCheckReleases is the background check, when it is on and the last
// one is a day old: a newer version surfaces in the sidebar and tray.
func (a *app) autoCheckReleases() {
	r := a.releases()
	if r == nil {
		return
	}
	if u := r.store.Get().Updates; u.NoAutoCheck || time.Since(u.LastCheck) < releaseEvery {
		return
	}
	a.checkReleasesBackground()
}

// checkReleasesBackground runs a non-dialog release check right away;
// a newer version surfaces via the sidebar footer button and tray menu
// (OnChange → loadUpdates), and any legacy sidebar card is cleared.
func (a *app) checkReleasesBackground() {
	r := a.releases()
	if r == nil {
		return
	}
	a.runReleaseCheck(func(_ release, _ bool, err error) {
		if err != nil {
			log.Printf("updates: %v", err)
			return
		}
		a.setProblem(problemRelease, "", nil)
	})
}

// watchReleases runs the background check; main starts it once the
// window is open.
func (a *app) watchReleases() {
	if a.releases() == nil {
		return
	}
	go func() {
		time.Sleep(releaseFirstWait)
		for {
			a.post(a.autoCheckReleases)
			time.Sleep(releaseTick)
		}
	}()
}

// keepReleaseCard drops a legacy card and any persisted Available version
// kept from before a restart that is not newer than running; main calls it.
func (a *app) keepReleaseCard(running string) {
	now, runningOK := parseVersion(running)
	if avail := a.prefs.Updates.Available; avail != "" && runningOK {
		if v, ok := parseVersion(avail); !ok || slices.Compare(v[:], now[:]) <= 0 {
			a.updateSettings(func(s *settings.Settings) { s.Updates.Available = "" })
		}
	}
	i := slices.IndexFunc(a.notices, func(n core.Notification) bool { return n.ID == problemRelease })
	if i < 0 {
		return
	}
	v, ok := parseVersion(a.notices[i].Version)
	if !ok || slices.Compare(v[:], now[:]) <= 0 {
		a.setProblem(problemRelease, "", nil)
	}
}

// releaseCardGone remembers the version of a dismissed card.
func (a *app) releaseCardGone(n core.Notification) {
	if n.ID == problemRelease && n.Version != "" {
		v := n.Version
		a.updateSettings(func(s *settings.Settings) { s.Updates.Dismissed = v })
		if r := a.releases(); r != nil {
			r.clearAvailable(v)
		}
	}
}
