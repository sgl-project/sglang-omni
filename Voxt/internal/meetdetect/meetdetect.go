// Package meetdetect decides which of the apps recording from the
// microphone is a meeting (Settings → Meetings → Detect meetings): the
// helper's mic.watch says which processes record, this package picks the
// meeting apps among them and remembers which ones the user was already
// asked about. A browser is a meeting only on a meeting's page, which the
// app reads (browser.url) and gives to Web.
//
// Pure logic: no helper, no clock of its own.
package meetdetect

import (
	"cmp"
	"maps"
	"net/url"
	"slices"
	"strings"
	"time"
)

// Meeting apps, as App and Web name them; the app has their names.
const (
	Zoom     = "zoom"
	Teams    = "teams"
	Tencent  = "tencent"
	Feishu   = "feishu"
	DingTalk = "dingtalk"
	WeCom    = "wecom"
	Slack    = "slack"
	Discord  = "discord"
	Webex    = "webex"
	Meet     = "meet"
)

// native are the meeting apps' bundle ids. A chat app with voice messages
// only (WeChat) is not one: each message would ask.
var native = []struct{ bundle, app string }{
	{"us.zoom.xos", Zoom},
	{"com.microsoft.teams2", Teams},
	{"com.microsoft.teams", Teams},
	{"com.tencent.meeting", Tencent},
	{"com.electron.lark", Feishu},
	{"com.bytedance.macos.feishu", Feishu},
	{"com.larksuite.larkApp", Feishu},
	{"com.alibaba.DingTalkMac", DingTalk},
	{"com.tencent.WeWorkMac", WeCom},
	{"com.tinyspeck.slackmacgap", Slack},
	{"com.hnc.Discord", Discord},
	{"Cisco-Systems.Spark", Webex},
	{"com.webex.meetingmanager", Webex},
	// Windows names an app by its program (WindowsKey).
	{"zoom", Zoom},
	{"ms-teams", Teams},
	{"teams", Teams},
	{"wemeetapp", Tencent},
	{"feishu", Feishu},
	{"lark", Feishu},
	{"dingtalk", DingTalk},
	{"wxwork", WeCom},
	{"slack", Slack},
	{"discord", Discord},
	{"ciscocollabhost", Webex},
	{"webex", Webex},
	{"atmgr", Webex},
}

// WindowsKey is the id a Windows app is known by here: a meeting app's
// program (ms-teams for ms-teams.exe), as proto.Program names it. Any other
// app keeps its id.
func WindowsKey(id, program string) string {
	for _, n := range native {
		if program != "" && n.bundle == program {
			return program
		}
	}
	return id
}

// web are the hosts of meetings held in a browser (the host itself or a
// subdomain of it).
var web = []struct{ host, app string }{
	{"meet.google.com", Meet},
	{"teams.microsoft.com", Teams},
	{"teams.live.com", Teams},
	{"teams.cloud.microsoft", Teams},
	{"zoom.us", Zoom},
	{"meeting.tencent.com", Tencent},
	{"voovmeeting.com", Tencent},
	{"webex.com", Webex},
}

// meetingHosts are the processes a meeting app runs only in a meeting:
// with none of them it records for something else, as Zoom does for the
// microphone test in its settings (11-25: the user found it brought the
// card). Zoom starts aomhost and CptHost for a meeting, with "-pid" its own.
var meetingHosts = map[string][]string{Zoom: {"aomhost", "CptHost"}}

// HostNames are the names of all meetingHosts, for mic.watch to look for.
func HostNames() []string {
	var names []string
	for _, list := range meetingHosts {
		names = append(names, list...)
	}
	slices.Sort(names)
	return slices.Compact(names)
}

// inMeeting reports whether u, which records for candidate c, does so for
// a meeting: its app needs no meeting process, or one of them runs for it
// (Hosts nil: the helper does not say, so it counts).
func inMeeting(c Candidate, u User) bool {
	need := meetingHosts[c.App]
	return len(need) == 0 || u.Hosts == nil || slices.ContainsFunc(u.Hosts, func(h string) bool { return slices.Contains(need, h) })
}

// webKit records for Safari's pages (and other WebKit views): its bundle
// id names no browser, so Safari's front tab is read.
const (
	webKit = "com.apple.WebKit.GPU"
	safari = "com.apple.Safari"
)

// Quiet is how long an app must stay off the microphone before its next
// use asks again: an app that lets go of the microphone while muted asks
// once a meeting, not at every unmute.
const Quiet = 2 * time.Minute

// Hold is how long an app must record before it is a candidate: a
// microphone probe of a moment is no meeting, and with Start recording
// automatically it would start one. It was 3 s until 11-25, when the user
// found the card slow: one second still passes over a probe.
const Hold = time.Second

// ChatHold skips short voice messages in apps that also host calls: it
// counts the time on the microphone, so a muted listener is asked once
// their unmuted time adds up, and voice messages a minute apart are not.
// A longer message can still ask, so these apps never start automatically.
const ChatHold = 2 * time.Minute

// IsChat reports whether app also records voice messages or audio clips.
func IsChat(app string) bool {
	switch app {
	case Feishu, DingTalk, WeCom, Slack, Discord:
		return true
	default:
		return false
	}
}

// User is a process recording from an input (the helper's mic.watch), and
// the names of the meeting processes that run for it (meetingHosts; nil
// when the helper does not say).
type User struct {
	PID      int
	BundleID string
	Hosts    []string
}

// Candidate is an app recording now that the user was not asked about:
// a meeting app (App), or a browser whose front tab says whether it is a
// meeting (Browser: App is "" until Web names it).
type Candidate struct {
	Key     string // the app's bundle id: what Settle takes
	App     string
	Browser string // the browser's bundle id, for browser.url
}

// owns reports whether a process with bundle id belongs to the app with
// bundle id app: the app itself or a helper of it ("<app>.helper").
func owns(app, id string) bool {
	if len(id) < len(app) || !strings.EqualFold(id[:len(app)], app) {
		return false
	}
	return len(id) == len(app) || id[len(app)] == '.'
}

// IsNative reports whether the bundle belongs to a known meeting app,
// even before it starts using the microphone.
func IsNative(bundle string) bool {
	c, ok := classify(bundle, nil)
	return ok && c.App != ""
}

// classify names the candidate a recording process stands for; browsers
// are the bundle ids of the browsers the app knows.
func classify(id string, browsers []string) (Candidate, bool) {
	if id == "" {
		return Candidate{}, false
	}
	for _, n := range native {
		if owns(n.bundle, id) {
			return Candidate{Key: n.bundle, App: n.app}, true
		}
	}
	if strings.EqualFold(id, webKit) {
		return Candidate{Key: safari, Browser: safari}, true
	}
	best := ""
	for _, b := range browsers {
		// The longest id wins: Chrome Beta's helper is not Chrome's.
		if owns(b, id) && len(b) > len(best) {
			best = b
		}
	}
	if best == "" {
		return Candidate{}, false
	}
	return Candidate{Key: best, Browser: best}, true
}

// Web names the meeting a browser's tab at address holds.
func Web(address string) (app string, ok bool) {
	address = strings.TrimSpace(address)
	if !strings.Contains(address, "://") {
		address = "https://" + address
	}
	u, err := url.Parse(address)
	if err != nil {
		return "", false
	}
	host := strings.ToLower(strings.TrimSuffix(u.Hostname(), "."))
	for _, w := range web {
		if host == w.host || strings.HasSuffix(host, "."+w.host) {
			return w.app, true
		}
	}
	return "", false
}

// Detector remembers which apps recording now are settled: the user was
// asked, or there is nothing to ask. The zero value is ready. Not safe
// for concurrent use (the app's main thread).
type Detector struct {
	// Hold replaces the package's Hold when it is not zero (tests).
	Hold time.Duration
	// settled has an app's key while it records (the zero time), and for
	// Quiet after it stopped (when it stopped).
	settled map[string]time.Time
	// since keeps a chat call's first use across mute gaps shorter than Quiet.
	since map[string]time.Time
	// on is when the app's current use began; used is the microphone time
	// of the call's earlier uses (what ChatHold counts).
	on   map[string]time.Time
	used map[string]time.Duration
	// left is when a chat app stopped recording for its current mute gap.
	left    map[string]time.Time
	present []string
}

// Update takes the processes recording at now and returns the candidates
// to decide about, each app once, by key, and how long until an app that
// just started has recorded for Hold (a confirmed meeting process skips
// that wait; 0: none waits; call Update again
// then). An app that stopped recording more than Quiet ago is forgotten:
// its next use is a candidate again.
func (d *Detector) Update(users []User, browsers []string, now time.Time) (found []Candidate, wait time.Duration) {
	d.present = d.present[:0]
	confirmed := map[string]bool{}
	for _, u := range users {
		c, ok := classify(u.BundleID, browsers)
		if !ok || slices.Contains(d.present, c.Key) || !inMeeting(c, u) {
			continue // a meeting app outside a meeting records for no meeting
		}
		d.present = append(d.present, c.Key)
		found = append(found, c)
		confirmed[c.Key] = u.Hosts != nil && len(meetingHosts[c.App]) > 0
	}
	if d.since == nil {
		d.since = map[string]time.Time{}
		d.left = map[string]time.Time{}
		d.on = map[string]time.Time{}
		d.used = map[string]time.Duration{}
	}
	maps.DeleteFunc(d.since, func(key string, _ time.Time) bool {
		left, absent := d.left[key]
		if slices.Contains(d.present, key) {
			delete(d.left, key)
			if absent && now.Sub(left) >= Quiet {
				delete(d.used, key)
				return true
			}
			return false
		}
		if on, ok := d.on[key]; ok {
			d.used[key] += now.Sub(on)
			delete(d.on, key)
		}
		candidate, _ := classify(key, nil)
		gone := !IsChat(candidate.App)
		if !gone && !absent {
			d.left[key] = now
		} else if !gone && now.Sub(left) >= Quiet {
			delete(d.left, key)
			gone = true
		}
		if gone {
			delete(d.used, key)
		}
		return gone
	})
	for _, key := range d.present {
		if _, recording := d.since[key]; !recording {
			d.since[key] = now
		}
		if _, recording := d.on[key]; !recording {
			d.on[key] = now
		}
	}
	for key, left := range d.settled {
		switch {
		case !left.IsZero() && now.Sub(left) > Quiet:
			// Long gone: forgotten, also when it records again just now
			// (Update runs only when something changes).
			delete(d.settled, key)
		case slices.Contains(d.present, key):
			d.settled[key] = time.Time{}
		case left.IsZero():
			d.settled[key] = now
		}
	}
	found = slices.DeleteFunc(found, func(c Candidate) bool {
		if _, done := d.settled[c.Key]; done {
			return true
		}
		if confirmed[c.Key] {
			return false // Zoom's meeting process already rules out its microphone test.
		}
		hold := cmp.Or(d.Hold, Hold)
		if d.Hold == 0 && IsChat(c.App) {
			hold = ChatHold
		}
		if left := hold - d.used[c.Key] - now.Sub(d.on[c.Key]); left > 0 {
			if wait == 0 || left < wait {
				wait = left
			}
			return true
		}
		return false
	})
	slices.SortFunc(found, func(a, b Candidate) int { return strings.Compare(a.Key, b.Key) })
	return found, wait
}

// Settle marks key as decided for this use: Update returns it again only
// after the app stayed off the microphone for Quiet.
func (d *Detector) Settle(key string) {
	if d.settled == nil {
		d.settled = map[string]time.Time{}
	}
	d.settled[key] = time.Time{}
}

// Forget undoes Settle: an app that still records is a candidate again at
// the next Update (the user asked to be asked later).
func (d *Detector) Forget(key string) { delete(d.settled, key) }

// Since reports when the app with key began recording, as of the last
// Update (false: it does not record).
func (d *Detector) Since(key string) (time.Time, bool) {
	at, ok := d.since[key]
	return at, ok && d.Recording(key)
}

// Recording reports whether the app with key records now (as of the last
// Update).
func (d *Detector) Recording(key string) bool { return slices.Contains(d.present, key) }
