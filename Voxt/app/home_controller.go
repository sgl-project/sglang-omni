package main

import (
	"context"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/dictation"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/permission"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

type homeState struct {
	hm struct {
		// read: the history was read once; loading a read is on its way
		// (seq numbers them: only the last lands); stale an entry was kept
		// since.
		read, loading, stale bool
		seq                  int
		usage                homeUsage
		err                  string
		// gen numbers the landed reads; view is the last built state,
		// viewKey its inputs (homePageModel).
		gen     int
		view    homeViewState
		viewKey homeViewCacheKey
	}
	act homeActivity // home_activity_controller.go
}

// homeViewCacheKey is every input of a homeViewState: when it matches the
// last build's, homePageModel reuses the state instead of rebuilding it
// every frame.
type homeViewCacheKey struct {
	settings     uint64
	gen          int
	err          string
	readiness    homeReadinessKey
	minute       int64
	location     string
	zoneOffset   int
	locale       string
	activityGen  int
	activityPage int
	loading      bool
	language     homeModelViewState
}

// homeReadinessKey is the comparable part of homeReadinessInput: the
// derived scalars buildHomeReadinessList reads, not the values they came
// from.
type homeReadinessKey struct {
	speechID, speechName            string
	speechReady, speechExplicit     bool
	speechDownloading, speechOnDisk bool
	speechDone, speechTotal         int64
	speechDownloadLeft              string
	languageName                    string
	languageReady                   bool
	permissionsChecked              bool
	microphone                      permission.State
	accessibility                   bool
	hotkeysInstalled                bool
	helperState                     helper.State
	helperReason                    helper.FailReason
}

func homeReadinessKeyFor(input homeReadinessInput) homeReadinessKey {
	return homeReadinessKey{
		speechID: input.SpeechModelID, speechName: input.SpeechModelName,
		speechReady: input.SpeechReady, speechExplicit: input.SpeechExplicit,
		speechDownloading: input.SpeechStatus.Downloading, speechOnDisk: input.SpeechStatus.OnDisk,
		speechDone: input.SpeechStatus.Done, speechTotal: input.SpeechStatus.Total,
		speechDownloadLeft: input.SpeechDownloadLeft,
		languageName:       input.LanguageModelName, languageReady: input.LanguageModelReady,
		permissionsChecked: input.PermissionsChecked, microphone: input.Microphone,
		accessibility: input.Accessibility, hotkeysInstalled: input.HotkeysInstalled,
		helperState: input.Helper.State, helperReason: input.Helper.Reason,
	}
}

// Each source is newest first. Keep only the four entries shown on Home.
func (u *homeUsage) addRecent(item recentItem) {
	for i, old := range u.recent {
		if old.id == "" || item.at.After(old.at) {
			copy(u.recent[i+1:], u.recent[i:])
			u.recent[i] = item
			return
		}
	}
}

// readHomeUsage reads recent results and recognition times for the last 26 weeks.
func readHomeUsage(ctx context.Context, h store.History, now time.Time) (homeUsage, error) {
	y, m, d := now.Date()
	since := time.Date(y, m, d, 0, 0, 0, 0, now.Location()).AddDate(0, 0, -7*26)
	usage := homeUsage{used: map[string]bool{}}
	const page = 500
	for off := 0; ; off += page {
		entries, err := h.List(ctx, store.HistoryQuery{Limit: page, Offset: off})
		if err != nil {
			return usage, err
		}
		for _, entry := range entries {
			if usage.count >= homeNewResults && entry.CreatedAt.Before(since) {
				return usage, nil
			}
			if entry.Status != store.StatusDone || strings.TrimSpace(entry.Result) == "" {
				continue
			}
			if entry.ASRMS > 0 && !entry.CreatedAt.Before(since) {
				usage.asrMS += entry.ASRMS
				usage.asrCount++
			}
			if usage.recent[3].id == "" {
				usage.addRecent(recentItem{id: entry.ID, kind: string(entry.Kind), title: entry.Result, source: entry.AppName, at: entry.CreatedAt})
			}
			usage.count++
			usage.used[string(entry.Kind)] = true
		}
		if len(entries) < page {
			return usage, nil
		}
	}
}

// loadHome reads Home's history-derived usage in the background.
func (a *app) loadHome() {
	hm := &a.hm
	hm.seq++
	hm.loading, hm.stale = true, false
	seq := hm.seq
	h := a.lib.store.History()
	notes, meetings := a.lib.store.Notes(), a.lib.store.Meetings()
	dictionary, docs := a.lib.store.Dictionary(), a.lib.store.Documents()
	now := a.now()
	keep := a.prefs.Privacy.KeepHistory
	showNotes := keep && !a.prefs.Features.IsHidden("notes")
	showMeetings := keep && !a.prefs.Features.IsHidden("meetings")
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		usage, err := readHomeUsage(ctx, h, now)
		if err == nil && showNotes {
			if list, e := notes.List(ctx); e == nil {
				usage.used["notes"] = len(list) > 0
				for _, note := range list[:min(4, len(list))] {
					usage.addRecent(recentItem{id: note.ID, kind: "notes", title: note.Text, source: note.AppName, at: note.CreatedAt})
				}
			}
		}
		if err == nil && showMeetings {
			if list, e := meetings.ListMeetings(ctx, store.MeetingQuery{Limit: 4}); e == nil {
				usage.used["meetings"] = len(list) > 0
				for _, meeting := range list {
					usage.addRecent(recentItem{id: meeting.ID, kind: "meetings", title: meeting.Title, at: meeting.CreatedAt, length: time.Duration(meeting.DurationMS) * time.Millisecond})
				}
			}
		}
		if err == nil {
			terms, e := dictionary.List(ctx, "")
			usage.used["dictionary"] = e == nil && len(terms) > 0
			list, e := readSnippets(ctx, docs)
			usage.used["snippets"] = e == nil && len(list.Snippets) > 0
		}
		a.post(func() {
			if seq != a.hm.seq {
				return
			}
			hm := &a.hm
			hm.gen++
			hm.loading, hm.read = false, true
			if err != nil {
				hm.err = err.Error()
				return
			}
			hm.usage, hm.err = usage, ""
		})
	})
}

// homeChanged refreshes the history-derived model and latency, now when
// Home shows, else on its next visit.
func (a *app) homeChanged() {
	if a.currentPage() == "home" && !a.settingsOpen {
		a.loadHome()
		return
	}
	a.hm.stale = true
}

func (a *app) prepareHomePage() {
	if !a.hm.loading && (!a.hm.read || a.hm.stale) {
		a.loadHome()
	}
	a.loadActivity()
	if !a.perms.checked {
		a.recheckPermissions()
	}
}

func (a *app) homePageModel(now time.Time) homeViewState {
	readiness := a.homeReadinessInput()
	_, zoneOffset := now.Zone()
	key := homeViewCacheKey{
		settings: a.settingsRevision, gen: a.hm.gen, err: a.hm.err,
		readiness: homeReadinessKeyFor(readiness),
		minute:    now.Unix() / 60, location: now.Location().String(), zoneOffset: zoneOffset, locale: i18n.Locale(),
		activityPage: a.act.page, activityGen: a.act.gen, loading: !a.hm.read, language: a.homeLanguageStatus(),
	}
	if key != a.hm.viewKey {
		a.hm.view = buildHomeViewState(i18n.CurrentTranslator(), homeViewStateInput{
			KeepHistory: a.prefs.Privacy.KeepHistory, Error: a.hm.err, Features: a.prefs.Features,
			Readiness: buildHomeReadinessList(i18n.CurrentTranslator(), a.prefs.Features, readiness), Now: now,
			StatsRange:   a.prefs.Appearance.HomeStatsRange,
			ActivityPage: key.activityPage, Activity: a.act.log, ActivityRead: a.act.loaded, Usage: a.hm.usage,
			Loading: key.loading, Language: key.language, OpenAtLogin: a.prefs.General.LaunchAtLogin, Hidden: a.prefs.Appearance.HomeHidden,
			SidebarHidden: a.prefs.Appearance.SidebarHidden, SGLiveAvailable: sgliveShipped(),
		})
		a.hm.viewKey = key
	}
	return a.hm.view
}

// homeLanguageStatus is how the AI service Transcribe uses is, empty without one.
func (a *app) homeLanguageStatus() (state homeModelViewState) {
	if status := a.featureModelStatus(local.LLM, hotkey.Transcribe, featureOf(a.prefs, hotkey.Transcribe).LLM); status.Service != nil {
		card := buildRemoteProviderCardState(i18n.CurrentTranslator(), *status.Service)
		state.State, state.Status = card.StatusText, card.Status
	}
	return state
}

// startHomeStep does a first step, or opens the page it is done on.
func (a *app) startHomeStep(id string) {
	switch id {
	case "ai":
		a.navigate(remotePath)
	case "login":
		a.setOpenAtLogin(true)
	case "translate", "rewrite":
		a.navigate("/settings/" + id) // where it can be tried
	default:
		a.navigate("/" + id)
	}
}

// setHomeLink edits only the appearance preference, except for a
// separate, explicitly named Enable item for a feature disabled in JSON.
func (a *app) setHomeLink(path string, show, enable bool) {
	if !sidebarOptional(path) || pageHiddenIn(a.prefs.Features, path) != enable || enable && (!show || path == sglivePath) {
		return
	}
	id := path[1:]
	a.updateSettings(func(s *settings.Settings) {
		without := func(ids []string) []string {
			return slices.DeleteFunc(slices.Clone(ids), func(item string) bool { return item == id })
		}
		if enable {
			if path == tasksPath {
				s.Features.TasksOn = true
			} else {
				s.Features.Hidden = without(s.Features.Hidden)
			}
		}
		s.Appearance.SidebarHidden = without(s.Appearance.SidebarHidden)
		if !show {
			s.Appearance.SidebarHidden = append(s.Appearance.SidebarHidden, id)
		}
	})
	if enable && path == tasksPath {
		a.openTasks()
	}
}

func (a *app) setHomeStatsRange(period string) {
	a.updateSettings(func(s *settings.Settings) { s.Appearance.HomeStatsRange = period })
}

// hideHomeNext stops suggesting a feature.
func (a *app) hideHomeNext(id string) {
	a.updateSettings(func(s *settings.Settings) { s.Appearance.HomeHidden = append(s.Appearance.HomeHidden, id) })
}

func (a *app) homeReadinessInput() homeReadinessInput {
	speech, speechReady := a.featureModel(local.ASR, hotkey.Transcribe)
	language, languageReady := a.featureModel(local.LLM, hotkey.Transcribe)
	return homeReadinessInput{
		SpeechModelID: speech.ID, SpeechModelName: speech.Name, SpeechReady: speechReady,
		SpeechExplicit: featureOf(a.prefs, hotkey.Transcribe).ASR == dictation.ModelID,
		SpeechStatus:   a.modelStatus[a.obSpeech()], SpeechDownloadLeft: a.obDownloadLeft(),
		LanguageModelName: language.Name, LanguageModelReady: languageReady,
		PermissionsChecked: a.perms.checked, Microphone: a.perms.mic, Accessibility: a.perms.access,
		HotkeysInstalled: a.hotkeys.Installed, Helper: a.helperStatus(),
	}
}

func (a *app) fixHomeReadiness(fix string) {
	switch fix {
	case homeFixSpeechDownload:
		a.obDownload()
	case homeFixSpeechModels:
		a.navigate(modelsPath)
	case homeFixLanguageModels:
		a.navigate(remotePath)
	case homeFixMicrophone:
		a.askPermission(proto.PermissionMicrophone, nil)
	case homeFixPermissions:
		a.navigate("/settings/permissions")
	case homeFixTranscribe:
		a.navigate("/settings/transcribe")
	case homeFixRestartHelper:
		a.restartHelper()
	case homeFixRelaunch:
		a.relaunch()
	}
}

func (a *app) addHomeShortcut() {
	a.openShortcutFeature("/settings/shortcuts")
}
