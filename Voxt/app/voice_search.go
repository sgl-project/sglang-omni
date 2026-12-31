package main

// The panel only owns presentation. This bridge runs on Voxt's UI queue;
// provider requests and Keychain access run off it.
import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/secrets"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/websearch"
)

type searchBridge struct {
	out        chan any
	process    *os.Process
	cancel     context.CancelFunc
	recording  string
	stopped    bool
	heard      bool
	generation int
}
type searchCommand struct {
	Op, Key string
	Request websearch.Request
}
type searchReply struct {
	Op, Text string
	Turn     *websearch.Turn `json:",omitempty"`
}

// Discover the bundled executable once, outside the UI build pass.
// Non-Mac builds and bundles without the companion expose no search actions.
var searchPanelPath = bundledSearchPanel()

func bundledSearchPanel() string {
	if runtime.GOOS != "darwin" {
		return ""
	}
	exe, err := os.Executable()
	if err != nil {
		return ""
	}
	path := filepath.Join(filepath.Dir(exe), "../Resources/helper/voxt-search")
	if info, err := os.Stat(path); err != nil || !info.Mode().IsRegular() || info.Mode().Perm()&0111 == 0 {
		return ""
	}
	return path
}

func (a *app) startSearchPanel() {
	if a.web != nil || searchPanelPath == "" {
		return
	}
	cmd := exec.Command(searchPanelPath, a.dataDir(), i18n.Locale())
	writer, e := cmd.StdinPipe()
	if e != nil {
		return
	}
	reader, e := cmd.StdoutPipe()
	if e != nil {
		return
	}
	if e = cmd.Start(); e != nil {
		return
	}
	b := &searchBridge{out: make(chan any, 64), process: cmd.Process}
	a.web = b
	go func() {
		defer writer.Close()
		enc := json.NewEncoder(writer)
		for msg := range b.out {
			if enc.Encode(msg) != nil {
				return
			}
		}
	}()
	go func() {
		scan := bufio.NewScanner(reader)
		scan.Buffer(nil, 8<<20)
		for scan.Scan() {
			var m searchCommand
			if json.Unmarshal(scan.Bytes(), &m) == nil {
				a.post(func() {
					if a.web == b {
						a.searchCommand(m)
					}
				})
			}
		}
		if scan.Err() != nil {
			_ = cmd.Process.Kill()
		} // A malformed oversized message must not block Wait.
		_ = cmd.Wait() // EOF or abnormal exit: release the active session in either case.
		a.post(func() {
			if a.web == b {
				a.stopSearchPanel()
			}
		})
	}()
	a.searchModels()
}

// The UI queue must stay responsive if the companion stops draining its pipe.
// Intermediate transcripts are optional. Losing a final event would leave the
// panel stuck, so disconnect it and allow the next Open to start a new one.
func (a *app) sendSearch(message any) {
	b := a.web
	if b == nil {
		return
	}
	select {
	case b.out <- message:
	default:
		a.stopSearchPanel()
		if b.process != nil {
			_ = b.process.Kill() // It may have already exited; the reader owns Wait.
		}
	}
}

func (a *app) stopSearchPanel() {
	if b := a.web; b != nil {
		a.abortSearch()
		close(b.out)
		a.web = nil
	}
}

func (a *app) abortSearch() {
	b := a.web
	b.generation++
	if b.cancel != nil {
		b.cancel()
		b.cancel = nil
	}
	if b.recording != "" {
		id := b.recording
		b.recording = ""
		a.mgr.Cancel(id)
	}
}

// Pin a paired model to the actual provider configuration, not just a mutable preset ID.
func (a *app) searchModelID(id string) string {
	for _, p := range a.prefs.Providers.LLM {
		if p.ID == id {
			digest := sha256.Sum256([]byte(p.Endpoint + "|" + p.Model + "|" + p.APIFormat))
			return fmt.Sprintf("%s@%x", id, digest[:12])
		}
	}
	return id
}

func (a *app) searchModels() {
	if a.web == nil {
		return
	}
	models := map[string]string{}
	if a.local != nil {
		for _, m := range a.local.Installed(local.LLM) {
			models[a.searchModelID(m.ID)] = m.Name
		}
	}
	h := a.prefs.History
	days, count := h.Days(), h.PerKind()
	if h.CleanupOff {
		days, count = 0, 0
	}
	a.sendSearch(map[string]any{"Op": "models", "Models": models, "Keep": a.prefs.Privacy.KeepHistory, "Days": days, "Count": count})
}

func (a *app) openSearch() {
	a.startSearchPanel()
	if a.web != nil {
		a.searchModels()
		a.sendSearch(searchReply{Op: "open"})
	} else {
		a.toast(i18n.T("Build the voice search panel first."))
	}
}

func (a *app) searchSpeech(s session.Snapshot) {
	b := a.web
	if b == nil || b.recording == "" || s.ID != b.recording {
		return
	}
	if !s.State.Ended() {
		if !b.heard && !b.stopped && !s.HeardAt.IsZero() {
			a.sendSearch(searchReply{Op: "micReady"})
			b.heard = true
		}
		if s.Partial != "" && a.web == b && len(b.out) < cap(b.out)/2 {
			a.sendSearch(searchReply{Op: "partial", Text: s.Partial})
		}
		return
	}
	b.recording = ""
	if b.stopped && s.State == session.Done && strings.TrimSpace(s.Raw) != "" {
		a.sendSearch(searchReply{Op: "recognized", Text: s.Raw})
	} else {
		msg := i18n.T("No search was sent. Try speaking again.")
		if s.Problem != nil {
			switch s.Problem.Code {
			case session.ProblemNoSpeech, session.ProblemMicMuted, session.ProblemNoWords, session.ProblemTooShort:
				op := "noWords"
				if s.HeardAt.IsZero() {
					op = "noInput"
				}
				a.sendSearch(searchReply{Op: op})
				return
			}
			msg, _, _ = sessionProblemText(s.Problem)
		}
		a.sendSearch(searchReply{Op: "error", Text: msg})
	}
}

func searchSecret(cfg websearch.Config) secrets.Item {
	// A changed custom endpoint must never inherit another server's key.
	sum := sha256.Sum256([]byte(cfg.URL()))
	return secrets.Key(fmt.Sprintf("search.%s.%x", cfg.Service, sum[:12]), "Voxt · "+cfg.Service)
}

func (a *app) searchCommand(m searchCommand) {
	b := a.web
	switch m.Op {
	case "cancel":
		a.abortSearch()
	case "models":
		a.searchModels()
	case "start":
		if b.recording != "" {
			return
		}
		id, n := a.startSessionID(session.StartRequest{Kind: store.KindTranscribe, Try: true, WebSearch: true})
		if id == "" {
			msg := i18n.T("Check your speech model and microphone in Voxt.")
			if n != nil {
				msg = n.text
			}
			a.sendSearch(searchReply{Op: "error", Text: msg})
		} else {
			b.recording = id
			b.stopped = false
			b.heard = false
		}
	case "stop":
		if b.recording != "" {
			b.stopped = true
			a.mgr.Stop(b.recording)
		}
	case "save", "query":
		cfg := m.Request.Config
		if m.Op == "query" && (cfg.Service == "Tavily" || cfg.Service == "Custom") {
			found := false
			if a.local != nil {
				for _, model := range a.local.Installed(local.LLM) {
					if a.searchModelID(model.ID) == cfg.Model {
						m.Request.Model = model.ID
						found = true
						break
					}
				}
			}
			if !found {
				a.searchModels()
				a.sendSearch(searchReply{Op: "error", Text: searchFailure(websearch.ErrModel)})
				return
			}
		}
		if cfg.URL() == "" {
			a.sendSearch(searchReply{Op: "error", Text: i18n.T("Check the search service and model.")})
			return
		}
		a.abortSearch()
		generation := b.generation
		ctx, cancel := context.WithCancel(context.Background())
		b.cancel = cancel
		services := a.local
		client := a.remoteHTTP.Load()
		a.async(func() {
			defer cancel()
			reply := searchReply{Op: "saved"}
			key := searchSecret(cfg)
			if m.Op != "query" {
				if strings.TrimSpace(m.Key) == "" || key.Set(m.Key) != nil {
					reply = searchReply{Op: "error", Text: i18n.T("Could not save the search API key.")}
				}
			} else {
				token, err := key.Get()
				if err != nil || token == "" && cfg.Service != "Custom" {
					reply = searchReply{Op: "error", Text: i18n.T("Add the search API key in Voice Search settings.")}
				} else {
					engine := websearch.Client{HTTP: client, Answer: func(ctx context.Context, id, prompt string) (string, error) {
						if services == nil {
							return "", websearch.ErrModel
						}
						client, model, e := services.LLM(ctx, id)
						if e != nil || model.ID != id || client == nil {
							return "", websearch.ErrModel
						}
						result, e := client.Chat(ctx, llm.Request{Messages: []llm.Message{{Role: llm.User, Content: prompt}}})
						return result.Text, e
					}}
					turn, e := engine.Search(ctx, m.Request, token)
					if e == nil {
						reply = searchReply{Op: "answer", Turn: &turn}
					} else {
						reply = searchReply{Op: "error", Text: searchFailure(e)}
					}
				}
			}
			a.post(func() {
				if b == a.web && generation == b.generation {
					b.cancel = nil
					a.sendSearch(reply)
				}
			})
		})
	}
}

func searchFailure(err error) string {
	switch {
	case errors.Is(err, websearch.ErrConfig):
		return i18n.T("Check the search service and model.")
	case errors.Is(err, websearch.ErrAuth):
		return i18n.T("The search service rejected the API key.")
	case errors.Is(err, websearch.ErrQuota):
		return i18n.T("Search limit reached. Try later or check your quota.")
	case errors.Is(err, websearch.ErrModel):
		return i18n.T("Check the selected answer model in Voxt.")
	case errors.Is(err, websearch.ErrSources):
		return i18n.T("No verified source links returned. Try another query.")
	default:
		return i18n.T("Search failed. Check your connection and try again.")
	}
}
