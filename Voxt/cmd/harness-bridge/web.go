package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"time"
)

// shown is a task as the page shows it.
type shown struct {
	Voice    string   `json:"voice,omitempty"`
	Review   *review  `json:"review,omitempty"`
	ID       string   `json:"id"`
	Title    string   `json:"title"`
	State    string   `json:"state"`
	Line     string   `json:"line"`
	Seconds  int      `json:"seconds"`
	Shown    string   `json:"shown"`
	Question string   `json:"question"`
	Options  []string `json:"options"`
}

// page streams local task cards and handles their controls.
func (t *tasks) page() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /tasks/events", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-store")
		last := ""
		for {
			state, changed := t.state()
			b, _ := json.Marshal(state)
			if now := string(b); now != last {
				last = now
				fmt.Fprintf(w, "data: %s\n\n", b)
			} else {
				fmt.Fprint(w, ":\n\n") // finds a page that went away
			}
			w.(http.Flusher).Flush()
			select {
			case <-changed:
			case <-time.After(15 * time.Second):
			case <-r.Context().Done():
				return
			}
		}
	})
	mux.HandleFunc("POST /tasks/{id}/stop", func(w http.ResponseWriter, r *http.Request) {
		t.stop(r.PathValue("id"))
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("POST /tasks/{id}/decide/{action}", func(w http.ResponseWriter, r *http.Request) {
		if !t.decide(r.PathValue("id"), r.Header.Get("X-Task-Action"), r.PathValue("action")) {
			w.WriteHeader(http.StatusConflict)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("POST /tasks/{id}/voice/{action}", func(w http.ResponseWriter, r *http.Request) {
		action := r.PathValue("action")
		if r.Header.Get("X-Task-Action") != "1" || action != "detach" && action != "focus" || !t.selectTask(r.PathValue("id"), action) || !t.waitForVoice(r.Context(), r.PathValue("id"), action) {
			w.WriteHeader(http.StatusConflict)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Any page the user opens can send requests to a port of this Mac.
		host, _, _ := strings.Cut(r.Host, ":")
		origin := r.Header.Get("Origin")
		if host != "127.0.0.1" && host != "localhost" || origin != "" && !slices.Contains([]string{"http://127.0.0.1:8799", "http://localhost:8799"}, origin) {
			http.Error(w, "forbidden", http.StatusForbidden)
			return
		}
		mux.ServeHTTP(w, r)
	})
}
