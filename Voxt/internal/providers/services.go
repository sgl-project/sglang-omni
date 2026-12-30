package providers

import (
	"context"
	"net/url"
	"slices"
	"strings"
	"sync"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/speaker"
)

// Services is base (the local models) with the remote language models and
// speech services that are ready listed after the local ones of their
// kind: a feature uses one when the user chose it, or, left on automatic,
// when no local model of its kind is installed. A speech model that a
// feature names is never replaced by a remote speech service (ASR).
// Goroutine-safe; the app sets the ready lists
// on the main thread (SetReady).
type Services struct {
	base local.Services
	// name is what the UI calls a setup of a kind; openLLM and openASR
	// build its client (they read the key, off the main thread).
	name    func(local.Kind, settings.Provider) string
	openLLM func(ctx context.Context, p settings.Provider) (local.Chat, error)
	openASR func(ctx context.Context, p settings.Provider) (asr.Provider, error)

	mu    sync.Mutex
	ready map[local.Kind][]settings.Provider
	queue *local.Queue
}

// SetQueue shares the user-priority queue with loopback/local LLMs opened
// here; cloud LLMs and speech services are never gated by it.
func (s *Services) SetQueue(q *local.Queue) {
	s.mu.Lock()
	s.queue = q
	s.mu.Unlock()
}

func (s *Services) Speakers(ctx context.Context) (speaker.Stream, error) {
	return local.OpenSpeakers(ctx, s.base)
}

// NewServices is base with the remote models SetReady lists.
func NewServices(base local.Services, name func(local.Kind, settings.Provider) string,
	openLLM func(context.Context, settings.Provider) (local.Chat, error),
	openASR func(context.Context, settings.Provider) (asr.Provider, error)) *Services {
	return &Services{base: base, name: name, openLLM: openLLM, openASR: openASR, ready: map[local.Kind][]settings.Provider{}}
}

// SetReady sets the setups of kind that can be used (Ready, SpeechReady).
func (s *Services) SetReady(kind local.Kind, list []settings.Provider) {
	s.mu.Lock()
	s.ready[kind] = list
	s.mu.Unlock()
}

// remote is the ready setup of kind's model id.
func (s *Services) remote(kind local.Kind, id string) (settings.Provider, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	i := slices.IndexFunc(s.ready[kind], func(p settings.Provider) bool { return p.ID == id })
	if i < 0 {
		return settings.Provider{}, false
	}
	return s.ready[kind][i], true
}

func serviceHost(p settings.Provider) string {
	if u, err := url.Parse(p.Endpoint); err == nil {
		return u.Host
	}
	return ""
}

func (s *Services) Installed(kind local.Kind) []local.Model {
	out := slices.Clip(s.base.Installed(kind)) // appending never writes into base's array
	s.mu.Lock()
	defer s.mu.Unlock()
	nameCounts := map[string]int{}
	for _, p := range s.ready[kind] {
		nameCounts[s.name(kind, p)]++
	}
	for _, p := range s.ready[kind] {
		name := s.name(kind, p)
		if nameCounts[name] > 1 && serviceHost(p) != "" {
			name += " @ " + serviceHost(p)
		}
		out = append(out, local.Model{Kind: kind, ID: p.ID, Name: name, Stream: kind == local.ASR && SpeechStreaming(p), Remote: kind == local.LLM && overNetwork(p)})
	}
	return out
}

func (s *Services) ASR(ctx context.Context, id string) (asr.Provider, local.Model, error) {
	m, ok := local.Choose(s.Installed(local.ASR), id)
	// A speech model that is named but not installed is not replaced by a
	// remote service: the audio would go to a service the user set up for
	// something else (local.Choose falls back to the first in the list).
	if strings.TrimSpace(id) != "" && m.ID != strings.TrimSpace(id) {
		if _, remote := s.remote(local.ASR, m.ID); remote {
			return s.base.ASR(ctx, id)
		}
	}
	if p, remote := s.remote(local.ASR, m.ID); ok && remote {
		c, err := s.openASR(ctx, p)
		return c, m, err
	}
	return s.base.ASR(ctx, id)
}

func (s *Services) LLM(ctx context.Context, id string) (local.Chat, local.Model, error) {
	m, ok := local.Choose(s.Installed(local.LLM), id)
	if p, remote := s.remote(local.LLM, m.ID); ok && remote {
		c, err := s.openLLM(ctx, p)
		if err == nil && c != nil && !overNetwork(p) {
			s.mu.Lock()
			q := s.queue
			s.mu.Unlock()
			if q != nil {
				c = q.WrapChat(c)
			}
		}
		return c, m, err
	}
	return s.base.LLM(ctx, id)
}
