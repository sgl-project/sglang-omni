package websearch

import (
	"fmt"
	"net/url"
	"sort"
	"strings"
)

type hit struct {
	Nested                       *hit `json:"url_citation"`
	Title, URL, Content, Snippet string
	End                          int `json:"end_index"`
}
type block struct {
	Type, Text  string
	Annotations []hit
}
type part struct {
	Type          string
	Content       []block
	Results       []hit
	SearchResults []hit `json:"search_results"`
}
type response struct {
	Output, Steps []part
	Results       []hit
	Citations     []string
}

func (t *Turn) add(h hit) bool {
	u, e := url.Parse(h.URL)
	if e != nil || u.Hostname() == "" || u.User != nil || (u.Scheme != "https" && u.Scheme != "http") {
		return false
	}
	if strings.TrimSpace(h.Title) == "" {
		h.Title = u.Hostname()
	}
	t.Sources = append(t.Sources, Source{h.Title, h.URL})
	return true
}

// An annotation can refer to a source already used in another paragraph.
func (t *Turn) citation(h hit) int {
	for i, s := range t.Sources {
		if s.URL == h.URL {
			return i + 1
		}
	}
	if t.add(h) {
		return len(t.Sources)
	}
	return 0
}

func (t *Turn) read(r response) {
	for _, u := range r.Citations {
		t.add(hit{URL: u})
	}
	for _, o := range append(r.Output, r.Steps...) {
		if o.Type == "search_results" {
			for _, h := range append(o.Results, o.SearchResults...) {
				t.add(h)
			}
		}
		if o.Type != "message" && o.Type != "model_output" {
			continue
		}
		for _, b := range o.Content {
			if b.Type != "output_text" && b.Type != "text" {
				continue
			}
			text := []rune(b.Text)
			for i, h := range b.Annotations {
				if h.Nested != nil {
					nested := *h.Nested
					if nested.End == 0 {
						nested.End = h.End
					}
					b.Annotations[i] = nested
				}
			}
			sort.SliceStable(b.Annotations, func(i, j int) bool { return b.Annotations[i].End < b.Annotations[j].End })
			start := 0
			for _, h := range b.Annotations {
				n := t.citation(h)
				if n == 0 {
					continue
				}
				end := h.End
				if end <= 0 || end > len(text) {
					end = len(text)
				}
				end = max(start, end)
				t.Answer += string(text[start:end]) + fmt.Sprintf("[%d]", n)
				start = end
			}
			t.Answer += string(text[start:]) + "\n"
		}
	}
	t.Answer = strings.TrimSpace(t.Answer)
}
