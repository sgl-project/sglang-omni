package main

import (
	"context"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// An HTTP link must be present in the answer and match the listener of
// the tracked service. Do not probe ports or assume every socket is HTTP.
var taskLoopback = regexp.MustCompile(`https?://(?:localhost|127\.0\.0\.1|\[::1\]):([0-9]{1,5})(?:[/\s，。]|$)`)

func taskServiceURLs(services []harness.Service, text string) map[int]string {
	if runtime.GOOS != "darwin" && runtime.GOOS != "windows" || len(services) == 0 || !taskLoopback.MatchString(text) {
		return nil
	}
	var pids []int
	for _, s := range services {
		if s.PID > 0 {
			pids = append(pids, s.PID)
		}
	}
	if len(pids) == 0 {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	listeners, err := listeningSockets(ctx, pids)
	if err != nil {
		return nil
	}
	return reportedServiceURLs(text, listeners)
}

// tcpListener is a process's listening TCP socket.
type tcpListener struct {
	pid  int
	host string // "*", "127.0.0.1", "[::1]" or another address
	port string
}

// parseLsof reads lsof -Fpn: a "p<pid>" line, then an "n<address>:<port>"
// line for each of its sockets.
func parseLsof(out string) []tcpListener {
	var listeners []tcpListener
	pid := 0
	for line := range strings.SplitSeq(out, "\n") {
		if rest, ok := strings.CutPrefix(line, "p"); ok {
			pid, _ = strconv.Atoi(rest)
		} else if address, ok := strings.CutPrefix(line, "n"); ok && pid > 0 {
			if i := strings.LastIndex(address, ":"); i >= 0 {
				listeners = append(listeners, tcpListener{pid: pid, host: address[:i], port: address[i+1:]})
			}
		}
	}
	return listeners
}

func reportedServiceURLs(text string, listeners []tcpListener) map[int]string {
	urls := map[string]string{}
	for _, m := range taskLoopback.FindAllStringSubmatch(text, 32) {
		port, _ := strconv.Atoi(m[1])
		if port <= 0 || port > 65535 || strconv.Itoa(port) != m[1] {
			continue
		}
		scheme, _, _ := strings.Cut(m[0], ":")
		urls[m[1]] = scheme + "://localhost:" + m[1]
	}
	result := map[int]string{}
	for _, l := range listeners {
		switch l.host {
		case "*", "127.0.0.1", "[::1]":
			if url := urls[l.port]; url != "" {
				result[l.pid] = url
			}
		}
	}
	return result
}

func developerReport(translator *i18n.Translator, in taskStateInput) string {
	if !taskGives(in.Snapshot) || len(in.Files) == 0 {
		return ""
	}
	var done, failed, denied int
	for _, s := range in.Snapshot.Steps {
		switch {
		case s.Denied:
			denied++
		case s.Failed:
			failed++
		case s.Done:
			done++
		}
	}
	var parts []string
	if done > 0 {
		parts = append(parts, translator.T("Steps completed: %d", done))
	}
	if failed > 0 {
		parts = append(parts, translator.T("Failed steps: %d", failed))
	}
	if denied > 0 {
		parts = append(parts, translator.T("Denied steps: %d", denied))
	}
	return strings.Join(parts, " · ")
}
