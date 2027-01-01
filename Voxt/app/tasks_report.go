package main

import (
	"context"
	"os/exec"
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
	if runtime.GOOS != "darwin" || len(services) == 0 || !taskLoopback.MatchString(text) {
		return nil
	}
	var pids []string
	for _, s := range services {
		if s.PID > 0 {
			pids = append(pids, strconv.Itoa(s.PID))
		}
	}
	if len(pids) == 0 {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "/usr/sbin/lsof", "-nP", "-a", "-p", strings.Join(pids, ","), "-iTCP", "-sTCP:LISTEN", "-Fpn").Output()
	if err != nil {
		return nil
	}
	return reportedServiceURLs(text, string(out))
}

func reportedServiceURLs(text, out string) map[int]string {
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
	pid := 0
	for line := range strings.SplitSeq(out, "\n") {
		if strings.HasPrefix(line, "p") {
			pid, _ = strconv.Atoi(line[1:])
			continue
		}
		if pid <= 0 || !strings.HasPrefix(line, "n") {
			continue
		}
		for _, host := range []string{"*:", "127.0.0.1:", "[::1]:"} {
			if port, ok := strings.CutPrefix(line[1:], host); ok && urls[port] != "" {
				result[pid] = urls[port]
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
