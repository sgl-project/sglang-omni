package main

import (
	"bytes"
	"encoding/json"
	"math"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/egoist/mygo/ui/editor"
)

// Presentations never replace Give. Only bounded, complete structures get
// special treatment; malformed rows and long output stay selectable.
type developerResult struct {
	kind, language, raw, task, folder string
	sections                          []devSection
	table                             [][]string
	series                            []float64
	trend                             bool
	locations                         []string
	tree                              []devNode
	todos                             []devTodo
	added, removed                    int
}
type devSection struct{ title, text string }
type devNode struct {
	name, path string
	depth      int
	branch     bool
}
type devTodo struct {
	name string
	done bool
}

var devLocation = regexp.MustCompile(`(?:^|\s)([\p{L}\p{N}_./-]+\.[[:alnum:]]{1,12}):([1-9][0-9]{0,6})(?::([1-9][0-9]{0,6}))?`)
var devError = regexp.MustCompile(`(?i)(?:^|[ :])(error|fatal|panic|exception|traceback|failed)\b`)
var devNumber = regexp.MustCompile(`^(-?[0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z%µ/秒毫个次]*)$`)
var devDivider = regexp.MustCompile(`^:?-{3,}:?$`)
var devHTTP = regexp.MustCompile(`^HTTP/(?:1\.[01]|2|3) [1-5][0-9]{2}(?: .*)?$`)

func (a *taskAnswerViewState) developer(raw, id, dir string) {
	if a.Result != nil || a.Give == "" || len(a.Give) > 32768 || strings.Count(a.Give, "\n") > 400 || !utf8.ValidString(a.Give) {
		return
	}
	d := &developerResult{raw: a.Give, task: id, folder: dir}
	text := a.Give
	lang := ""
	if a.Code {
		var tag string
		for line := range strings.SplitSeq(raw, "\n") {
			if t, ok := strings.CutPrefix(strings.TrimSpace(line), "```"); ok {
				tag = t
				break
			}
		}
		lang = strings.ToLower(strings.TrimSpace(tag))
		if len(lang) > 24 || strings.IndexFunc(lang, func(r rune) bool {
			return !unicode.IsLetter(r) && !unicode.IsDigit(r) && !strings.ContainsRune("+#.-", r)
		}) >= 0 {
			lang = ""
		}
	}
	lines := strings.Split(text, "\n")
	plain := !a.Code || lang == "text" || lang == ""
	if (plain && (d.readTable(lines) || d.readTodos(lines))) || ((plain || lang == "tree") && d.readTree(lines)) {
		a.dev = d
		return
	}
	first, tail, _ := strings.Cut(text, "\n")
	if devHTTP.MatchString(strings.TrimSpace(first)) {
		d.kind = "http"
		text = tail
		d.sections = append(d.sections, devSection{text: first})
		if h, b, ok := strings.Cut(strings.ReplaceAll(tail, "\r\n", "\n"), "\n\n"); ok && !json.Valid([]byte(tail)) && json.Valid([]byte(b)) {
			d.sections[0].text += "\n" + h
			text = b
		}
	}
	trim := strings.TrimSpace(text)
	switch {
	case (strings.HasPrefix(trim, "{") || strings.HasPrefix(trim, "[")) && json.Valid([]byte(trim)):
		var b bytes.Buffer
		if json.Indent(&b, []byte(trim), "", "  ") != nil || b.Len() > 65536 || strings.Count(b.String(), "\n") > 600 {
			return
		}
		d.kind, d.language = "json", "JSON"
		text = b.String()
	case lang == "diff" || lang == "patch" || strings.HasPrefix(text, "diff --git ") || strings.HasPrefix(text, "--- ") && strings.Contains(text, "\n+++ "):
		d.kind, d.language = "diff", "Diff"
		for _, line := range lines {
			if strings.HasPrefix(line, "+") && !strings.HasPrefix(line, "+++ ") {
				d.added++
			}
			if strings.HasPrefix(line, "-") && !strings.HasPrefix(line, "--- ") {
				d.removed++
			}
		}
		if strings.HasPrefix(text, "diff --git ") {
			for _, part := range strings.Split(text, "\ndiff --git ") {
				if len(d.sections) > 0 {
					part = "diff --git " + part
				}
				header, _, _ := strings.Cut(part, "\n")
				d.sections = append(d.sections, devSection{strings.TrimPrefix(header, "diff --git "), part})
			}
			if len(d.sections) > 40 {
				return
			}
		}
	case lang == "log" || (!a.Code || lang == "" || lang == "text") && len(lines) > 1 && (devError.MatchString(first) || devLocation.MatchString(text)):
		d.kind = "log"
		seen := map[string]bool{}
		for _, m := range devLocation.FindAllStringSubmatch(text, 6) {
			loc := strings.TrimSpace(m[0])
			if seen[loc] {
				continue
			}
			seen[loc] = true
			d.locations = append(d.locations, loc)
		}
	case a.Code:
		d.kind = "code"
		d.language = lang
		if l := editor.LanguageNamed(lang); l != nil {
			d.language = l.Name
		}
		if shellLanguage(lang) && id != "" && len(text) <= 2048 && strings.TrimSpace(text) != "" && !strings.HasPrefix(strings.TrimSpace(text), "$ ") && !strings.HasPrefix(strings.TrimSpace(text), "#") && len(lines) == 1 && strings.IndexFunc(text, func(r rune) bool { return unicode.IsControl(r) || unicode.Is(unicode.Cf, r) }) < 0 {
			d.kind = "shell"
			d.language = lang
		}
	case d.kind != "http":
		return
	}
	if d.kind != "diff" || len(d.sections) == 0 {
		d.sections = append(d.sections, devSection{text: text})
	}
	a.dev = d
}

func (d *developerResult) readTable(lines []string) bool {
	if len(lines) < 3 || len(lines) > 400 || !strings.HasPrefix(lines[0], "|") {
		return false
	}
	var rows [][]string
	for i, line := range lines {
		line = strings.TrimSpace(line)
		if len(line) < 3 || line[0] != '|' || !strings.HasSuffix(line, "|") || strings.Contains(line, "\\|") {
			return false
		}
		cols := strings.Split(line[1:len(line)-1], "|")
		if len(cols) < 2 || len(cols) > 8 || i > 0 && len(cols) != len(rows[0]) {
			return false
		}
		for j, v := range cols {
			cols[j] = strings.TrimSpace(v)
			if i == 1 && !devDivider.MatchString(cols[j]) || i == 0 && cols[j] == "" || len(v) > 400 {
				return false
			}
		}
		if i != 1 {
			rows = append(rows, cols)
		}
	}
	d.kind, d.table = "table", rows
	if len(rows[0]) == 2 && len(rows) > 2 {
		switch strings.ToLower(rows[0][0]) {
		case "日期", "时间", "月份", "季度", "年份", "星期", "周", "时段", "date", "time", "month", "quarter", "year", "week", "day":
			d.trend = true
		}
		unit := ""
		for i, row := range rows[1:] {
			m := devNumber.FindStringSubmatch(row[1])
			if m == nil || i > 0 && m[2] != unit {
				d.trend = false
				d.series = nil
				return true
			}
			unit = m[2]
			v, err := strconv.ParseFloat(m[1], 64)
			if err != nil || v < 0 || v > 1e15 {
				d.trend = false
				d.series = nil
				return true
			}
			d.series = append(d.series, v)
		}
	}
	if len(rows[0]) == 3 && (strings.EqualFold(rows[0][1], "before") && strings.EqualFold(rows[0][2], "after") || rows[0][1] == "优化前" && rows[0][2] == "优化后") {
		rows[0] = append(rows[0], "Δ %")
		for i, row := range rows[1:] {
			x, y := devNumber.FindStringSubmatch(row[1]), devNumber.FindStringSubmatch(row[2])
			delta := "—"
			if x != nil && y != nil && x[2] == y[2] {
				a, e := strconv.ParseFloat(x[1], 64)
				b, f := strconv.ParseFloat(y[1], 64)
				if e == nil && f == nil && a > 0 && b >= 0 && !math.IsInf(b/a*100, 0) {
					n := (b - a) / a * 100
					delta = strconv.FormatFloat(n, 'f', 1, 64) + "%"
					if n > 0 {
						delta = "+" + delta
					}
				}
			}
			rows[i+1] = append(row, delta)
		}
	}
	return true
}

func (d *developerResult) readTodos(lines []string) bool {
	if len(lines) > 60 {
		return false
	}
	var todos []devTodo
	for _, s := range lines {
		if len(s) < 7 || !(strings.HasPrefix(s, "- [ ] ") || strings.HasPrefix(s, "- [x] ") || strings.HasPrefix(s, "- [X] ")) {
			return false
		}
		todos = append(todos, devTodo{s[6:], s[3] != ' '})
	}
	d.kind, d.todos = "todos", todos
	return true
}

func (d *developerResult) readTree(lines []string) bool {
	if len(lines) < 2 || len(lines) > 120 || !strings.Contains(lines[1], "── ") {
		return false
	}
	root := strings.TrimSuffix(lines[0], "/")
	if strings.ContainsAny(root, "/\\") || root == ".." {
		return false
	}
	stack := []string{root}
	nodes := []devNode{{name: lines[0], branch: true}}
	for _, s := range lines[1:] {
		n := 0
		for strings.HasPrefix(s, "│   ") || strings.HasPrefix(s, "    ") {
			n++
			if strings.HasPrefix(s, "│") {
				s = s[len("│   "):]
			} else {
				s = s[4:]
			}
			if n > 12 {
				return false
			}
		}
		if n >= len(stack) || !(strings.HasPrefix(s, "├── ") || strings.HasPrefix(s, "└── ")) {
			return false
		}
		name := strings.TrimSuffix(s[len("├── "):], "/")
		if name == "" || name == "." || name == ".." || strings.ContainsAny(name, "/\\") {
			return false
		}
		stack = append(stack[:n+1], name)
		if nodes[len(nodes)-1].depth < n+1 {
			nodes[len(nodes)-1].branch = true
		}
		nodes = append(nodes, devNode{name: name, path: strings.TrimPrefix(strings.Join(stack, "/"), "./"), depth: n + 1, branch: strings.HasSuffix(s, "/")})
	}
	d.kind, d.tree = "tree", nodes
	return true
}

// shellLanguage reports a code block that this computer's shell runs: sh
// and its kin on a Mac, PowerShell or cmd on Windows.
func shellLanguage(lang string) bool {
	if runtime.GOOS == "windows" {
		switch lang {
		case "powershell", "pwsh", "ps1", "ps", "cmd", "bat", "batch", "shell":
			return true
		}
		return false
	}
	return lang == "sh" || lang == "bash" || lang == "zsh" || lang == "shell"
}
