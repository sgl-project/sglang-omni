// Command knownfailures reads `go test -json` on its standard input and
// fails on a test failure that a list does not name, so that a platform
// whose tests do not all pass yet still stops new failures (Voxt CI's
// Windows job, testdata/windows-known-failures.txt).
//
//	go test -json ./... | go run ./internal/tools/knownfailures testdata/windows-known-failures.txt
//
// The list has a line per test: the package, relative to the module, and
// the test's name, such as "app TestTasksUndoOwnership". A package that
// fails without a failed test of its own (a build, a TestMain, a timeout)
// is written with the name "(package)". "flaky" after the name marks a test
// that fails only some of the time. A line starting with # is a comment.
//
// It exits 1 when a test or package fails that the list does not name, and
// when a listed test that is not flaky ran and passed: that line must go,
// so the list only shrinks. A listed test that did not run (another
// shard's, or one -run left out) counts as neither. It writes the output of
// each new failure, then a summary.
package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"
)

const packageEntry = "(package)"

// event is one line of `go test -json` (cmd/test2json).
type event struct {
	Action  string
	Package string
	Test    string
	Output  string
}

// entry is a line of the list.
type entry struct {
	flaky bool
	line  int
}

// result is what one run of the tests did: by "package test", whether each
// top-level test passed or failed, and the output of each that failed.
type result struct {
	passed map[string]bool
	failed map[string]bool
	output map[string][]string
}

func main() {
	if len(os.Args) != 2 {
		fmt.Fprintln(os.Stderr, "usage: go test -json ./... | knownfailures LIST")
		os.Exit(2)
	}
	module, err := modulePath("go.mod")
	if err != nil {
		fmt.Fprintln(os.Stderr, "knownfailures:", err)
		os.Exit(2)
	}
	list, err := os.ReadFile(os.Args[1])
	if err != nil {
		fmt.Fprintln(os.Stderr, "knownfailures:", err)
		os.Exit(2)
	}
	known, err := parseList(string(list))
	if err != nil {
		fmt.Fprintf(os.Stderr, "knownfailures: %s: %v\n", os.Args[1], err)
		os.Exit(2)
	}
	run, err := readEvents(os.Stdin, module)
	if err != nil {
		fmt.Fprintln(os.Stderr, "knownfailures:", err)
		os.Exit(2)
	}
	if !report(os.Stdout, os.Args[1], known, run, os.Getenv("GITHUB_ACTIONS") == "true") {
		os.Exit(1)
	}
}

// modulePath is the module line of a go.mod.
func modulePath(path string) (string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	for _, line := range strings.Split(string(data), "\n") {
		if name, found := strings.CutPrefix(strings.TrimSpace(line), "module "); found {
			return strings.Trim(strings.TrimSpace(name), `"`), nil
		}
	}
	return "", fmt.Errorf("%s has no module line", path)
}

// parseList reads the list's lines: "package test" or "package test flaky".
func parseList(text string) (map[string]entry, error) {
	known := map[string]entry{}
	for number, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 || len(fields) > 3 || len(fields) == 3 && fields[2] != "flaky" {
			return nil, fmt.Errorf("line %d: want \"package test\" or \"package test flaky\": %q", number+1, line)
		}
		key := fields[0] + " " + fields[1]
		if _, twice := known[key]; twice {
			return nil, fmt.Errorf("line %d: %s is listed twice", number+1, key)
		}
		known[key] = entry{flaky: len(fields) == 3, line: number + 1}
	}
	return known, nil
}

// readEvents reads `go test -json`. Subtests count through their top-level
// test, which fails with them.
func readEvents(input io.Reader, module string) (result, error) {
	run := result{passed: map[string]bool{}, failed: map[string]bool{}, output: map[string][]string{}}
	packageFailed := map[string]bool{}
	testFailed := map[string]bool{}
	packageOutput := map[string][]string{}
	scanner := bufio.NewScanner(input)
	scanner.Buffer(make([]byte, 1024*1024), 16*1024*1024)
	events := 0
	for scanner.Scan() {
		line := scanner.Bytes()
		if len(line) == 0 || line[0] != '{' {
			continue // go test's own lines, such as a build error before the events
		}
		var e event
		if err := json.Unmarshal(line, &e); err != nil {
			return run, fmt.Errorf("reading go test -json: %w", err)
		}
		events++
		pkg := strings.TrimPrefix(strings.TrimPrefix(e.Package, module), "/")
		if pkg == "" {
			pkg = "."
		}
		test, _, _ := strings.Cut(e.Test, "/")
		switch {
		case e.Test == "" && e.Action == "output":
			packageOutput[pkg] = append(packageOutput[pkg], e.Output)
		case e.Test == "" && e.Action == "fail":
			packageFailed[pkg] = true
		case e.Action == "output":
			key := pkg + " " + test
			run.output[key] = append(run.output[key], e.Output)
		case e.Action == "fail" && e.Test == test:
			run.failed[pkg+" "+test] = true
			testFailed[pkg] = true
		case e.Action == "pass" && e.Test == test:
			run.passed[pkg+" "+test] = true
		}
	}
	if err := scanner.Err(); err != nil {
		return run, err
	}
	if events == 0 {
		return run, errors.New("no go test -json events on the standard input")
	}
	for pkg := range packageFailed {
		if !testFailed[pkg] {
			key := pkg + " " + packageEntry
			run.failed[key] = true
			run.output[key] = packageOutput[pkg]
		}
	}
	return run, nil
}

// report writes what is new and what is stale, and whether the run is
// good: no failure the list does not name, and no listed test that passed
// unless it is flaky. annotate marks those lines as GitHub Actions errors.
func report(out io.Writer, listName string, known map[string]entry, run result, annotate bool) bool {
	prefix := ""
	if annotate {
		prefix = "::error::"
	}
	var fresh, stale, still []string
	for key := range run.failed {
		if _, listed := known[key]; listed {
			still = append(still, key)
		} else {
			fresh = append(fresh, key)
		}
	}
	for key, e := range known {
		if run.passed[key] && !e.flaky {
			stale = append(stale, key)
		}
	}
	sort.Strings(fresh)
	sort.Strings(stale)
	sort.Strings(still)
	for _, key := range fresh {
		fmt.Fprintf(out, "=== new failure: %s\n%s", key, strings.Join(run.output[key], ""))
	}
	fmt.Fprintf(out, "\n%d failed as listed in %s, %d new failures, %d listed tests now pass\n", len(still), listName, len(fresh), len(stale))
	for _, key := range fresh {
		fmt.Fprintf(out, "%sNEW FAILURE  %s: fix it; it is not in %s\n", prefix, key, listName)
	}
	for _, key := range stale {
		fmt.Fprintf(out, "%sNOW PASSES   %s: remove line %d of %s (and lower the count in internal/archtest)\n", prefix, key, known[key].line, listName)
	}
	return len(fresh) == 0 && len(stale) == 0
}
