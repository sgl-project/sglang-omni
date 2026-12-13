//go:build linux

package macx

import (
	"bufio"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
)

func procMemory(pid int) (ProcMemory, error) {
	if pid <= 0 {
		return ProcMemory{}, errors.New("macx: invalid pid")
	}
	f, err := os.Open(fmt.Sprintf("/proc/%d/status", pid))
	if err != nil {
		return ProcMemory{}, err
	}
	defer f.Close()
	var rss, anon int64
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		switch {
		case strings.HasPrefix(line, "VmRSS:"):
			rss = parseKBLine(line)
		case strings.HasPrefix(line, "RssAnon:"):
			anon = parseKBLine(line)
		}
	}
	if anon == 0 {
		anon = rss
	}
	return ProcMemory{Footprint: anon, Resident: rss}, nil
}

func readSystemMemory() (SystemMemory, error) {
	f, err := os.Open("/proc/meminfo")
	if err != nil {
		return SystemMemory{}, err
	}
	defer f.Close()
	vals := map[string]int64{}
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		key, rest, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		vals[key] = parseKBValue(rest)
	}
	total := vals["MemTotal"]
	avail := vals["MemAvailable"]
	swapTotal := vals["SwapTotal"]
	swapFree := vals["SwapFree"]
	availPct := 100
	if total > 0 {
		availPct = int((avail * 100) / total)
	}
	pressure := "normal"
	switch {
	case availPct < 10:
		pressure = "critical"
	case availPct < 25:
		pressure = "warning"
	}
	var swapins, swapouts int64
	if vf, err := os.Open("/proc/vmstat"); err == nil {
		defer vf.Close()
		vsc := bufio.NewScanner(vf)
		for vsc.Scan() {
			fields := strings.Fields(vsc.Text())
			if len(fields) != 2 {
				continue
			}
			switch fields[0] {
			case "pswpin":
				swapins, _ = strconv.ParseInt(fields[1], 10, 64)
			case "pswpout":
				swapouts, _ = strconv.ParseInt(fields[1], 10, 64)
			}
		}
	}
	return SystemMemory{
		Pressure:         pressure,
		AvailablePercent: availPct,
		SwapUsedBytes:    max(swapTotal-swapFree, 0),
		SwapTotalBytes:   swapTotal,
		Swapins:          swapins,
		Swapouts:         swapouts,
	}, nil
}

func parseKBLine(line string) int64 {
	_, rest, ok := strings.Cut(line, ":")
	if !ok {
		return 0
	}
	return parseKBValue(rest)
}

func parseKBValue(rest string) int64 {
	fields := strings.Fields(rest)
	if len(fields) == 0 {
		return 0
	}
	n, err := strconv.ParseInt(fields[0], 10, 64)
	if err != nil {
		return 0
	}
	return n * 1024
}
