//go:build linux

package secrets

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

func linuxSecretToolPath() string {
	p, err := exec.LookPath("secret-tool")
	if err != nil {
		return ""
	}
	return p
}

func linuxFallbackPath() (string, error) {
	base := os.Getenv("XDG_DATA_HOME")
	if base == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", err
		}
		base = filepath.Join(home, ".local", "share")
	}
	dir := filepath.Join(base, "VoxtNew")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return "", err
	}
	return filepath.Join(dir, "secrets.json"), nil
}

func readFallbackMap() (map[string]string, error) {
	p, err := linuxFallbackPath()
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return map[string]string{}, nil
		}
		return nil, err
	}
	m := map[string]string{}
	if len(bytes.TrimSpace(raw)) == 0 {
		return m, nil
	}
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, err
	}
	return m, nil
}

func writeFallbackMap(m map[string]string) error {
	p, err := linuxFallbackPath()
	if err != nil {
		return err
	}
	raw, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, p)
}

func (k Item) fallbackKey() string { return k.Service + ":" + k.Account }

func linuxGet(k Item) (string, error) {
	if tool := linuxSecretToolPath(); tool != "" {
		cmd := exec.Command(tool, "lookup", "service", k.Service, "account", k.Account)
		out, err := cmd.Output()
		if err == nil {
			if v := strings.TrimSpace(string(out)); v != "" {
				return v, nil
			}
		}
	}
	m, err := readFallbackMap()
	if err != nil {
		return "", nil
	}
	return strings.TrimSpace(m[k.fallbackKey()]), nil
}

func linuxSet(k Item, label, value string) error {
	if tool := linuxSecretToolPath(); tool != "" {
		cmd := exec.Command(tool, "store", "--label", label, "service", k.Service, "account", k.Account)
		cmd.Stdin = strings.NewReader(value)
		if err := cmd.Run(); err == nil {
			return nil
		}
	}
	m, err := readFallbackMap()
	if err != nil {
		return fmt.Errorf("secrets: %w", err)
	}
	m[k.fallbackKey()] = value
	return writeFallbackMap(m)
}

func linuxDelete(k Item) error {
	if tool := linuxSecretToolPath(); tool != "" {
		_ = exec.Command(tool, "clear", "service", k.Service, "account", k.Account).Run()
	}
	m, err := readFallbackMap()
	if err != nil {
		return nil
	}
	if _, ok := m[k.fallbackKey()]; !ok {
		return nil
	}
	delete(m, k.fallbackKey())
	return writeFallbackMap(m)
}
