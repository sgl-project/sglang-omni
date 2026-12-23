package transfer

import (
	"bytes"
	"encoding/json"
	"encoding/json/jsontext"
	"errors"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
)

const maxSettingsVersion = settings.Version

type object = map[string]json.RawMessage
type field struct {
	section, typ string
	min          int
}

// Do not migrate a whole Features or Providers subtree. For example,
// meeting.autoStart, sendWindow and learn are permission decisions.
var fields = func() map[string]field {
	m := map[string]field{}
	add := func(section, typ string, v int, names ...string) {
		for _, name := range names {
			m[name] = field{section, typ, v}
		}
	}
	for _, f := range []string{"transcribe", "translate", "rewrite", "meeting"} {
		prefix := "features." + f + "."
		add(Prompts, "text", 1, prefix+"prompt")
		add(Models, "model", 1, prefix+"llm", prefix+"asr")
		if f != "meeting" {
			add(Preferences, "bool", 1, prefix+"cleanup", prefix+"showCard")
		}
	}
	add(Prompts, "text", 6, "features.meeting.correctionStyle")
	add(Prompts, "text", 1, "dictionary.speechContext", "dictionary.notes")
	add(Prompts, "bool", 1, "dictionary.notesOff")
	add(Preferences, "language", 1, "general.mainLanguage", "features.translate.target", "features.meeting.lang", "features.meeting.translateTarget")
	add(Preferences, "languages", 1, "general.otherLanguages")
	add(Preferences, "bool", 1, "general.copyResult", "features.transcribe.enhance", "features.transcribe.structure", "dictionary.enabled", "dictionary.asrHints", "dictionary.glossary")
	add(Preferences, "text", 1, "features.endWord")
	add(Preferences, "bool", 6, "features.transcribe.cleanAfterStop")
	add(Preferences, "bool", 8, "features.transcribe.cleanByTurn", "features.rewrite.polishInstruction")
	add(Preferences, "selectionAction", 8, "features.transcribe.selectionAction")
	add(Preferences, "count", 6, "features.transcribe.recleanSentences")
	add(Models, "model", 1, "features.translate.fallback")
	add(Appearance, "theme", 1, "appearance.theme")
	add(Appearance, "color", 1, "appearance.palette")
	add(Appearance, "bool", 1, "appearance.reduceMotion", "overlay.showTime", "overlay.hideLiveText", "overlay.liveLines")
	add(Appearance, "position", 1, "overlay.position")
	add(Appearance, "opacity", 1, "overlay.opacity")
	add(Appearance, "interface", 1, "general.language")
	return m
}()

type local struct {
	data                                  Data
	version                               int
	root                                  object
	groups                                []object
	snippets                              []object
	ruleRoot                              object
	snippetRoot                           object
	rootDirty, groupsDirty, snippetsDirty bool
}

func readLocal(data Data) (*local, error) {
	l := &local{data: data.Clone(), ruleRoot: object{"version": marshal(1)}, snippetRoot: object{}}
	raw := data.Docs[settings.Key]
	if raw == "" {
		if data.Version >= 13 {
			raw = string(marshal(settings.Defaults()))
		} else {
			raw = `{"version":4}`
		}
	}
	if !jsontext.Value(raw).IsValid() || json.Unmarshal([]byte(raw), &l.root) != nil || l.root == nil {
		return nil, errors.New("invalid settings document")
	}
	l.version = as[int](l.root["version"])
	if l.version < 1 || l.version > maxSettingsVersion {
		return nil, errors.New("unsupported settings document version")
	}
	if _, err := settings.Migrate([]byte(raw)); err != nil {
		return nil, errors.New("invalid setting type")
	}
	if src := data.Docs[appctx.Key]; src != "" {
		var parsed appctx.Rules
		if !jsontext.Value(src).IsValid() || json.Unmarshal([]byte(src), &parsed) != nil || parsed.Version != appctx.Version ||
			json.Unmarshal([]byte(src), &l.ruleRoot) != nil || readObjects(l.ruleRoot["groups"], &l.groups) != nil {
			return nil, errors.New("invalid or unsupported app rules")
		}
	}
	if src := data.Docs[snippet.Key]; src != "" {
		if !jsontext.Value(src).IsValid() || json.Unmarshal([]byte(src), &l.snippetRoot) != nil || l.snippetRoot == nil ||
			readObjects(l.snippetRoot["snippets"], &l.snippets) != nil {
			return nil, errors.New("invalid snippets")
		}
		if _, err := snippet.Unmarshal([]byte(src)); err != nil {
			return nil, errors.New("invalid snippet type")
		}
	}
	for _, name := range []string{"asr", "llm"} {
		var rows []object
		if err := readObjects(get(l.root, "providers."+name), &rows); err != nil {
			return nil, err
		}
	}
	return l, nil
}

func readObjects(data json.RawMessage, dest *[]object) error {
	if len(data) == 0 {
		return nil
	}
	if err := json.Unmarshal(data, dest); err != nil {
		return errors.New("invalid list")
	}
	seen := map[string]bool{}
	for _, row := range *dest {
		id := as[string](row["id"])
		if !validateID(id) || seen[id] {
			return errors.New("invalid or duplicate item ID")
		}
		seen[id] = true
	}
	return nil
}

func get(m object, path string) json.RawMessage {
	head, tail, more := strings.Cut(path, ".")
	if !more {
		return m[head]
	}
	return get(as[object](m[head]), tail)
}

func put(m object, path string, data json.RawMessage) {
	head, tail, more := strings.Cut(path, ".")
	if !more {
		if len(data) == 0 {
			delete(m, head)
		} else {
			m[head] = data
		}
		return
	}
	child := as[object](m[head])
	if child == nil {
		child = object{}
	}
	put(child, tail, data)
	m[head] = marshal(child)
}

func (l *local) set(path string, d json.RawMessage) {
	if !bytes.Equal(get(l.root, path), d) {
		put(l.root, path, d)
		l.rootDirty = true
	}
}

func (l *local) finish() (Data, error) {
	if l.rootDirty {
		b := marshal(l.root)
		if _, err := settings.Migrate(b); err != nil {
			return Data{}, errors.New("incompatible setting type")
		}
		l.data.Docs[settings.Key] = string(b)
	}
	if l.groupsDirty {
		l.ruleRoot["groups"] = marshal(l.groups)
		l.data.Docs[appctx.Key] = string(marshal(l.ruleRoot))
	}
	if l.snippetsDirty {
		l.snippetRoot["snippets"] = marshal(l.snippets)
		l.data.Docs[snippet.Key] = string(marshal(l.snippetRoot))
	}
	return l.data, nil
}

func objectAt(rows []object, id string) int {
	return slices.IndexFunc(rows, func(o object) bool { return as[string](o["id"]) == id })
}

func normalized(raw json.RawMessage) json.RawMessage {
	if len(raw) == 0 {
		return nil
	}
	var buf bytes.Buffer
	if json.Compact(&buf, raw) != nil {
		return nil
	}
	return buf.Bytes()
}
