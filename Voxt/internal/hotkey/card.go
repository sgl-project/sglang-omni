package hotkey

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// The binding IDs of the cards' keys (#4127): copy the answer, take its
// main action, ask for changes, open More, pick another language. They
// go out as bindings only while the card shows, so the letters reach
// the app in front at any other time, as the cancel shortcut's key does.
const (
	CardCopy    = "card.copy"
	CardInsert  = "card.insert"
	CardRewrite = "card.rewrite"
	CardMore    = "card.more"

	CardLanguage = "card.language"
)

// CardBindings are the card's keys as the helper's event tap takes
// them: bare c and r, swallowed while bound. Their ids carry the card's
// generation, and a bare cancel key keeps priority over the same card key.
func CardBindings(generation uint64, cancel *proto.HotkeyBinding) []proto.HotkeyBinding {
	return cardBindings(generation, cancel, map[string]string{CardCopy: "C", CardInsert: "R"})
}

// resultKeys are the result card's keys: Return is its main action's.
var resultKeys = map[string]string{CardCopy: "C", CardInsert: "Return", CardRewrite: "R", CardMore: "M", CardLanguage: "L"}

// ResultBindings are the result card's keys for actions. The task panel
// keeps CardBindings'.
func ResultBindings(generation uint64, cancel *proto.HotkeyBinding, actions ...string) []proto.HotkeyBinding {
	keys := map[string]string{}
	for _, action := range actions {
		keys[action] = resultKeys[action]
	}
	return cardBindings(generation, cancel, keys)
}

func cardBindings(generation uint64, cancel *proto.HotkeyBinding, keys map[string]string) []proto.HotkeyBinding {
	out := make([]proto.HotkeyBinding, 0, len(keys))
	for _, action := range []string{CardCopy, CardInsert, CardRewrite, CardMore, CardLanguage} {
		key, ok := keys[action]
		if !ok {
			continue
		}
		b := binding(action, Chord{Key: key, Code: keyCodes[key], Mods: map[string]string{}}, proto.BehaviorTap)
		if cancel != nil && len(cancel.Modifiers) == 0 && cancel.Key != nil && *cancel.Key == *b.Key {
			continue
		}
		b.ID = fmt.Sprintf("%s/%d", b.ID, generation)
		out = append(out, b)
	}
	return out
}

// CardAction reads a generation-qualified card binding id.
func CardAction(id string) (action string, generation uint64, ok bool) {
	for _, action := range []string{CardCopy, CardInsert, CardRewrite, CardMore, CardLanguage} {
		rest, found := strings.CutPrefix(id, action+"/")
		if !found {
			continue
		}
		generation, err := strconv.ParseUint(rest, 10, 64)
		if err != nil || generation == 0 {
			return "", 0, false
		}
		return action, generation, true
	}
	return "", 0, false
}
