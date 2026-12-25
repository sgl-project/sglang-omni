package main

// What Voxt did for the user's last words to a task, so that Resume repeats
// nothing (continueTask).

import (
	"sync/atomic"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
)

// sgliveDid counts what is on the screen or may still get there. A request that
// only goes on with the same words shares it.
type sgliveDid struct {
	home     proto.App    // where the user said them; zero if that is not known
	acts     atomic.Int32 // on what a look showed, spoken keys and opened apps
	typed    atomic.Int32 // dictations
	dictates atomic.Bool  // the words are a dictation
}

// sgliveSaid is for new words of the user, said in app.
func sgliveSaid(app proto.App) *sgliveDid {
	did := &sgliveDid{}
	if !isSelf(app) {
		did.home = app
	}
	return did
}

// sgliveUnknown is for a task of an earlier run of Voxt.
func sgliveUnknown() *sgliveDid {
	did := &sgliveDid{}
	did.acts.Store(1)
	return did
}

// maybeDone counts act from before it begins, because the user can resume a
// stopped task while its act still ends.
func maybeDone(count *atomic.Int32, act func() sglive.Result) sglive.Result {
	count.Add(1)
	result := act()
	if result.Result != sglive.Done && result.Result != sglive.Unsure {
		count.Add(-1)
	}
	return result
}

func (d *sgliveDid) acted() bool { return d == nil || d.acts.Load() > 0 }

// sgliveAsked is what a stopped or broken task still has to do.
type sgliveAsked struct {
	said   []string // the user's words
	did    *sgliveDid
	target proto.App // where dictated text goes
	field  string
}

// asked is what Resume repeats. A follow-up that the gateway ignored is not
// in it, and an answer to a question goes with the request that asked.
func (item *taskItem) asked() sgliveAsked {
	newest := sgliveAsked{item.said, item.did, item.target, item.field}
	if run, ok := item.run.(*sgliveRun); ok {
		if asked := run.asked(); asked.did != nil && asked.did != item.did {
			return asked
		} else if asked.did != nil {
			newest.said = asked.said // an act can have used up the field since
		}
	}
	if newest.did == nil {
		newest.said = item.lastSaid()
	}
	return newest
}

func (r *sgliveRun) asked() (asked sgliveAsked) {
	r.link.mu.Lock()
	defer r.link.mu.Unlock()
	for i, id := range r.turn.Resumes() {
		screen := r.sent[id]
		// Resume goes by the newest one that did something: a follow-up can type while the words before it did not.
		if i == 0 || screen.did.acted() || screen.did.typed.Load() > 0 {
			asked.did, asked.target, asked.field = screen.did, screen.target, screen.field
		}
		asked.said = append(asked.said, screen.said...)
	}
	return asked
}

// sgliveNoRepeat reports whether item's words must not go out again by themselves:
// Voxt may have typed them, or can only type them and has no field for that.
func (a *app) sgliveNoRepeat(item *taskItem) bool {
	if !item.sglive || a.sgliveTypes == nil || !a.sgliveTypes() {
		return false
	}
	asked := item.asked()
	if asked.did == nil {
		return false // an earlier run of Voxt: Resume sends words that Voxt never types
	}
	return asked.did.typed.Load() > 0 || asked.did.dictates.Load() && asked.field == ""
}
