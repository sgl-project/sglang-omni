package session

import (
	"context"
	"sync/atomic"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// timedChat runs req on client and logs its timing, without text: when
// its first token came (a streamed request), its output tokens and how
// long it took in all, to compare a run with the clean-up evaluation.
func (r *run) timedChat(ctx context.Context, client LLM, req llm.Request) (llm.Response, error) {
	start := r.now()
	var first atomic.Int64 // nanoseconds after start, 0: none yet
	if onDelta := req.OnDelta; onDelta != nil {
		req.OnDelta = func(delta string) {
			first.CompareAndSwap(0, int64(max(r.now().Sub(start), 1)))
			onDelta(delta)
		}
	}
	resp, err := client.Chat(ctx, req)
	r.recordChatCost(resp, err)
	ttft := "-"
	if n := first.Load(); n > 0 {
		ttft = time.Duration(n).Round(time.Millisecond).String()
	}
	result := "ok"
	if err != nil {
		result = "failed"
	}
	r.logf("info", "language model request %s: first token %s, %d output tokens, %v in all (%d prompt, %d cached)",
		result, ttft, resp.Usage.CompletionTokens, r.now().Sub(start).Round(time.Millisecond), resp.Usage.PromptTokens, resp.Usage.CachedTokens)
	return resp, err
}

// cleanTuning is the clean-up's thresholds in effect: the user's
// (settings.CleanTuning) where set, else Voxt's own.
type cleanTuning struct {
	partWords, partsTogether        int
	turnsAfter                      time.Duration
	separateParts, carrySentence    bool
	liveBlockChars, contextChars    int
	headPauseMS, headAsks, headKeep int
	liveMaxTerms                    int
	liveOnLocalLLM                  bool
}

func (r *run) clean() cleanTuning {
	t, or := r.settings.Tuning.Clean, settings.Or
	return cleanTuning{
		partWords: or(t.PartWords, compose.PieceWords), partsTogether: or(t.PartsTogether, partsTogether),
		turnsAfter: time.Duration(or(t.EarlyCleanAfterSec, int(earlyCleanAfter/time.Second))) * time.Second, separateParts: t.SeparateParts,
		carrySentence:  t.CarrySentence,
		liveBlockChars: or(t.LiveBlockChars, compose.PieceChars), contextChars: or(t.LiveContextChars, compose.PieceChars),
		headPauseMS: or(t.HeadPauseMS, headHangover), headAsks: or(t.HeadAsks, HeadAsks), headKeep: or(t.HeadKeep, headKeep),
		liveMaxTerms: or(t.LiveMaxTerms, compose.GlossaryAllUpTo), liveOnLocalLLM: t.LiveOnLocalLLM,
	}
}

// contextChars is how much of the cleaned text before a stretch goes with it.
func (r *run) contextChars() int { return r.clean().contextChars }

// logTuning writes the clean-up's thresholds in effect, once a clean-up
// starts (Settings → Experimental).
func (r *run) logTuning() {
	c := r.clean()
	r.logf("info", "clean-up tuning: part %d words, %d together, turns after %v (separate %t, carry %t), live block %d, context %d, head pause %dms, %d asks, keep %d, live up to %d terms, live on a local model %t",
		c.partWords, c.partsTogether, c.turnsAfter, c.separateParts, c.carrySentence, c.liveBlockChars, c.contextChars, c.headPauseMS, c.headAsks, c.headKeep, c.liveMaxTerms, c.liveOnLocalLLM)
}
