package voxtcore

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

// Methods for a language model the app runs itself (experimental, off by
// default). prepare returns the messages process would send; the app
// answers them; finalize builds process's result from those answers. Both
// rebuild the parts from the same request, so nothing is kept between the
// two calls, and neither opens the request's provider: no network.
const (
	MethodPrepare  = "process.prepare"
	MethodFinalize = "process.finalize"
)

// PrepareResult is either Result (no model call is needed: a whole
// snippet, clean-up off) or Parts to answer in order. Digest names the
// parts; finalize refuses answers to other parts.
type PrepareResult struct {
	Result *ProcessResult  `json:"result,omitempty"`
	Parts  [][]llm.Message `json:"parts,omitempty"`
	Digest string          `json:"digest,omitempty"`
}

// LocalAnswer is the app's answer to one part. Error marks a part the
// model failed on; it is kept as recognised, as a remote failure is.
type LocalAnswer struct {
	Text             string `json:"text"`
	FinishReason     string `json:"finishReason"`
	Error            string `json:"error,omitempty"`
	PromptTokens     int    `json:"promptTokens,omitempty"`
	CompletionTokens int    `json:"completionTokens,omitempty"`
}

type FinalizeRequest struct {
	Request ProcessRequest `json:"request"`
	Digest  string         `json:"digest"`
	Answers []LocalAnswer  `json:"answers"`
}

var errLocalTask = errors.New("voxtcore: only transcribe runs on a local model")

// localBackend records each request and answers from answers, in order.
type localBackend struct {
	asked   [][]llm.Message
	answers []LocalAnswer // nil: answer every part with a stub
}

func (b *localBackend) Info() llm.BackendInfo { return llm.BackendInfo{ID: "local"} }

func (b *localBackend) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	i := len(b.asked)
	b.asked = append(b.asked, req.Messages)
	if b.answers == nil {
		return llm.Response{Text: "-", FinishReason: llm.FinishStop}, nil
	}
	if i >= len(b.answers) {
		return llm.Response{}, &Error{Code: CodeParams, Message: fmt.Sprintf("no answer for part %d", i+1)}
	}
	a := b.answers[i]
	if a.Error != "" {
		return llm.Response{}, &llm.Error{Code: llm.CodeServer, Err: errors.New(a.Error)}
	}
	return llm.Response{Text: a.Text, FinishReason: a.FinishReason,
		Usage: llm.Usage{PromptTokens: a.PromptTokens, CompletionTokens: a.CompletionTokens, TotalTokens: a.PromptTokens + a.CompletionTokens}}, nil
}

// runLocal runs transcribe over b behind the same llm.Client checks a
// remote answer gets (empty answer, a reply that is not a clean-up), once.
func runLocal(ctx context.Context, req ProcessRequest, b *localBackend) (ProcessResult, error) {
	if compose.Task(req.Task) != compose.Transcribe {
		return ProcessResult{}, &Error{Code: CodeParams, Message: errLocalTask.Error()}
	}
	compose.StopBeforeCJK.Store(req.StopBeforeCJK)
	client := &llm.Client{Backend: b, Timeout: LLMTimeout, Retry: llm.RetryPolicy{MaxAttempts: 1}}
	start := time.Now()
	res, err := transcribe(ctx, client, nil, req)
	res.LatencyMillis = time.Since(start).Milliseconds()
	return res, err
}

func digest(parts [][]llm.Message) string {
	raw, _ := json.Marshal(parts)
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

// Prepare returns the parts transcribe would send for req.
func Prepare(ctx context.Context, req ProcessRequest) (PrepareResult, error) {
	b := &localBackend{}
	res, err := runLocal(ctx, req, b)
	if len(b.asked) == 0 {
		if err != nil {
			return PrepareResult{}, err
		}
		return PrepareResult{Result: &res}, nil
	}
	if ctx.Err() != nil {
		return PrepareResult{}, ctx.Err()
	}
	return PrepareResult{Parts: b.asked, Digest: digest(b.asked)}, nil
}

// Finalize is process's result for req, with the app's answers.
func Finalize(ctx context.Context, f FinalizeRequest) (ProcessResult, error) {
	b := &localBackend{answers: f.Answers}
	res, err := runLocal(ctx, f.Request, b)
	if got := digest(b.asked); got != f.Digest || len(b.asked) != len(f.Answers) {
		return ProcessResult{}, &Error{Code: CodeParams, Message: "the answers are for other parts (settings changed since prepare)"}
	}
	return res, err
}
