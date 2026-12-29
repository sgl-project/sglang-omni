package voxtcore

import (
	"context"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

const (
	MethodMeetingSummarizeStart  = "meeting.summarize.start"
	MethodMeetingSummarizePoll   = "meeting.summarize.poll"
	MethodMeetingSummarizeCancel = "meeting.summarize.cancel"
)

// MeetingSummaryStartResult is returned by `meeting.summarize.start`.
type MeetingSummaryStartResult struct {
	JobID string `json:"jobID"`
}

// MeetingSummaryPollRequest polls incremental draft/final state of a running summary job.
type MeetingSummaryPollRequest struct {
	JobID    string `json:"jobID"`
	AfterSeq uint64 `json:"afterSeq,omitempty"`
	WaitMS   int    `json:"waitMS,omitempty"`
}

// MeetingSummaryDraft holds the incrementally parsed streaming summary fields.
type MeetingSummaryDraft struct {
	Title     string   `json:"title,omitempty"`
	Body      string   `json:"body,omitempty"`
	Takeaways []string `json:"takeaways,omitempty"`
	Todos     []string `json:"todos,omitempty"`
}

// MeetingSummaryPollResult is returned by `meeting.summarize.poll`.
type MeetingSummaryPollResult struct {
	Seq        uint64                `json:"seq"`
	Done       bool                  `json:"done"`
	Draft      *MeetingSummaryDraft  `json:"draft,omitempty"`
	Result     *MeetingSummaryResult `json:"result,omitempty"`
	Error      string                `json:"error,omitempty"`
	ErrorCode  string                `json:"errorCode,omitempty"`
	ErrorField string                `json:"errorField,omitempty"`
	RotatedKey string                `json:"rotatedKey,omitempty"`
}

func (r MeetingSummaryPollResult) rotatedKeyValue() string {
	if r.RotatedKey != "" {
		return r.RotatedKey
	}
	if r.Result != nil {
		return r.Result.RotatedKey
	}
	return ""
}

// MeetingSummaryCancelRequest cancels an in-flight streaming summary job.
type MeetingSummaryCancelRequest struct {
	JobID string `json:"jobID"`
}

// MeetingSummaryCancelResult is returned by `meeting.summarize.cancel`.
type MeetingSummaryCancelResult struct {
	Cancelled  bool   `json:"cancelled"`
	RotatedKey string `json:"rotatedKey,omitempty"`
}

func (r MeetingSummaryCancelResult) rotatedKeyValue() string { return r.RotatedKey }

var summaryDraftMinInterval = 80 * time.Millisecond

type activeSummaryJob struct {
	cancel        context.CancelFunc
	mu            sync.Mutex
	changed       chan struct{}
	seq           uint64
	done          bool
	draft         *MeetingSummaryDraft
	lastDraftEmit time.Time
	flushTimer    *time.Timer
	dirty         bool
	result        *MeetingSummaryResult
	rotated       func() string
	rotatedKey    string
	errMsg        string
	errCode       string
	errField      string
}

func (j *activeSummaryJob) notifyLocked() {
	close(j.changed)
	j.changed = make(chan struct{})
}

func cloneDraft(d *MeetingSummaryDraft) *MeetingSummaryDraft {
	if d == nil {
		return nil
	}
	return &MeetingSummaryDraft{
		Title:     d.Title,
		Body:      d.Body,
		Takeaways: slices.Clone(d.Takeaways),
		Todos:     slices.Clone(d.Todos),
	}
}

func draftEqual(a, b *MeetingSummaryDraft) bool {
	if a == nil || b == nil {
		return a == b
	}
	return a.Title == b.Title &&
		a.Body == b.Body &&
		slices.Equal(a.Takeaways, b.Takeaways) &&
		slices.Equal(a.Todos, b.Todos)
}

func draftEmpty(d *MeetingSummaryDraft) bool {
	return d == nil || (d.Title == "" && d.Body == "" && len(d.Takeaways) == 0 && len(d.Todos) == 0)
}

var nextSummaryJobSeq atomic.Uint64

func (c *Calls) meetingSummarizeStart(req MeetingSummaryRequest) (MeetingSummaryStartResult, error) {
	chat, rotated, opts, err := prepareMeetingSummary(req, c.httpClient())
	if err != nil {
		return MeetingSummaryStartResult{}, err
	}

	jobCtx, jobCancel := context.WithCancel(context.Background())
	job := &activeSummaryJob{
		cancel:  jobCancel,
		changed: make(chan struct{}),
		rotated: rotated,
	}
	opts.OnDraft = func(d meeting.Summary) {
		next := &MeetingSummaryDraft{
			Title:     d.Title,
			Body:      d.Body,
			Takeaways: slices.Clone(d.Takeaways),
			Todos:     slices.Clone(d.Todos),
		}
		if draftEmpty(next) {
			return
		}
		now := time.Now()
		job.mu.Lock()
		if !job.done && !draftEqual(job.draft, next) {
			job.draft = next
			if summaryDraftMinInterval <= 0 || job.lastDraftEmit.IsZero() || now.Sub(job.lastDraftEmit) >= summaryDraftMinInterval {
				job.dirty = false
				if job.flushTimer != nil {
					job.flushTimer.Stop()
					job.flushTimer = nil
				}
				job.lastDraftEmit = now
				job.seq++
				job.notifyLocked()
			} else {
				job.dirty = true
				if job.flushTimer == nil {
					wait := summaryDraftMinInterval - now.Sub(job.lastDraftEmit)
					job.flushTimer = time.AfterFunc(wait, func() {
						defer func() {
							if rec := recover(); rec != nil {
								job.mu.Lock()
								if !job.done {
									job.done = true
									job.dirty = false
									job.flushTimer = nil
									job.errCode = CodeInternal
									job.errMsg = fmt.Sprintf("internal error: %v", rec)
									job.seq++
									job.notifyLocked()
								}
								job.mu.Unlock()
							}
						}()
						func() {
							job.mu.Lock()
							defer job.mu.Unlock()
							job.flushTimer = nil
							if !job.done && job.dirty {
								job.dirty = false
								job.lastDraftEmit = time.Now()
								job.seq++
								job.notifyLocked()
							}
						}()
					})
				}
			}
		}
		job.mu.Unlock()
	}

	id := "ms" + strconv.FormatUint(nextSummaryJobSeq.Add(1), 10)
	c.mu.Lock()
	if c.summaryJobs == nil {
		c.summaryJobs = map[string]*activeSummaryJob{}
	}
	c.summaryJobs[id] = job
	c.mu.Unlock()

	go func() {
		defer jobCancel()
		defer func() {
			if rec := recover(); rec != nil {
				var rk string
				if rotated != nil {
					rk = rotated()
				}
				job.mu.Lock()
				if rk != "" {
					job.rotatedKey = rk
				}
				if !job.done {
					job.errMsg = fmt.Sprintf("internal error: %v", rec)
					job.errCode = CodeInternal
					job.errField = ""
					job.done = true
					job.dirty = false
					if job.flushTimer != nil {
						job.flushTimer.Stop()
						job.flushTimer = nil
					}
					job.seq++
					job.notifyLocked()
				}
				job.mu.Unlock()
			}
		}()
		start := time.Now()
		sum, runErr := meeting.Summarize(jobCtx, chat, opts)
		var rk string
		if rotated != nil {
			rk = rotated()
		}
		func() {
			job.mu.Lock()
			defer job.mu.Unlock()
			if rk != "" {
				job.rotatedKey = rk
			}
			if !job.done {
				if runErr != nil {
					mapped := errorOf(jobCtx, runErr)
					job.errMsg = mapped.Message
					job.errCode = mapped.Code
					job.errField = mapped.Field
				} else {
					res := MeetingSummaryResult{
						Title:         strings.TrimSpace(sum.Title),
						Body:          strings.TrimSpace(sum.Body),
						Takeaways:     sum.Takeaways,
						Todos:         sum.Todos,
						LatencyMillis: time.Since(start).Milliseconds(),
						RotatedKey:    rk,
					}
					job.result = &res
				}
				job.done = true
				job.dirty = false
				if job.flushTimer != nil {
					job.flushTimer.Stop()
					job.flushTimer = nil
				}
				job.seq++
				job.notifyLocked()
			}
		}()
	}()

	return MeetingSummaryStartResult{JobID: id}, nil
}

func (c *Calls) meetingSummarizePoll(ctx context.Context, req MeetingSummaryPollRequest) (MeetingSummaryPollResult, error) {
	c.mu.Lock()
	job := c.summaryJobs[req.JobID]
	c.mu.Unlock()
	if job == nil {
		return MeetingSummaryPollResult{}, &Error{Code: CodeParams, Message: fmt.Sprintf("unknown summary job %q", req.JobID)}
	}

	waitMS := req.WaitMS
	if waitMS < 0 {
		waitMS = 0
	}
	if waitMS > 5000 {
		waitMS = 5000
	}

	var timer *time.Timer
	var timerCh <-chan time.Time
	if waitMS > 0 {
		timer = time.NewTimer(time.Duration(waitMS) * time.Millisecond)
		defer timer.Stop()
		timerCh = timer.C
	}

	for {
		job.mu.Lock()
		ready := job.done || job.seq > req.AfterSeq
		if ready || waitMS == 0 {
			out := snapshotSummaryJobLocked(job)
			done := job.done
			job.mu.Unlock()
			if done {
				c.mu.Lock()
				if c.summaryJobs[req.JobID] == job {
					delete(c.summaryJobs, req.JobID)
				}
				c.mu.Unlock()
			}
			return out, nil
		}
		ch := job.changed
		job.mu.Unlock()

		select {
		case <-ch:
		case <-timerCh:
			job.mu.Lock()
			out := snapshotSummaryJobLocked(job)
			done := job.done
			job.mu.Unlock()
			if done {
				c.mu.Lock()
				if c.summaryJobs[req.JobID] == job {
					delete(c.summaryJobs, req.JobID)
				}
				c.mu.Unlock()
			}
			return out, nil
		case <-ctx.Done():
			job.mu.Lock()
			rk := currentRotatedKeyLocked(job)
			job.mu.Unlock()
			return MeetingSummaryPollResult{RotatedKey: rk}, attachRotatedKey(ctx.Err(), rk)
		}
	}
}

func currentRotatedKeyLocked(job *activeSummaryJob) string {
	if job.rotated != nil {
		if rk := job.rotated(); rk != "" {
			job.rotatedKey = rk
		}
	}
	return job.rotatedKey
}

func snapshotSummaryJobLocked(job *activeSummaryJob) MeetingSummaryPollResult {
	rk := currentRotatedKeyLocked(job)
	var resCopy *MeetingSummaryResult
	if job.result != nil {
		cp := *job.result
		cp.Takeaways = slices.Clone(job.result.Takeaways)
		cp.Todos = slices.Clone(job.result.Todos)
		if cp.RotatedKey == "" && rk != "" {
			cp.RotatedKey = rk
		}
		resCopy = &cp
	}
	return MeetingSummaryPollResult{
		Seq:        job.seq,
		Done:       job.done,
		Draft:      cloneDraft(job.draft),
		Result:     resCopy,
		Error:      job.errMsg,
		ErrorCode:  job.errCode,
		ErrorField: job.errField,
		RotatedKey: rk,
	}
}

func (c *Calls) meetingSummarizeCancel(req MeetingSummaryCancelRequest) MeetingSummaryCancelResult {
	c.mu.Lock()
	job := c.summaryJobs[req.JobID]
	delete(c.summaryJobs, req.JobID)
	c.mu.Unlock()
	if job == nil {
		return MeetingSummaryCancelResult{Cancelled: false}
	}
	job.cancel()
	job.mu.Lock()
	rk := currentRotatedKeyLocked(job)
	if !job.done {
		job.done = true
		job.dirty = false
		if job.flushTimer != nil {
			job.flushTimer.Stop()
			job.flushTimer = nil
		}
		job.errMsg = "cancelled"
		job.errCode = CodeCancelled
		job.seq++
		job.notifyLocked()
	}
	job.mu.Unlock()
	return MeetingSummaryCancelResult{Cancelled: true, RotatedKey: rk}
}
