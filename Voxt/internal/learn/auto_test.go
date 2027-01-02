package learn

import (
	"context"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/dict"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestAutoCorrection(t *testing.T) {
	ctx := context.Background()
	ins := insertion()
	ins.Text = "打开Wechart看看"
	ins.ProfileID = "default"
	ins.LearnedNote = "Auto"
	base, edit := saw(inField(ins.Text)), saw(inField("打开WeChat看看"))
	lt := newLearnTest(t, base, edit)
	repo := lt.st.Dictionary()
	lt.Learn(ctx, ins)
	terms, err := repo.List(ctx, "")
	if err != nil || len(terms) != 1 || terms[0].Note != "Auto" || dict.Replace("use Wechart", terms) != "use WeChat" {
		t.Fatalf("terms %+v, error %v logs %v", terms, err, *lt.logs)
	}
	if err := repo.Delete(ctx, terms[0].ID, ""); err != nil {
		t.Fatal(err)
	}
	lt.Read = &fakeField{script: []fieldRead{base, edit}}
	lt.Learn(ctx, ins)
	terms, err = repo.List(ctx, "")
	if err != nil || len(terms) != 0 || len(pendingTerms(t, lt.book)) != 1 {
		t.Fatal("undo did not hold", terms, err)
	}
}

func TestManualReview(t *testing.T) {
	ctx := context.Background()
	for _, pair := range [][2]string{{"豆包", "DouBao"}, {"Terminal band这样的", "Terminal bench这样的"}, {"cloud", "Claude"}, {"Wechart", "WeChat"}} {
		ins := insertion()
		ins.Text = pair[0]
		ins.ProfileID = "default"
		lt := newLearnTest(t, saw(inField(pair[0])), saw(inField(pair[1])))
		if pair[0] == "Wechart" {
			if _, err := lt.book.Propose(ctx, []Suggestion{{Term: "WeChat", Source: FromHistory}}); err != nil {
				t.Fatal(err)
			}
		}
		lt.Learn(ctx, ins)
		terms, err := lt.st.Dictionary().List(ctx, "")
		if err != nil || len(terms) != 0 || len(pendingTerms(t, lt.book)) != 1 {
			t.Fatal(pair, terms, err, *lt.logs)
		}
	}
}

func TestLearnBeforeSend(t *testing.T) {
	ctx := context.Background()
	for _, tc := range []struct {
		before, after, heard, term string
		auto                       bool
	}{
		{"Wechart 的问题", "WeChat的问题", "Wechart", "WeChat", true},
		{"Go Host》的介绍", "GoHost的介绍", "Go Host", "GoHost", false},
	} {
		for _, end := range []string{"open", "empty", "placeholder"} {
			t.Run(tc.term+"/"+end, func(t *testing.T) {
				ins := insertion()
				ins.ProfileID = "default"
				ins.Text = "查看" + tc.before
				ins.At = 0
				base, edit := saw(ins.Text), saw("查看"+tc.after)
				script := []fieldRead{base, edit}
				switch end {
				case "empty":
					script = append(script, saw(""))
				case "placeholder":
					script = append(script, saw("\n"))
				}
				lt := newLearnTest(t, script...)
				propose(t, lt.book, Suggestion{Term: tc.after, Heard: []string{tc.before}, Source: FromEdit})
				lt.Learn(ctx, ins)
				terms, err := lt.st.Dictionary().List(ctx, "")
				if !tc.auto {
					got := pending(t, lt.book)
					if err != nil || len(terms) != 0 || len(got) != 2 || got[0].Term != tc.term || len(got[0].Heard) != 1 || got[0].Heard[0] != tc.heard || got[1].Term != tc.after {
						t.Fatalf("terms %+v, err %v, pending %+v", terms, err, got)
					}
					return
				}
				if err != nil || len(terms) != 1 || terms[0].Term != tc.term || len(terms[0].Aliases) != 1 || terms[0].Aliases[0] != tc.heard || dict.Replace("use "+tc.heard, terms) != "use "+tc.term {
					t.Fatalf("got %+v, err %v, pending %v, logs %v", terms, err, pending(t, lt.book), *lt.logs)
				}
				if got := pending(t, lt.book); len(got) != 1 || got[0].Term != tc.after {
					t.Fatal(got)
				}
			})
		}
	}
}

func TestSendWithoutCompletedCorrection(t *testing.T) {
	ctx := context.Background()
	ins := insertion()
	ins.ProfileID = "default"
	ins.Text = "Wechart 的问题"
	ins.At = 0
	base, edit := saw(ins.Text), saw("WeChat的问题")
	for _, seq := range [][]fieldRead{{base, saw("")}, {base, edit, base, saw("")}, {base, edit, fieldSecure}, {base, edit, saw("的问题"), saw("")}, {base, saw("WeCha的问题"), saw("")}, {base, edit, {value: "", element: 2}, fieldSecure}} {
		lt := newLearnTest(t, seq...)
		lt.Learn(ctx, ins)
		if terms, err := lt.st.Dictionary().List(ctx, ""); err != nil || len(terms) != 0 {
			t.Fatal(terms, err)
		}
	}
}

func TestAutoAddRespectsExistingChoices(t *testing.T) {
	for _, reason := range []string{"suggestions only", "dismissed", "alias", "profile changed", "partial"} {
		t.Run(reason, func(t *testing.T) {
			ctx := context.Background()
			ins := insertion()
			ins.Text = "open Wechart now"
			ins.ProfileID = "default"
			correction := "open WeChat now"
			if reason == "partial" {
				correction = "open WeCha now"
			}
			lt := newLearnTest(t, saw(inField(ins.Text)), saw(inField(correction)), saw(""))
			repo := lt.st.Dictionary()
			switch reason {
			case "suggestions only":
				ins.ProfileID = ""
			case "dismissed":
				s := Suggestion{Term: "WeChat", Source: FromEdit}
				propose(t, lt.book, s)
				if err := lt.book.Dismiss(ctx, s.Key()); err != nil {
					t.Fatal(err)
				}
			case "alias":
				if err := repo.Put(ctx, store.Term{ID: "manual", Term: "Chart", Aliases: []string{"Wechart"}, Enabled: true}); err != nil {
					t.Fatal(err)
				}
			case "profile changed":
				if err := repo.CreateProfile(ctx, store.DictionaryProfile{ID: "work", Name: "Work"}); err != nil {
					t.Fatal(err)
				}
				if err := repo.ActivateProfile(ctx, "work"); err != nil {
					t.Fatal(err)
				}
			}
			lt.Learn(ctx, ins)
			terms, err := repo.List(ctx, "")
			if err != nil {
				t.Fatal(err)
			}
			if reason == "alias" {
				if len(terms) != 1 || terms[0].Term != "Chart" {
					t.Fatal(terms)
				}
			} else if len(terms) != 0 {
				t.Fatal(terms)
			}
			if reason == "suggestions only" && len(pendingTerms(t, lt.book)) != 1 {
				t.Fatal("expected a suggestion")
			}
		})
	}
}

func TestCapitalizedEditsStayInSuggestions(t *testing.T) {
	for _, pair := range [][2]string{
		{"These", "Those"}, {"March", "Match"}, {"Since", "Science"}, {"Later", "Latter"},
		{"Trail", "Trial"}, {"Brain", "Brian"}, {"Steven", "Stephen"}, {"Cedar Lakes", "Ceder Lake"}, {"Wechart", "WECHAT"},
		{"linked in", "LinkedIn"}, {"DeepSeek", "DeepSpeed"}, {"Go Host", "GoHost"},
	} {
		t.Run(pair[0], func(t *testing.T) {
			ins := insertion()
			ins.ProfileID = "default"
			ins.Text = pair[0] + " example"
			lt := newLearnTest(t, saw(inField(ins.Text)), saw(inField(pair[1]+" example")))
			lt.Learn(t.Context(), ins)
			terms, err := lt.st.Dictionary().List(t.Context(), "")
			if err != nil || len(terms) != 0 {
				t.Fatalf("unexpected auto-add: %+v, err %v", terms, err)
			}
			got := pending(t, lt.book)
			if len(got) != 1 || got[0].Term != pair[1] || len(got[0].Heard) != 1 || got[0].Heard[0] != pair[0] {
				t.Fatalf("suggestions: %+v", got)
			}
		})
	}
}

// An ordinary word corrected once must not be replaced wherever it is said
// next ("reach out" was typed "ReAct out").
func TestOrdinaryWordsStayInSuggestions(t *testing.T) {
	for _, tc := range []struct{ heard, term, next string }{
		{"reach", "ReAct", "reach out to them"},
		{"Reach", "ReAct", "Reach out to them"},
		{"reached", "ReActed", "we reached it"},
		{"makes", "MakeR", "it makes sense"},
		{"stopped", "StopPad", "it stopped"},
	} {
		t.Run(tc.heard, func(t *testing.T) {
			ins := insertion()
			ins.ProfileID = "default"
			ins.Text = tc.heard + " example"
			lt := newLearnTest(t, saw(inField(ins.Text)), saw(inField(tc.term+" example")))
			lt.Learn(t.Context(), ins)
			terms, err := lt.st.Dictionary().List(t.Context(), "")
			if err != nil || dict.Replace(tc.next, terms) != tc.next {
				t.Fatalf("the next dictation changed: %+v, err %v", terms, err)
			}
			got := pending(t, lt.book)
			if len(got) != 1 || got[0].Term != tc.term || len(got[0].Heard) != 1 || got[0].Heard[0] != tc.heard {
				t.Fatalf("suggestions: %+v", got)
			}
		})
	}
}

// These extraction rules apply to Suggestions even when auto-add is off.
func TestSuggestionsWithoutAutoAdd(t *testing.T) {
	for _, tc := range []struct{ before, after, heard, term string }{
		{"打开Wechart看看", "打开WeChat看看", "Wechart", "WeChat"},
		{"Go Host", "GoHost", "Go Host", "GoHost"},
		{"查看Go Host》的介绍", "查看GoHost的介绍", "Go Host", "GoHost"},
		{"豆包", "DouBao", "豆包", "DouBao"},
		{"查看Cedar Lakes》的介绍", "查看Ceder Lake的介绍", "Cedar Lakes", "Ceder Lake"},
	} {
		t.Run(tc.term, func(t *testing.T) {
			ins := insertion()
			ins.Text = tc.before
			lt := newLearnTest(t, saw(inField(tc.before)), saw(inField(tc.after)))
			lt.Learn(t.Context(), ins)
			got := pending(t, lt.book)
			if len(got) != 1 || got[0].Term != tc.term || len(got[0].Heard) != 1 || got[0].Heard[0] != tc.heard {
				t.Fatalf("suggestions: %+v", got)
			}
			terms, err := lt.st.Dictionary().List(t.Context(), "")
			if err != nil || len(terms) != 0 {
				t.Fatalf("unexpected terms %+v, err %v", terms, err)
			}
		})
	}
}

func TestAutoAddPollingBudget(t *testing.T) {
	for _, tc := range []struct {
		profile string
		reads   int
	}{{"", 31}, {"default", 43}} {
		ins := insertion()
		ins.ProfileID = tc.profile
		lt := newLearnTest(t, saw(inField(ins.Text)))
		lt.Learn(t.Context(), ins)
		if got := len(lt.field.reads()); got != tc.reads {
			t.Errorf("profile %q: %d reads in idle window, want %d", tc.profile, got, tc.reads)
		}
	}
}
