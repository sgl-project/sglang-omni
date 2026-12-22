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
	for _, tc := range []struct{ before, after, heard, term string }{
		{"Luner 的问题", "Lunar的问题", "Luner", "Lunar"},
		{"Cedar Lakes》的介绍", "Ceder Lake的介绍", "Cedar Lakes", "Ceder Lake"},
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
	ins.Text = "Luner 的问题"
	ins.At = 0
	base, edit := saw(ins.Text), saw("Lunar的问题")
	for _, seq := range [][]fieldRead{{base, saw("")}, {base, edit, base, saw("")}, {base, edit, fieldSecure}, {base, edit, saw("的问题"), saw("")}, {base, saw("Lun的问题"), saw("")}, {base, edit, {value: "", element: 2}, fieldSecure}} {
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
