package eval

import "testing"

func TestComparePunct(t *testing.T) {
	for _, c := range []struct {
		name, want, got string
		punct           Punct
	}{
		{"the same", "我不同意他去，你呢？", "我不同意他去，你呢？", Punct{1, 1, 1, 1}},
		{"a break too many", "我不同意他去", "我不同意。他去", Punct{0, 1, 0, 0}},
		{"a comma that moved", "评审里提过对旧版的优化，都得保留", "评审里提过，对旧版的优化都得保留", Punct{1, 1, 0, 0}},
		{"a comma lost", "苹果、香蕉和梨", "苹果香蕉和梨", Punct{1, 0, 0, 0}},
		{"another kind of mark", "你来吗？我来。", "你来吗。我来", Punct{1, 1, 1, 0}},
		{"full width or not, a space", "Merge it, then release 2.1 today", "merge it， then release 2.1  today.", Punct{1, 1, 1, 1}},
		{"a filler left in", "我想，把文件发给他", "我想呃，把文件发给他", Punct{1, 1, 1, 1}},
		{"empty", "好，走吧", "", Punct{}},
	} {
		if got := ComparePunct(c.want, c.got); got != c.punct {
			t.Errorf("%s: %+v, want %+v", c.name, got, c.punct)
		}
	}
	p := Punct{Wanted: 4, Found: 2, Right: 1, SameMark: 1}
	if p.Precision() != 0.5 || p.Recall() != 0.25 || p.Kind() != 1 || (Punct{}).Precision() != 1 {
		t.Errorf("shares: %v %v %v", p.Precision(), p.Recall(), p.Kind())
	}
}
