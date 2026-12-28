package compose

import (
	"slices"
	"testing"
)

func TestPartialStringArray(t *testing.T) {
	cases := []struct {
		name string
		raw  string
		key  string
		want []string
	}{
		{
			name: "missing key",
			raw:  `{"transcript_summary":{"title":"Sync"}}`,
			key:  "takeaways",
			want: nil,
		},
		{
			name: "empty array",
			raw:  `{"transcript_summary":{"takeaways":[]}}`,
			key:  "takeaways",
			want: nil,
		},
		{
			name: "complete array",
			raw:  `{"transcript_summary":{"title":"Q3","takeaways":["Price locked at $20","Ship Friday"]},"todo_list":["Send deck"]}`,
			key:  "takeaways",
			want: []string{"Price locked at $20", "Ship Friday"},
		},
		{
			name: "unclosed trailing element",
			raw:  `{"transcript_summary":{"takeaways":["Confirmed budget","Need legal rev`,
			key:  "takeaways",
			want: []string{"Confirmed budget", "Need legal rev"},
		},
		{
			name: "escaped characters and CJK",
			raw:  `{"todo_list":["发\"定价\"文档给王总","下周二评审\n最终稿`,
			key:  "todo_list",
			want: []string{`发"定价"文档给王总`, "下周二评审\n最终稿"},
		},
		{
			name: "trailing open quote with no chars yet",
			raw:  `{"takeaways":["Point 1","`,
			key:  "takeaways",
			want: []string{"Point 1"},
		},
		{
			name: "non-array value",
			raw:  `{"takeaways":"not an array"}`,
			key:  "takeaways",
			want: nil,
		},
		{
			name: "key mentioned earlier inside string value",
			raw:  `{"summary":"We discussed \"takeaways\": later","takeaways":["Real point"]}`,
			key:  "takeaways",
			want: []string{"Real point"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := PartialStringArray(tc.raw, tc.key)
			if !slices.Equal(got, tc.want) {
				t.Fatalf("PartialStringArray(%q, %q) = %#v, want %#v", tc.raw, tc.key, got, tc.want)
			}
		})
	}
}
