package main

import (
	"bytes"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"image"
	"image/jpeg"
	"io"
	"net/http"
	"strings"
	"testing"
)

func TestTaskBilibiliSource(t *testing.T) {
	const bv = "BV17x411w7KC"
	for raw, want := range map[string]string{
		"https://www.bilibili.com/video/" + bv + "/?p=3&t=4": bv,
		"https://m.bilibili.com/video/av170001":              "av170001",
		"https://bilibili.com/video/" + bv:                   bv,
	} {
		if id := taskVideoID(taskSourceURL(raw)); id != "bilibili:"+want || taskVideoSite(id) != "Bilibili" {
			t.Fatal(raw, id)
		}
		s := harness.Snapshot{Result: "Title\n" + raw}
		if readVideoCover(s) != "" {
			t.Fatal("unsolicited cover")
		}
		s.Steps = []harness.Step{{Tool: "voxt_browser", Done: true, Input: `{"action":"read","url":"` + raw + `"}`}}
		if readVideoCover(s) != "bilibili:"+want {
			t.Fatal(raw)
		}
		s.Steps[0].Denied = true
		if readVideoCover(s) != "" {
			t.Fatal("denied cover")
		}
	}
	for _, raw := range []string{"https://b23.tv/" + bv, "https://bilibili.com.evil.test/video/" + bv, "https://www.bilibili.com:8443/video/" + bv, "https://bilibili.com/video/BV17x411w7K0", "https://bilibili.com/video/BV27x411w7KC", "https://bilibili.com/video/av01", "https://bilibili.com/video/" + bv + "/extra", "https://bilibili.com/video/" + bv + "?bvid=" + bv} {
		if taskVideoID(taskSourceURL(raw)) != "" {
			t.Fatal(raw)
		}
	}
}
func TestTaskBilibiliCover(t *testing.T) {
	const bv = "BV17x411w7KC"
	const path = "i2.hdslb.com/bfs/archive/0123456789012345678901234567890123456789.jpg"
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 32, 18)), nil); err != nil {
		t.Fatal(err)
	}
	const valid = `{"code":0,"data":{"aid":170001,"bvid":"BV17x411w7KC","title":"Test video","pic":"http://` + path + `"}}`
	for _, tc := range []struct {
		id, param, body string
		want            int
	}{
		{bv, "bvid=" + bv, valid, 2}, {"av170001", "aid=170001", valid, 2},
		{"../bad", "", "", 0}, {bv, "bvid=" + bv, strings.Replace(valid, bv, "BV17x411w7KF", 1), 1},
		{bv, "bvid=" + bv, strings.Replace(valid, ".com/", ".com.evil.test/", 1), 1},
		{bv, "bvid=" + bv, strings.Replace(valid, ".jpg", ".jpg?x=1", 1), 1},
	} {
		calls := 0
		tr := taskCoverTransport(func(req *http.Request) (*http.Response, error) {
			calls++
			if len(req.Header) > 0 {
				t.Fatal(req.Header)
			}
			if calls == 1 && req.URL.String() == "https://api.bilibili.com/x/web-interface/view?"+tc.param {
				return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(tc.body))}, nil
			}
			if calls != 2 || req.URL.String() != "https://"+path+"@320w_180h_1c.jpg" {
				t.Fatal(req.URL)
			}
			return &http.Response{StatusCode: 200, Body: io.NopCloser(bytes.NewReader(buf.Bytes()))}, nil
		})
		got := fetchTaskCover(tr, "bilibili:"+tc.id)
		if calls != tc.want || (got.image != nil) != (tc.want == 2) || tc.want == 2 && got.title != "Test video" {
			t.Fatal(tc.id, calls, got.title)
		}
	}
}
