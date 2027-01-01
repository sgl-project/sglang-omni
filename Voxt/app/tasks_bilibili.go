package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

const taskBiliPrefix = "bilibili:"

var taskBiliIDPattern = regexp.MustCompile(`^(BV1[1-9A-HJ-NP-Za-km-z]{9}|av[1-9][0-9]{0,15})$`)
var taskBiliCoverPattern = regexp.MustCompile(`^https?://(i[0-2]\.hdslb\.com/bfs/archive/[0-9a-f]{40}\.(?:jpg|png|jpeg))$`)

func taskVideoSite(id string) string {
	if taskVideoIDPattern.MatchString(id) {
		return "YouTube"
	}
	if video, ok := strings.CutPrefix(id, taskBiliPrefix); ok && taskBiliIDPattern.MatchString(video) {
		return "Bilibili"
	}
	return ""
}

func taskVideoID(u *url.URL) string {
	if id := taskYouTubeID(u); id != "" {
		return id
	}
	if u == nil || (u.Scheme != "https" && u.Scheme != "http") || u.User != nil || u.RawPath != "" {
		return ""
	}
	switch strings.ToLower(u.Host) {
	case "bilibili.com", "www.bilibili.com", "m.bilibili.com":
	default:
		return ""
	}
	video, ok := strings.CutPrefix(u.Path, "/video/")
	q, err := url.ParseQuery(u.RawQuery)
	if !ok || err != nil {
		return ""
	}
	for k := range q {
		switch strings.ToLower(k) {
		case "aid", "avid", "bvid", "v", "vid":
			return ""
		}
	}
	id := strings.TrimSuffix(video, "/")
	if !taskBiliIDPattern.MatchString(id) {
		return ""
	}
	return taskBiliPrefix + id
}

// Do not follow short links or accept an arbitrary image URL from metadata.
// The caller supplies a cookie-free client with redirects disabled.
func taskBiliMetadata(ctx context.Context, client *http.Client, id string) (string, string) {
	if taskVideoSite(id) != "Bilibili" {
		return "", ""
	}
	video := strings.TrimPrefix(id, taskBiliPrefix)
	param := "bvid=" + video
	if strings.HasPrefix(video, "av") {
		param = "aid=" + video[2:]
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "https://api.bilibili.com/x/web-interface/view?"+param, nil)
	if err != nil {
		return "", ""
	}
	resp, err := client.Do(req)
	if err != nil {
		return "", ""
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", ""
	}
	const limit = 512 << 10
	body, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
	var reply struct {
		Code *int
		Data struct {
			BVID, Pic, Title string
			AID              int64
		}
	}
	if err != nil || len(body) > limit || json.Unmarshal(body, &reply) != nil || reply.Code == nil || *reply.Code != 0 {
		return "", ""
	}
	data := reply.Data
	if strings.HasPrefix(video, "BV") && data.BVID != video || strings.HasPrefix(video, "av") && "av"+strconv.FormatInt(data.AID, 10) != video {
		return "", ""
	}
	m := taskBiliCoverPattern.FindStringSubmatch(data.Pic)
	if m == nil {
		return "", ""
	}
	title := strings.TrimSpace(data.Title)
	if utf8.RuneCountInString(title) > 120 || strings.IndexFunc(title, func(r rune) bool { return unicode.IsControl(r) || unicode.Is(unicode.Cf, r) }) >= 0 {
		title = ""
	}
	return "https://" + m[1] + "@320w_180h_1c.jpg", title
}
