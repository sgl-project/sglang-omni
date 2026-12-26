package voxtcore

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

type cachedMCPSession struct {
	id         string
	serverName string
	lastUsed   time.Time
}

const (
	mcpSessionIdleTTL = 5 * time.Minute
	mcpSessionMaxPool = 16
)

var (
	mcpSessionMu   sync.Mutex
	mcpSessionPool = map[string]cachedMCPSession{}
)

func mcpSessionPoolKey(endpoint string, headers map[string]string) string {
	h := sha256.New()
	_, _ = h.Write([]byte(strings.TrimSpace(endpoint)))
	_, _ = h.Write([]byte{0})
	if len(headers) > 0 {
		keys := make([]string, 0, len(headers))
		for k := range headers {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			_, _ = h.Write([]byte(strings.ToLower(k)))
			_, _ = h.Write([]byte{':'})
			_, _ = h.Write([]byte(headers[k]))
			_, _ = h.Write([]byte{0})
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

func getCachedMCPSession(key string) (cachedMCPSession, bool) {
	mcpSessionMu.Lock()
	defer mcpSessionMu.Unlock()
	sess, ok := mcpSessionPool[key]
	if !ok {
		return cachedMCPSession{}, false
	}
	if time.Since(sess.lastUsed) > mcpSessionIdleTTL {
		delete(mcpSessionPool, key)
		return cachedMCPSession{}, false
	}
	sess.lastUsed = time.Now()
	mcpSessionPool[key] = sess
	return sess, true
}

func storeCachedMCPSession(key, id, serverName string) {
	if id == "" {
		return
	}
	mcpSessionMu.Lock()
	defer mcpSessionMu.Unlock()
	now := time.Now()
	for k, s := range mcpSessionPool {
		if now.Sub(s.lastUsed) > mcpSessionIdleTTL {
			delete(mcpSessionPool, k)
		}
	}
	if len(mcpSessionPool) >= mcpSessionMaxPool {
		var oldestKey string
		var oldestTime time.Time
		for k, s := range mcpSessionPool {
			if oldestKey == "" || s.lastUsed.Before(oldestTime) {
				oldestKey = k
				oldestTime = s.lastUsed
			}
		}
		if oldestKey != "" {
			delete(mcpSessionPool, oldestKey)
		}
	}
	mcpSessionPool[key] = cachedMCPSession{id: id, serverName: serverName, lastUsed: now}
}

func evictCachedMCPSession(key string) {
	mcpSessionMu.Lock()
	delete(mcpSessionPool, key)
	mcpSessionMu.Unlock()
}

func isMCPSessionExpiredError(err error) bool {
	var he *mcpHTTPError
	if !errors.As(err, &he) {
		return false
	}
	if he.status == http.StatusNotFound {
		return true
	}
	if he.status == http.StatusBadRequest && strings.Contains(strings.ToLower(he.body), "session") {
		return true
	}
	return false
}

func mcpHandshake(ctx context.Context, client *http.Client, endpoint string, headers map[string]string) (string, string, error) {
	if err := validateMCPEndpoint(endpoint); err != nil {
		return "", "", err
	}
	initBody := map[string]any{
		"jsonrpc": "2.0",
		"id":      1,
		"method":  "initialize",
		"params": map[string]any{
			"protocolVersion": mcpProtocolVersion,
			"capabilities":    map[string]any{},
			"clientInfo":      map[string]any{"name": "voxt-ios", "version": "1.0"},
		},
	}
	resp, sid, err := postMCP(ctx, client, endpoint, headers, "", false, initBody)
	if err != nil {
		return "", "", err
	}
	var serverName string
	if res, ok := resp["result"].(map[string]any); ok {
		if info, ok := res["serverInfo"].(map[string]any); ok {
			serverName, _ = info["name"].(string)
		}
	}
	notifyBody := map[string]any{
		"jsonrpc": "2.0",
		"method":  "notifications/initialized",
	}
	_, sid2, _ := postMCP(ctx, client, endpoint, headers, sid, true, notifyBody)
	if sid2 != "" {
		sid = sid2
	}
	return sid, strings.TrimSpace(serverName), nil
}

func mcpPostWithSessionRetry(
	ctx context.Context,
	client *http.Client,
	endpoint string,
	headers map[string]string,
	payload map[string]any,
) (map[string]any, string, error) {
	key := mcpSessionPoolKey(endpoint, headers)
	var sid, serverName string
	var reused bool
	if cached, ok := getCachedMCPSession(key); ok {
		sid, serverName, reused = cached.id, cached.serverName, true
	} else {
		var err error
		sid, serverName, err = mcpHandshake(ctx, client, endpoint, headers)
		if err != nil {
			return nil, "", err
		}
		storeCachedMCPSession(key, sid, serverName)
	}
	rpcResp, newSid, err := postMCP(ctx, client, endpoint, headers, sid, false, payload)
	if err != nil && reused && isMCPSessionExpiredError(err) {
		evictCachedMCPSession(key)
		sid, serverName, err = mcpHandshake(ctx, client, endpoint, headers)
		if err != nil {
			return nil, "", err
		}
		storeCachedMCPSession(key, sid, serverName)
		rpcResp, newSid, err = postMCP(ctx, client, endpoint, headers, sid, false, payload)
	}
	if err != nil {
		return nil, "", err
	}
	if newSid != "" {
		storeCachedMCPSession(key, newSid, serverName)
	}
	return rpcResp, serverName, nil
}

func mcpToolsList(ctx context.Context, req MCPToolsListRequest, client *http.Client) (MCPToolsListResult, error) {
	ctx, cancel := withDefaultTimeout(ctx, defaultMCPTimeout)
	defer cancel()
	client = mcpHTTPClient(client, isMCPLoopbackEndpoint(req.Endpoint))
	callBody := map[string]any{
		"jsonrpc": "2.0",
		"id":      2,
		"method":  "tools/list",
		"params":  map[string]any{},
	}
	rpcResp, serverName, err := mcpPostWithSessionRetry(ctx, client, req.Endpoint, req.Headers, callBody)
	if err != nil {
		if isMCPUnauthorized(err) {
			return MCPToolsListResult{Unauthorized: true, Tools: []MCPToolInfo{}}, nil
		}
		return MCPToolsListResult{}, err
	}
	if errObj, ok := rpcResp["error"].(map[string]any); ok {
		return MCPToolsListResult{}, fmt.Errorf("MCP error %v: %s", errObj["code"], scrubAndClipMCPErrorBody(fmt.Sprint(errObj["message"])))
	}
	resultMap, _ := rpcResp["result"].(map[string]any)
	rawTools, _ := resultMap["tools"].([]any)
	tools := make([]MCPToolInfo, 0, len(rawTools))
	for _, entry := range rawTools {
		m, ok := entry.(map[string]any)
		if !ok {
			continue
		}
		name, _ := m["name"].(string)
		if strings.TrimSpace(name) == "" {
			continue
		}
		info := MCPToolInfo{
			Name:        name,
			Title:       mcpStr(m, "title"),
			Description: mcpStr(m, "description"),
		}
		if schema, ok := m["inputSchema"]; ok && schema != nil {
			if b, err := json.Marshal(schema); err == nil {
				info.InputSchemaJSON = string(b)
			}
		}
		if ann, ok := m["annotations"].(map[string]any); ok {
			if info.Title == "" {
				info.Title = mcpStr(ann, "title")
			}
			info.ReadOnlyHint, _ = ann["readOnlyHint"].(bool)
			info.DestructiveHint, _ = ann["destructiveHint"].(bool)
		}
		tools = append(tools, info)
	}
	return MCPToolsListResult{ServerName: serverName, Tools: tools}, nil
}

func mcpToolsCall(ctx context.Context, req MCPToolsCallRequest, client *http.Client) (MCPToolsCallResult, error) {
	ctx, cancel := withDefaultTimeout(ctx, defaultMCPToolCallTimeout)
	defer cancel()
	client = mcpHTTPClient(client, isMCPLoopbackEndpoint(req.Endpoint))
	if strings.TrimSpace(req.ToolName) == "" {
		return MCPToolsCallResult{}, &Error{Code: CodeParams, Message: "toolName is required"}
	}
	args := map[string]any{}
	if strings.TrimSpace(req.ArgumentsJSON) != "" {
		if err := json.Unmarshal([]byte(req.ArgumentsJSON), &args); err != nil {
			return MCPToolsCallResult{}, &Error{Code: CodeParams, Message: fmt.Sprintf("invalid argumentsJSON: %v", err)}
		}
	}
	callBody := map[string]any{
		"jsonrpc": "2.0",
		"id":      2,
		"method":  "tools/call",
		"params": map[string]any{
			"name":      req.ToolName,
			"arguments": args,
		},
	}
	rpcResp, _, err := mcpPostWithSessionRetry(ctx, client, req.Endpoint, req.Headers, callBody)
	if err != nil {
		if isMCPUnauthorized(err) {
			return MCPToolsCallResult{Unauthorized: true}, nil
		}
		return MCPToolsCallResult{}, err
	}
	if errObj, ok := rpcResp["error"].(map[string]any); ok {
		return MCPToolsCallResult{}, fmt.Errorf("MCP error %v: %s", errObj["code"], scrubAndClipMCPErrorBody(fmt.Sprint(errObj["message"])))
	}
	resultObj := rpcResp["result"]
	raw, _ := json.Marshal(resultObj)
	isErr := false
	if m, ok := resultObj.(map[string]any); ok {
		isErr, _ = m["isError"].(bool)
	}
	return MCPToolsCallResult{ResultJSON: string(raw), IsError: isErr}, nil
}

func isMCPUnauthorized(err error) bool {
	var he *mcpHTTPError
	return errors.As(err, &he) && he.status == http.StatusUnauthorized
}

func clipUTF8Runes(s string, maxRunes int) string {
	if maxRunes <= 0 || utf8.RuneCountInString(s) <= maxRunes {
		return s
	}
	runes := []rune(s)
	return string(runes[:maxRunes])
}

func mcpStr(m map[string]any, key string) string {
	v, _ := m[key].(string)
	return strings.TrimSpace(v)
}

func postMCP(
	ctx context.Context,
	client *http.Client,
	endpoint string,
	headers map[string]string,
	sessionID string,
	allowEmpty bool,
	payload map[string]any,
) (map[string]any, string, error) {
	ctx, cancel := withDefaultTimeout(ctx, defaultMCPTimeout)
	defer cancel()
	client = mcpHTTPClient(client, isMCPLoopbackEndpoint(endpoint))
	raw, err := json.Marshal(payload)
	if err != nil {
		return nil, "", err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(raw))
	if err != nil {
		return nil, "", err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "application/json, text/event-stream")
	httpReq.Header.Set("MCP-Protocol-Version", mcpProtocolVersion)
	if sessionID != "" {
		httpReq.Header.Set("Mcp-Session-Id", sessionID)
	}
	for k, v := range headers {
		httpReq.Header.Set(k, v)
	}
	resp, err := client.Do(httpReq)
	if err != nil {
		return nil, "", err
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		bodyBytes, _ := io.ReadAll(io.LimitReader(resp.Body, maxMCPResponseBytes))
		snippet := scrubAndClipMCPErrorBody(string(bodyBytes))
		return nil, "", &mcpHTTPError{
			status:          resp.StatusCode,
			wwwAuthenticate: resp.Header.Get("WWW-Authenticate"),
			body:            snippet,
		}
	}
	newSid := resp.Header.Get("Mcp-Session-Id")
	if newSid == "" {
		newSid = sessionID
	}
	ct := strings.ToLower(resp.Header.Get("Content-Type"))
	if strings.Contains(ct, "text/event-stream") {
		parsed, err := parseMCPSSEStream(io.LimitReader(resp.Body, maxMCPResponseBytes), allowEmpty)
		return parsed, newSid, err
	}
	bodyBytes, err := io.ReadAll(io.LimitReader(resp.Body, maxMCPResponseBytes))
	if err != nil {
		return nil, "", err
	}
	if allowEmpty && len(bytes.TrimSpace(bodyBytes)) == 0 {
		return map[string]any{}, newSid, nil
	}
	var out map[string]any
	if err := json.Unmarshal(bodyBytes, &out); err != nil {
		return nil, newSid, fmt.Errorf("invalid MCP JSON: %w", err)
	}
	return out, newSid, nil
}

func parseMCPSSEStream(r io.Reader, allowEmpty bool) (map[string]any, error) {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 4096), maxMCPResponseBytes)
	var buf strings.Builder
	var last map[string]any
	tryFlush := func() (map[string]any, bool) {
		if buf.Len() == 0 {
			return nil, false
		}
		payload := buf.String()
		buf.Reset()
		var m map[string]any
		if json.Unmarshal([]byte(payload), &m) == nil && m != nil {
			last = m
			if _, hasResult := m["result"]; hasResult {
				return m, true
			}
			if _, hasErr := m["error"]; hasErr {
				return m, true
			}
			if _, hasMethod := m["method"]; !hasMethod {
				return m, true
			}
		}
		return nil, false
	}
	for scanner.Scan() {
		line := strings.TrimRight(scanner.Text(), "\r")
		if line == "" {
			if m, ok := tryFlush(); ok {
				return m, nil
			}
			continue
		}
		if strings.HasPrefix(line, "data:") {
			if buf.Len() > 0 {
				buf.WriteByte('\n')
			}
			buf.WriteString(strings.TrimSpace(strings.TrimPrefix(line, "data:")))
		}
	}
	if m, ok := tryFlush(); ok {
		return m, nil
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if last != nil {
		return last, nil
	}
	if allowEmpty {
		return map[string]any{}, nil
	}
	return nil, errors.New("no JSON payload in MCP SSE stream")
}

func parseMCPSSE(body []byte) (map[string]any, error) {
	return parseMCPSSEStream(bytes.NewReader(body), false)
}
