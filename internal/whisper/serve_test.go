package whisper

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"mime/multipart"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func buildAudioMultipart(t *testing.T, filename, content, lang string) (*bytes.Buffer, string) {
	t.Helper()
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	part, err := mw.CreateFormFile("file", filename)
	if err != nil {
		t.Fatalf("CreateFormFile: %v", err)
	}
	if _, err := io.WriteString(part, content); err != nil {
		t.Fatalf("WriteString: %v", err)
	}
	if lang != "" {
		if err := mw.WriteField("language", lang); err != nil {
			t.Fatalf("WriteField language: %v", err)
		}
	}
	if err := mw.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	return &buf, mw.FormDataContentType()
}

func TestServeHealthEndpoints(t *testing.T) {
	t.Run("upstream_health_ok", func(t *testing.T) {
		up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/health" {
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(`{"status":"ok"}`))
				return
			}
			w.WriteHeader(http.StatusNotFound)
		}))
		defer up.Close()

		h := NewServeHandler(ServeConfig{UpstreamURL: up.URL, APIKey: "k"})
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/health", nil))
		if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"status":"ok"`) {
			t.Fatalf("health = %d %s", rec.Code, rec.Body.String())
		}
	})

	t.Run("fallback_to_root_when_no_health", func(t *testing.T) {
		up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/" {
				w.WriteHeader(http.StatusOK)
				return
			}
			w.WriteHeader(http.StatusNotFound)
		}))
		defer up.Close()

		h := NewServeHandler(ServeConfig{UpstreamURL: up.URL, APIKey: "k"})
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/health", nil))
		if rec.Code != http.StatusOK {
			t.Fatalf("health fallback = %d %s", rec.Code, rec.Body.String())
		}
	})

	t.Run("upstream_loading_returns_503", func(t *testing.T) {
		up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusServiceUnavailable)
		}))
		defer up.Close()

		h := NewServeHandler(ServeConfig{UpstreamURL: up.URL, APIKey: "k"})
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/health", nil))
		if rec.Code != http.StatusServiceUnavailable {
			t.Fatalf("health loading = %d, want 503", rec.Code)
		}
	})
}

func TestServeAuthAndTranscriptionForwarding(t *testing.T) {
	var gotFormat, gotTemp, gotLang, gotFile string
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/inference" || r.Method != http.MethodPost {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		if err := r.ParseMultipartForm(4 << 20); err != nil {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		gotFormat = r.FormValue("response_format")
		gotTemp = r.FormValue("temperature")
		gotLang = r.FormValue("language")
		f, hdr, err := r.FormFile("file")
		if err != nil {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		defer func() { _ = f.Close() }()
		b, _ := io.ReadAll(f)
		gotFile = hdr.Filename + ":" + string(b)

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"task": "transcribe",
			"language": "en",
			"duration": 2.3456,
			"text": " Hello world. ",
			"segments": [{
				"id": 0,
				"start": 0.0,
				"end": 2.3456,
				"text": " Hello world. ",
				"tokens": [50364, 1234],
				"words": [
					{"word": " Hello", "start": 0.1234, "end": 0.9876, "probability": 0.91234},
					{"word": " world.", "start": 1.0, "end": 2.0}
				]
			}]
		}`))
	}))
	defer up.Close()

	h := NewServeHandler(ServeConfig{UpstreamURL: up.URL, APIKey: "top-secret-token"})

	// Missing auth -> 401
	body, ct := buildAudioMultipart(t, "clip.mp4", "abc", "en")
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", ct)
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("missing auth = %d, want 401", rec.Code)
	}

	// Wrong token -> 401
	body, ct = buildAudioMultipart(t, "clip.mp4", "abc", "en")
	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", ct)
	req.Header.Set("Authorization", "Bearer wrong-token")
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("bad auth = %d, want 401", rec.Code)
	}

	// Unconfigured API key -> 500
	unconf := NewServeHandler(ServeConfig{UpstreamURL: up.URL, APIKey: ""})
	body, ct = buildAudioMultipart(t, "clip.mp4", "abc", "en")
	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", ct)
	unconf.ServeHTTP(rec, req)
	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("unconfigured auth = %d, want 500", rec.Code)
	}

	// Valid request -> 200 normalized verbose_json
	body, ct = buildAudioMultipart(t, "chapter1.m4a", "audio-bytes", "fr")
	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", ct)
	req.Header.Set("Authorization", "Bearer top-secret-token")
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("valid transcribe = %d %s", rec.Code, rec.Body.String())
	}
	if gotFormat != "verbose_json" || gotTemp != "0.0" || gotLang != "fr" || gotFile != "chapter1.m4a:audio-bytes" {
		t.Fatalf("upstream form mismatch: format=%q temp=%q lang=%q file=%q", gotFormat, gotTemp, gotLang, gotFile)
	}

	var resp VerboseJSONResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("unmarshal response: %v", err)
	}
	if resp.Task != "transcribe" || resp.Language != "en" || resp.Duration != 2.346 || resp.Text != "Hello world." {
		t.Fatalf("unexpected top-level response: %+v", resp)
	}
	if len(resp.Words) != 2 || resp.Words[0].Word != "Hello" || resp.Words[0].Probability != 0.9123 || resp.Words[1].Probability != 1.0 {
		t.Fatalf("unexpected words: %+v", resp.Words)
	}
	if len(resp.Segments) != 1 || len(resp.Segments[0].Words) != 2 || resp.Segments[0].Text != "Hello world." {
		t.Fatalf("unexpected segments: %+v", resp.Segments)
	}
}

func TestNormalizeVerboseJSONSchemas(t *testing.T) {
	t.Run("token_objects_merged_on_space_boundary", func(t *testing.T) {
		raw := []byte(`{
			"language": "en",
			"segments": [{
				"start": 0.0,
				"end": 1.2,
				"text": " Hello world!",
				"tokens": [
					{"text": "[_BEG_]", "t0": 0, "t1": 0, "p": 1.0},
					{"text": " Hel", "offsets": {"from": 0, "to": 200}, "p": 0.8},
					{"text": "lo", "offsets": {"from": 200, "to": 400}, "p": 1.0},
					{"text": " world", "offsets": {"from": 400, "to": 900}, "p": 0.9},
					{"text": "!", "offsets": {"from": 900, "to": 1000}, "p": 0.7}
				]
			}]
		}`)
		got, err := NormalizeVerboseJSON(raw, "en")
		if err != nil {
			t.Fatalf("NormalizeVerboseJSON: %v", err)
		}
		if got.Duration != 1.2 {
			t.Fatalf("duration = %v, want 1.2", got.Duration)
		}
		if len(got.Words) != 2 {
			t.Fatalf("got %d words, want 2: %+v", len(got.Words), got.Words)
		}
		if got.Words[0].Word != "Hello" || got.Words[0].Start != 0 || got.Words[0].End != 0.4 || got.Words[0].Probability != 0.9 {
			t.Fatalf("word[0] = %+v", got.Words[0])
		}
		if got.Words[1].Word != "world!" || got.Words[1].Start != 0.4 || got.Words[1].End != 1.0 || got.Words[1].Probability != 0.8 {
			t.Fatalf("word[1] = %+v", got.Words[1])
		}
	})

	t.Run("top_level_words_fallback_with_segments", func(t *testing.T) {
		raw := []byte(`{
			"language": "en",
			"duration": 3.0,
			"text": "One two three four",
			"words": [
				{"word": "One", "start": 0.0, "end": 0.5, "probability": 0.9},
				{"word": "two", "start": 0.6, "end": 1.0},
				{"word": "three", "start": 1.5, "end": 2.0},
				{"word": "four", "start": 2.1, "end": 2.8}
			],
			"segments": [
				{"id": 0, "start": 0.0, "end": 1.2, "text": "One two"},
				{"id": 1, "start": 1.4, "end": 3.0, "text": "three four"}
			]
		}`)
		got, err := NormalizeVerboseJSON(raw, "en")
		if err != nil {
			t.Fatalf("NormalizeVerboseJSON: %v", err)
		}
		if len(got.Words) != 4 || len(got.Segments[0].Words) != 2 || len(got.Segments[1].Words) != 2 {
			t.Fatalf("unexpected fallback word distribution: %+v", got)
		}
	})

	t.Run("top_level_words_without_segments", func(t *testing.T) {
		raw := []byte(`{
			"words": [
				{"word": "Solo", "start": 0.2, "end": 0.7, "probability": 0.95}
			]
		}`)
		got, err := NormalizeVerboseJSON(raw, "en")
		if err != nil {
			t.Fatalf("NormalizeVerboseJSON: %v", err)
		}
		if len(got.Segments) != 1 || got.Segments[0].Text != "Solo" || got.Duration != 0.7 {
			t.Fatalf("unexpected synthesized segment: %+v", got)
		}
	})
}

func TestServeConcurrencyLimit(t *testing.T) {
	var inFlight atomic.Int32
	var maxSeen atomic.Int32
	release := make(chan struct{})
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cur := inFlight.Add(1)
		for {
			prev := maxSeen.Load()
			if cur <= prev || maxSeen.CompareAndSwap(prev, cur) {
				break
			}
		}
		defer inFlight.Add(-1)
		<-release
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"text":"ok","segments":[]}`))
	}))
	defer up.Close()

	srv := httptest.NewServer(NewServeHandler(ServeConfig{
		UpstreamURL:   up.URL,
		APIKey:        "k",
		MaxConcurrent: 2,
	}))
	defer srv.Close()

	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			body, ct := buildAudioMultipart(t, "a.wav", "data", "en")
			req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/audio/transcriptions", body)
			req.Header.Set("Content-Type", ct)
			req.Header.Set("Authorization", "Bearer k")
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				t.Errorf("request failed: %v", err)
				return
			}
			_ = resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Errorf("status = %d, want 200", resp.StatusCode)
			}
		}()
	}

	time.Sleep(150 * time.Millisecond)
	if got := maxSeen.Load(); got > 2 {
		t.Fatalf("max concurrent upstream requests = %d, want <= 2", got)
	}
	close(release)
	wg.Wait()
	if maxSeen.Load() == 0 {
		t.Fatal("expected upstream requests to run")
	}
}

func TestServeUploadIdleTimeout(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"text":"never"}`))
	}))
	defer up.Close()

	srv := httptest.NewServer(NewServeHandler(ServeConfig{
		UpstreamURL:       up.URL,
		APIKey:            "k",
		UploadIdleTimeout: 150 * time.Millisecond,
	}))
	defer srv.Close()

	pr, pw := io.Pipe()
	go func() {
		_, _ = io.WriteString(pw, "--boundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp4\"\r\n\r\npartial")
		// Stall without closing pw to trigger idle upload timeout.
		time.Sleep(400 * time.Millisecond)
		_ = pw.Close()
	}()

	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/audio/transcriptions", pr)
	req.Header.Set("Content-Type", "multipart/form-data; boundary=boundary")
	req.Header.Set("Authorization", "Bearer k")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("request failed: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusRequestTimeout {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("stalled upload = %d %s, want 408", resp.StatusCode, string(b))
	}
}

func TestServeStalledOpenTCPReturns408PromptlyAndRejectsDuplicateFile(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"text":"never"}`))
	}))
	defer up.Close()

	srv := httptest.NewServer(NewServeHandler(ServeConfig{
		UpstreamURL:       up.URL,
		APIKey:            "k",
		UploadIdleTimeout: 150 * time.Millisecond,
	}))
	defer srv.Close()

	// Keep a real TCP socket open after sending a partial Content-Length body;
	// clearing SetReadDeadline before origBody.Close() would hang forever in net/http drain.
	addr := strings.TrimPrefix(srv.URL, "http://")
	conn, err := net.DialTimeout("tcp", addr, 2*time.Second)
	if err != nil {
		t.Fatalf("dial %s: %v", addr, err)
	}
	defer func() { _ = conn.Close() }()
	_ = conn.SetDeadline(time.Now().Add(2 * time.Second))

	rawReq := "POST /v1/audio/transcriptions HTTP/1.1\r\n" +
		"Host: " + addr + "\r\n" +
		"Authorization: Bearer k\r\n" +
		"Content-Type: multipart/form-data; boundary=boundary\r\n" +
		"Content-Length: 100000\r\n\r\n" +
		"--boundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp4\"\r\n\r\npartial"
	if _, err := io.WriteString(conn, rawReq); err != nil {
		t.Fatalf("write raw request: %v", err)
	}

	start := time.Now()
	resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
	if err != nil {
		t.Fatalf("ReadResponse failed (elapsed %v): %v", time.Since(start), err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusRequestTimeout {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("stalled TCP upload = %d %s, want 408", resp.StatusCode, string(b))
	}
	if !resp.Close && !strings.EqualFold(resp.Header.Get("Connection"), "close") {
		t.Fatalf("expected Connection: close (resp.Close=true) on timeout, got Close=%v Connection=%q", resp.Close, resp.Header.Get("Connection"))
	}
	if elapsed := time.Since(start); elapsed > 1*time.Second {
		t.Fatalf("expected prompt 408 response, took %v", elapsed)
	}

	// Reject duplicate file upload parts.
	var dupBuf bytes.Buffer
	mw := multipart.NewWriter(&dupBuf)
	p1, _ := mw.CreateFormFile("file", "one.wav")
	_, _ = io.WriteString(p1, "first")
	p2, _ := mw.CreateFormFile("file", "two.wav")
	_, _ = io.WriteString(p2, "second")
	_ = mw.Close()

	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/audio/transcriptions", &dupBuf)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	req.Header.Set("Authorization", "Bearer k")
	dupResp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("duplicate file request failed: %v", err)
	}
	defer func() { _ = dupResp.Body.Close() }()
	if dupResp.StatusCode != http.StatusBadRequest {
		b, _ := io.ReadAll(dupResp.Body)
		t.Fatalf("duplicate file = %d %s, want 400", dupResp.StatusCode, string(b))
	}
}
