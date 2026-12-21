package whisper

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"mime/multipart"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const (
	defaultServeHost        = "127.0.0.1"
	defaultServePort        = 8080
	defaultServeUpstream    = "http://127.0.0.1:8081"
	defaultUploadIdleTimout = 60 * time.Second
	defaultMaxConcurrent    = 2
	maxUploadBytes          = 1 << 30 // 1 GiB
)

// ServeConfig configures the whisper-serve HTTP adapter.
type ServeConfig struct {
	Host              string
	Port              int
	UpstreamURL       string
	APIKey            string
	UploadIdleTimeout time.Duration
	MaxConcurrent     int
	HTTPClient        *http.Client
	HealthClient      *http.Client
}

// Word is a Storyteller-compatible word timestamp entry.
type Word struct {
	Word        string  `json:"word"`
	Start       float64 `json:"start"`
	End         float64 `json:"end"`
	Probability float64 `json:"probability"`
}

// Segment is a Storyteller-compatible transcript segment entry.
type Segment struct {
	ID    int     `json:"id"`
	Start float64 `json:"start"`
	End   float64 `json:"end"`
	Text  string  `json:"text"`
	Words []Word  `json:"words"`
}

// VerboseJSONResponse matches Storyteller's OpenAI verbose_json schema.
type VerboseJSONResponse struct {
	Task     string    `json:"task"`
	Language string    `json:"language"`
	Duration float64   `json:"duration"`
	Text     string    `json:"text"`
	Words    []Word    `json:"words"`
	Segments []Segment `json:"segments"`
}

type whisperServer struct {
	upstream     string
	apiKey       string
	idleTimeout  time.Duration
	sem          chan struct{}
	httpClient   *http.Client
	healthClient *http.Client
}

// NewServeHandler builds the HTTP handler for whisper-serve.
func NewServeHandler(cfg ServeConfig) http.Handler {
	idleTimeout := cfg.UploadIdleTimeout
	if idleTimeout <= 0 {
		idleTimeout = defaultUploadIdleTimout
	}
	maxConc := cfg.MaxConcurrent
	if maxConc <= 0 {
		maxConc = defaultMaxConcurrent
	}
	httpClient := cfg.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{
			Timeout: 0,
			Transport: &http.Transport{
				ResponseHeaderTimeout: 30 * time.Minute,
				MaxIdleConns:          16,
				IdleConnTimeout:       90 * time.Second,
			},
		}
	}
	healthClient := cfg.HealthClient
	if healthClient == nil {
		healthClient = &http.Client{Timeout: 3 * time.Second}
	}
	s := &whisperServer{
		upstream:     strings.TrimRight(cfg.UpstreamURL, "/"),
		apiKey:       cfg.APIKey,
		idleTimeout:  idleTimeout,
		sem:          make(chan struct{}, maxConc),
		httpClient:   httpClient,
		healthClient: healthClient,
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", s.handleHealth)
	mux.HandleFunc("POST /v1/audio/transcriptions", s.handleTranscribe)
	mux.HandleFunc("POST /audio/transcriptions", s.handleTranscribe)
	return mux
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	body, err := json.Marshal(payload)
	if err != nil {
		http.Error(w, `{"detail":"internal serialization error"}`, http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Content-Length", strconv.Itoa(len(body)))
	w.WriteHeader(status)
	_, _ = w.Write(body)
}

func (s *whisperServer) probeUpstream(ctx context.Context, path string) (int, error) {
	reqCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, s.upstream+path, nil)
	if err != nil {
		return 0, err
	}
	resp, err := s.healthClient.Do(req)
	if err != nil {
		return 0, err
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	_ = resp.Body.Close()
	return resp.StatusCode, nil
}

func (s *whisperServer) handleHealth(w http.ResponseWriter, r *http.Request) {
	status, err := s.probeUpstream(r.Context(), "/health")
	if err == nil && (status == http.StatusNotFound || status == http.StatusMethodNotAllowed) {
		status, err = s.probeUpstream(r.Context(), "/")
	}
	if err != nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]any{
			"status":       "unavailable",
			"model_loaded": false,
			"error":        err.Error(),
		})
		return
	}
	if status >= 200 && status < 300 {
		writeJSON(w, http.StatusOK, map[string]any{
			"status":          "ok",
			"model_loaded":    true,
			"upstream_status": status,
		})
		return
	}
	writeJSON(w, http.StatusServiceUnavailable, map[string]any{
		"status":          "loading",
		"model_loaded":    false,
		"upstream_status": status,
	})
}

func (s *whisperServer) checkAuth(authHeader string) (int, string) {
	if s.apiKey == "" {
		return http.StatusInternalServerError, "WHISPER_API_KEY not configured"
	}
	if !strings.HasPrefix(authHeader, "Bearer ") {
		return http.StatusUnauthorized, "Missing Bearer token"
	}
	token := strings.TrimSpace(strings.TrimPrefix(authHeader, "Bearer "))
	if subtle.ConstantTimeCompare([]byte(token), []byte(s.apiKey)) != 1 {
		return http.StatusUnauthorized, "Invalid token"
	}
	return 0, ""
}

type idleDeadlineReader struct {
	rc      *http.ResponseController
	r       io.Reader
	timeout time.Duration
}

func (i *idleDeadlineReader) Read(p []byte) (int, error) {
	if i.rc != nil && i.timeout > 0 {
		_ = i.rc.SetReadDeadline(time.Now().Add(i.timeout))
	}
	return i.r.Read(p)
}

func isTimeoutErr(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, os.ErrDeadlineExceeded) {
		return true
	}
	var netErr net.Error
	return errors.As(err, &netErr) && netErr.Timeout()
}

func (s *whisperServer) handleTranscribe(w http.ResponseWriter, r *http.Request) {
	if code, detail := s.checkAuth(r.Header.Get("Authorization")); code != 0 {
		writeJSON(w, code, map[string]string{"detail": detail})
		return
	}

	rc := http.NewResponseController(w)
	origBody := r.Body
	limitedBody := http.MaxBytesReader(w, origBody, maxUploadBytes)
	r.Body = io.NopCloser(&idleDeadlineReader{
		rc:      rc,
		r:       limitedBody,
		timeout: s.idleTimeout,
	})
	uploadDone := false
	defer func() {
		if uploadDone {
			_ = rc.SetReadDeadline(time.Time{})
		} else {
			_ = rc.SetReadDeadline(time.Now().Add(-time.Second))
		}
		_ = origBody.Close()
	}()
	abortUpload := func(status int, detail string) {
		w.Header().Set("Connection", "close")
		_ = rc.SetReadDeadline(time.Now().Add(-time.Second))
		writeJSON(w, status, map[string]string{"detail": detail})
	}
	isTooLarge := func(err error) bool {
		var maxErr *http.MaxBytesError
		return errors.As(err, &maxErr)
	}

	mr, err := r.MultipartReader()
	if err != nil {
		if isTimeoutErr(err) {
			abortUpload(http.StatusRequestTimeout, "Request body upload timed out")
			return
		}
		if isTooLarge(err) {
			abortUpload(http.StatusRequestEntityTooLarge, "Uploaded audio exceeds 1 GiB limit")
			return
		}
		abortUpload(http.StatusBadRequest, "Expected multipart/form-data request")
		return
	}

	var tmpPath string
	defer func() {
		if tmpPath != "" {
			_ = os.Remove(tmpPath)
		}
	}()

	uploadName := "audio.mp4"
	language := "en"
	for {
		part, err := mr.NextPart()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			if isTimeoutErr(err) {
				abortUpload(http.StatusRequestTimeout, "Request body upload timed out")
				return
			}
			if isTooLarge(err) {
				abortUpload(http.StatusRequestEntityTooLarge, "Uploaded audio exceeds 1 GiB limit")
				return
			}
			abortUpload(http.StatusBadRequest, fmt.Sprintf("Read multipart upload: %v", err))
			return
		}
		field := part.FormName()
		switch field {
		case "file":
			if tmpPath != "" {
				_ = part.Close()
				abortUpload(http.StatusBadRequest, "Duplicate file upload part")
				return
			}
			if fn := filepath.Base(part.FileName()); fn != "" && fn != "." && fn != "/" {
				uploadName = fn
			}
			ext := filepath.Ext(uploadName)
			if ext == "" || len(ext) > 16 {
				ext = ".mp4"
			}
			tmp, err := os.CreateTemp("", "whisper-upload-*"+ext)
			if err != nil {
				_ = part.Close()
				abortUpload(http.StatusInternalServerError, "Failed to allocate temp file")
				return
			}
			tmpPath = tmp.Name()
			if _, err := io.Copy(tmp, part); err != nil {
				_ = tmp.Close()
				_ = part.Close()
				if isTimeoutErr(err) {
					abortUpload(http.StatusRequestTimeout, "Request body upload timed out")
					return
				}
				if isTooLarge(err) {
					abortUpload(http.StatusRequestEntityTooLarge, "Uploaded audio exceeds 1 GiB limit")
					return
				}
				abortUpload(http.StatusBadRequest, fmt.Sprintf("Read uploaded audio: %v", err))
				return
			}
			if err := tmp.Close(); err != nil {
				_ = part.Close()
				abortUpload(http.StatusInternalServerError, "Failed to finalize temp file")
				return
			}
		case "language":
			b, err := io.ReadAll(io.LimitReader(part, 128))
			if err != nil {
				if isTimeoutErr(err) {
					_ = part.Close()
					abortUpload(http.StatusRequestTimeout, "Request body upload timed out")
					return
				}
				if isTooLarge(err) {
					_ = part.Close()
					abortUpload(http.StatusRequestEntityTooLarge, "Uploaded audio exceeds 1 GiB limit")
					return
				}
			}
			if trimmed := strings.TrimSpace(string(b)); trimmed != "" {
				language = trimmed
			}
		default:
			if _, err := io.Copy(io.Discard, io.LimitReader(part, 16<<10)); err != nil {
				if isTimeoutErr(err) {
					_ = part.Close()
					abortUpload(http.StatusRequestTimeout, "Request body upload timed out")
					return
				}
				if isTooLarge(err) {
					_ = part.Close()
					abortUpload(http.StatusRequestEntityTooLarge, "Uploaded audio exceeds 1 GiB limit")
					return
				}
			}
		}
		_ = part.Close()
	}

	// Clear read deadline only after upload completes so long GPU transcriptions never time out.
	uploadDone = true
	_ = rc.SetReadDeadline(time.Time{})

	if tmpPath == "" {
		writeJSON(w, http.StatusBadRequest, map[string]string{"detail": "Missing file upload"})
		return
	}

	select {
	case s.sem <- struct{}{}:
		defer func() { <-s.sem }()
	case <-r.Context().Done():
		return
	}

	raw, status, err := s.forwardInference(r.Context(), tmpPath, uploadName, language)
	if err != nil {
		writeJSON(w, http.StatusBadGateway, map[string]string{"detail": fmt.Sprintf("Upstream inference failed: %v", err)})
		return
	}
	if status < 200 || status >= 300 {
		msg := strings.TrimSpace(string(raw))
		if len(msg) > 512 {
			msg = msg[:512]
		}
		writeJSON(w, http.StatusBadGateway, map[string]string{
			"detail": fmt.Sprintf("Upstream whisper-server returned HTTP %d: %s", status, msg),
		})
		return
	}

	normalized, err := NormalizeVerboseJSON(raw, language)
	if err != nil {
		writeJSON(w, http.StatusBadGateway, map[string]string{"detail": fmt.Sprintf("Normalize upstream JSON: %v", err)})
		return
	}
	writeJSON(w, http.StatusOK, normalized)
}

func (s *whisperServer) forwardInference(ctx context.Context, filePath, filename, language string) ([]byte, int, error) {
	f, err := os.Open(filePath)
	if err != nil {
		return nil, 0, err
	}

	pr, pw := io.Pipe()
	mw := multipart.NewWriter(pw)
	done := make(chan struct{})
	go func() {
		defer close(done)
		defer func() { _ = f.Close() }()
		defer func() { _ = pw.Close() }()
		part, err := mw.CreateFormFile("file", filename)
		if err != nil {
			_ = pw.CloseWithError(err)
			return
		}
		if _, err := io.Copy(part, f); err != nil {
			_ = pw.CloseWithError(err)
			return
		}
		fields := [][2]string{
			{"response_format", "verbose_json"},
			{"temperature", "0.0"},
			{"language", language},
		}
		for _, kv := range fields {
			if err := mw.WriteField(kv[0], kv[1]); err != nil {
				_ = pw.CloseWithError(err)
				return
			}
		}
		if err := mw.Close(); err != nil {
			_ = pw.CloseWithError(err)
		}
	}()
	defer func() {
		_ = pr.Close()
		<-done
	}()

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.upstream+"/inference", pr)
	if err != nil {
		_ = pr.CloseWithError(err)
		return nil, 0, err
	}
	req.Header.Set("Content-Type", mw.FormDataContentType())

	resp, err := s.httpClient.Do(req)
	if err != nil {
		return nil, 0, err
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 64<<20))
	if err != nil {
		return nil, resp.StatusCode, err
	}
	return body, resp.StatusCode, nil
}

type rawOffsets struct {
	From *float64 `json:"from"`
	To   *float64 `json:"to"`
}

type rawWordItem struct {
	Word        string      `json:"word"`
	Text        string      `json:"text"`
	Start       *float64    `json:"start"`
	End         *float64    `json:"end"`
	Probability *float64    `json:"probability"`
	P           *float64    `json:"p"`
	Offsets     *rawOffsets `json:"offsets"`
	T0          *float64    `json:"t0"`
	T1          *float64    `json:"t1"`
	TDTW        *float64    `json:"t_dtw"`
}

type rawSegmentItem struct {
	ID      *int            `json:"id"`
	Start   *float64        `json:"start"`
	End     *float64        `json:"end"`
	Text    string          `json:"text"`
	Offsets *rawOffsets     `json:"offsets"`
	Words   []rawWordItem   `json:"words"`
	Tokens  json.RawMessage `json:"tokens"`
}

type rawVerbosePayload struct {
	Task          string           `json:"task"`
	Language      string           `json:"language"`
	Duration      float64          `json:"duration"`
	Text          string           `json:"text"`
	Words         []rawWordItem    `json:"words"`
	Segments      []rawSegmentItem `json:"segments"`
	Transcription []rawSegmentItem `json:"transcription"`
}

func round3(v float64) float64 {
	return math.Round(v*1000) / 1000
}

func round4(v float64) float64 {
	return math.Round(v*10000) / 10000
}

func extractWordTiming(rw rawWordItem) (start, end, prob float64) {
	switch {
	case rw.Start != nil && rw.End != nil:
		start, end = *rw.Start, *rw.End
	case rw.Offsets != nil && rw.Offsets.From != nil && rw.Offsets.To != nil:
		start, end = *rw.Offsets.From/1000.0, *rw.Offsets.To/1000.0
	case rw.T0 != nil && rw.T1 != nil:
		start, end = *rw.T0*0.01, *rw.T1*0.01
	default:
		if rw.Start != nil {
			start = *rw.Start
		} else if rw.TDTW != nil && *rw.TDTW >= 0 {
			start = *rw.TDTW * 0.01
		}
		if rw.End != nil {
			end = *rw.End
		} else {
			end = start
		}
	}
	switch {
	case rw.Probability != nil:
		prob = *rw.Probability
	case rw.P != nil:
		prob = *rw.P
	default:
		prob = 1.0
	}
	return round3(start), round3(end), round4(prob)
}

func isSpecialToken(s string) bool {
	trimmed := strings.TrimSpace(s)
	return (strings.HasPrefix(trimmed, "[_") && strings.HasSuffix(trimmed, "]")) ||
		(strings.HasPrefix(trimmed, "<|") && strings.HasSuffix(trimmed, "|>"))
}

func normalizeExplicitWords(raw []rawWordItem) []Word {
	out := make([]Word, 0, len(raw))
	for _, rw := range raw {
		text := rw.Word
		if text == "" {
			text = rw.Text
		}
		text = strings.TrimSpace(text)
		if text == "" || isSpecialToken(text) {
			continue
		}
		start, end, prob := extractWordTiming(rw)
		out = append(out, Word{
			Word:        text,
			Start:       start,
			End:         end,
			Probability: prob,
		})
	}
	return out
}

func normalizeTokenObjects(raw json.RawMessage) []Word {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return nil
	}
	var items []json.RawMessage
	if err := json.Unmarshal(trimmed, &items); err != nil || len(items) == 0 {
		return nil
	}
	var tokItems []rawWordItem
	for _, it := range items {
		itTrim := bytes.TrimSpace(it)
		if len(itTrim) == 0 || itTrim[0] != '{' {
			// Raw integer token IDs (OpenAI verbose_json format) carry no timing info.
			return nil
		}
		var rw rawWordItem
		if err := json.Unmarshal(itTrim, &rw); err != nil {
			continue
		}
		tokItems = append(tokItems, rw)
	}
	if len(tokItems) == 0 {
		return nil
	}

	// Merge BPE subwords when whisper.cpp emits leading-space word boundaries.
	hasSpaceBoundaries := false
	for _, rw := range tokItems {
		s := rw.Text
		if s == "" {
			s = rw.Word
		}
		if isSpecialToken(s) {
			continue
		}
		if strings.HasPrefix(s, " ") || strings.HasPrefix(s, "\t") {
			hasSpaceBoundaries = true
			break
		}
	}
	if !hasSpaceBoundaries {
		return normalizeExplicitWords(tokItems)
	}

	words := make([]Word, 0, len(tokItems))
	var probSum float64
	var probCount int
	for _, rw := range tokItems {
		s := rw.Text
		if s == "" {
			s = rw.Word
		}
		if s == "" || isSpecialToken(s) {
			continue
		}
		start, end, prob := extractWordTiming(rw)
		startsWord := strings.HasPrefix(s, " ") || strings.HasPrefix(s, "\t")
		piece := strings.TrimSpace(s)
		if piece == "" {
			continue
		}
		if len(words) == 0 || startsWord {
			words = append(words, Word{
				Word:        piece,
				Start:       start,
				End:         end,
				Probability: prob,
			})
			probSum = prob
			probCount = 1
		} else {
			last := &words[len(words)-1]
			last.Word += piece
			if end > last.End {
				last.End = end
			}
			probSum += prob
			probCount++
			last.Probability = round4(probSum / float64(probCount))
		}
	}
	return words
}

// NormalizeVerboseJSON transforms whisper.cpp server output into Storyteller's
// exact OpenAI verbose_json schema.
func NormalizeVerboseJSON(raw []byte, fallbackLang string) (*VerboseJSONResponse, error) {
	var p rawVerbosePayload
	if err := json.Unmarshal(raw, &p); err != nil {
		return nil, err
	}
	lang := strings.TrimSpace(p.Language)
	if lang == "" {
		lang = strings.TrimSpace(fallbackLang)
	}
	if lang == "" {
		lang = "en"
	}
	task := strings.TrimSpace(p.Task)
	if task == "" {
		task = "transcribe"
	}

	rawSegs := p.Segments
	if len(rawSegs) == 0 && len(p.Transcription) > 0 {
		rawSegs = p.Transcription
	}

	outSegs := make([]Segment, 0, len(rawSegs))
	allWords := make([]Word, 0)
	textParts := make([]string, 0, len(rawSegs))
	var maxEnd float64

	for idx, rs := range rawSegs {
		id := idx
		if rs.ID != nil {
			id = *rs.ID
		}
		var segStart, segEnd float64
		if rs.Start != nil {
			segStart = *rs.Start
		} else if rs.Offsets != nil && rs.Offsets.From != nil {
			segStart = *rs.Offsets.From / 1000.0
		}
		if rs.End != nil {
			segEnd = *rs.End
		} else if rs.Offsets != nil && rs.Offsets.To != nil {
			segEnd = *rs.Offsets.To / 1000.0
		}

		segWords := normalizeExplicitWords(rs.Words)
		if len(segWords) == 0 {
			segWords = normalizeTokenObjects(rs.Tokens)
		}
		if segWords == nil {
			segWords = []Word{}
		}
		for _, w := range segWords {
			allWords = append(allWords, w)
			if w.End > maxEnd {
				maxEnd = w.End
			}
		}

		segText := strings.TrimSpace(rs.Text)
		if segText != "" {
			textParts = append(textParts, segText)
		}
		segStart = round3(segStart)
		segEnd = round3(segEnd)
		if segEnd > maxEnd {
			maxEnd = segEnd
		}
		outSegs = append(outSegs, Segment{
			ID:    id,
			Start: segStart,
			End:   segEnd,
			Text:  segText,
			Words: segWords,
		})
	}

	// Fallback to top-level words array when segments carry no word timings.
	if len(allWords) == 0 && len(p.Words) > 0 {
		fallbackWords := normalizeExplicitWords(p.Words)
		allWords = append(allWords, fallbackWords...)
		for _, w := range fallbackWords {
			if w.End > maxEnd {
				maxEnd = w.End
			}
		}
		if len(outSegs) == 0 {
			var start, end float64
			if len(fallbackWords) > 0 {
				start = fallbackWords[0].Start
				end = fallbackWords[len(fallbackWords)-1].End
			}
			txt := strings.TrimSpace(p.Text)
			if txt == "" {
				parts := make([]string, 0, len(fallbackWords))
				for _, w := range fallbackWords {
					parts = append(parts, w.Word)
				}
				txt = strings.Join(parts, " ")
			}
			outSegs = append(outSegs, Segment{
				ID:    0,
				Start: start,
				End:   end,
				Text:  txt,
				Words: fallbackWords,
			})
		} else {
			for i := range outSegs {
				if len(outSegs) == 1 {
					outSegs[i].Words = append([]Word(nil), fallbackWords...)
					continue
				}
				matched := make([]Word, 0)
				for _, w := range fallbackWords {
					mid := (w.Start + w.End) / 2
					if mid >= outSegs[i].Start && mid <= outSegs[i].End {
						matched = append(matched, w)
					}
				}
				outSegs[i].Words = matched
			}
		}
	}

	fullText := strings.TrimSpace(p.Text)
	if fullText == "" && len(textParts) > 0 {
		fullText = strings.Join(textParts, " ")
	}
	dur := p.Duration
	if dur <= 0 {
		dur = maxEnd
	}

	return &VerboseJSONResponse{
		Task:     task,
		Language: lang,
		Duration: round3(dur),
		Text:     fullText,
		Words:    allWords,
		Segments: outSegs,
	}, nil
}

// RunServe launches the whisper-serve HTTP adapter until ctx is cancelled or SIGINT/SIGTERM arrives.
func RunServe(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	if stdout == nil {
		stdout = os.Stdout
	}
	if stderr == nil {
		stderr = os.Stderr
	}
	fs := flag.NewFlagSet("whisper-serve", flag.ContinueOnError)
	fs.SetOutput(stderr)
	host := fs.String("host", defaultServeHost, "Bind address")
	port := fs.Int("port", defaultServePort, "Listen port")
	upstream := fs.String("upstream", defaultServeUpstream, "Upstream whisper.cpp server base URL")
	fs.Usage = func() {
		fmt.Fprint(fs.Output(), `whisper-serve: OpenAI-compatible HTTP adapter for whisper.cpp server

Usage:
  whisper-serve [--host 127.0.0.1] [--port 8080] [--upstream http://127.0.0.1:8081]
  gce-gpu whisper-serve [--host 127.0.0.1] [--port 8080] [--upstream http://127.0.0.1:8081]

Environment:
  WHISPER_API_KEY  Required Bearer token for POST /v1/audio/transcriptions
`)
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() > 0 {
		fmt.Fprintf(stderr, "ERROR: whisper-serve takes no positional arguments\n")
		return 2
	}
	if *port < 1 || *port > 65535 {
		fmt.Fprintf(stderr, "ERROR: --port must be in 1..65535\n")
		return 2
	}

	addr := net.JoinHostPort(*host, strconv.Itoa(*port))
	srv := &http.Server{
		Addr: addr,
		Handler: NewServeHandler(ServeConfig{
			Host:        *host,
			Port:        *port,
			UpstreamURL: *upstream,
			APIKey:      os.Getenv("WHISPER_API_KEY"),
		}),
		ReadHeaderTimeout: 15 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	sigCtx, stop := signal.NotifyContext(ctx, syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	errCh := make(chan error, 1)
	go func() {
		fmt.Fprintf(stdout, "whisper-serve listening on http://%s (upstream %s)\n", addr, *upstream)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		}
		close(errCh)
	}()

	select {
	case err := <-errCh:
		if err != nil {
			fmt.Fprintf(stderr, "ERROR: %v\n", err)
			return 1
		}
		return 0
	case <-sigCtx.Done():
		shutCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutCtx)
		return 0
	}
}
