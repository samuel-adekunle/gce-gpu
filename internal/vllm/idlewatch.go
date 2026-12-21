package vllm

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/syslog"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const (
	idleWatchMetricRunning = "vllm:num_requests_running"
	idleWatchMetricWaiting = "vllm:num_requests_waiting"
	idleWatchCounterSucc   = "vllm:request_success_total"
	idleWatchCounterPrompt = "vllm:prompt_tokens_total"
	idleWatchCounterGen    = "vllm:generation_tokens_total"
)

var (
	idleWatchGauges = []string{
		idleWatchMetricRunning,
		idleWatchMetricWaiting,
	}
	idleWatchCounters = []string{
		idleWatchCounterSucc,
		idleWatchCounterPrompt,
		idleWatchCounterGen,
	}
	idleWatchWanted = map[string]bool{
		idleWatchMetricRunning: true,
		idleWatchMetricWaiting: true,
		idleWatchCounterSucc:   true,
		idleWatchCounterPrompt: true,
		idleWatchCounterGen:    true,
	}
	idleWatchSampleRe = regexp.MustCompile(`^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+(\S+)(?:\s+\d+)?$`)
)

// IdleWatchConfig controls vllm-idle-watch thresholds and paths.
type IdleWatchConfig struct {
	MetricsURL          string
	IdleMinutes         float64
	UnreachableMinutes  float64
	BootGraceMinutes    float64
	IdleSamplesRequired int
	StatePath           string
	KeepalivePath       string
	DryRun              bool
}

// DefaultIdleWatchConfig returns the production lab defaults.
func DefaultIdleWatchConfig() IdleWatchConfig {
	return IdleWatchConfig{
		MetricsURL:          "http://127.0.0.1:8000/metrics",
		IdleMinutes:         30.0,
		UnreachableMinutes:  20.0,
		BootGraceMinutes:    15.0,
		IdleSamplesRequired: 2,
		StatePath:           "/run/vllm-idle-watch.state",
		KeepalivePath:       "/run/vllm-idle-watch.keepalive",
		DryRun:              false,
	}
}

// IdleWatchConfigFromEnv builds IdleWatchConfig from a lookup function.
func IdleWatchConfigFromEnv(lookup func(string) (string, bool)) (IdleWatchConfig, error) {
	cfg := DefaultIdleWatchConfig()
	parsePos := func(key string, def float64) (float64, error) {
		raw, ok := lookup(key)
		if !ok || strings.TrimSpace(raw) == "" {
			return def, nil
		}
		v, err := strconv.ParseFloat(strings.TrimSpace(raw), 64)
		if err != nil {
			return 0, fmt.Errorf("%s must be a number, got %q: %w", key, raw, err)
		}
		if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 {
			return 0, fmt.Errorf("%s must be positive, got %q", key, raw)
		}
		return v, nil
	}

	if v, ok := lookup("METRICS_URL"); ok {
		cfg.MetricsURL = v
	}
	var err error
	if cfg.IdleMinutes, err = parsePos("IDLE_MINUTES", cfg.IdleMinutes); err != nil {
		return IdleWatchConfig{}, err
	}
	if cfg.UnreachableMinutes, err = parsePos("UNREACHABLE_MINUTES", cfg.UnreachableMinutes); err != nil {
		return IdleWatchConfig{}, err
	}
	if cfg.BootGraceMinutes, err = parsePos("BOOT_GRACE_MINUTES", cfg.BootGraceMinutes); err != nil {
		return IdleWatchConfig{}, err
	}
	if raw, ok := lookup("IDLE_SAMPLES_REQUIRED"); ok && strings.TrimSpace(raw) != "" {
		samples, err := strconv.Atoi(strings.TrimSpace(raw))
		if err != nil || samples < 1 {
			return IdleWatchConfig{}, fmt.Errorf("IDLE_SAMPLES_REQUIRED must be an integer >= 1, got %q", raw)
		}
		cfg.IdleSamplesRequired = samples
	}
	if v, ok := lookup("STATE_PATH"); ok {
		cfg.StatePath = v
	}
	if v, ok := lookup("KEEPALIVE_PATH"); ok {
		cfg.KeepalivePath = v
	}
	if raw, ok := lookup("DRY_RUN"); ok {
		switch strings.ToLower(strings.TrimSpace(raw)) {
		case "1", "true", "yes":
			cfg.DryRun = true
		default:
			cfg.DryRun = false
		}
	}
	return cfg, nil
}

// IdleWatchState persists across timer runs in tmpfs.
type IdleWatchState struct {
	LastActive    float64            `json:"last_active"`
	LastReachable *float64           `json:"last_reachable"`
	Counters      map[string]float64 `json:"counters"`
	IdleStreak    int                `json:"idle_streak"`
	BootID        string             `json:"boot_id"`
}

// FreshIdleWatchState creates an initial state bound to bootID.
func FreshIdleWatchState(now float64, bootID string) IdleWatchState {
	return IdleWatchState{
		LastActive: now,
		BootID:     bootID,
	}
}

// IdleWatchSample captures one observation. Metrics is nil when scraping failed.
type IdleWatchSample struct {
	Now               float64
	BootEpoch         float64
	Metrics           map[string]float64
	Interactive       bool
	ReasonUnreachable string
}

// IdleWatchDecision holds the pure transition output.
type IdleWatchDecision struct {
	Poweroff bool
	Reason   string
	State    IdleWatchState
}

// LogindSession mirrors the subset of `loginctl list-sessions -o json` fields used.
type LogindSession struct {
	TTY   *string `json:"tty"`
	State string  `json:"state"`
}

// ParseIdleWatchMetrics sums every series of watched metrics across labels.
// Returns an error when a required gauge is missing.
func ParseIdleWatchMetrics(text string) (map[string]float64, error) {
	totals := make(map[string]float64)
	for _, rawLine := range strings.Split(text, "\n") {
		line := strings.TrimRight(rawLine, "\r")
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		m := idleWatchSampleRe.FindStringSubmatch(strings.TrimSpace(line))
		if m == nil || !idleWatchWanted[m[1]] {
			continue
		}
		val, err := strconv.ParseFloat(m[2], 64)
		if err != nil {
			continue
		}
		totals[m[1]] += val
	}
	var missing []string
	for _, g := range idleWatchGauges {
		if _, ok := totals[g]; !ok {
			missing = append(missing, g)
		}
	}
	if len(missing) > 0 {
		return nil, fmt.Errorf("metrics missing required gauges: %s", strings.Join(missing, ", "))
	}
	for _, c := range idleWatchCounters {
		if _, ok := totals[c]; !ok {
			totals[c] = 0.0
		}
	}
	return totals, nil
}

// HasTTYSession reports whether any live session has a real TTY with recent input.
func HasTTYSession(sessions []LogindSession, now, idleSeconds *float64, atimeFn func(path string) (float64, error)) bool {
	if atimeFn == nil {
		atimeFn = fileAtimeSeconds
	}
	for _, s := range sessions {
		if s.TTY == nil {
			continue
		}
		tty := strings.TrimSpace(*s.TTY)
		if tty == "" || tty == "-" {
			continue
		}
		if s.State == "closing" {
			continue
		}
		if now != nil && idleSeconds != nil && ttyIdle(tty, *now, *idleSeconds, atimeFn) {
			continue
		}
		return true
	}
	return false
}

func ttyIdle(tty string, now, idleSeconds float64, atimeFn func(path string) (float64, error)) bool {
	p := tty
	if !strings.HasPrefix(p, "/") {
		p = "/dev/" + p
	}
	lastInput, err := atimeFn(p)
	if err != nil {
		return false
	}
	return now-lastInput >= idleSeconds
}

func fileAtimeSeconds(path string) (float64, error) {
	info, err := os.Stat(path)
	if err != nil {
		return 0, err
	}
	st, ok := info.Sys().(*syscall.Stat_t)
	if !ok {
		return float64(info.ModTime().UnixNano()) / 1e9, nil
	}
	return float64(st.Atim.Sec) + float64(st.Atim.Nsec)/1e9, nil
}

// KeepaliveActive returns true when the keepalive file exists and is empty,
// unreadable, unparseable, or holds a future expiry epoch.
func KeepaliveActive(path string, now float64) bool {
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return false
		}
		return true
	}
	content := strings.TrimSpace(string(data))
	if content == "" {
		return true
	}
	expiry, err := strconv.ParseFloat(content, 64)
	if err != nil {
		return true
	}
	return now < expiry
}

func copyFloatMap(in map[string]float64) map[string]float64 {
	if in == nil {
		return nil
	}
	out := make(map[string]float64, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}

func floatPtr(v float64) *float64 {
	return &v
}

func copyFloatPtr(p *float64) *float64 {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

func mapsEqual(a, b map[string]float64) bool {
	if len(a) != len(b) {
		return false
	}
	for k, v := range a {
		bv, ok := b[k]
		if !ok || v != bv {
			return false
		}
	}
	return true
}

// DecideIdleWatch computes the next state and poweroff decision without mutating state.
func DecideIdleWatch(state IdleWatchState, sample IdleWatchSample, cfg IdleWatchConfig) IdleWatchDecision {
	now := sample.Now
	idleLimit := cfg.IdleMinutes * 60
	unreachableLimit := cfg.UnreachableMinutes * 60
	graceEnd := sample.BootEpoch + cfg.BootGraceMinutes*60

	next := IdleWatchState{
		LastActive:    state.LastActive,
		LastReachable: copyFloatPtr(state.LastReachable),
		Counters:      copyFloatMap(state.Counters),
		IdleStreak:    state.IdleStreak,
		BootID:        state.BootID,
	}

	if sample.Metrics != nil {
		next.LastReachable = floatPtr(now)
	}

	if sample.Interactive {
		next.LastActive = now
		next.IdleStreak = 0
		if sample.Metrics != nil {
			current := make(map[string]float64, len(idleWatchCounters))
			for _, c := range idleWatchCounters {
				current[c] = sample.Metrics[c]
			}
			next.Counters = current
		}
		return IdleWatchDecision{
			Poweroff: false,
			Reason:   "interactive session or keepalive present",
			State:    next,
		}
	}

	if sample.Metrics == nil {
		next.IdleStreak = 0
		ref := graceEnd
		if next.LastReachable != nil && *next.LastReachable > ref {
			ref = *next.LastReachable
		}
		downFor := now - ref
		reason := sample.ReasonUnreachable
		if reason == "" {
			reason = "no detail"
		}
		if now >= graceEnd && downFor >= unreachableLimit {
			return IdleWatchDecision{
				Poweroff: true,
				Reason:   fmt.Sprintf("vLLM unreachable for %.1f min past boot grace (%s)", downFor/60, reason),
				State:    next,
			}
		}
		rem := unreachableLimit - downFor
		if rem < 0 {
			rem = 0
		}
		return IdleWatchDecision{
			Poweroff: false,
			Reason:   fmt.Sprintf("vLLM unreachable (%s); %.1f min until poweroff", reason, rem/60),
			State:    next,
		}
	}

	var inFlight float64
	for _, g := range idleWatchGauges {
		inFlight += sample.Metrics[g]
	}
	current := make(map[string]float64, len(idleWatchCounters))
	for _, c := range idleWatchCounters {
		current[c] = sample.Metrics[c]
	}
	countersChanged := next.Counters == nil || !mapsEqual(current, next.Counters)
	next.Counters = current

	if inFlight > 0 || countersChanged {
		next.LastActive = now
		next.IdleStreak = 0
		detail := "counters moved"
		if inFlight > 0 {
			detail = fmt.Sprintf("%.0f in flight", inFlight)
		}
		return IdleWatchDecision{
			Poweroff: false,
			Reason:   fmt.Sprintf("active (%s)", detail),
			State:    next,
		}
	}

	idleFor := now - next.LastActive
	if idleFor < idleLimit {
		next.IdleStreak = 0
		return IdleWatchDecision{
			Poweroff: false,
			Reason:   fmt.Sprintf("idle %.1f of %g min", idleFor/60, cfg.IdleMinutes),
			State:    next,
		}
	}

	next.IdleStreak++
	if next.IdleStreak >= cfg.IdleSamplesRequired {
		return IdleWatchDecision{
			Poweroff: true,
			Reason:   fmt.Sprintf("idle %.1f min across %d consecutive samples", idleFor/60, next.IdleStreak),
			State:    next,
		}
	}
	return IdleWatchDecision{
		Poweroff: false,
		Reason:   fmt.Sprintf("idle %.1f min, sample %d of %d", idleFor/60, next.IdleStreak, cfg.IdleSamplesRequired),
		State:    next,
	}
}

// LoadIdleWatchState loads and validates the persisted watchdog state, resetting
// on missing/corrupt/mismatched-boot files.
func LoadIdleWatchState(path string, now float64, bootID string) IdleWatchState {
	data, err := os.ReadFile(path)
	if err != nil {
		return FreshIdleWatchState(now, bootID)
	}
	var raw struct {
		LastActive    *float64           `json:"last_active"`
		LastReachable *float64           `json:"last_reachable"`
		Counters      map[string]float64 `json:"counters"`
		IdleStreak    int                `json:"idle_streak"`
		BootID        string             `json:"boot_id"`
	}
	if err := json.Unmarshal(data, &raw); err != nil || raw.LastActive == nil {
		return FreshIdleWatchState(now, bootID)
	}
	if raw.BootID != bootID {
		return FreshIdleWatchState(now, bootID)
	}
	return IdleWatchState{
		LastActive:    *raw.LastActive,
		LastReachable: raw.LastReachable,
		Counters:      raw.Counters,
		IdleStreak:    raw.IdleStreak,
		BootID:        raw.BootID,
	}
}

// SaveIdleWatchState atomically writes state with 0600 permissions.
func SaveIdleWatchState(path string, state IdleWatchState) error {
	data, err := json.Marshal(state)
	if err != nil {
		return err
	}
	dir := filepath.Dir(path)
	if dir == "" {
		dir = "."
	}
	tmp, err := os.CreateTemp(dir, ".vllm-idle-watch.*")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Chmod(tmpPath, 0o600); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return err
	}
	cleanup = false
	return nil
}

type idleWatchLogger struct {
	sys    *syslog.Writer
	stdout io.Writer
	stderr io.Writer
}

func newIdleWatchLogger(stdout, stderr io.Writer) *idleWatchLogger {
	if stdout == nil {
		stdout = os.Stdout
	}
	if stderr == nil {
		stderr = os.Stderr
	}
	sys, _ := syslog.New(syslog.LOG_DAEMON|syslog.LOG_INFO, "vllm-idle-watch")
	return &idleWatchLogger{sys: sys, stdout: stdout, stderr: stderr}
}

func (l *idleWatchLogger) close() {
	if l.sys != nil {
		_ = l.sys.Close()
	}
}

func (l *idleWatchLogger) log(prio syslog.Priority, msg string) {
	if l.sys != nil {
		switch prio {
		case syslog.LOG_WARNING:
			_ = l.sys.Warning(msg)
		case syslog.LOG_NOTICE:
			_ = l.sys.Notice(msg)
		default:
			_ = l.sys.Info(msg)
		}
	}
	if prio <= syslog.LOG_WARNING {
		fmt.Fprintln(l.stderr, msg)
	} else {
		fmt.Fprintln(l.stdout, msg)
	}
}

func readBootID() (string, error) {
	data, err := os.ReadFile("/proc/sys/kernel/random/boot_id")
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(data)), nil
}

func readBootEpoch(now float64) (float64, error) {
	data, err := os.ReadFile("/proc/uptime")
	if err != nil {
		return 0, err
	}
	fields := strings.Fields(string(data))
	if len(fields) == 0 {
		return 0, errors.New("empty /proc/uptime")
	}
	uptime, err := strconv.ParseFloat(fields[0], 64)
	if err != nil {
		return 0, err
	}
	return now - uptime, nil
}

func scrapeIdleWatchMetrics(ctx context.Context, url string, timeout time.Duration) (map[string]float64, string) {
	reqCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, url, nil)
	if err != nil {
		return nil, fmt.Sprintf("RequestError: %v", err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, fmt.Sprintf("%T: %v", err, err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Sprintf("HTTPError: HTTP %d", resp.StatusCode)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return nil, fmt.Sprintf("%T: %v", err, err)
	}
	parsed, err := ParseIdleWatchMetrics(string(body))
	if err != nil {
		return nil, fmt.Sprintf("ParseError: %v", err)
	}
	return parsed, ""
}

func interactiveSessionsPresent(ctx context.Context, now, idleSeconds float64, logger *idleWatchLogger) bool {
	if loginctl, err := exec.LookPath("loginctl"); err == nil {
		cmdCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
		out, runErr := exec.CommandContext(cmdCtx, loginctl, "list-sessions", "-o", "json", "--no-pager").Output()
		cancel()
		if runErr == nil {
			text := strings.TrimSpace(string(out))
			if text == "" {
				text = "[]"
			}
			var sessions []LogindSession
			if err := json.Unmarshal([]byte(text), &sessions); err == nil {
				return HasTTYSession(sessions, &now, &idleSeconds, fileAtimeSeconds)
			}
			logger.log(syslog.LOG_WARNING, fmt.Sprintf("loginctl failed (%v); falling back to who", err))
		} else {
			logger.log(syslog.LOG_WARNING, fmt.Sprintf("loginctl failed (%v); falling back to who", runErr))
		}
	}
	who, err := exec.LookPath("who")
	if err != nil {
		return false
	}
	cmdCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	out, err := exec.CommandContext(cmdCtx, who).Output()
	cancel()
	if err != nil {
		return false
	}
	var sessions []LogindSession
	for _, line := range strings.Split(string(out), "\n") {
		parts := strings.Fields(line)
		if len(parts) >= 2 && (strings.HasPrefix(parts[1], "pts/") || strings.HasPrefix(parts[1], "tty")) {
			tty := parts[1]
			sessions = append(sessions, LogindSession{TTY: &tty})
		}
	}
	return HasTTYSession(sessions, &now, &idleSeconds, fileAtimeSeconds)
}

func triggerPowerOff(ctx context.Context, reason string, dryRun bool, logger *idleWatchLogger) {
	logger.log(syslog.LOG_WARNING, "powering off: "+reason)
	if dryRun {
		logger.log(syslog.LOG_NOTICE, "DRY_RUN set; skipping vllm stop and poweroff")
		return
	}
	runWithTimeout(ctx, 120*time.Second, "systemctl", "stop", "vllm.service")
	runWithTimeout(ctx, 60*time.Second, "sync")
	runWithTimeout(ctx, 60*time.Second, "systemctl", "poweroff")
}

func runWithTimeout(parent context.Context, timeout time.Duration, name string, args ...string) {
	ctx, cancel := context.WithTimeout(parent, timeout)
	defer cancel()
	_ = exec.CommandContext(ctx, name, args...).Run()
}

// RunIdleWatch executes the oneshot vllm-idle-watch watchdog.
func RunIdleWatch(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	if stdout == nil {
		stdout = os.Stdout
	}
	if stderr == nil {
		stderr = os.Stderr
	}
	fs := flag.NewFlagSet("vllm-idle-watch", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() {
		fmt.Fprint(fs.Output(), `vllm-idle-watch: power off the vllm-lab VM after sustained idleness

Usage:
  vllm-idle-watch
  gce-gpu idle-watch

Configuration (environment variables, typically /etc/vllm/idle-watch.env):
  METRICS_URL            default http://127.0.0.1:8000/metrics
  IDLE_MINUTES           default 30
  UNREACHABLE_MINUTES    default 20
  BOOT_GRACE_MINUTES     default 15
  IDLE_SAMPLES_REQUIRED  default 2
  STATE_PATH             default /run/vllm-idle-watch.state
  KEEPALIVE_PATH         default /run/vllm-idle-watch.keepalive
  DRY_RUN                default 0 (1/true/yes skips stop and poweroff)
`)
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() > 0 {
		fmt.Fprintf(stderr, "ERROR: vllm-idle-watch takes no positional arguments\n")
		return 2
	}

	logger := newIdleWatchLogger(stdout, stderr)
	defer logger.close()

	cfg, err := IdleWatchConfigFromEnv(os.LookupEnv)
	if err != nil {
		logger.log(syslog.LOG_WARNING, fmt.Sprintf("invalid config: %v", err))
		return 1
	}
	now := float64(time.Now().UnixNano()) / 1e9
	bootID, err := readBootID()
	if err != nil {
		logger.log(syslog.LOG_WARNING, fmt.Sprintf("read boot_id: %v", err))
		return 1
	}
	bootEpoch, err := readBootEpoch(now)
	if err != nil {
		logger.log(syslog.LOG_WARNING, fmt.Sprintf("read boot epoch: %v", err))
		return 1
	}
	state := LoadIdleWatchState(cfg.StatePath, now, bootID)
	metrics, why := scrapeIdleWatchMetrics(ctx, cfg.MetricsURL, 5*time.Second)
	interactive := KeepaliveActive(cfg.KeepalivePath, now) || interactiveSessionsPresent(ctx, now, cfg.IdleMinutes*60, logger)
	decision := DecideIdleWatch(state, IdleWatchSample{
		Now:               now,
		BootEpoch:         bootEpoch,
		Metrics:           metrics,
		Interactive:       interactive,
		ReasonUnreachable: why,
	}, cfg)
	if err := SaveIdleWatchState(cfg.StatePath, decision.State); err != nil {
		logger.log(syslog.LOG_WARNING, fmt.Sprintf("save state: %v", err))
		return 1
	}
	if decision.Poweroff {
		triggerPowerOff(ctx, decision.Reason, cfg.DryRun, logger)
	} else {
		logger.log(syslog.LOG_INFO, decision.Reason)
	}
	return 0
}
