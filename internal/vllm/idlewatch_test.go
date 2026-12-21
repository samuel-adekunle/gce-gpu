package vllm

import (
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

const (
	testBoot = 1_000_000.0
	testMin  = 60.0
)

func testIdleWatchMetricsText(running, waiting, success, prompt, gen float64, extra string) string {
	return fmt.Sprintf(`# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="gemma4-12b-w4a16"} %g
vllm:num_requests_waiting{engine="0",model_name="gemma4-12b-w4a16"} %g
vllm:request_success_total{engine="0",finished_reason="stop",model_name="gemma4-12b-w4a16"} %g
vllm:request_success_total{engine="0",finished_reason="length",model_name="gemma4-12b-w4a16"} 0.0
vllm:prompt_tokens_total{engine="0",model_name="gemma4-12b-w4a16"} %g
vllm:generation_tokens_total{engine="0",model_name="gemma4-12b-w4a16"} %g
vllm:request_success_created{engine="0",finished_reason="stop",model_name="gemma4-12b-w4a16"} 1.7e9
%s`, running, waiting, success, prompt, gen, extra)
}

func mustParseIdleMetrics(t *testing.T, running, waiting, success, prompt, gen float64, extra string) map[string]float64 {
	t.Helper()
	parsed, err := ParseIdleWatchMetrics(testIdleWatchMetricsText(running, waiting, success, prompt, gen, extra))
	if err != nil {
		t.Fatalf("ParseIdleWatchMetrics: %v", err)
	}
	return parsed
}

func baseCounters(t *testing.T) map[string]float64 {
	t.Helper()
	parsed := mustParseIdleMetrics(t, 0, 0, 5, 1000, 200, "")
	out := make(map[string]float64, len(idleWatchCounters))
	for _, c := range idleWatchCounters {
		out[c] = parsed[c]
	}
	return out
}

func testSample(now float64, metrics map[string]float64, interactive bool, reason string) IdleWatchSample {
	return IdleWatchSample{
		Now:               now,
		BootEpoch:         testBoot,
		Metrics:           metrics,
		Interactive:       interactive,
		ReasonUnreachable: reason,
	}
}

func strPtr(s string) *string { return &s }

func TestIdleWatchParseMetrics(t *testing.T) {
	t.Run("sums_series_across_labels", func(t *testing.T) {
		parsed := mustParseIdleMetrics(t, 1, 2, 7, 1000, 200, "")
		if parsed[idleWatchMetricRunning] != 1 || parsed[idleWatchMetricWaiting] != 2 || parsed[idleWatchCounterSucc] != 7 {
			t.Fatalf("unexpected parsed metrics: %v", parsed)
		}
	})

	t.Run("ignores_created_and_comments", func(t *testing.T) {
		parsed := mustParseIdleMetrics(t, 0, 0, 5, 1000, 200, "")
		if _, exists := parsed["vllm:request_success_created"]; exists {
			t.Fatalf("expected created series ignored, got %v", parsed)
		}
	})

	t.Run("tp2_engines_are_summed", func(t *testing.T) {
		text := testIdleWatchMetricsText(1, 0, 5, 1000, 200, `vllm:num_requests_running{engine="1",model_name="x"} 2`+"\n")
		parsed, err := ParseIdleWatchMetrics(text)
		if err != nil {
			t.Fatalf("ParseIdleWatchMetrics: %v", err)
		}
		if parsed[idleWatchMetricRunning] != 3 {
			t.Fatalf("running = %v, want 3", parsed[idleWatchMetricRunning])
		}
	})

	t.Run("missing_gauge_raises", func(t *testing.T) {
		if _, err := ParseIdleWatchMetrics("vllm:prompt_tokens_total 5\n"); err == nil {
			t.Fatal("expected error for missing required gauges")
		}
	})

	t.Run("missing_counters_default_to_zero", func(t *testing.T) {
		parsed, err := ParseIdleWatchMetrics("vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n")
		if err != nil {
			t.Fatalf("ParseIdleWatchMetrics: %v", err)
		}
		if parsed[idleWatchCounterGen] != 0 {
			t.Fatalf("generation_tokens_total = %v, want 0", parsed[idleWatchCounterGen])
		}
	})

	t.Run("timestamped_sample_line", func(t *testing.T) {
		parsed, err := ParseIdleWatchMetrics("vllm:num_requests_running 0 1700000000000\nvllm:num_requests_waiting 3\n")
		if err != nil {
			t.Fatalf("ParseIdleWatchMetrics: %v", err)
		}
		if parsed[idleWatchMetricWaiting] != 3 {
			t.Fatalf("waiting = %v, want 3", parsed[idleWatchMetricWaiting])
		}
	})
}

func TestIdleWatchSessions(t *testing.T) {
	fakeAtime := func(atimes map[string]float64) func(string) (float64, error) {
		return func(path string) (float64, error) {
			v, ok := atimes[path]
			if !ok {
				return 0, os.ErrNotExist
			}
			return v, nil
		}
	}

	t.Run("tty_session_counts", func(t *testing.T) {
		if !HasTTYSession([]LogindSession{{TTY: strPtr("pts/0"), State: "active"}}, nil, nil, nil) {
			t.Fatal("expected active tty session to count")
		}
	})

	t.Run("non_tty_forward_ignored", func(t *testing.T) {
		sessions := []LogindSession{
			{TTY: nil, State: "active"},
			{TTY: strPtr(""), State: "online"},
			{TTY: strPtr("-"), State: "active"},
		}
		if HasTTYSession(sessions, nil, nil, nil) {
			t.Fatal("expected non-tty sessions to be ignored")
		}
	})

	t.Run("closing_session_ignored", func(t *testing.T) {
		if HasTTYSession([]LogindSession{{TTY: strPtr("pts/3"), State: "closing"}}, nil, nil, nil) {
			t.Fatal("expected closing session to be ignored")
		}
	})

	t.Run("recent_tty_input_counts", func(t *testing.T) {
		now := 1000.0 + 29*testMin
		idle := 30 * testMin
		if !HasTTYSession([]LogindSession{{TTY: strPtr("pts/0")}}, &now, &idle, fakeAtime(map[string]float64{"/dev/pts/0": 1000.0})) {
			t.Fatal("expected recent tty input to count")
		}
	})

	t.Run("abandoned_tty_is_ignored", func(t *testing.T) {
		now := 1000.0 + 30*testMin
		idle := 30 * testMin
		if HasTTYSession([]LogindSession{{TTY: strPtr("pts/0")}}, &now, &idle, fakeAtime(map[string]float64{"/dev/pts/0": 1000.0})) {
			t.Fatal("expected abandoned tty to be ignored")
		}
	})

	t.Run("one_active_tty_among_idle_ones_counts", func(t *testing.T) {
		now := 5060.0
		idle := 30 * testMin
		fn := fakeAtime(map[string]float64{"/dev/pts/0": 0.0, "/dev/pts/1": 5000.0})
		if !HasTTYSession([]LogindSession{{TTY: strPtr("pts/0")}, {TTY: strPtr("pts/1")}}, &now, &idle, fn) {
			t.Fatal("expected one active tty among idle ones to count")
		}
	})

	t.Run("unstattable_tty_is_conservatively_active", func(t *testing.T) {
		now := 1e9
		idle := 30 * testMin
		if !HasTTYSession([]LogindSession{{TTY: strPtr("pts/9")}}, &now, &idle, fakeAtime(map[string]float64{})) {
			t.Fatal("expected unstattable tty to be conservatively active")
		}
	})
}

func TestIdleWatchKeepalive(t *testing.T) {
	t.Run("absent", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "keepalive")
		if KeepaliveActive(p, 100.0) {
			t.Fatal("expected absent keepalive to be inactive")
		}
	})

	t.Run("empty_is_indefinite", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "keepalive")
		if err := os.WriteFile(p, nil, 0o600); err != nil {
			t.Fatalf("WriteFile: %v", err)
		}
		if !KeepaliveActive(p, 1e12) {
			t.Fatal("expected empty keepalive to be indefinite")
		}
	})

	t.Run("expiry_epoch", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "keepalive")
		if err := os.WriteFile(p, []byte("200\n"), 0o600); err != nil {
			t.Fatalf("WriteFile: %v", err)
		}
		if !KeepaliveActive(p, 199.0) {
			t.Fatal("expected keepalive active before expiry")
		}
		if KeepaliveActive(p, 200.0) {
			t.Fatal("expected keepalive inactive at expiry")
		}
	})

	t.Run("garbage_is_conservative", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "keepalive")
		if err := os.WriteFile(p, []byte("soon"), 0o600); err != nil {
			t.Fatalf("WriteFile: %v", err)
		}
		if !KeepaliveActive(p, 1e12) {
			t.Fatal("expected garbage keepalive to be conservatively active")
		}
	})
}

func TestIdleWatchDecide(t *testing.T) {
	cfg := DefaultIdleWatchConfig()
	runSeq := func(start IdleWatchState, samples []IdleWatchSample) IdleWatchDecision {
		st := start
		var d IdleWatchDecision
		for _, s := range samples {
			d = DecideIdleWatch(st, s, cfg)
			st = d.State
		}
		return d
	}

	t.Run("in_flight_request_is_active", func(t *testing.T) {
		ts := testBoot + 60*testMin
		d := DecideIdleWatch(IdleWatchState{LastActive: testBoot, Counters: baseCounters(t)}, testSample(ts, mustParseIdleMetrics(t, 1, 0, 5, 1000, 200, ""), false, ""), cfg)
		if d.Poweroff || d.State.LastActive != ts {
			t.Fatalf("unexpected decision: %+v", d)
		}
	})

	t.Run("waiting_request_is_active", func(t *testing.T) {
		ts := testBoot + 60*testMin
		d := DecideIdleWatch(IdleWatchState{LastActive: testBoot, Counters: baseCounters(t)}, testSample(ts, mustParseIdleMetrics(t, 0, 4, 5, 1000, 200, ""), false, ""), cfg)
		if d.Poweroff || d.State.LastActive != ts {
			t.Fatalf("unexpected decision: %+v", d)
		}
	})

	t.Run("counter_increase_is_active", func(t *testing.T) {
		ts := testBoot + 60*testMin
		d := DecideIdleWatch(IdleWatchState{LastActive: testBoot, Counters: baseCounters(t)}, testSample(ts, mustParseIdleMetrics(t, 0, 0, 5, 1000, 201, ""), false, ""), cfg)
		if d.State.LastActive != ts {
			t.Fatalf("last_active = %v, want %v", d.State.LastActive, ts)
		}
	})

	t.Run("counter_decrease_after_restart_is_active", func(t *testing.T) {
		ts := testBoot + 60*testMin
		d := DecideIdleWatch(IdleWatchState{LastActive: testBoot, Counters: baseCounters(t)}, testSample(ts, mustParseIdleMetrics(t, 0, 0, 0, 0, 0, ""), false, ""), cfg)
		if d.Poweroff || d.State.LastActive != ts {
			t.Fatalf("unexpected decision: %+v", d)
		}
	})

	t.Run("first_sample_without_baseline_is_active", func(t *testing.T) {
		ts := testBoot + 11*testMin
		d := DecideIdleWatch(FreshIdleWatchState(testBoot, "b"), testSample(ts, mustParseIdleMetrics(t, 0, 0, 5, 1000, 200, ""), false, ""), cfg)
		if d.Poweroff || d.State.LastActive != ts {
			t.Fatalf("unexpected decision: %+v", d)
		}
	})

	t.Run("idle_below_threshold_no_poweroff", func(t *testing.T) {
		st := IdleWatchState{LastActive: testBoot + 10*testMin, Counters: baseCounters(t)}
		d := DecideIdleWatch(st, testSample(testBoot+39*testMin, mustParseIdleMetrics(t, 0, 0, 5, 1000, 200, ""), false, ""), cfg)
		if d.Poweroff || d.State.IdleStreak != 0 {
			t.Fatalf("unexpected decision: %+v", d)
		}
	})

	t.Run("single_idle_sample_past_threshold_waits", func(t *testing.T) {
		st := IdleWatchState{LastActive: testBoot + 10*testMin, Counters: baseCounters(t)}
		d := DecideIdleWatch(st, testSample(testBoot+41*testMin, mustParseIdleMetrics(t, 0, 0, 5, 1000, 200, ""), false, ""), cfg)
		if d.Poweroff || d.State.IdleStreak != 1 {
			t.Fatalf("unexpected decision: %+v", d)
		}
	})

	t.Run("two_consecutive_idle_samples_power_off", func(t *testing.T) {
		st := IdleWatchState{LastActive: testBoot + 10*testMin, Counters: baseCounters(t)}
		d := runSeq(st, []IdleWatchSample{
			testSample(testBoot+41*testMin, mustParseIdleMetrics(t, 0, 0, 5, 1000, 200, ""), false, ""),
			testSample(testBoot+42*testMin, mustParseIdleMetrics(t, 0, 0, 5, 1000, 200, ""), false, ""),
		})
		if !d.Poweroff || !strings.Contains(d.Reason, "idle") {
			t.Fatalf("expected idle poweroff, got %+v", d)
		}
	})

	t.Run("activity_between_idle_samples_resets_streak", func(t *testing.T) {
		st := IdleWatchState{LastActive: testBoot + 10*testMin, Counters: baseCounters(t)}
		d := runSeq(st, []IdleWatchSample{
			testSample(testBoot+41*testMin, mustParseIdleMetrics(t, 0, 0, 5, 1000, 200, ""), false, ""),
			testSample(testBoot+42*testMin, mustParseIdleMetrics(t, 0, 0, 5, 1000, 500, ""), false, ""),
			testSample(testBoot+43*testMin, mustParseIdleMetrics(t, 0, 0, 5, 1000, 500, ""), false, ""),
		})
		if d.Poweroff || d.State.IdleStreak != 0 {
			t.Fatalf("expected streak reset, got %+v", d)
		}
	})

	t.Run("tty_session_blocks_idle_poweroff", func(t *testing.T) {
		st := IdleWatchState{LastActive: testBoot, Counters: baseCounters(t), IdleStreak: 1}
		d := DecideIdleWatch(st, testSample(testBoot+120*testMin, mustParseIdleMetrics(t, 0, 0, 5, 1000, 200, ""), true, ""), cfg)
		if d.Poweroff || d.State.IdleStreak != 0 || d.State.LastActive != testBoot+120*testMin {
			t.Fatalf("unexpected decision: %+v", d)
		}
	})

	t.Run("unreachable_inside_grace_no_poweroff", func(t *testing.T) {
		d := DecideIdleWatch(FreshIdleWatchState(testBoot+10*testMin, "b"), testSample(testBoot+14*testMin, nil, false, "refused"), cfg)
		if d.Poweroff {
			t.Fatalf("unexpected poweroff inside grace: %+v", d)
		}
	})

	t.Run("never_reachable_powers_off_after_grace_plus_window", func(t *testing.T) {
		st := FreshIdleWatchState(testBoot+10*testMin, "b")
		if DecideIdleWatch(st, testSample(testBoot+34*testMin, nil, false, ""), cfg).Poweroff {
			t.Fatal("should not power off before grace + unreachable window")
		}
		if !DecideIdleWatch(st, testSample(testBoot+35*testMin, nil, false, ""), cfg).Poweroff {
			t.Fatal("expected poweroff at grace + unreachable window")
		}
	})

	t.Run("lost_after_reachable_counts_from_last_reachable", func(t *testing.T) {
		st := IdleWatchState{LastActive: testBoot + 50*testMin, LastReachable: floatPtr(testBoot + 60*testMin), Counters: baseCounters(t)}
		if DecideIdleWatch(st, testSample(testBoot+79*testMin, nil, false, ""), cfg).Poweroff {
			t.Fatal("should not power off before unreachable window elapses")
		}
		d := DecideIdleWatch(st, testSample(testBoot+80*testMin, nil, false, "ConnectionRefusedError"), cfg)
		if !d.Poweroff || !strings.Contains(d.Reason, "unreachable") {
			t.Fatalf("expected unreachable poweroff, got %+v", d)
		}
	})

	t.Run("unreachable_with_tty_never_powers_off", func(t *testing.T) {
		st := IdleWatchState{LastActive: testBoot, LastReachable: floatPtr(testBoot + 20*testMin)}
		if DecideIdleWatch(st, testSample(testBoot+300*testMin, nil, true, ""), cfg).Poweroff {
			t.Fatal("expected tty to block unreachable poweroff")
		}
	})

	t.Run("unreachable_resets_idle_streak", func(t *testing.T) {
		st := IdleWatchState{LastActive: testBoot + 10*testMin, LastReachable: floatPtr(testBoot + 41*testMin), Counters: baseCounters(t), IdleStreak: 1}
		d := DecideIdleWatch(st, testSample(testBoot+42*testMin, nil, false, ""), cfg)
		if d.State.IdleStreak != 0 || d.Poweroff {
			t.Fatalf("unexpected decision: %+v", d)
		}
	})

	t.Run("decide_does_not_mutate_input", func(t *testing.T) {
		base := baseCounters(t)
		orig := copyFloatMap(base)
		st := IdleWatchState{LastActive: testBoot, Counters: base}
		_ = DecideIdleWatch(st, testSample(testBoot+60*testMin, mustParseIdleMetrics(t, 0, 0, 5, 1000, 999, ""), false, ""), cfg)
		if !reflect.DeepEqual(st.Counters, orig) || st.LastActive != testBoot {
			t.Fatalf("input state mutated: %+v", st)
		}
	})
}

func TestIdleWatchStatePersistence(t *testing.T) {
	t.Run("roundtrip", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "state")
		st := IdleWatchState{
			LastActive:    5.0,
			LastReachable: floatPtr(6.0),
			Counters:      map[string]float64{"a": 1.0},
			IdleStreak:    1,
			BootID:        "boot-a",
		}
		if err := SaveIdleWatchState(p, st); err != nil {
			t.Fatalf("SaveIdleWatchState: %v", err)
		}
		info, err := os.Stat(p)
		if err != nil {
			t.Fatalf("Stat: %v", err)
		}
		if info.Mode().Perm() != 0o600 {
			t.Fatalf("mode = %o, want 0600", info.Mode().Perm())
		}
		got := LoadIdleWatchState(p, 99.0, "boot-a")
		if !reflect.DeepEqual(got, st) {
			t.Fatalf("loaded = %+v, want %+v", got, st)
		}
	})

	t.Run("boot_id_change_resets", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "state")
		if err := SaveIdleWatchState(p, IdleWatchState{LastActive: 5.0, BootID: "boot-a"}); err != nil {
			t.Fatalf("SaveIdleWatchState: %v", err)
		}
		got := LoadIdleWatchState(p, 99.0, "boot-b")
		if !reflect.DeepEqual(got, FreshIdleWatchState(99.0, "boot-b")) {
			t.Fatalf("loaded = %+v, want fresh", got)
		}
	})

	t.Run("corrupt_file_resets", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "state")
		if err := os.WriteFile(p, []byte("{not json"), 0o600); err != nil {
			t.Fatalf("WriteFile: %v", err)
		}
		got := LoadIdleWatchState(p, 7.0, "x")
		if !reflect.DeepEqual(got, FreshIdleWatchState(7.0, "x")) {
			t.Fatalf("loaded = %+v, want fresh", got)
		}
	})

	t.Run("wrong_shape_resets", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "state")
		if err := os.WriteFile(p, []byte(`["list"]`), 0o600); err != nil {
			t.Fatalf("WriteFile: %v", err)
		}
		got := LoadIdleWatchState(p, 7.0, "x")
		if !reflect.DeepEqual(got, FreshIdleWatchState(7.0, "x")) {
			t.Fatalf("loaded = %+v, want fresh", got)
		}
	})

	t.Run("missing_file_is_fresh", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "state")
		got := LoadIdleWatchState(p, 3.0, "x")
		if !reflect.DeepEqual(got, FreshIdleWatchState(3.0, "x")) {
			t.Fatalf("loaded = %+v, want fresh", got)
		}
	})
}

func TestIdleWatchConfig(t *testing.T) {
	mapLookup := func(m map[string]string) func(string) (string, bool) {
		return func(k string) (string, bool) {
			v, ok := m[k]
			return v, ok
		}
	}

	t.Run("env_overrides", func(t *testing.T) {
		cfg, err := IdleWatchConfigFromEnv(mapLookup(map[string]string{
			"IDLE_MINUTES": "5",
			"DRY_RUN":      "yes",
			"METRICS_URL":  "http://x/m",
		}))
		if err != nil {
			t.Fatalf("IdleWatchConfigFromEnv: %v", err)
		}
		if cfg.IdleMinutes != 5.0 || !cfg.DryRun || cfg.MetricsURL != "http://x/m" {
			t.Fatalf("unexpected cfg: %+v", cfg)
		}
	})

	t.Run("rejects_non_positive", func(t *testing.T) {
		if _, err := IdleWatchConfigFromEnv(mapLookup(map[string]string{"IDLE_MINUTES": "0"})); err == nil {
			t.Fatal("expected error for non-positive IDLE_MINUTES")
		}
	})

	t.Run("defaults_match_lab_spec", func(t *testing.T) {
		cfg, err := IdleWatchConfigFromEnv(mapLookup(nil))
		if err != nil {
			t.Fatalf("IdleWatchConfigFromEnv: %v", err)
		}
		if cfg.IdleMinutes != 30.0 || cfg.UnreachableMinutes != 20.0 || cfg.BootGraceMinutes != 15.0 || cfg.IdleSamplesRequired != 2 {
			t.Fatalf("unexpected defaults: %+v", cfg)
		}
		if cfg.StatePath != "/run/vllm-idle-watch.state" {
			t.Fatalf("state_path = %q, want /run/vllm-idle-watch.state", cfg.StatePath)
		}
	})
}
