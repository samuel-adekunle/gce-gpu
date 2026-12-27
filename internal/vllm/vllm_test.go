package vllm

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/samuel-adekunle/gce-gpu/internal/execx"
)

func newTestApp(t *testing.T, fake *execx.FakeRunner, env map[string]string) (*App, *bytes.Buffer, *bytes.Buffer) {
	t.Helper()
	cfgDir := filepath.Join(t.TempDir(), "vllm-lab")
	var out, errBuf bytes.Buffer
	getenv := func(k string) string {
		if k == "VLLM_LAB_CONFIG_DIR" {
			return cfgDir
		}
		if v, ok := env[k]; ok {
			return v
		}
		if k == "PROJECT_ID" {
			return "test-project"
		}
		return ""
	}
	app, err := NewApp(Options{
		Runner:        fake,
		Stdout:        &out,
		Stderr:        &errBuf,
		Stdin:         strings.NewReader(""),
		Getenv:        getenv,
		Sleep:         func(time.Duration) {},
		Now:           func() time.Time { return time.Date(2026, 12, 20, 12, 0, 0, 0, time.UTC) },
		IsInteractive: func() bool { return false },
		SkipBinCheck:  true,
	})
	if err != nil {
		t.Fatalf("NewApp: %v", err)
	}
	return app, &out, &errBuf
}

func TestProjectAndGcloudResolution(t *testing.T) {
	t.Run("help works without project", func(t *testing.T) {
		fake := &execx.FakeRunner{}
		app, out, _ := newTestApp(t, fake, map[string]string{"PROJECT_ID": ""})
		if err := app.Execute(context.Background(), []string{"--help"}); err != nil {
			t.Fatalf("--help failed: %v", err)
		}
		if !strings.Contains(out.String(), "<from gcloud config>") || !strings.Contains(out.String(), "GCP_PROJECT") {
			t.Fatalf("unexpected help output:\n%s", out.String())
		}
		if len(fake.SnapshotCalls()) != 0 {
			t.Fatalf("help should not invoke gcloud, got %v", fake.SnapshotCalls())
		}
	})

	t.Run("metrics works without project", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte("vllm:num_requests_running 0\n"))
		}))
		defer srv.Close()
		hostPort := strings.TrimPrefix(srv.URL, "http://")
		host, port, _ := strings.Cut(hostPort, ":")
		fake := &execx.FakeRunner{}
		app, _, _ := newTestApp(t, fake, map[string]string{"PROJECT_ID": "", "TS_HOST": host, "LAB_PORT": port})
		if err := app.Execute(context.Background(), []string{"metrics"}); err != nil {
			t.Fatalf("metrics failed without project: %v", err)
		}
		if len(fake.SnapshotCalls()) != 0 {
			t.Fatalf("metrics should not invoke gcloud, got %v", fake.SnapshotCalls())
		}
	})

	t.Run("GCP_PROJECT fallback and gcloud fallback", func(t *testing.T) {
		app, _, _ := newTestApp(t, &execx.FakeRunner{}, map[string]string{"PROJECT_ID": "", "GCP_PROJECT": "gcp-proj"})
		if app.ProjectID != "gcp-proj" {
			t.Fatalf("ProjectID = %q, want gcp-proj", app.ProjectID)
		}

		fake := &execx.FakeRunner{
			Handler: func(call execx.Call) execx.FakeResponse {
				if strings.Join(call.Args, " ") == "config get-value project --quiet" {
					return execx.FakeResponse{Stdout: []byte("gcloud-proj\n")}
				}
				return execx.FakeResponse{Stdout: []byte("[]")}
			},
		}
		app2, _, _ := newTestApp(t, fake, map[string]string{"PROJECT_ID": "", "GCP_PROJECT": "", "GCLOUD": "gcloud"})
		if err := app2.ensureProject(context.Background()); err != nil {
			t.Fatalf("ensureProject failed: %v", err)
		}
		if app2.ProjectID != "gcloud-proj" || app2.GCE.ProjectID != "gcloud-proj" {
			t.Fatalf("resolved project mismatch: app=%q gce=%q", app2.ProjectID, app2.GCE.ProjectID)
		}
	})

	t.Run("unset gcloud project errors cleanly", func(t *testing.T) {
		fake := &execx.FakeRunner{
			Handler: func(call execx.Call) execx.FakeResponse {
				return execx.FakeResponse{Stdout: []byte("(unset)\n")}
			},
		}
		app, _, _ := newTestApp(t, fake, map[string]string{"PROJECT_ID": "", "GCP_PROJECT": ""})
		if err := app.ensureProject(context.Background()); err == nil || !strings.Contains(err.Error(), "GCP_PROJECT") {
			t.Fatalf("expected actionable project error, got %v", err)
		}
	})
}

func TestEmbeddedBundleContainsAllTemplates(t *testing.T) {
	app, _, _ := newTestApp(t, &execx.FakeRunner{}, nil)
	tgz, err := app.buildBundleTarGz()
	if err != nil {
		t.Fatalf("buildBundleTarGz: %v", err)
	}
	gr, err := gzip.NewReader(bytes.NewReader(tgz))
	if err != nil {
		t.Fatalf("gzip.NewReader: %v", err)
	}
	defer func() { _ = gr.Close() }()
	tr := tar.NewReader(gr)
	seen := make(map[string]int64)
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatalf("tar.Next: %v", err)
		}
		seen[hdr.Name] = hdr.Mode
	}
	want := []string{
		"./bootstrap.sh",
		"./idle-watch.env",
		"./models/gemma4-12b-w4a16.env",
		"./vllm-idle-watch.service",
		"./vllm-idle-watch.timer",
		"./vllm-run.sh",
		"./vllm.service",
	}
	for _, name := range want {
		if _, ok := seen[name]; !ok {
			t.Fatalf("missing embedded template %s in bundle (got %v)", name, seen)
		}
	}
	if _, ok := seen["./vllm-idle-watch.py"]; ok {
		t.Fatalf("unexpected python script in bundle: %v", seen)
	}
	if seen["./bootstrap.sh"] != 0o755 || seen["./vllm-run.sh"] != 0o755 {
		t.Fatalf("expected executable mode 0755 for scripts: %v", seen)
	}
}

func TestModelPresetAndValidation(t *testing.T) {
	app, _, _ := newTestApp(t, &execx.FakeRunner{}, nil)
	preset, err := app.LoadModelPreset("gemma4-12b-w4a16")
	if err != nil {
		t.Fatalf("LoadModelPreset: %v", err)
	}
	if preset.Model != "google/gemma-4-12B-it-qat-w4a16-ct" || preset.ServedName != "gemma4-12b-w4a16" || preset.MinGPUs != 1 {
		t.Fatalf("unexpected preset: %+v", preset)
	}
	if _, err := app.LoadModelPreset("../evil"); err == nil {
		t.Fatal("expected path traversal rejection")
	}
}

func TestCreatePipesSecretsViaStdinAndSavesState0600(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			w.WriteHeader(http.StatusOK)
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	hostPort := strings.TrimPrefix(srv.URL, "http://")
	host, port, _ := strings.Cut(hostPort, ":")

	const (
		tsAuthKey = "tskey-auth-supersecret999"
		hfToken   = "hf_supersecret888"
	)

	fake := &execx.FakeRunner{
		Handler: func(call execx.Call) execx.FakeResponse {
			joined := strings.Join(call.Args, " ")
			switch {
			case call.Name == "tailscale" && strings.Contains(joined, "status --json"):
				return execx.FakeResponse{
					Stdout: []byte(`{
						"BackendState": "Running",
						"Self": {"Tags": ["tag:server"]},
						"Peer": {
							"p1": {
								"ID": "node-1",
								"HostName": "gpu-lab",
								"DNSName": "gpu-lab.tail.ts.net.",
								"Online": true,
								"TailscaleIPs": ["100.64.0.99"],
								"Tags": ["tag:gpu-lab"]
							}
						}
					}`),
				}
			case call.Name == "tailscale" && strings.Contains(joined, "ip -4"):
				return execx.FakeResponse{Stdout: []byte("100.64.0.10\n")}
			case strings.Contains(joined, "instances describe"):
				return execx.FakeResponse{
					Err:    errors.New("exit status 1"),
					Stderr: "ERROR: The resource 'projects/test-project/zones/europe-west4-b/instances/gpu-lab' was not found",
				}
			case strings.Contains(joined, "ping -c 2 -W 2"):
				// Reverse path must report BLOCKED explicitly.
				return execx.FakeResponse{Stdout: []byte("BLOCKED\n")}
			case strings.Contains(joined, "tailscale status --json"):
				// Remote VM is not yet logged in, forcing stdin auth key push.
				return execx.FakeResponse{Stdout: []byte(`{"BackendState":"NeedsLogin"}`)}
			default:
				return execx.FakeResponse{}
			}
		},
	}

	app, _, _ := newTestApp(t, fake, map[string]string{
		"TS_HOST":     host,
		"LAB_PORT":    port,
		"TS_AUTH_KEY": tsAuthKey,
	})
	app.TSAPIBaseURL = srv.URL
	fakeBin := filepath.Join(t.TempDir(), "gce-gpu")
	fakeBinBytes := []byte("fake-gce-gpu-binary")
	if err := os.WriteFile(fakeBin, fakeBinBytes, 0o755); err != nil {
		t.Fatalf("WriteFile fakeBin: %v", err)
	}
	app.ExecutablePath = fakeBin
	if err := os.MkdirAll(app.ConfigDir, 0o700); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}
	if err := os.WriteFile(app.HFTokenFile, []byte(hfToken+"\n"), 0o600); err != nil {
		t.Fatalf("WriteFile hf-token: %v", err)
	}

	// Provide a stub handler that makes preflight see no existing peer while
	// verifyTSPeerTag sees the newly joined peer with tag:gpu-lab.
	statusCalls := 0
	origHandler := fake.Handler
	fake.Handler = func(call execx.Call) execx.FakeResponse {
		if call.Name == "tailscale" && strings.Contains(strings.Join(call.Args, " "), "status --json") {
			statusCalls++
			if statusCalls == 1 {
				return execx.FakeResponse{
					Stdout: []byte(`{"BackendState":"Running","Self":{"Tags":["tag:server"]},"Peer":{}}`),
				}
			}
		}
		return origHandler(call)
	}

	if err := app.Execute(context.Background(), []string{"create", "--spot", "--model", "gemma4-12b-w4a16", "--zone", "europe-west4-b"}); err != nil {
		t.Fatalf("create failed: %v", err)
	}

	apiKeyBytes, err := os.ReadFile(app.APIKeyFile)
	if err != nil {
		t.Fatalf("read generated api-key: %v", err)
	}
	apiKey := strings.TrimSpace(string(apiKeyBytes))

	var sawCreateSpot, sawMRD4h, sawAPIEnvStdin, sawTSAuthStdin, sawBundleStdin, sawWatchBinStdin bool
	for _, c := range fake.SnapshotCalls() {
		joined := strings.Join(c.Args, " ")
		if strings.Contains(joined, tsAuthKey) || strings.Contains(joined, hfToken) || strings.Contains(joined, apiKey) {
			t.Fatalf("secret leaked in CLI argv: %s %v", c.Name, c.Args)
		}
		if strings.Contains(joined, "instances create") {
			sawCreateSpot = strings.Contains(joined, "--provisioning-model=SPOT")
			sawMRD4h = strings.Contains(joined, "--max-run-duration=4h")
		}
		if c.Method == "RunWithStdin" && strings.Contains(joined, "/etc/vllm/api.env") {
			sawAPIEnvStdin = strings.Contains(string(c.Stdin), "VLLM_API_KEY="+apiKey) &&
				strings.Contains(string(c.Stdin), "HF_TOKEN="+hfToken)
		}
		if c.Method == "RunWithStdin" && strings.Contains(joined, "/run/ts-auth.key") {
			sawTSAuthStdin = string(c.Stdin) == tsAuthKey
		}
		if c.Method == "RunWithStdin" && strings.Contains(joined, "tar -xzf -") {
			sawBundleStdin = len(c.Stdin) > 0
		}
		if c.Method == "RunWithStdin" && strings.Contains(joined, "/usr/local/bin/vllm-idle-watch") {
			sawWatchBinStdin = bytes.Equal(c.Stdin, fakeBinBytes) && strings.Contains(joined, "chmod 0755")
		}
	}
	if !sawCreateSpot || !sawMRD4h {
		t.Fatalf("missing spot/max-run-duration flags: spot=%v mrd4h=%v", sawCreateSpot, sawMRD4h)
	}
	if !sawAPIEnvStdin || !sawTSAuthStdin || !sawBundleStdin || !sawWatchBinStdin {
		t.Fatalf("expected stdin delivery: apiEnv=%v tsAuth=%v bundle=%v watchBin=%v", sawAPIEnvStdin, sawTSAuthStdin, sawBundleStdin, sawWatchBinStdin)
	}

	info, err := os.Stat(app.StateFile)
	if err != nil {
		t.Fatalf("stat state.env: %v", err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("state.env mode = %o, want 0600", info.Mode().Perm())
	}
}

func TestCreateValidationErrors(t *testing.T) {
	app, _, _ := newTestApp(t, &execx.FakeRunner{}, nil)
	if err := app.Execute(context.Background(), []string{"create", "--disk-gb", "50"}); err == nil {
		t.Fatal("expected error for disk-gb < 100")
	}
	if err := app.Execute(context.Background(), []string{"create", "--max-run-duration", "0h"}); err == nil {
		t.Fatal("expected error for invalid max-run-duration")
	}
	if err := app.Execute(context.Background(), []string{"create", "--machine", "n1-standard-4"}); err == nil {
		t.Fatal("expected error for non-g2 machine type")
	}
}

func TestSwitchRejectsReservedFlagsAndPipesModelEnv(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()
	host, port, _ := strings.Cut(strings.TrimPrefix(srv.URL, "http://"), ":")

	fake := &execx.FakeRunner{
		Handler: func(call execx.Call) execx.FakeResponse {
			if strings.Contains(strings.Join(call.Args, " "), "instances describe") {
				return execx.FakeResponse{Stdout: []byte(`{"name":"gpu-lab","status":"RUNNING"}`)}
			}
			return execx.FakeResponse{}
		},
	}
	app, _, _ := newTestApp(t, fake, map[string]string{"TS_HOST": host, "LAB_PORT": port})

	if err := app.Execute(context.Background(), []string{"switch", "gemma4-12b-w4a16", "--", "--api-key=bad"}); err == nil {
		t.Fatal("expected --api-key rejection")
	}
	if err := app.Execute(context.Background(), []string{"switch", "gemma4-12b-w4a16", "--", "--port", "9000"}); err == nil {
		t.Fatal("expected --port rejection")
	}
	if err := app.Execute(context.Background(), []string{"switch", "gemma4-12b-w4a16", "--", "--gpu-memory-utilization", "0.92"}); err != nil {
		t.Fatalf("switch failed: %v", err)
	}
	var sawModelStdin bool
	for _, c := range fake.SnapshotCalls() {
		if c.Method == "RunWithStdin" && strings.Contains(strings.Join(c.Args, " "), "/etc/vllm/model.env.new") {
			body := string(c.Stdin)
			sawModelStdin = strings.Contains(body, "MODEL=google/gemma-4-12B-it-qat-w4a16-ct") &&
				strings.Contains(body, "VLLM_EXTRA_ARGS=('--gpu-memory-utilization' '0.92')")
		}
	}
	if !sawModelStdin {
		t.Fatal("expected model.env piped over stdin with quoted extra args")
	}
}

func TestDestroyRequiresYesAndVerifiesClean(t *testing.T) {
	listCount := 0
	fake := &execx.FakeRunner{
		Handler: func(call execx.Call) execx.FakeResponse {
			joined := strings.Join(call.Args, " ")
			switch {
			case call.Name == "tailscale":
				return execx.FakeResponse{Stdout: []byte(`{"BackendState":"Running","Peer":{}}`)}
			case strings.Contains(joined, "instances describe"):
				return execx.FakeResponse{Stdout: []byte(`{"name":"gpu-lab","status":"TERMINATED"}`)}
			case strings.Contains(joined, "disks list"):
				listCount++
				if listCount == 2 {
					return execx.FakeResponse{Stdout: []byte(`[{"name":"gpu-lab","zone":"europe-west2-a"}]`)}
				}
				return execx.FakeResponse{Stdout: []byte(`[]`)}
			case strings.Contains(joined, "instances list"), strings.Contains(joined, "snapshots list"):
				return execx.FakeResponse{Stdout: []byte(`[]`)}
			default:
				return execx.FakeResponse{}
			}
		},
	}
	app, _, _ := newTestApp(t, fake, nil)
	if err := app.Execute(context.Background(), []string{"destroy"}); err == nil {
		t.Fatal("expected non-interactive destroy without --yes to fail")
	}
	err := app.Execute(context.Background(), []string{"destroy", "--yes"})
	if err == nil || !strings.Contains(err.Error(), "destroy incomplete") {
		t.Fatalf("expected destroy incomplete error when disk lingers, got %v", err)
	}
}

func TestMetricsAndQuotasFormatting(t *testing.T) {
	sample := `# HELP vllm:num_requests_running
vllm:num_requests_running{engine="0"} 2
vllm:num_requests_waiting{engine="0"} 1
vllm:kv_cache_usage_perc{engine="0"} 0.25
vllm:request_success_total{engine="0"} 10
vllm:prompt_tokens_total{engine="0"} 4000
vllm:generation_tokens_total{engine="0"} 500
vllm:prefix_cache_queries_total{engine="0"} 1000
vllm:prefix_cache_hits_total{engine="0"} 750
vllm:spec_decode_num_draft_tokens_total{engine="0"} 200
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 150
vllm:time_to_first_token_seconds_bucket{le="0.1"} 5
vllm:time_to_first_token_seconds_bucket{le="0.5"} 9
vllm:time_to_first_token_seconds_bucket{le="+Inf"} 10
`
	out := FormatMetrics(sample)
	for _, want := range []string{
		"running 2   waiting 1   KV cache used 25.0%",
		"prefix cache hit rate 75.0% (750/1000 tokens)",
		"spec decode acceptance 75.0% (150/200 draft tokens)",
		"TTFT p50 100 ms  p90 500 ms",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("metrics output missing %q:\n%s", want, out)
		}
	}

	fake := &execx.FakeRunner{
		Handler: func(call execx.Call) execx.FakeResponse {
			joined := strings.Join(call.Args, " ")
			if strings.Contains(joined, "project-info") {
				return execx.FakeResponse{Stdout: []byte(`{"quotas":[{"metric":"GPUS_ALL_REGIONS","usage":0,"limit":0}]}`)}
			}
			return execx.FakeResponse{Stdout: []byte(`{"quotas":[{"metric":"NVIDIA_L4_GPUS","usage":0,"limit":1}]}`)}
		},
	}
	app, stdout, _ := newTestApp(t, fake, nil)
	if err := app.Execute(context.Background(), []string{"quotas"}); err != nil {
		t.Fatalf("quotas: %v", err)
	}
	if !strings.Contains(stdout.String(), "<-- blocks the 1x L4 lab") {
		t.Fatalf("expected blocker flag in quotas output:\n%s", stdout.String())
	}
}

func TestReversePathCheckFailsClosed(t *testing.T) {
	for _, tc := range []struct {
		name    string
		resp    execx.FakeResponse
		wantErr string
	}{
		{"blocked", execx.FakeResponse{Stdout: []byte("BLOCKED\n")}, ""},
		{"open", execx.FakeResponse{Stdout: []byte("OPEN\n")}, "REVERSE PATH OPEN"},
		{"ssh_error", execx.FakeResponse{Err: errors.New("ssh failed")}, "reverse path check failed"},
		{"missing_ping_or_empty", execx.FakeResponse{Stdout: []byte("")}, "unexpected output"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fake := &execx.FakeRunner{
				Handler: func(call execx.Call) execx.FakeResponse {
					if call.Name == "tailscale" {
						return execx.FakeResponse{Stdout: []byte("100.64.0.10\n")}
					}
					return tc.resp
				},
			}
			app, _, _ := newTestApp(t, fake, nil)
			err := app.reversePathCheck(context.Background())
			if tc.wantErr == "" && err != nil {
				t.Fatalf("expected nil error, got %v", err)
			}
			if tc.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tc.wantErr)) {
				t.Fatalf("expected error containing %q, got %v", tc.wantErr, err)
			}
		})
	}

	// IdleWatchConfigFromEnv rejects float IDLE_SAMPLES_REQUIRED.
	if _, err := IdleWatchConfigFromEnv(func(k string) (string, bool) {
		if k == "IDLE_SAMPLES_REQUIRED" {
			return "2.5", true
		}
		return "", false
	}); err == nil {
		t.Fatal("expected error for non-integer IDLE_SAMPLES_REQUIRED")
	}
}

func TestUpAndWakeEnforceIsolationAndStopVLLMOnFail(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()
	host, port, _ := strings.Cut(strings.TrimPrefix(srv.URL, "http://"), ":")

	for _, cmd := range []string{"up", "wake"} {
		for _, tc := range []struct {
			name        string
			probe       string
			wantErr     bool
			wantStopSvc bool
		}{
			{"blocked_ok", "BLOCKED\n", false, false},
			{"open_stops_vllm", "OPEN\n", true, true},
		} {
			t.Run(cmd+"_"+tc.name, func(t *testing.T) {
				var fake *execx.FakeRunner
				fake = &execx.FakeRunner{
					Handler: func(call execx.Call) execx.FakeResponse {
						joined := strings.Join(call.Args, " ")
						switch {
						case call.Name == "tailscale" && strings.Contains(joined, "status"):
							return execx.FakeResponse{Stdout: []byte(`{"BackendState":"Running","Peer":{"p1":{"HostName":"gpu-lab","Online":true,"Tags":["tag:gpu-lab"],"TailscaleIPs":["100.64.0.9"]}}}`)}
						case call.Name == "tailscale" && strings.Contains(joined, "ip -4"):
							return execx.FakeResponse{Stdout: []byte("100.64.0.10\n")}
						case strings.Contains(joined, "instances describe"):
							if cmd == "wake" {
								return execx.FakeResponse{Err: errors.New("exit status 1"), Stderr: "ERROR: The resource 'projects/p/zones/europe-west2-a/instances/gpu-lab' was not found"}
							}
							return execx.FakeResponse{Stdout: []byte(`{"name":"gpu-lab","status":"RUNNING"}`)}
						case strings.Contains(joined, "snapshots list"):
							return execx.FakeResponse{Stdout: []byte(`[{"name":"vllm-lab-snap-1"}]`)}
						case strings.Contains(joined, "command -v ping"):
							return execx.FakeResponse{Stdout: []byte(tc.probe)}
						default:
							return execx.FakeResponse{}
						}
					},
				}
				app, _, _ := newTestApp(t, fake, map[string]string{"TS_HOST": host, "LAB_PORT": port})
				if err := os.MkdirAll(app.ConfigDir, 0o700); err != nil {
					t.Fatal(err)
				}
				const hfToken = "hf_sync_test_token_123"
				if err := os.WriteFile(app.HFTokenFile, []byte(hfToken+"\n"), 0o600); err != nil {
					t.Fatal(err)
				}
				fakeBin := filepath.Join(t.TempDir(), "gce-gpu")
				if err := os.WriteFile(fakeBin, []byte("bin"), 0o755); err != nil {
					t.Fatal(err)
				}
				app.ExecutablePath = fakeBin
				if err := app.saveState("gemma4-12b-w4a16", "SPOT"); err != nil {
					t.Fatal(err)
				}
				err := app.Execute(context.Background(), []string{cmd})
				if tc.wantErr && err == nil {
					t.Fatalf("expected error for %s/%s, got nil", cmd, tc.name)
				}
				if !tc.wantErr && err != nil {
					t.Fatalf("unexpected error for %s/%s: %v", cmd, tc.name, err)
				}
				apiKeyBytes, readErr := os.ReadFile(app.APIKeyFile)
				if readErr != nil {
					t.Fatalf("read api-key: %v", readErr)
				}
				apiKey := strings.TrimSpace(string(apiKeyBytes))

				sawStop := false
				pushIdx := -1
				restartIdx := -1
				calls := fake.SnapshotCalls()
				for i, c := range calls {
					joined := strings.Join(c.Args, " ")
					if strings.Contains(joined, apiKey) || strings.Contains(joined, hfToken) {
						t.Fatalf("secret leaked in argv for %s/%s: %s", cmd, tc.name, joined)
					}
					if strings.Contains(joined, "sudo systemctl stop vllm.service") {
						sawStop = true
					}
					if c.Method == "RunWithStdin" && strings.Contains(joined, "/etc/vllm/api.env") {
						body := string(c.Stdin)
						if strings.Contains(body, "VLLM_API_KEY="+apiKey) && strings.Contains(body, "HF_TOKEN="+hfToken) {
							pushIdx = i
						}
					}
					if strings.Contains(joined, "sudo systemctl restart vllm.service") {
						restartIdx = i
					}
				}
				if sawStop != tc.wantStopSvc {
					t.Fatalf("sawStop=%v, want %v", sawStop, tc.wantStopSvc)
				}
				if tc.wantErr {
					if pushIdx != -1 || restartIdx != -1 {
						t.Fatalf("expected no api.env push or restart on isolation failure: pushIdx=%d restartIdx=%d", pushIdx, restartIdx)
					}
				} else {
					if pushIdx == -1 || restartIdx == -1 || restartIdx <= pushIdx {
						t.Fatalf("expected pushAPIEnv before systemctl restart for %s: pushIdx=%d restartIdx=%d", cmd, pushIdx, restartIdx)
					}
				}
				if cmd == "wake" && !tc.wantErr {
					sawIdlePush := false
					for _, c := range calls {
						if strings.Contains(strings.Join(c.Args, " "), "/usr/local/bin/vllm-idle-watch") {
							sawIdlePush = true
						}
					}
					if !sawIdlePush {
						t.Fatalf("expected wake to push vllm-idle-watch binary")
					}
				}
			})
		}
	}

	// Verify offline tailnet peer fails verifyTSPeerTag.
	offlineFake := &execx.FakeRunner{
		Handler: func(call execx.Call) execx.FakeResponse {
			return execx.FakeResponse{Stdout: []byte(`{"BackendState":"Running","Peer":{"p1":{"HostName":"gpu-lab","Online":false,"Tags":["tag:gpu-lab"],"TailscaleIPs":["100.64.0.9"]}}}`)}
		},
	}
	offlineApp, _, _ := newTestApp(t, offlineFake, nil)
	if err := offlineApp.verifyTSPeerTag(context.Background()); err == nil || !strings.Contains(err.Error(), "online") {
		t.Fatalf("expected offline peer error, got %v", err)
	}
}

func TestRotateKey(t *testing.T) {
	const (
		oldKey  = "old_key_0123456789abcdef0123456789abcdef0123456789abcdef01234567"
		hfToken = "hf_rotate_secret_999"
	)

	writeInitialKey := func(t *testing.T, app *App) {
		t.Helper()
		if err := os.MkdirAll(app.ConfigDir, 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(app.APIKeyFile, []byte(oldKey), 0o600); err != nil {
			t.Fatal(err)
		}
	}

	assertKeyFileValid := func(t *testing.T, path string) string {
		t.Helper()
		info, err := os.Stat(path)
		if err != nil {
			t.Fatalf("stat %s: %v", path, err)
		}
		if info.Mode().Perm() != 0o600 {
			t.Fatalf("mode = %o, want 0600", info.Mode().Perm())
		}
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("read %s: %v", path, err)
		}
		if len(data) != 64 || strings.ContainsAny(string(data), "\r\n") || !apiKeyRe.Match(data) {
			t.Fatalf("invalid rotated key format: len=%d", len(data))
		}
		return string(data)
	}

	assertNoSecretLeaks := func(t *testing.T, calls []execx.Call, out, errBuf string, err error, secrets ...string) {
		t.Helper()
		for _, s := range secrets {
			if s == "" {
				continue
			}
			if strings.Contains(out, s) || strings.Contains(errBuf, s) || (err != nil && strings.Contains(err.Error(), s)) {
				t.Fatalf("secret leaked in output or error")
			}
			for _, c := range calls {
				if strings.Contains(strings.Join(c.Args, " "), s) {
					t.Fatalf("secret leaked in CLI argv: %s %v", c.Name, c.Args)
				}
			}
		}
	}

	t.Run("absent", func(t *testing.T) {
		fake := &execx.FakeRunner{
			Handler: func(call execx.Call) execx.FakeResponse {
				joined := strings.Join(call.Args, " ")
				switch {
				case strings.Contains(joined, "instances describe"):
					return execx.FakeResponse{Err: errors.New("exit status 1"), Stderr: "ERROR: The resource 'projects/test-project/zones/europe-west2-a/instances/gpu-lab' was not found"}
				case strings.Contains(joined, "snapshots list"):
					return execx.FakeResponse{Stdout: []byte(`[]`)}
				default:
					return execx.FakeResponse{}
				}
			},
		}
		app, out, errBuf := newTestApp(t, fake, nil)
		writeInitialKey(t, app)
		if err := app.Execute(context.Background(), []string{"rotate-key"}); err != nil {
			t.Fatalf("rotate-key absent: %v", err)
		}
		newKey := assertKeyFileValid(t, app.APIKeyFile)
		if newKey == oldKey {
			t.Fatal("expected key to change")
		}
		if !strings.Contains(errBuf.String(), "vllm-lab create") {
			t.Fatalf("expected vllm-lab create hint in stderr:\n%s", errBuf.String())
		}
		if !strings.Contains(errBuf.String(), "{file:") || !strings.Contains(errBuf.String(), "opencode reload") {
			t.Fatalf("expected OpenCode reminder in stderr:\n%s", errBuf.String())
		}
		for _, c := range fake.SnapshotCalls() {
			if strings.Contains(strings.Join(c.Args, " "), "ssh") {
				t.Fatalf("unexpected SSH call when absent: %v", c.Args)
			}
		}
		assertNoSecretLeaks(t, fake.SnapshotCalls(), out.String(), errBuf.String(), nil, oldKey, newKey)
	})

	t.Run("terminated", func(t *testing.T) {
		fake := &execx.FakeRunner{
			Handler: func(call execx.Call) execx.FakeResponse {
				joined := strings.Join(call.Args, " ")
				switch {
				case strings.Contains(joined, "instances describe"):
					return execx.FakeResponse{Stdout: []byte(`{"name":"gpu-lab","status":"TERMINATED"}`)}
				case strings.Contains(joined, "snapshots list"):
					return execx.FakeResponse{Stdout: []byte(`[]`)}
				default:
					return execx.FakeResponse{}
				}
			},
		}
		app, out, errBuf := newTestApp(t, fake, nil)
		writeInitialKey(t, app)
		if err := app.Execute(context.Background(), []string{"rotate-key"}); err != nil {
			t.Fatalf("rotate-key terminated: %v", err)
		}
		newKey := assertKeyFileValid(t, app.APIKeyFile)
		if newKey == oldKey {
			t.Fatal("expected key to change")
		}
		if !strings.Contains(errBuf.String(), "vllm-lab up") {
			t.Fatalf("expected vllm-lab up hint in stderr:\n%s", errBuf.String())
		}
		if !strings.Contains(errBuf.String(), "{file:") || !strings.Contains(errBuf.String(), "opencode reload") {
			t.Fatalf("expected OpenCode reminder in stderr:\n%s", errBuf.String())
		}
		for _, c := range fake.SnapshotCalls() {
			if strings.Contains(strings.Join(c.Args, " "), "ssh") {
				t.Fatalf("unexpected SSH call when terminated: %v", c.Args)
			}
		}
		assertNoSecretLeaks(t, fake.SnapshotCalls(), out.String(), errBuf.String(), nil, oldKey, newKey)
	})

	t.Run("running_with_snapshot_warning", func(t *testing.T) {
		var pushedKey string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/health" {
				w.WriteHeader(http.StatusOK)
				return
			}
			if r.URL.Path == "/v1/models" {
				auth := r.Header.Get("Authorization")
				if pushedKey != "" && auth == "Bearer "+pushedKey {
					w.WriteHeader(http.StatusOK)
					_, _ = w.Write([]byte(`{"data":[{"id":"gemma4-12b-w4a16"}]}`))
					return
				}
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			w.WriteHeader(http.StatusNotFound)
		}))
		defer srv.Close()
		host, port, _ := strings.Cut(strings.TrimPrefix(srv.URL, "http://"), ":")

		fake := &execx.FakeRunner{
			Handler: func(call execx.Call) execx.FakeResponse {
				joined := strings.Join(call.Args, " ")
				switch {
				case strings.Contains(joined, "instances describe"):
					return execx.FakeResponse{Stdout: []byte(`{"name":"gpu-lab","status":"RUNNING"}`)}
				case strings.Contains(joined, "snapshots list"):
					return execx.FakeResponse{Stdout: []byte(`[{"name":"vllm-lab-snap-20261220-120000"}]`)}
				case call.Method == "RunWithStdin" && strings.Contains(joined, "/etc/vllm/api.env"):
					for _, line := range strings.Split(string(call.Stdin), "\n") {
						if v, ok := strings.CutPrefix(line, "VLLM_API_KEY="); ok {
							pushedKey = v
						}
					}
					return execx.FakeResponse{}
				default:
					return execx.FakeResponse{}
				}
			},
		}
		app, out, errBuf := newTestApp(t, fake, map[string]string{"TS_HOST": host, "LAB_PORT": port})
		writeInitialKey(t, app)
		if err := os.WriteFile(app.HFTokenFile, []byte(hfToken+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := app.Execute(context.Background(), []string{"rotate-key"}); err != nil {
			t.Fatalf("rotate-key running: %v", err)
		}
		newKey := assertKeyFileValid(t, app.APIKeyFile)
		if newKey == oldKey || newKey != pushedKey {
			t.Fatalf("expected rotated local key to equal pushed key and differ from old")
		}
		if !strings.Contains(errBuf.String(), "WARN:") || !strings.Contains(errBuf.String(), "vllm-lab-snap-20261220-120000") {
			t.Fatalf("expected snapshot warning in stderr:\n%s", errBuf.String())
		}
		if !strings.Contains(errBuf.String(), "401") || !strings.Contains(errBuf.String(), "200") {
			t.Fatalf("expected 401/200 verification message in stderr:\n%s", errBuf.String())
		}
		if !strings.Contains(errBuf.String(), "{file:") || !strings.Contains(errBuf.String(), "opencode reload") {
			t.Fatalf("expected OpenCode reminder in stderr:\n%s", errBuf.String())
		}
		var sawAPIEnv, sawRestart bool
		for _, c := range fake.SnapshotCalls() {
			joined := strings.Join(c.Args, " ")
			if c.Method == "RunWithStdin" && strings.Contains(joined, "/etc/vllm/api.env") {
				sawAPIEnv = strings.Contains(string(c.Stdin), "VLLM_API_KEY="+newKey) &&
					strings.Contains(string(c.Stdin), "HF_TOKEN="+hfToken)
			}
			if strings.Contains(joined, "sudo systemctl restart vllm.service") {
				sawRestart = true
			}
		}
		if !sawAPIEnv || !sawRestart {
			t.Fatalf("expected api.env push with HF_TOKEN and restart: apiEnv=%v restart=%v", sawAPIEnv, sawRestart)
		}
		assertNoSecretLeaks(t, fake.SnapshotCalls(), out.String(), errBuf.String(), nil, oldKey, newKey, hfToken)
	})

	t.Run("running_push_failure_keeps_local_key", func(t *testing.T) {
		var pushedKey string
		fake := &execx.FakeRunner{
			Handler: func(call execx.Call) execx.FakeResponse {
				joined := strings.Join(call.Args, " ")
				switch {
				case strings.Contains(joined, "instances describe"):
					return execx.FakeResponse{Stdout: []byte(`{"name":"gpu-lab","status":"RUNNING"}`)}
				case strings.Contains(joined, "snapshots list"):
					return execx.FakeResponse{Stdout: []byte(`[]`)}
				case call.Method == "RunWithStdin" && strings.Contains(joined, "/etc/vllm/api.env"):
					for _, line := range strings.Split(string(call.Stdin), "\n") {
						if v, ok := strings.CutPrefix(line, "VLLM_API_KEY="); ok {
							pushedKey = v
						}
					}
					return execx.FakeResponse{Err: errors.New("iap ssh failed")}
				default:
					return execx.FakeResponse{}
				}
			},
		}
		app, out, errBuf := newTestApp(t, fake, nil)
		writeInitialKey(t, app)
		err := app.Execute(context.Background(), []string{"rotate-key"})
		if err == nil || !strings.Contains(err.Error(), "local key unchanged") {
			t.Fatalf("expected push failure error keeping local key, got %v", err)
		}
		got, _ := os.ReadFile(app.APIKeyFile)
		if string(got) != oldKey {
			t.Fatal("local api-key was modified despite push failure")
		}
		for _, c := range fake.SnapshotCalls() {
			if strings.Contains(strings.Join(c.Args, " "), "systemctl restart") {
				t.Fatal("should not restart vllm.service on push failure")
			}
		}
		assertNoSecretLeaks(t, fake.SnapshotCalls(), out.String(), errBuf.String(), err, oldKey, pushedKey)
	})

	t.Run("running_local_write_failure_rolls_back_remote", func(t *testing.T) {
		if os.Geteuid() == 0 {
			t.Skip("chmod 0500 does not prevent writes as root")
		}
		var pushedKeys []string
		fake := &execx.FakeRunner{
			Handler: func(call execx.Call) execx.FakeResponse {
				joined := strings.Join(call.Args, " ")
				switch {
				case strings.Contains(joined, "instances describe"):
					return execx.FakeResponse{Stdout: []byte(`{"name":"gpu-lab","status":"RUNNING"}`)}
				case strings.Contains(joined, "snapshots list"):
					return execx.FakeResponse{Stdout: []byte(`[]`)}
				case call.Method == "RunWithStdin" && strings.Contains(joined, "/etc/vllm/api.env"):
					for _, line := range strings.Split(string(call.Stdin), "\n") {
						if v, ok := strings.CutPrefix(line, "VLLM_API_KEY="); ok {
							pushedKeys = append(pushedKeys, v)
						}
					}
					return execx.FakeResponse{}
				case strings.Contains(joined, "systemctl restart"):
					return execx.FakeResponse{Err: errors.New("unexpected restart after local write failure")}
				default:
					return execx.FakeResponse{}
				}
			},
		}
		app, out, errBuf := newTestApp(t, fake, nil)
		writeInitialKey(t, app)
		if err := os.Chmod(app.ConfigDir, 0o500); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = os.Chmod(app.ConfigDir, 0o700) })

		err := app.Execute(context.Background(), []string{"rotate-key"})
		if err == nil || !strings.Contains(err.Error(), "rolled back remote") {
			t.Fatalf("expected rollback error, got %v", err)
		}
		if len(pushedKeys) != 2 || pushedKeys[0] == oldKey || pushedKeys[1] != oldKey {
			t.Fatalf("expected [newKey, oldKey] pushes, got %d pushes (rollback match=%v)", len(pushedKeys), len(pushedKeys) == 2 && pushedKeys[1] == oldKey)
		}
		got, _ := os.ReadFile(app.APIKeyFile)
		if string(got) != oldKey {
			t.Fatal("local api-key should remain unchanged")
		}
		for _, c := range fake.SnapshotCalls() {
			if strings.Contains(strings.Join(c.Args, " "), "systemctl restart") {
				t.Fatal("should not restart vllm.service after local write failure")
			}
		}
		secrets := append([]string{oldKey}, pushedKeys...)
		assertNoSecretLeaks(t, fake.SnapshotCalls(), out.String(), errBuf.String(), err, secrets...)
	})

	t.Run("running_verify_failure_no_secret_leak", func(t *testing.T) {
		var pushedKey string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			// Intentionally return 200 even for old key to trigger auth verification failure.
			w.WriteHeader(http.StatusOK)
		}))
		defer srv.Close()
		host, port, _ := strings.Cut(strings.TrimPrefix(srv.URL, "http://"), ":")

		fake := &execx.FakeRunner{
			Handler: func(call execx.Call) execx.FakeResponse {
				joined := strings.Join(call.Args, " ")
				switch {
				case strings.Contains(joined, "instances describe"):
					return execx.FakeResponse{Stdout: []byte(`{"name":"gpu-lab","status":"RUNNING"}`)}
				case strings.Contains(joined, "snapshots list"):
					return execx.FakeResponse{Stdout: []byte(`[]`)}
				case call.Method == "RunWithStdin" && strings.Contains(joined, "/etc/vllm/api.env"):
					for _, line := range strings.Split(string(call.Stdin), "\n") {
						if v, ok := strings.CutPrefix(line, "VLLM_API_KEY="); ok {
							pushedKey = v
						}
					}
					return execx.FakeResponse{}
				default:
					return execx.FakeResponse{}
				}
			},
		}
		app, out, errBuf := newTestApp(t, fake, map[string]string{"TS_HOST": host, "LAB_PORT": port})
		writeInitialKey(t, app)
		err := app.Execute(context.Background(), []string{"rotate-key"})
		if err == nil || !strings.Contains(err.Error(), "401") {
			t.Fatalf("expected HTTP 401 verification error, got %v", err)
		}
		assertNoSecretLeaks(t, fake.SnapshotCalls(), out.String(), errBuf.String(), err, oldKey, pushedKey)
	})
}

func TestSaveAndLoadDiskGB(t *testing.T) {
	app, _, _ := newTestApp(t, &execx.FakeRunner{}, nil)
	app.DiskGB = 220
	if err := app.saveState("gemma4-12b-w4a16", "SPOT"); err != nil {
		t.Fatal(err)
	}
	reloaded, err := NewApp(Options{
		Runner: &execx.FakeRunner{},
		Getenv: func(k string) string {
			if k == "VLLM_LAB_CONFIG_DIR" {
				return app.ConfigDir
			}
			return ""
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if reloaded.DiskGB != 220 {
		t.Fatalf("reloaded DiskGB=%d, want 220", reloaded.DiskGB)
	}
}
