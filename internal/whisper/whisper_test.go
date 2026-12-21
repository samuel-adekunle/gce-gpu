package whisper

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/samuel-adekunle/gce-gpu/internal/execx"
	"github.com/samuel-adekunle/gce-gpu/internal/gce"
)

func mockStorytellerServer(t *testing.T) (*httptest.Server, func() map[string]any) {
	t.Helper()
	var mu sync.Mutex
	settings := map[string]any{
		"transcriptionEngine": "whisper.cpp",
		"openAiBaseUrl":       nil,
		"openAiApiKey":        nil,
		"openAiModelName":     nil,
		"parallelTranscribes": 1,
		"maxTrackLength":      2,
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/api/v2/token":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"access_token":"tok-123"}`))
		case r.Method == http.MethodGet && r.URL.Path == "/api/v2/settings":
			mu.Lock()
			defer mu.Unlock()
			_ = json.NewEncoder(w).Encode(settings)
		case r.Method == http.MethodPut && r.URL.Path == "/api/v2/settings":
			mu.Lock()
			defer mu.Unlock()
			var next map[string]any
			if err := json.NewDecoder(r.Body).Decode(&next); err != nil {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			settings = next
			w.WriteHeader(http.StatusNoContent)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)
	return srv, func() map[string]any {
		mu.Lock()
		defer mu.Unlock()
		cp := make(map[string]any, len(settings))
		for k, v := range settings {
			cp[k] = v
		}
		return cp
	}
}

func newTestWhisperApp(t *testing.T, fake *execx.FakeRunner, stURL string) (*App, *bytes.Buffer, *bytes.Buffer) {
	t.Helper()
	cfgDir := filepath.Join(t.TempDir(), "storyteller")
	if err := os.MkdirAll(cfgDir, 0o700); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}
	if err := os.WriteFile(filepath.Join(cfgDir, "credentials.json"), []byte(`{"usernameOrEmail":"sam","password":"pw"}`), 0o600); err != nil {
		t.Fatalf("WriteFile creds: %v", err)
	}
	var out, errBuf bytes.Buffer
	app, err := NewApp(Options{
		Runner: fake,
		Stdout: &out,
		Stderr: &errBuf,
		Getenv: func(k string) string {
			switch k {
			case "STORYTELLER_CONFIG_DIR":
				return cfgDir
			case "STORYTELLER_URL":
				return stURL
			case "GCLOUD":
				return "/usr/bin/gcloud"
			case "PROJECT_ID":
				return "test-project"
			default:
				return ""
			}
		},
		Sleep:        func(time.Duration) {},
		SkipBinCheck: true,
	})
	if err != nil {
		t.Fatalf("NewApp: %v", err)
	}
	app.TunnelPIDFile = filepath.Join(t.TempDir(), "whisper-gpu-tunnel.pid")
	return app, &out, &errBuf
}

func TestWhisperProjectResolution(t *testing.T) {
	fake := &execx.FakeRunner{
		Handler: func(call execx.Call) execx.FakeResponse {
			if strings.Join(call.Args, " ") == "config get-value project --quiet" {
				return execx.FakeResponse{Stdout: []byte("whisper-proj\n")}
			}
			return execx.FakeResponse{}
		},
	}
	var out, errBuf bytes.Buffer
	app, err := NewApp(Options{
		Runner: fake,
		Stdout: &out,
		Stderr: &errBuf,
		Getenv: func(k string) string {
			if k == "GCLOUD" {
				return "gcloud"
			}
			return ""
		},
		SkipBinCheck: true,
	})
	if err != nil {
		t.Fatalf("NewApp: %v", err)
	}
	if err := app.Execute(context.Background(), []string{"help"}); err != nil {
		t.Fatalf("help failed: %v", err)
	}
	if !strings.Contains(out.String(), "GCP_PROJECT") {
		t.Fatalf("help missing GCP_PROJECT:\n%s", out.String())
	}
	if err := app.ensureProject(context.Background()); err != nil {
		t.Fatalf("ensureProject failed: %v", err)
	}
	if app.ProjectID != "whisper-proj" || app.GCE.ProjectID != "whisper-proj" {
		t.Fatalf("resolved project mismatch: app=%q gce=%q", app.ProjectID, app.GCE.ProjectID)
	}
}

func TestModelDownloadURL(t *testing.T) {
	url, err := ModelDownloadURL("large-v3-turbo")
	if err != nil {
		t.Fatalf("ModelDownloadURL: %v", err)
	}
	want := "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin"
	if url != want {
		t.Fatalf("url = %q, want %q", url, want)
	}
	for _, bad := range []string{"", "../base", "base.en;id", "foo/bar"} {
		if _, err := ModelDownloadURL(bad); err == nil {
			t.Fatalf("expected error for model %q", bad)
		}
	}
}

func TestUpZoneFailoverStdinSecretsAndStorytellerUpdate(t *testing.T) {
	srv, getSettings := mockStorytellerServer(t)
	fake := &execx.FakeRunner{
		Handler: func(call execx.Call) execx.FakeResponse {
			joined := strings.Join(call.Args, " ")
			switch {
			case strings.Contains(joined, "instances list"):
				return execx.FakeResponse{Stdout: []byte(`[]`)}
			case strings.Contains(joined, "instances create") && strings.Contains(joined, "g2-standard-4"):
				return execx.FakeResponse{
					Err:    errors.New("exit status 1"),
					Stderr: "ZONE_RESOURCE_POOL_EXHAUSTED",
				}
			case call.Name == "podman" && strings.Contains(joined, "getent hosts"):
				return execx.FakeResponse{Stdout: []byte("10.88.0.1 host.containers.internal\n")}
			case call.Name == "systemctl" && strings.Contains(joined, "is-active"):
				return execx.FakeResponse{Err: errors.New("inactive")}
			default:
				return execx.FakeResponse{}
			}
		},
	}

	app, stdout, _ := newTestWhisperApp(t, fake, srv.URL)
	fakeBin := filepath.Join(t.TempDir(), "gce-gpu")
	fakeBinBytes := []byte("fake-whisper-serve-binary")
	if err := os.WriteFile(fakeBin, fakeBinBytes, 0o755); err != nil {
		t.Fatalf("WriteFile fakeBin: %v", err)
	}
	app.ExecutablePath = fakeBin
	if err := app.Execute(context.Background(), []string{"up", "--spot", "--model", "base.en"}); err != nil {
		t.Fatalf("up failed: %v", err)
	}

	keyBytes, err := os.ReadFile(app.KeyFile)
	if err != nil {
		t.Fatalf("read key file: %v", err)
	}
	apiKey := strings.TrimSpace(string(keyBytes))

	var sawT4Create, sawServeBinStdin, sawSecretStdin, sawDockerSetup, sawTunnelStart bool
	for _, c := range fake.SnapshotCalls() {
		joined := strings.Join(c.Args, " ")
		if strings.Contains(joined, apiKey) {
			t.Fatalf("whisper API key leaked into argv: %s %v", c.Name, c.Args)
		}
		if strings.Contains(joined, "instances create") && strings.Contains(joined, "nvidia-tesla-t4") {
			sawT4Create = strings.Contains(joined, "--max-run-duration=4h")
		}
		if c.Method == "RunWithStdin" && strings.Contains(joined, "/tmp/whisper-app/whisper-serve") {
			sawServeBinStdin = bytes.Equal(c.Stdin, fakeBinBytes) && strings.Contains(joined, "chmod 0755")
		}
		if c.Method == "RunWithStdin" && strings.Contains(joined, "/tmp/whisper-app/api.env") {
			sawSecretStdin = strings.Contains(string(c.Stdin), "WHISPER_API_KEY="+apiKey)
		}
		if strings.Contains(joined, "ghcr.io/ggml-org/whisper.cpp:main-cuda") &&
			strings.Contains(joined, "mkdir -p /tmp/whisper-app/models") &&
			strings.Contains(joined, "-v /tmp/whisper-app/models:/work") &&
			strings.Contains(joined, "--entrypoint whisper-server ghcr.io/ggml-org/whisper.cpp:main-cuda -m /work/'ggml-base.en.bin'") &&
			!strings.Contains(joined, "-v /tmp/whisper-app:/work") &&
			strings.Contains(joined, "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin") &&
			strings.Contains(joined, "/tmp/whisper-app/whisper-serve --host 127.0.0.1 --port 8080 --upstream http://127.0.0.1:8081") {
			sawDockerSetup = true
		}
		if c.Name == "systemd-run" && strings.Contains(joined, "10.88.0.1:8090:127.0.0.1:8080") {
			sawTunnelStart = strings.Contains(joined, "--quiet")
		}
	}
	if !sawT4Create || !sawServeBinStdin || !sawSecretStdin || !sawDockerSetup || !sawTunnelStart {
		t.Fatalf("missing expected operations: t4=%v serveBin=%v secret=%v docker=%v tunnel=%v",
			sawT4Create, sawServeBinStdin, sawSecretStdin, sawDockerSetup, sawTunnelStart)
	}

	stateInfo, err := os.Stat(app.StateFile)
	if err != nil {
		t.Fatalf("stat state file: %v", err)
	}
	if stateInfo.Mode().Perm() != 0o600 {
		t.Fatalf("state mode = %o, want 0600", stateInfo.Mode().Perm())
	}
	state, err := gce.LoadState(app.StateFile)
	if err != nil {
		t.Fatalf("LoadState: %v", err)
	}
	if state["STATE_GPU"] != "T4" || state["STATE_PROVISIONING"] != "SPOT" || state["STATE_BIND_IP"] != "10.88.0.1" {
		t.Fatalf("unexpected state: %+v", state)
	}

	st := getSettings()
	if st["transcriptionEngine"] != "openai-cloud" || st["openAiModelName"] != "base.en" || st["openAiApiKey"] != apiKey {
		t.Fatalf("unexpected Storyteller settings after up: %+v", st)
	}
	if !strings.Contains(stdout.String(), "READY:") {
		t.Fatalf("expected READY output, got:\n%s", stdout.String())
	}
}

func TestUpRejectsUnsafeModelName(t *testing.T) {
	srv, _ := mockStorytellerServer(t)
	app, _, _ := newTestWhisperApp(t, &execx.FakeRunner{}, srv.URL)
	if err := app.Execute(context.Background(), []string{"up", "--model", "base.en;id"}); err == nil {
		t.Fatal("expected invalid model name error")
	}
}

func TestStatusRedactsKeyAndDownCleansUp(t *testing.T) {
	srv, getSettings := mockStorytellerServer(t)
	fake := &execx.FakeRunner{
		Handler: func(call execx.Call) execx.FakeResponse {
			joined := strings.Join(call.Args, " ")
			switch {
			case strings.Contains(joined, "instances list"):
				return execx.FakeResponse{Stdout: []byte(`[]`)}
			case strings.Contains(joined, "disks list"):
				return execx.FakeResponse{Stdout: []byte(`[]`)}
			default:
				return execx.FakeResponse{}
			}
		},
	}

	app, stdout, _ := newTestWhisperApp(t, fake, srv.URL)
	if err := os.WriteFile(app.KeyFile, []byte("secret-whisper-key"), 0o600); err != nil {
		t.Fatalf("WriteFile key: %v", err)
	}
	if _, err := app.storytellerSettingsUpdate(context.Background(), "up", "base.en"); err != nil {
		t.Fatalf("seed storyteller up: %v", err)
	}
	if err := app.saveState("europe-west2-a", "base.en", "L4", "STANDARD", "10.88.0.1"); err != nil {
		t.Fatalf("saveState: %v", err)
	}

	if err := app.Execute(context.Background(), []string{"status"}); err != nil {
		t.Fatalf("status: %v", err)
	}
	if strings.Contains(stdout.String(), "secret-whisper-key") {
		t.Fatalf("status leaked openAiApiKey: %s", stdout.String())
	}

	if err := app.Execute(context.Background(), []string{"down"}); err != nil {
		t.Fatalf("down: %v", err)
	}
	st := getSettings()
	if st["transcriptionEngine"] != "whisper.cpp" || st["openAiApiKey"] != nil {
		t.Fatalf("expected storyteller restored to whisper.cpp, got %+v", st)
	}
	if _, err := os.Stat(app.StateFile); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected state file removed on down, err=%v", err)
	}
}

func TestDownErrorsPreserveStateAndUpValidatesBeforeCreate(t *testing.T) {
	srv, _ := mockStorytellerServer(t)

	// Invalid ports fail before any VM creation attempt.
	var createCalls int
	fakeUp := &execx.FakeRunner{
		Handler: func(call execx.Call) execx.FakeResponse {
			if strings.Contains(strings.Join(call.Args, " "), "instances create") {
				createCalls++
			}
			return execx.FakeResponse{}
		},
	}
	appUp, _, _ := newTestWhisperApp(t, fakeUp, srv.URL)
	appUp.TunnelPort = "not-a-port"
	if err := appUp.Execute(context.Background(), []string{"up"}); err == nil {
		t.Fatal("expected invalid TUNNEL_PORT error")
	}
	if createCalls != 0 {
		t.Fatalf("expected 0 VM create calls, got %d", createCalls)
	}

	// Missing Storyteller credentials fail before VM creation.
	appCreds, _, _ := newTestWhisperApp(t, fakeUp, srv.URL)
	_ = os.Remove(appCreds.CredsFile)
	if err := appCreds.Execute(context.Background(), []string{"up"}); err == nil {
		t.Fatal("expected missing credentials error")
	}
	if createCalls != 0 {
		t.Fatalf("expected 0 VM create calls with missing creds, got %d", createCalls)
	}

	// podman containerHostIP failure aborts before VM creation.
	fakePodman := &execx.FakeRunner{
		Handler: func(call execx.Call) execx.FakeResponse {
			joined := strings.Join(call.Args, " ")
			if call.Name == "podman" {
				return execx.FakeResponse{Err: errors.New("container stopped")}
			}
			if strings.Contains(joined, "instances create") {
				createCalls++
			}
			return execx.FakeResponse{}
		},
	}
	appPodman, _, _ := newTestWhisperApp(t, fakePodman, srv.URL)
	if err := appPodman.Execute(context.Background(), []string{"up"}); err == nil {
		t.Fatal("expected containerHostIP error before VM create")
	}
	if createCalls != 0 {
		t.Fatalf("expected 0 VM create calls when storyteller container down, got %d", createCalls)
	}

	// down keeps state file and does NOT print $0 standing cost when delete or list fails.
	fakeDown := &execx.FakeRunner{
		Handler: func(call execx.Call) execx.FakeResponse {
			joined := strings.Join(call.Args, " ")
			switch {
			case strings.Contains(joined, "instances delete"):
				return execx.FakeResponse{Err: errors.New("exit status 1"), Stderr: "PERMISSION_DENIED"}
			case strings.Contains(joined, "instances list"):
				return execx.FakeResponse{Stdout: []byte(`[{"name":"whisper-l4","zone":"projects/p/zones/europe-west2-a"}]`)}
			case strings.Contains(joined, "disks list"):
				return execx.FakeResponse{Stdout: []byte(`[]`)}
			case call.Name == "systemctl" && strings.Contains(joined, "show"):
				return execx.FakeResponse{Stdout: []byte("activating\n")}
			default:
				return execx.FakeResponse{}
			}
		},
	}
	appDown, stdoutDown, _ := newTestWhisperApp(t, fakeDown, srv.URL)
	if err := appDown.saveState("europe-west2-a", "base.en", "L4", "STANDARD", "10.88.0.1"); err != nil {
		t.Fatal(err)
	}
	err := appDown.Execute(context.Background(), []string{"down"})
	if err == nil {
		t.Fatal("expected down to return error when delete fails")
	}
	if strings.Contains(stdoutDown.String(), "$0 standing cost") {
		t.Fatalf("down falsely printed $0 standing cost: %s", stdoutDown.String())
	}
	if _, serr := os.Stat(appDown.StateFile); serr != nil {
		t.Fatalf("expected state file preserved after failed down, got %v", serr)
	}
	var stoppedTunnel bool
	for _, c := range fakeDown.SnapshotCalls() {
		if c.Name == "systemctl" && strings.Contains(strings.Join(c.Args, " "), "stop whisper-gpu-tunnel.service") {
			stoppedTunnel = true
		}
	}
	if !stoppedTunnel {
		t.Fatal("expected stopTunnel to stop unit even in activating state")
	}

	// down falls back to findExistingZone if STATE_ZONE missed, and errors if ListDisks fails.
	var deletedZones []string
	fakeFallback := &execx.FakeRunner{
		Handler: func(call execx.Call) execx.FakeResponse {
			joined := strings.Join(call.Args, " ")
			switch {
			case strings.Contains(joined, "instances delete") && strings.Contains(joined, "europe-west2-a"):
				deletedZones = append(deletedZones, "europe-west2-a")
				return execx.FakeResponse{Err: errors.New("exit status 1"), Stderr: "ERROR: The resource 'projects/test-project/zones/europe-west2-a/instances/whisper-l4' was not found"}
			case strings.Contains(joined, "instances delete") && strings.Contains(joined, "europe-west4-b"):
				deletedZones = append(deletedZones, "europe-west4-b")
				return execx.FakeResponse{}
			case strings.Contains(joined, "instances list"):
				if len(deletedZones) < 2 {
					return execx.FakeResponse{Stdout: []byte(`[{"name":"whisper-l4","zone":"projects/p/zones/europe-west4-b"}]`)}
				}
				return execx.FakeResponse{Stdout: []byte(`[]`)}
			case strings.Contains(joined, "disks list"):
				return execx.FakeResponse{Err: errors.New("gcloud disks timeout")}
			default:
				return execx.FakeResponse{}
			}
		},
	}
	appFB, _, _ := newTestWhisperApp(t, fakeFallback, srv.URL)
	if err := appFB.saveState("europe-west2-a", "base.en", "L4", "STANDARD", "10.88.0.1"); err != nil {
		t.Fatal(err)
	}
	if err := appFB.Execute(context.Background(), []string{"down"}); err == nil || !strings.Contains(err.Error(), "verify disk removal") {
		t.Fatalf("expected verify disk removal error, got %v", err)
	}
	if len(deletedZones) != 2 || deletedZones[1] != "europe-west4-b" {
		t.Fatalf("expected fallback delete in europe-west4-b, got %v", deletedZones)
	}
	if _, serr := os.Stat(appFB.StateFile); serr != nil {
		t.Fatalf("expected state file preserved when disks list errors, got %v", serr)
	}
}
