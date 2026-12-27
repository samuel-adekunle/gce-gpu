package vllm

import (
	"archive/tar"
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/samuel-adekunle/gce-gpu/internal/execx"
	"github.com/samuel-adekunle/gce-gpu/internal/gce"
)

const (
	snapshotPrefix = "vllm-lab-snap"
	networkTag     = gce.DefaultNetworkTag
	tsTag          = "tag:gpu-lab"
	keepalivePath  = "/run/vllm-idle-watch.keepalive"
	remoteBundle   = "/tmp/vllm-lab-bootstrap"
	defaultModelID = "gemma4-12b-w4a16"
)

var (
	modelKeyRe    = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]*$`)
	apiKeyRe      = regexp.MustCompile(`^[A-Za-z0-9_-]+$`)
	hfTokenRe     = regexp.MustCompile(`^[A-Za-z0-9_-]+$`)
	durationRe    = regexp.MustCompile(`^[1-9][0-9]*[smhd]$`)
	digitsOnlyRe  = regexp.MustCompile(`^[0-9]+$`)
	positiveIntRe = regexp.MustCompile(`^[1-9][0-9]*$`)
)

// ModelPreset holds the metadata parsed from an embedded templates/models/<key>.env file.
type ModelPreset struct {
	Key          string
	Model        string
	ServedName   string
	MinGPUs      int
	ChatTemplate string
	Raw          []byte
}

// App encapsulates vllm-lab configuration and injectable dependencies.
type App struct {
	ConfigDir       string
	StateFile       string
	APIKeyFile      string
	TSAuthKeyFile   string
	HFTokenFile     string
	TSAPIKeyFile    string
	ProjectID       string
	Zone            string
	VMName          string
	MachineType     string
	DiskGB          int
	MaxRunDuration  string
	ImageFamily     string
	ImageProject    string
	GcloudBin       string
	VLLMImageTag    string
	TSHost          string
	LabPort         string
	DefaultModel    string
	StateModel      string
	StateProv       string
	TSAPIBaseURL    string
	ExecutablePath  string
	Runner          execx.Runner
	GCE             *gce.Client
	HTTPClient      *http.Client
	Stdout          io.Writer
	Stderr          io.Writer
	Stdin           io.Reader
	Getenv          func(string) string
	Sleep           func(time.Duration)
	Now             func() time.Time
	PromptSecret    func(prompt string) (string, error)
	IsInteractive   func() bool
	SkipBinCheck    bool
	Templates       fs.FS
}

// Options configures NewApp with optional overrides for tests.
type Options struct {
	Runner        execx.Runner
	HTTPClient    *http.Client
	Stdout        io.Writer
	Stderr        io.Writer
	Stdin         io.Reader
	Getenv        func(string) string
	Sleep         func(time.Duration)
	Now           func() time.Time
	PromptSecret  func(prompt string) (string, error)
	IsInteractive func() bool
	SkipBinCheck   bool
	ExecutablePath string
}

// NewApp constructs a vllm-lab App populated from environment variables and state.env.
func NewApp(opts Options) (*App, error) {
	getenv := opts.Getenv
	if getenv == nil {
		getenv = os.Getenv
	}
	home, _ := os.UserHomeDir()
	configDir := envOr(getenv, "VLLM_LAB_CONFIG_DIR", filepath.Join(home, ".config", "vllm-lab"))
	stateFile := filepath.Join(configDir, "state.env")
	state, err := gce.LoadState(stateFile)
	if err != nil {
		return nil, fmt.Errorf("load %s: %w", stateFile, err)
	}
	stateZone := state["ZONE"]
	stateMachine := state["MACHINE_TYPE"]
	stateModel := state["MODEL"]
	stateProv := state["PROVISIONING"]

	vmName := envOr(getenv, "VM_NAME", "gpu-lab")
	projectID := firstNonEmpty(strings.TrimSpace(getenv("PROJECT_ID")), strings.TrimSpace(getenv("GCP_PROJECT")))
	zone := envOr(getenv, "ZONE", firstNonEmpty(stateZone, "europe-west2-a"))
	machineType := envOr(getenv, "MACHINE_TYPE", firstNonEmpty(stateMachine, "g2-standard-4"))
	defaultModel := envOr(getenv, "DEFAULT_MODEL", firstNonEmpty(stateModel, defaultModelID))
	runner := opts.Runner
	if runner == nil {
		runner = execx.NewOSRunner()
	}
	gcloudBin := strings.TrimSpace(getenv("GCLOUD"))
	if gcloudBin == "" {
		if found, err := gce.ResolveGcloudBin(runner, getenv); err == nil {
			gcloudBin = found
		} else {
			gcloudBin = "gcloud"
		}
	}
	diskGB := 150
	if raw := firstNonEmpty(getenv("DISK_GB"), state["DISK_GB"]); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil {
			return nil, fmt.Errorf("invalid DISK_GB %q: %w", raw, err)
		}
		diskGB = v
	}
	stdout := opts.Stdout
	if stdout == nil {
		stdout = os.Stdout
	}
	stderr := opts.Stderr
	if stderr == nil {
		stderr = os.Stderr
	}
	stdin := opts.Stdin
	if stdin == nil {
		stdin = os.Stdin
	}
	httpClient := opts.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{Timeout: 30 * time.Second}
	}
	sleepFn := opts.Sleep
	if sleepFn == nil {
		sleepFn = time.Sleep
	}
	nowFn := opts.Now
	if nowFn == nil {
		nowFn = time.Now
	}
	isInteractive := opts.IsInteractive
	if isInteractive == nil {
		isInteractive = stdinIsTTY
	}

	gceClient := gce.NewClient(runner, gcloudBin, projectID)
	gceClient.Sleep = sleepFn

	return &App{
		ConfigDir:      configDir,
		StateFile:      stateFile,
		APIKeyFile:     filepath.Join(configDir, "api-key"),
		TSAuthKeyFile:  filepath.Join(configDir, "ts-authkey"),
		HFTokenFile:    filepath.Join(configDir, "hf-token"),
		TSAPIKeyFile:   filepath.Join(configDir, "ts-api-key"),
		ProjectID:      projectID,
		Zone:           zone,
		VMName:         vmName,
		MachineType:    machineType,
		DiskGB:         diskGB,
		MaxRunDuration: envOr(getenv, "MAX_RUN_DURATION", "auto"),
		ImageFamily:    envOr(getenv, "IMAGE_FAMILY", gce.DefaultImageFamily),
		ImageProject:   envOr(getenv, "IMAGE_PROJECT", gce.DefaultImageProject),
		GcloudBin:      gcloudBin,
		VLLMImageTag:   envOr(getenv, "VLLM_IMAGE_TAG", "v0.35.0"),
		TSHost:         envOr(getenv, "TS_HOST", vmName),
		LabPort:        envOr(getenv, "LAB_PORT", "8000"),
		DefaultModel:   defaultModel,
		StateModel:     stateModel,
		StateProv:      stateProv,
		TSAPIBaseURL:   "https://api.tailscale.com",
		Runner:         runner,
		GCE:            gceClient,
		HTTPClient:     httpClient,
		Stdout:         stdout,
		Stderr:         stderr,
		Stdin:          stdin,
		Getenv:         getenv,
		Sleep:          sleepFn,
		Now:            nowFn,
		PromptSecret:   opts.PromptSecret,
		IsInteractive:  isInteractive,
		SkipBinCheck:   opts.SkipBinCheck,
		ExecutablePath: opts.ExecutablePath,
		Templates:      TemplatesFS,
	}, nil
}

// Run executes the vllm-lab CLI using default OS dependencies.
func Run(ctx context.Context, args []string, opts Options) int {
	app, err := NewApp(opts)
	if err != nil {
		stderr := opts.Stderr
		if stderr == nil {
			stderr = os.Stderr
		}
		fmt.Fprintf(stderr, "ERROR: %v\n", err)
		return 1
	}
	if err := app.Execute(ctx, args); err != nil {
		fmt.Fprintf(app.Stderr, "ERROR: %v\n", err)
		return 1
	}
	return 0
}

func envOr(getenv func(string) string, key, fallback string) string {
	if v := getenv(key); v != "" {
		return v
	}
	return fallback
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}

func stdinIsTTY() bool {
	info, err := os.Stdin.Stat()
	if err != nil {
		return false
	}
	return (info.Mode() & os.ModeCharDevice) != 0
}

func (a *App) infof(format string, args ...any) {
	fmt.Fprintf(a.Stderr, "==> "+format+"\n", args...)
}

func (a *App) warnf(format string, args ...any) {
	fmt.Fprintf(a.Stderr, "WARN: "+format+"\n", args...)
}

func (a *App) sleep(d time.Duration) {
	if a.Sleep != nil {
		a.Sleep(d)
		return
	}
	time.Sleep(d)
}

func (a *App) now() time.Time {
	if a.Now != nil {
		return a.Now()
	}
	return time.Now()
}

func (a *App) ensureProject(ctx context.Context) error {
	if strings.TrimSpace(a.ProjectID) != "" {
		a.GCE.ProjectID = a.ProjectID
		return nil
	}
	gcloudBin := a.GcloudBin
	if resolved, err := gce.ResolveGcloudBin(a.Runner, a.Getenv); err == nil {
		gcloudBin = resolved
		a.GcloudBin = resolved
		a.GCE.GcloudBin = resolved
	}
	projectID, err := gce.ResolveProjectID(ctx, a.Runner, gcloudBin, a.Getenv)
	if err != nil {
		return err
	}
	a.ProjectID = projectID
	a.GCE.ProjectID = projectID
	return nil
}

func (a *App) requireBins() error {
	if a.SkipBinCheck {
		return nil
	}
	resolved, err := gce.ResolveGcloudBin(a.Runner, a.Getenv)
	if err != nil {
		return err
	}
	a.GcloudBin = resolved
	a.GCE.GcloudBin = resolved
	for _, bin := range []string{"tailscale"} {
		if _, err := a.Runner.LookPath(bin); err != nil {
			return fmt.Errorf("'%s' is required on this host", bin)
		}
	}
	return nil
}

func (a *App) saveState(model, provisioning string) error {
	if model == "" {
		model = a.DefaultModel
	}
	if provisioning == "" {
		provisioning = firstNonEmpty(a.StateProv, "STANDARD")
	}
	return gce.SaveState(a.StateFile, []string{"ZONE", "MACHINE_TYPE", "DISK_GB", "MODEL", "PROVISIONING"}, map[string]string{
		"ZONE":         a.Zone,
		"MACHINE_TYPE": a.MachineType,
		"DISK_GB":      strconv.Itoa(a.DiskGB),
		"MODEL":        model,
		"PROVISIONING": provisioning,
	})
}

func gpusForMachine(machine string) (int, error) {
	switch machine {
	case "g2-standard-4", "g2-standard-8", "g2-standard-12", "g2-standard-16", "g2-standard-32":
		return 1, nil
	case "g2-standard-24":
		return 2, nil
	case "g2-standard-48":
		return 4, nil
	case "g2-standard-96":
		return 8, nil
	default:
		return 0, fmt.Errorf("unsupported machine type '%s' (expected a g2-standard-* shape)", machine)
	}
}

func validateDuration(d string) error {
	if d == "auto" || d == "none" || durationRe.MatchString(d) {
		return nil
	}
	return fmt.Errorf("invalid duration '%s' (examples: 30m, 4h, 1d, none, auto)", d)
}

func (a *App) resolveMaxRunDuration(provisioning string) string {
	if a.MaxRunDuration == "auto" {
		if provisioning == "SPOT" {
			return "4h"
		}
		return "none"
	}
	return a.MaxRunDuration
}

// ModelKeys returns the sorted list of embedded model preset keys.
func (a *App) ModelKeys() []string {
	entries, err := fs.ReadDir(a.Templates, "templates/models")
	if err != nil {
		return nil
	}
	var keys []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".env") {
			keys = append(keys, strings.TrimSuffix(e.Name(), ".env"))
		}
	}
	sort.Strings(keys)
	return keys
}

// LoadModelPreset loads and validates an embedded model preset.
func (a *App) LoadModelPreset(key string) (*ModelPreset, error) {
	if !modelKeyRe.MatchString(key) {
		return nil, fmt.Errorf("unknown model '%s' (have: %s)", key, strings.Join(a.ModelKeys(), "|"))
	}
	raw, err := fs.ReadFile(a.Templates, path.Join("templates", "models", key+".env"))
	if err != nil {
		return nil, fmt.Errorf("unknown model '%s' (have: %s)", key, strings.Join(a.ModelKeys(), "|"))
	}
	preset, err := ParseModelPreset(key, raw)
	if err != nil {
		return nil, err
	}
	return preset, nil
}

// ParseModelPreset extracts scalar metadata from a model preset env file.
func ParseModelPreset(key string, raw []byte) (*ModelPreset, error) {
	preset := &ModelPreset{
		Key:     key,
		MinGPUs: 1,
		Raw:     raw,
	}
	for _, line := range strings.Split(string(raw), "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		if strings.HasPrefix(trimmed, "VLLM_ARGS=(") {
			break
		}
		k, v, ok := strings.Cut(trimmed, "=")
		if !ok {
			continue
		}
		v = strings.TrimSpace(v)
		if len(v) >= 2 && ((v[0] == '"' && v[len(v)-1] == '"') || (v[0] == '\'' && v[len(v)-1] == '\'')) {
			v = v[1 : len(v)-1]
		}
		switch strings.TrimSpace(k) {
		case "MODEL_KEY":
			preset.Key = v
		case "MODEL":
			preset.Model = v
		case "SERVED_NAME":
			preset.ServedName = v
		case "CHAT_TEMPLATE":
			preset.ChatTemplate = v
		case "MIN_GPUS":
			if v != "" {
				n, err := strconv.Atoi(v)
				if err != nil || n < 1 {
					return nil, fmt.Errorf("invalid MIN_GPUS %q in model preset %s", v, key)
				}
				preset.MinGPUs = n
			}
		}
	}
	return preset, nil
}

func (a *App) ensureAPIKey() (string, error) {
	key, created, err := gce.EnsureKeyFile(a.APIKeyFile, 48)
	if err != nil {
		return "", err
	}
	if created {
		a.infof("generating %s", a.APIKeyFile)
	}
	if len(key) < 32 || !apiKeyRe.MatchString(key) {
		return "", fmt.Errorf("%s must hold >=32 chars of [A-Za-z0-9_-] with no newline", a.APIKeyFile)
	}
	return key, nil
}

func (a *App) readTSAuthKey() (string, error) {
	key := strings.TrimSpace(a.Getenv("TS_AUTH_KEY"))
	if key == "" {
		data, err := os.ReadFile(a.TSAuthKeyFile)
		if err == nil {
			key = strings.TrimRight(string(data), "\r\n")
		}
	}
	if key == "" && a.IsInteractive() {
		prompt := fmt.Sprintf("Tailscale auth key for %s (input hidden): ", tsTag)
		var err error
		if a.PromptSecret != nil {
			key, err = a.PromptSecret(prompt)
		} else {
			key, err = readSecretFromTTY(prompt, a.Stderr)
		}
		if err != nil {
			return "", err
		}
		key = strings.TrimRight(key, "\r\n")
	}
	if !tsKeyRe.MatchString(key) {
		return "", fmt.Errorf("no valid Tailscale auth key (set TS_AUTH_KEY, write %s, or run interactively)", a.TSAuthKeyFile)
	}
	return key, nil
}

func readSecretFromTTY(prompt string, out io.Writer) (string, error) {
	tty, err := os.OpenFile("/dev/tty", os.O_RDWR, 0)
	if err != nil {
		return "", err
	}
	defer func() { _ = tty.Close() }()
	fmt.Fprint(out, prompt)
	defer fmt.Fprintln(out)
	sttyOff := exec.Command("stty", "-echo")
	sttyOff.Stdin = tty
	if err := sttyOff.Run(); err == nil {
		defer func() {
			sttyOn := exec.Command("stty", "echo")
			sttyOn.Stdin = tty
			_ = sttyOn.Run()
		}()
	}
	line, err := bufio.NewReader(tty).ReadString('\n')
	if err != nil && !errors.Is(err, io.EOF) {
		return "", err
	}
	return strings.TrimRight(line, "\r\n"), nil
}

func (a *App) buildBundleTarGz() ([]byte, error) {
	var buf bytes.Buffer
	gw := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gw)
	err := fs.WalkDir(a.Templates, "templates", func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel := strings.TrimPrefix(p, "templates")
		rel = strings.TrimPrefix(rel, "/")
		if rel == "" {
			return nil
		}
		tarName := "./" + rel
		if d.IsDir() {
			return tw.WriteHeader(&tar.Header{
				Name:     tarName + "/",
				Typeflag: tar.TypeDir,
				Mode:     0o755,
			})
		}
		data, err := fs.ReadFile(a.Templates, p)
		if err != nil {
			return err
		}
		mode := int64(0o644)
		if strings.HasSuffix(rel, ".sh") {
			mode = 0o755
		}
		if err := tw.WriteHeader(&tar.Header{
			Name:     tarName,
			Typeflag: tar.TypeReg,
			Mode:     mode,
			Size:     int64(len(data)),
		}); err != nil {
			return err
		}
		_, err = tw.Write(data)
		return err
	})
	if err != nil {
		_ = tw.Close()
		_ = gw.Close()
		return nil, err
	}
	if err := tw.Close(); err != nil {
		_ = gw.Close()
		return nil, err
	}
	if err := gw.Close(); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func (a *App) pushBundle(ctx context.Context) error {
	a.infof("copying templates to %s:%s", a.VMName, remoteBundle)
	tgz, err := a.buildBundleTarGz()
	if err != nil {
		return fmt.Errorf("build embedded template bundle: %w", err)
	}
	cmd := fmt.Sprintf("rm -rf %s && mkdir -p %s && tar -xzf - -C %s", remoteBundle, remoteBundle, remoteBundle)
	return a.GCE.SSHStdin(ctx, a.VMName, a.Zone, bytes.NewReader(tgz), cmd)
}

func (a *App) pushIdleWatchBinary(ctx context.Context) error {
	execPath := a.ExecutablePath
	if execPath == "" {
		var err error
		execPath, err = os.Executable()
		if err != nil {
			return fmt.Errorf("resolve executable path: %w", err)
		}
	}
	bin, err := os.ReadFile(execPath)
	if err != nil {
		return fmt.Errorf("read executable %s: %w", execPath, err)
	}
	a.infof("uploading /usr/local/bin/vllm-idle-watch (0755) over IAP SSH")
	return a.GCE.WriteRemoteFile(ctx, a.VMName, a.Zone, "/usr/local/bin/vllm-idle-watch", bin, gce.RemoteFileOpts{
		UseSudo: true,
		Mode:    "0755",
		Atomic:  true,
	})
}

func (a *App) pushAPIEnv(ctx context.Context, apiKey string) error {
	var hfToken string
	if data, err := os.ReadFile(a.HFTokenFile); err == nil {
		hfToken = strings.TrimRight(string(data), "\r\n")
		if hfToken != "" && !hfTokenRe.MatchString(hfToken) {
			return fmt.Errorf("%s has unexpected characters", a.HFTokenFile)
		}
	}
	a.infof("writing /etc/vllm/api.env (0600) over IAP SSH")
	var content strings.Builder
	fmt.Fprintf(&content, "VLLM_API_KEY=%s\n", apiKey)
	if hfToken != "" {
		fmt.Fprintf(&content, "HF_TOKEN=%s\n", hfToken)
	}
	return a.GCE.WriteRemoteFile(ctx, a.VMName, a.Zone, "/etc/vllm/api.env", []byte(content.String()), gce.RemoteFileOpts{
		UseSudo: true,
		Mode:    "0600",
		Atomic:  true,
	})
}

func (a *App) healthURL() string {
	return fmt.Sprintf("http://%s:%s/health", a.TSHost, a.LabPort)
}

func (a *App) checkHealth(ctx context.Context) bool {
	reqCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, a.healthURL(), nil)
	if err != nil {
		return false
	}
	resp, err := a.HTTPClient.Do(req)
	if err != nil {
		return false
	}
	_ = resp.Body.Close()
	return resp.StatusCode >= 200 && resp.StatusCode < 300
}

func (a *App) waitForHealth(ctx context.Context, timeout time.Duration) error {
	start := a.now()
	a.infof("waiting up to %d min for %s", int(timeout.Minutes()), a.healthURL())
	for {
		if a.checkHealth(ctx) {
			a.infof("vLLM healthy after %d s", int(a.now().Sub(start).Seconds()))
			return nil
		}
		elapsed := a.now().Sub(start)
		if elapsed > timeout {
			a.warnf("health check over Tailscale timed out; probing loopback on the VM over IAP")
			if err := a.GCE.SSH(ctx, a.VMName, a.Zone, "curl -fsS --max-time 5 -o /dev/null http://127.0.0.1:8000/health"); err == nil {
				return fmt.Errorf("vLLM is healthy on the VM but unreachable over Tailscale: check the tailnet ACL (tag:server -> %s:8000) and MagicDNS name '%s'", tsTag, a.TSHost)
			}
			return fmt.Errorf("vLLM never became healthy; inspect with: vllm-lab ssh -- sudo journalctl -u vllm -n 200 --no-pager")
		}
		if int(elapsed.Seconds())%60 < 6 {
			status, err := a.GCE.InstanceStatus(ctx, a.VMName, a.Zone)
			if err != nil {
				return err
			}
			if status != "RUNNING" {
				return fmt.Errorf("%s is %s while waiting for vLLM (watchdog or max-run-duration may have stopped it)", a.VMName, status)
			}
		}
		a.sleep(5 * time.Second)
	}
}

func (a *App) setKeepalive(ctx context.Context, seconds int) error {
	cmd := fmt.Sprintf("echo $(( $(date +%%s) + %d )) | sudo tee %s >/dev/null", seconds, keepalivePath)
	return a.GCE.SSH(ctx, a.VMName, a.Zone, cmd)
}

func (a *App) clearKeepalive(ctx context.Context) {
	if err := a.GCE.SSH(ctx, a.VMName, a.Zone, "sudo rm -f "+keepalivePath); err != nil {
		a.warnf("could not clear %s", keepalivePath)
	}
}

func (a *App) printKVLines(ctx context.Context) {
	out, err := a.GCE.SSHOutput(ctx, a.VMName, a.Zone, "sudo journalctl -u vllm.service -b --no-pager -o cat | grep -E 'Model loading took|GPU KV cache size|Maximum concurrency' | tail -n 6")
	if err != nil {
		a.warnf("could not read vLLM startup lines from the journal")
		return
	}
	if s := strings.TrimSpace(string(out)); s != "" {
		fmt.Fprintln(a.Stdout, s)
	}
}

func (a *App) startVLLMAndReport(ctx context.Context, timeout time.Duration) error {
	if err := a.setKeepalive(ctx, 5400); err != nil {
		return err
	}
	if err := a.GCE.SSH(ctx, a.VMName, a.Zone, "sudo systemctl restart vllm.service"); err != nil {
		return err
	}
	if err := a.waitForHealth(ctx, timeout); err != nil {
		return err
	}
	a.clearKeepalive(ctx)
	a.printKVLines(ctx)
	return nil
}

func (a *App) displayAPIKeyPath() string {
	home, _ := os.UserHomeDir()
	displayKey := a.APIKeyFile
	if home != "" && strings.HasPrefix(displayKey, home) {
		displayKey = "~" + strings.TrimPrefix(displayKey, home)
	}
	return displayKey
}

func (a *App) probeModelsStatus(ctx context.Context, bearerKey string) (int, error) {
	reqCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	url := fmt.Sprintf("http://%s:%s/v1/models", a.TSHost, a.LabPort)
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, url, nil)
	if err != nil {
		return 0, fmt.Errorf("build /v1/models request: %w", err)
	}
	req.Header.Set("Authorization", "Bearer "+bearerKey)
	resp, err := a.HTTPClient.Do(req)
	if err != nil {
		return 0, fmt.Errorf("request %s failed: %w", url, err)
	}
	_ = resp.Body.Close()
	return resp.StatusCode, nil
}

func (a *App) openCodeHint(served string) {
	fmt.Fprintf(a.Stderr, "\nOpenCode: providers.vllm.settings.baseURL = http://%s:%s/v1\n", a.TSHost, a.LabPort)
	fmt.Fprintf(a.Stderr, "          apiKey = {file:%s}\n", a.displayAPIKeyPath())
	fmt.Fprintf(a.Stderr, "          run:  opencode run --model vllm/%s \"...\"\n", served)
	fmt.Fprintln(a.Stderr, "Stop for the night with 'vllm-lab down'; tear down on Sunday with 'vllm-lab destroy'.")
}

func (a *App) requireInstance(ctx context.Context) (string, error) {
	status, err := a.GCE.InstanceStatus(ctx, a.VMName, a.Zone)
	if err != nil {
		return "", err
	}
	if status == "ABSENT" {
		return "", fmt.Errorf("%s does not exist in %s (run 'vllm-lab create' or 'vllm-lab wake')", a.VMName, a.Zone)
	}
	return status, nil
}

func (a *App) servedNameRemote(ctx context.Context) string {
	out, err := a.GCE.SSHOutput(ctx, a.VMName, a.Zone, `. /etc/vllm/model.env && printf '%s' "$SERVED_NAME"`)
	if err != nil || len(bytes.TrimSpace(out)) == 0 {
		return "<served-name>"
	}
	return strings.TrimSpace(string(out))
}

func (a *App) latestSnapshot(ctx context.Context) (string, error) {
	snaps, err := a.GCE.ListSnapshots(ctx, fmt.Sprintf("name~^%s-", snapshotPrefix))
	if err != nil {
		return "", err
	}
	if len(snaps) == 0 {
		return "", nil
	}
	return snaps[0].Name, nil
}

// Execute dispatches a vllm-lab subcommand.
func (a *App) Execute(ctx context.Context, args []string) error {
	cmd := "help"
	var rest []string
	if len(args) > 0 {
		cmd = args[0]
		rest = args[1:]
	}
	switch cmd {
	case "create":
		if err := a.ensureProject(ctx); err != nil {
			return err
		}
		return a.cmdCreate(ctx, rest)
	case "up":
		if err := a.ensureProject(ctx); err != nil {
			return err
		}
		return a.cmdUp(ctx, rest)
	case "down":
		if err := a.ensureProject(ctx); err != nil {
			return err
		}
		return a.cmdDown(ctx, rest)
	case "switch":
		if err := a.ensureProject(ctx); err != nil {
			return err
		}
		return a.cmdSwitch(ctx, rest)
	case "sleep":
		if err := a.ensureProject(ctx); err != nil {
			return err
		}
		return a.cmdSleep(ctx, rest)
	case "wake":
		if err := a.ensureProject(ctx); err != nil {
			return err
		}
		return a.cmdWake(ctx, rest)
	case "destroy":
		if err := a.ensureProject(ctx); err != nil {
			return err
		}
		return a.cmdDestroy(ctx, rest)
	case "rotate-key":
		if err := a.ensureProject(ctx); err != nil {
			return err
		}
		return a.cmdRotateKey(ctx, rest)
	case "status":
		if err := a.ensureProject(ctx); err != nil {
			return err
		}
		return a.cmdStatus(ctx, rest)
	case "ssh":
		if err := a.ensureProject(ctx); err != nil {
			return err
		}
		return a.cmdSSH(ctx, rest)
	case "metrics":
		return a.cmdMetrics(ctx, rest)
	case "bench":
		if err := a.ensureProject(ctx); err != nil {
			return err
		}
		return a.cmdBench(ctx, rest)
	case "quotas":
		if err := a.ensureProject(ctx); err != nil {
			return err
		}
		return a.cmdQuotas(ctx, rest)
	case "help", "-h", "--help":
		a.printUsage(a.Stdout)
		return nil
	default:
		a.printUsage(a.Stderr)
		return fmt.Errorf("unknown command '%s'", cmd)
	}
}

func (a *App) cmdCreate(ctx context.Context, args []string) error {
	provisioning := "STANDARD"
	model := a.DefaultModel
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--spot":
			provisioning = "SPOT"
		case "--on-demand":
			provisioning = "STANDARD"
		case "--model":
			if i+1 >= len(args) {
				return errors.New("--model needs a value")
			}
			i++
			model = args[i]
		case "--machine":
			if i+1 >= len(args) {
				return errors.New("--machine needs a value")
			}
			i++
			a.MachineType = args[i]
		case "--zone":
			if i+1 >= len(args) {
				return errors.New("--zone needs a value")
			}
			i++
			a.Zone = args[i]
		case "--disk-gb":
			if i+1 >= len(args) {
				return errors.New("--disk-gb needs a value")
			}
			i++
			if !digitsOnlyRe.MatchString(args[i]) {
				return errors.New("--disk-gb must be an integer >= 100")
			}
			n, _ := strconv.Atoi(args[i])
			a.DiskGB = n
		case "--max-run-duration":
			if i+1 >= len(args) {
				return errors.New("--max-run-duration needs a value")
			}
			i++
			a.MaxRunDuration = args[i]
		default:
			return fmt.Errorf("create: unknown option '%s'", args[i])
		}
	}
	if a.DiskGB < 100 {
		return errors.New("--disk-gb must be an integer >= 100")
	}
	if err := validateDuration(a.MaxRunDuration); err != nil {
		return err
	}
	preset, err := a.LoadModelPreset(model)
	if err != nil {
		return err
	}
	gpus, err := gpusForMachine(a.MachineType)
	if err != nil {
		return err
	}
	if gpus < preset.MinGPUs {
		return fmt.Errorf("model '%s' needs %d GPU(s); %s has %d", model, preset.MinGPUs, a.MachineType, gpus)
	}
	if err := a.requireBins(); err != nil {
		return err
	}
	existing, err := a.GCE.InstanceStatus(ctx, a.VMName, a.Zone)
	if err != nil {
		return err
	}
	if existing != "ABSENT" {
		return fmt.Errorf("%s already exists in %s (%s); use 'vllm-lab up' or 'vllm-lab destroy'", a.VMName, a.Zone, existing)
	}
	if err := a.localTSPreflight(ctx); err != nil {
		return err
	}
	apiKey, err := a.ensureAPIKey()
	if err != nil {
		return err
	}
	authKey, err := a.readTSAuthKey()
	if err != nil {
		return err
	}

	effectiveMRD := a.resolveMaxRunDuration(provisioning)
	a.infof("creating %s: %s (%dx L4), %s, %d GiB pd-balanced, %s, max run %s",
		a.VMName, a.MachineType, gpus, provisioning, a.DiskGB, a.Zone, effectiveMRD)
	if err := a.GCE.CreateInstance(ctx, gce.CreateSpec{
		VMName:            a.VMName,
		Zone:              a.Zone,
		MachineType:       a.MachineType,
		ProvisioningModel: provisioning,
		MaxRunDuration:    effectiveMRD,
		NetworkTag:        networkTag,
		Labels:            "vllm-lab=1",
		ImageFamily:       a.ImageFamily,
		ImageProject:      a.ImageProject,
		BootDiskSizeGB:    a.DiskGB,
	}); err != nil {
		return err
	}
	if err := a.saveState(model, provisioning); err != nil {
		return err
	}
	if err := a.GCE.WaitForSSH(ctx, a.VMName, a.Zone, 60, 5*time.Second); err != nil {
		return err
	}
	if err := a.setKeepalive(ctx, 5400); err != nil {
		return err
	}
	if err := a.pushBundle(ctx); err != nil {
		return err
	}
	if err := a.pushIdleWatchBinary(ctx); err != nil {
		return err
	}
	a.infof("running bootstrap (driver check, Docker, NVIDIA toolkit, Tailscale, image pin)")
	bootstrapCmd := fmt.Sprintf("sudo bash %s/bootstrap.sh --model %s --gpus %d --image-tag %s && rm -rf %s",
		remoteBundle, gce.ShellQuote(model), gpus, gce.ShellQuote(a.VLLMImageTag), remoteBundle)
	if err := a.GCE.SSH(ctx, a.VMName, a.Zone, bootstrapCmd); err != nil {
		return err
	}
	if err := a.pushAPIEnv(ctx, apiKey); err != nil {
		return err
	}
	if err := a.tailscaleJoin(ctx, authKey); err != nil {
		return err
	}
	if err := a.enforceIsolation(ctx, false); err != nil {
		return err
	}
	a.infof("starting vLLM; the first start downloads the weights")
	if err := a.startVLLMAndReport(ctx, 2700*time.Second); err != nil {
		return err
	}
	a.openCodeHint(preset.ServedName)
	return nil
}

func (a *App) enforceIsolation(ctx context.Context, stopVLLMOnFail bool) error {
	if err := a.verifyTSPeerTag(ctx); err != nil {
		if stopVLLMOnFail {
			if serr := a.GCE.SSH(ctx, a.VMName, a.Zone, "sudo systemctl stop vllm.service"); serr != nil {
				return fmt.Errorf("%w (additionally failed to stop vllm.service: %v)", err, serr)
			}
		}
		return err
	}
	if err := a.reversePathCheck(ctx); err != nil {
		if stopVLLMOnFail {
			if serr := a.GCE.SSH(ctx, a.VMName, a.Zone, "sudo systemctl stop vllm.service"); serr != nil {
				return fmt.Errorf("%w (additionally failed to stop vllm.service: %v)", err, serr)
			}
		}
		return err
	}
	return nil
}

func (a *App) cmdUp(ctx context.Context, args []string) error {
	if len(args) != 0 {
		return errors.New("up takes no arguments")
	}
	if err := a.requireBins(); err != nil {
		return err
	}
	status, err := a.requireInstance(ctx)
	if err != nil {
		return err
	}
	apiKey, err := a.ensureAPIKey()
	if err != nil {
		return err
	}
	switch status {
	case "RUNNING":
		a.infof("%s is already running", a.VMName)
	case "TERMINATED", "STOPPED", "SUSPENDED":
		a.infof("starting %s in %s", a.VMName, a.Zone)
		if err := a.GCE.StartInstance(ctx, a.VMName, a.Zone); err != nil {
			return fmt.Errorf("start failed; if the zone is out of L4 capacity, run 'vllm-lab sleep' then 'vllm-lab wake --zone <other-zone>': %w", err)
		}
	default:
		return fmt.Errorf("%s is %s; wait for it to settle", a.VMName, status)
	}
	if err := a.GCE.WaitForSSH(ctx, a.VMName, a.Zone, 60, 5*time.Second); err != nil {
		return err
	}
	if err := a.enforceIsolation(ctx, true); err != nil {
		return err
	}
	if err := a.pushAPIEnv(ctx, apiKey); err != nil {
		return err
	}
	if err := a.GCE.SSH(ctx, a.VMName, a.Zone, "sudo systemctl restart vllm.service"); err != nil {
		return err
	}
	if err := a.waitForHealth(ctx, 900*time.Second); err != nil {
		return err
	}
	if err := a.pushIdleWatchBinary(ctx); err != nil {
		return err
	}
	a.printKVLines(ctx)
	a.openCodeHint(a.servedNameRemote(ctx))
	return nil
}

func (a *App) cmdDown(ctx context.Context, args []string) error {
	if len(args) != 0 {
		return errors.New("down takes no arguments")
	}
	if err := a.requireBins(); err != nil {
		return err
	}
	status, err := a.requireInstance(ctx)
	if err != nil {
		return err
	}
	if status == "TERMINATED" || status == "STOPPED" {
		a.infof("%s is already stopped", a.VMName)
		return nil
	}
	a.infof("stopping %s (disk kept; only storage bills while stopped)", a.VMName)
	return a.GCE.StopInstance(ctx, a.VMName, a.Zone)
}

func (a *App) cmdSwitch(ctx context.Context, args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: vllm-lab switch <%s> [-- <extra vllm flags>]", strings.Join(a.ModelKeys(), "|"))
	}
	model := args[0]
	var extra []string
	if len(args) > 1 {
		if args[1] != "--" {
			return errors.New("extra vLLM flags must follow '--'")
		}
		extra = args[2:]
	}
	for _, arg := range extra {
		if arg == "--api-key" || strings.HasPrefix(arg, "--api-key=") {
			return errors.New("--api-key is injected from /etc/vllm/api.env; do not pass it")
		}
		if arg == "--host" || strings.HasPrefix(arg, "--host=") || arg == "--port" || strings.HasPrefix(arg, "--port=") {
			return fmt.Errorf("%s is fixed by vllm-run", arg)
		}
	}
	if err := a.requireBins(); err != nil {
		return err
	}
	status, err := a.requireInstance(ctx)
	if err != nil {
		return err
	}
	if status != "RUNNING" {
		return fmt.Errorf("%s is %s, not running (run 'vllm-lab up')", a.VMName, status)
	}
	preset, err := a.LoadModelPreset(model)
	if err != nil {
		return err
	}
	quotedExtra := gce.ShellJoin(extra)
	if quotedExtra != "" {
		a.infof("switching to %s with extra flags: %s", preset.ServedName, quotedExtra)
	} else {
		a.infof("switching to %s", preset.ServedName)
	}
	var payload bytes.Buffer
	payload.Write(preset.Raw)
	if len(preset.Raw) > 0 && preset.Raw[len(preset.Raw)-1] != '\n' {
		payload.WriteByte('\n')
	}
	fmt.Fprintf(&payload, "VLLM_EXTRA_ARGS=(%s)\n", quotedExtra)
	cmd := "sudo sh -c 'set -e; umask 022; trap \"rm -f /etc/vllm/model.env.new\" EXIT; cat > /etc/vllm/model.env.new && /usr/local/lib/vllm-lab/vllm-run check-model /etc/vllm/model.env.new && mv -f /etc/vllm/model.env.new /etc/vllm/model.env'"
	if err := a.GCE.SSHStdin(ctx, a.VMName, a.Zone, &payload, cmd); err != nil {
		return err
	}
	if err := a.saveState(model, ""); err != nil {
		return err
	}
	if err := a.startVLLMAndReport(ctx, 1800*time.Second); err != nil {
		return err
	}
	a.openCodeHint(preset.ServedName)
	return nil
}

func (a *App) cmdSleep(ctx context.Context, args []string) error {
	if len(args) != 0 {
		return errors.New("sleep takes no arguments")
	}
	if err := a.requireBins(); err != nil {
		return err
	}
	status, err := a.requireInstance(ctx)
	if err != nil {
		return err
	}
	if status != "TERMINATED" && status != "STOPPED" {
		a.infof("stopping %s before snapshotting", a.VMName)
		if err := a.GCE.StopInstance(ctx, a.VMName, a.Zone); err != nil {
			return err
		}
	}
	snap := fmt.Sprintf("%s-%s", snapshotPrefix, a.now().UTC().Format("20060102-150405"))
	region := gce.RegionOf(a.Zone)
	a.infof("snapshotting boot disk %s to %s (regional storage in %s)", a.VMName, snap, region)
	if err := a.GCE.CreateSnapshot(ctx, snap, a.VMName, a.Zone, region, "vllm-lab=1"); err != nil {
		return err
	}
	snaps, err := a.GCE.ListSnapshots(ctx, fmt.Sprintf("name~^%s-", snapshotPrefix))
	if err != nil {
		return err
	}
	for _, old := range snaps {
		if old.Name == "" || old.Name == snap {
			continue
		}
		a.infof("deleting older snapshot %s", old.Name)
		if err := a.GCE.DeleteSnapshot(ctx, old.Name); err != nil {
			return err
		}
	}
	a.infof("deleting %s and its disk; restore with 'vllm-lab wake'", a.VMName)
	return a.GCE.DeleteInstance(ctx, a.VMName, a.Zone, true)
}

func (a *App) cmdWake(ctx context.Context, args []string) error {
	provisioning := firstNonEmpty(a.StateProv, "STANDARD")
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--spot":
			provisioning = "SPOT"
		case "--on-demand":
			provisioning = "STANDARD"
		case "--zone":
			if i+1 >= len(args) {
				return errors.New("--zone needs a value")
			}
			i++
			a.Zone = args[i]
		case "--max-run-duration":
			if i+1 >= len(args) {
				return errors.New("--max-run-duration needs a value")
			}
			i++
			a.MaxRunDuration = args[i]
		default:
			return fmt.Errorf("wake: unknown option '%s'", args[i])
		}
	}
	if err := validateDuration(a.MaxRunDuration); err != nil {
		return err
	}
	if err := a.requireBins(); err != nil {
		return err
	}
	existing, err := a.GCE.InstanceStatus(ctx, a.VMName, a.Zone)
	if err != nil {
		return err
	}
	if existing != "ABSENT" {
		return fmt.Errorf("%s already exists in %s (%s); use 'vllm-lab up'", a.VMName, a.Zone, existing)
	}
	snap, err := a.latestSnapshot(ctx)
	if err != nil {
		return err
	}
	if snap == "" {
		return fmt.Errorf("no %s-* snapshot found; use 'vllm-lab create'", snapshotPrefix)
	}
	apiKey, err := a.ensureAPIKey()
	if err != nil {
		return err
	}
	a.infof("restoring disk %s from %s in %s", a.VMName, snap, a.Zone)
	if err := a.GCE.CreateDiskFromSnapshot(ctx, a.VMName, a.Zone, snap, "pd-balanced", a.DiskGB, "vllm-lab=1"); err != nil {
		return err
	}
	a.infof("creating %s (%s, %s) from the restored disk", a.VMName, a.MachineType, provisioning)
	if err := a.GCE.CreateInstance(ctx, gce.CreateSpec{
		VMName:            a.VMName,
		Zone:              a.Zone,
		MachineType:       a.MachineType,
		ProvisioningModel: provisioning,
		MaxRunDuration:    a.resolveMaxRunDuration(provisioning),
		NetworkTag:        networkTag,
		Labels:            "vllm-lab=1",
		BootDiskName:      a.VMName,
	}); err != nil {
		a.warnf("instance create failed; the restored disk %s still exists in %s (delete it or retry wake)", a.VMName, a.Zone)
		return err
	}
	if err := a.saveState(a.StateModel, provisioning); err != nil {
		return err
	}
	if err := a.GCE.WaitForSSH(ctx, a.VMName, a.Zone, 60, 5*time.Second); err != nil {
		return err
	}
	if err := a.enforceIsolation(ctx, true); err != nil {
		return err
	}
	if err := a.pushAPIEnv(ctx, apiKey); err != nil {
		return err
	}
	if err := a.GCE.SSH(ctx, a.VMName, a.Zone, "sudo systemctl restart vllm.service"); err != nil {
		return err
	}
	if err := a.waitForHealth(ctx, 1200*time.Second); err != nil {
		return err
	}
	if err := a.pushIdleWatchBinary(ctx); err != nil {
		return err
	}
	a.printKVLines(ctx)
	a.openCodeHint(a.servedNameRemote(ctx))
	return nil
}

func (a *App) cmdDestroy(ctx context.Context, args []string) error {
	yes := false
	for _, arg := range args {
		switch arg {
		case "--yes", "-y":
			yes = true
		default:
			return fmt.Errorf("destroy: unknown option '%s'", arg)
		}
	}
	if err := a.requireBins(); err != nil {
		return err
	}
	if !yes {
		if !a.IsInteractive() {
			return errors.New("destroy needs --yes when not run interactively")
		}
		fmt.Fprintf(a.Stderr, "Type '%s' to delete the VM, its disk and all %s-* snapshots: ", a.VMName, snapshotPrefix)
		line, err := bufio.NewReader(a.Stdin).ReadString('\n')
		if err != nil && !errors.Is(err, io.EOF) {
			return err
		}
		if strings.TrimSpace(line) != a.VMName {
			return errors.New("aborted")
		}
	}
	status, err := a.GCE.InstanceStatus(ctx, a.VMName, a.Zone)
	if err != nil {
		return err
	}
	if status == "RUNNING" {
		a.infof("logging %s out of the tailnet", a.VMName)
		if err := a.GCE.SSH(ctx, a.VMName, a.Zone, "sudo tailscale logout"); err != nil {
			a.warnf("tailscale logout failed; the device will be removed via the API or flagged below")
		}
	}
	if status != "ABSENT" {
		a.infof("deleting instance %s and attached disks", a.VMName)
		if err := a.GCE.DeleteInstance(ctx, a.VMName, a.Zone, true); err != nil {
			return err
		}
	}
	disks, err := a.GCE.ListDisks(ctx, fmt.Sprintf("name=%s AND zone:%s", a.VMName, a.Zone))
	if err != nil {
		return err
	}
	for _, d := range disks {
		if d.Name == "" {
			continue
		}
		a.infof("deleting leftover disk %s", d.Name)
		if err := a.GCE.DeleteDisk(ctx, d.Name, a.Zone); err != nil {
			return err
		}
	}
	snaps, err := a.GCE.ListSnapshots(ctx, fmt.Sprintf("name~^%s-", snapshotPrefix))
	if err != nil {
		return err
	}
	for _, s := range snaps {
		if s.Name == "" {
			continue
		}
		a.infof("deleting snapshot %s", s.Name)
		if err := a.GCE.DeleteSnapshot(ctx, s.Name); err != nil {
			return err
		}
	}

	leftInstances, err := a.GCE.ListInstances(ctx, "name="+a.VMName)
	if err != nil {
		return err
	}
	leftDisks, err := a.GCE.ListDisks(ctx, "name="+a.VMName)
	if err != nil {
		return err
	}
	leftSnaps, err := a.GCE.ListSnapshots(ctx, fmt.Sprintf("name~^%s-", snapshotPrefix))
	if err != nil {
		return err
	}
	var leftover []string
	if len(leftInstances) > 0 {
		parts := make([]string, len(leftInstances))
		for i, inst := range leftInstances {
			parts[i] = inst.Name + " " + inst.ShortZone()
		}
		leftover = append(leftover, "instance(s): "+strings.Join(parts, "; "))
	}
	if len(leftDisks) > 0 {
		parts := make([]string, len(leftDisks))
		for i, d := range leftDisks {
			parts[i] = d.Name + " " + d.ShortZone()
		}
		leftover = append(leftover, "disk(s): "+strings.Join(parts, "; "))
	}
	if len(leftSnaps) > 0 {
		parts := make([]string, len(leftSnaps))
		for i, s := range leftSnaps {
			parts[i] = s.Name
		}
		leftover = append(leftover, "snapshot(s): "+strings.Join(parts, "; "))
	}
	tsClean := a.deleteTSDevice(ctx)
	if len(leftover) > 0 {
		return fmt.Errorf("destroy incomplete; still billing in %s: %s", a.ProjectID, strings.Join(leftover, " "))
	}
	a.infof("destroyed: list calls confirm no %s instance, %s disk or %s-* snapshot in %s ($0/mo standing cost)",
		a.VMName, a.VMName, snapshotPrefix, a.ProjectID)
	if !tsClean {
		a.warnf("the next 'vllm-lab create' will refuse to run until the stale tailnet device is removed")
	}
	return nil
}

func (a *App) cmdRotateKey(ctx context.Context, args []string) error {
	if len(args) != 0 {
		return errors.New("rotate-key takes no arguments")
	}
	if err := a.requireBins(); err != nil {
		return err
	}
	status, err := a.GCE.InstanceStatus(ctx, a.VMName, a.Zone)
	if err != nil {
		return err
	}
	snaps, err := a.GCE.ListSnapshots(ctx, fmt.Sprintf("name~^%s", snapshotPrefix))
	if err != nil {
		return err
	}
	if len(snaps) > 0 {
		names := make([]string, len(snaps))
		for i, s := range snaps {
			names[i] = s.Name
		}
		a.warnf("existing snapshot(s) [%s] still contain the pre-rotation /etc/vllm/api.env on disk; 'vllm-lab wake' will resync /etc/vllm/api.env on boot, or remove old snapshots with 'vllm-lab destroy'", strings.Join(names, ", "))
	}

	newKey, err := gce.GenerateKey(48)
	if err != nil {
		return err
	}
	if len(newKey) != 64 || !apiKeyRe.MatchString(newKey) {
		return errors.New("generated API key failed format check")
	}
	displayKey := a.displayAPIKeyPath()
	remind := func() {
		a.infof("OpenCode reads {file:%s} dynamically; run 'opencode reload' if a session cached the previous key", displayKey)
	}

	switch status {
	case "ABSENT":
		if err := gce.WriteKeyFile(a.APIKeyFile, newKey); err != nil {
			return err
		}
		if len(snaps) > 0 {
			a.infof("rotated %s; %s is absent (sleeping on snapshot %s) -- the next 'vllm-lab wake' or 'vllm-lab create' will push /etc/vllm/api.env", displayKey, a.VMName, snaps[0].Name)
		} else {
			a.infof("rotated %s; %s is absent -- the next 'vllm-lab create' will push /etc/vllm/api.env", displayKey, a.VMName)
		}
		remind()
		return nil
	case "TERMINATED", "STOPPED", "SUSPENDED":
		if err := gce.WriteKeyFile(a.APIKeyFile, newKey); err != nil {
			return err
		}
		a.infof("rotated %s; %s is %s -- the next 'vllm-lab up' will push /etc/vllm/api.env", displayKey, a.VMName, status)
		remind()
		return nil
	case "RUNNING":
		var oldKey string
		data, err := os.ReadFile(a.APIKeyFile)
		if err == nil {
			oldKey = strings.TrimRight(string(data), "\r\n")
		} else if !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("read current %s: %w", a.APIKeyFile, err)
		}
		for oldKey != "" && newKey == oldKey {
			newKey, err = gce.GenerateKey(48)
			if err != nil {
				return err
			}
		}
		if err := a.pushAPIEnv(ctx, newKey); err != nil {
			return fmt.Errorf("push new /etc/vllm/api.env (local key unchanged): %w", err)
		}
		if err := gce.WriteKeyFile(a.APIKeyFile, newKey); err != nil {
			if oldKey != "" {
				if rbErr := a.pushAPIEnv(ctx, oldKey); rbErr != nil {
					return fmt.Errorf("failed writing %s AND failed rolling back remote /etc/vllm/api.env (remote has new key; fix permissions and re-run 'vllm-lab rotate-key'): write=%v; rollback=%v", a.APIKeyFile, err, rbErr)
				}
				return fmt.Errorf("failed writing %s (rolled back remote /etc/vllm/api.env): %w", a.APIKeyFile, err)
			}
			return fmt.Errorf("failed writing %s after updating remote /etc/vllm/api.env (fix permissions and re-run 'vllm-lab rotate-key'): %w", a.APIKeyFile, err)
		}
		if err := a.GCE.SSH(ctx, a.VMName, a.Zone, "sudo systemctl restart vllm.service"); err != nil {
			return fmt.Errorf("local %s and remote /etc/vllm/api.env updated, but restarting vllm.service failed (run 'vllm-lab ssh -- sudo systemctl restart vllm.service'): %w", displayKey, err)
		}
		if err := a.waitForHealth(ctx, 900*time.Second); err != nil {
			return fmt.Errorf("local %s and remote /etc/vllm/api.env updated, but vLLM did not become healthy: %w", displayKey, err)
		}
		if oldKey != "" {
			oldCode, err := a.probeModelsStatus(ctx, oldKey)
			if err != nil {
				return fmt.Errorf("verify old key rejected on /v1/models: %w", err)
			}
			if oldCode != http.StatusUnauthorized {
				return fmt.Errorf("old key expected HTTP 401 on /v1/models, got %d", oldCode)
			}
		}
		newCode, err := a.probeModelsStatus(ctx, newKey)
		if err != nil {
			return fmt.Errorf("verify new key accepted on /v1/models: %w", err)
		}
		if newCode != http.StatusOK {
			return fmt.Errorf("new key expected HTTP 200 on /v1/models, got %d", newCode)
		}
		if oldKey != "" {
			a.infof("rotated %s and verified /v1/models (old key -> 401, new key -> 200)", displayKey)
		} else {
			a.infof("rotated %s and verified /v1/models (new key -> 200)", displayKey)
		}
		remind()
		return nil
	default:
		return fmt.Errorf("%s is %s; wait for it to settle before rotating the API key", a.VMName, status)
	}
}

func (a *App) cmdStatus(ctx context.Context, args []string) error {
	if len(args) != 0 {
		return errors.New("status takes no arguments")
	}
	if err := a.requireBins(); err != nil {
		return err
	}
	inst, err := a.GCE.DescribeInstance(ctx, a.VMName, a.Zone)
	if err != nil {
		if errors.Is(err, gce.ErrNotFound) {
			snap, sErr := a.latestSnapshot(ctx)
			if sErr != nil {
				return sErr
			}
			if snap != "" {
				a.infof("%s: absent in %s (sleeping as snapshot %s; run 'vllm-lab wake')", a.VMName, a.Zone, snap)
			} else {
				a.infof("%s: absent in %s", a.VMName, a.Zone)
			}
			return nil
		}
		return err
	}
	ext := inst.ExternalIP()
	if ext == "" {
		ext = "none"
	}
	fmt.Fprintf(a.Stdout, "%s: %s  %s  %s  %s  external IP %s\n",
		inst.Name, inst.Status, inst.ShortMachineType(), inst.ShortZone(), inst.ProvisioningModelOrDefault(), ext)
	if inst.Status == "RUNNING" && inst.LastStartTimestamp != "" {
		if started, err := time.Parse(time.RFC3339Nano, inst.LastStartTimestamp); err == nil {
			now := a.now().UTC()
			up := now.Sub(started).Truncate(time.Second)
			line := fmt.Sprintf("uptime %s", up)
			var mrdSeconds int64
			if inst.Scheduling.MaxRunDuration != nil {
				mrdSeconds = int64(inst.Scheduling.MaxRunDuration.Seconds)
			}
			if inst.Scheduling.TerminationTime != "" {
				if end, err := time.Parse(time.RFC3339Nano, inst.Scheduling.TerminationTime); err == nil {
					line += fmt.Sprintf(", GCE hard stop at %s (in %s)", end.Local().Format("15:04 MST"), end.Sub(now).Truncate(time.Second))
				}
			} else if mrdSeconds > 0 {
				left := (time.Duration(mrdSeconds)*time.Second - up).Truncate(time.Second)
				line += fmt.Sprintf(", GCE hard stop in %s (max-run-duration %dh)", left, mrdSeconds/3600)
			}
			fmt.Fprintln(a.Stdout, line)
		}
	}
	if inst.Status == "RUNNING" {
		if a.checkHealth(ctx) {
			models := a.queryServedModels(ctx)
			if models == "" {
				models = "unknown (check api key)"
			}
			a.infof("vLLM healthy at http://%s:%s serving: %s", a.TSHost, a.LabPort, models)
		} else {
			a.warnf("vLLM not healthy at %s (still loading, stopped, or ACL issue)", a.healthURL())
		}
	}
	return nil
}

func (a *App) queryServedModels(ctx context.Context) string {
	keyBytes, err := os.ReadFile(a.APIKeyFile)
	if err != nil {
		return ""
	}
	key := strings.TrimSpace(string(keyBytes))
	reqCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, fmt.Sprintf("http://%s:%s/v1/models", a.TSHost, a.LabPort), nil)
	if err != nil {
		return ""
	}
	req.Header.Set("Authorization", "Bearer "+key)
	resp, err := a.HTTPClient.Do(req)
	if err != nil {
		return ""
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return ""
	}
	var payload struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		return ""
	}
	ids := make([]string, 0, len(payload.Data))
	for _, m := range payload.Data {
		ids = append(ids, m.ID)
	}
	return strings.Join(ids, ", ")
}

func (a *App) cmdSSH(ctx context.Context, args []string) error {
	if err := a.requireBins(); err != nil {
		return err
	}
	status, err := a.requireInstance(ctx)
	if err != nil {
		return err
	}
	if status != "RUNNING" {
		return fmt.Errorf("%s is %s, not running (run 'vllm-lab up')", a.VMName, status)
	}
	if len(args) == 0 {
		return a.GCE.SSHInteractive(ctx, a.VMName, a.Zone, nil)
	}
	if args[0] == "--" {
		args = args[1:]
	}
	if len(args) == 0 {
		return errors.New("usage: vllm-lab ssh [-- <command>]")
	}
	return a.GCE.SSHInteractive(ctx, a.VMName, a.Zone, args)
}

func (a *App) cmdMetrics(ctx context.Context, args []string) error {
	if len(args) != 0 {
		return errors.New("metrics takes no arguments")
	}
	metricsURL := fmt.Sprintf("http://%s:%s/metrics", a.TSHost, a.LabPort)
	reqCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, metricsURL, nil)
	if err != nil {
		return err
	}
	resp, err := a.HTTPClient.Do(req)
	if err != nil {
		return fmt.Errorf("could not scrape %s: %w", metricsURL, err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("could not scrape %s: HTTP %d", metricsURL, resp.StatusCode)
	}
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return err
	}
	_, err = io.WriteString(a.Stdout, FormatMetrics(string(body)))
	return err
}

func (a *App) cmdBench(ctx context.Context, args []string) error {
	if len(args) < 1 {
		return errors.New("usage: vllm-lab bench <random|prefix> [--concurrency N] [-- <extra bench flags>]")
	}
	mode := args[0]
	if mode != "random" && mode != "prefix" {
		return errors.New("bench mode must be 'random' or 'prefix'")
	}
	concurrency := 1
	var extra []string
	for i := 1; i < len(args); i++ {
		switch args[i] {
		case "--concurrency":
			if i+1 >= len(args) {
				return errors.New("--concurrency needs a value")
			}
			i++
			if !positiveIntRe.MatchString(args[i]) {
				return errors.New("--concurrency must be a positive integer")
			}
			concurrency, _ = strconv.Atoi(args[i])
		case "--":
			extra = args[i+1:]
			i = len(args)
		default:
			return fmt.Errorf("bench: unknown option '%s'", args[i])
		}
	}
	if err := a.requireBins(); err != nil {
		return err
	}
	status, err := a.requireInstance(ctx)
	if err != nil {
		return err
	}
	if status != "RUNNING" {
		return fmt.Errorf("%s is %s, not running (run 'vllm-lab up')", a.VMName, status)
	}
	prompts := concurrency * 8
	var benchArgs []string
	if mode == "random" {
		if prompts < 16 {
			prompts = 16
		}
		benchArgs = []string{"--dataset-name", "random", "--random-input-len", "8000", "--random-output-len", "512"}
	} else {
		if prompts < 32 {
			prompts = 32
		}
		benchArgs = []string{
			"--dataset-name", "prefix_repetition",
			"--prefix-repetition-prefix-len", "6000",
			"--prefix-repetition-suffix-len", "500",
			"--prefix-repetition-num-prefixes", "4",
			"--prefix-repetition-output-len", "256",
		}
	}
	benchArgs = append(benchArgs, "--num-prompts", strconv.Itoa(prompts), "--max-concurrency", strconv.Itoa(concurrency))
	benchArgs = append(benchArgs, extra...)
	a.infof("bench %s: concurrency %d, %d prompts (results in /srv/vllm/vllm-cache/bench on the VM)", mode, concurrency, prompts)

	remoteScript := `set -euo pipefail
VLLM_ARGS=() VLLM_EXTRA_ARGS=()
. /etc/vllm/model.env
set -a
. /etc/vllm/api.env
set +a
export OPENAI_API_KEY="$VLLM_API_KEY"
exec docker exec -e OPENAI_API_KEY vllm vllm bench serve \
  --backend openai-chat --base-url http://127.0.0.1:8000 --endpoint /v1/chat/completions \
  --model "$MODEL" --served-model-name "$SERVED_NAME" \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
  --save-result --result-dir /root/.cache/vllm/bench \
  "$@"
`
	return a.GCE.SSHStdin(ctx, a.VMName, a.Zone, strings.NewReader(remoteScript), "sudo bash -s -- "+gce.ShellJoin(benchArgs))
}

func (a *App) cmdQuotas(ctx context.Context, args []string) error {
	if len(args) != 0 {
		return errors.New("quotas takes no arguments")
	}
	if err := a.requireBins(); err != nil {
		return err
	}
	region := gce.RegionOf(a.Zone)
	global, err := a.GCE.DescribeProjectInfo(ctx)
	if err != nil {
		return err
	}
	regional, err := a.GCE.DescribeRegion(ctx, region)
	if err != nil {
		return err
	}
	a.printQuotas("global", global.Quotas, []string{"GPUS_ALL_REGIONS", "CPUS_ALL_REGIONS"})
	a.printQuotas(region, regional.Quotas, []string{
		"NVIDIA_L4_GPUS", "PREEMPTIBLE_NVIDIA_L4_GPUS", "CPUS", "PREEMPTIBLE_CPUS",
		"SSD_TOTAL_GB", "DISKS_TOTAL_GB", "IN_USE_ADDRESSES",
	})
	return nil
}

func (a *App) printQuotas(scope string, quotas []gce.Quota, want []string) {
	byMetric := make(map[string]gce.Quota, len(quotas))
	for _, q := range quotas {
		byMetric[q.Metric] = q
	}
	for _, metric := range want {
		q, ok := byMetric[metric]
		if !ok {
			fmt.Fprintf(a.Stdout, "%-13s %-28s not reported\n", scope, metric)
			continue
		}
		flag := ""
		if (metric == "GPUS_ALL_REGIONS" || metric == "NVIDIA_L4_GPUS") && q.Limit < 1 {
			flag = "  <-- blocks the 1x L4 lab"
		}
		fmt.Fprintf(a.Stdout, "%-13s %-28s %6g / %-6g%s\n", scope, metric, q.Usage, q.Limit, flag)
	}
}

func (a *App) printUsage(w io.Writer) {
	projectLabel := a.ProjectID
	if projectLabel == "" {
		projectLabel = "<from gcloud config>"
	}
	fmt.Fprintf(w, `vllm-lab: GCE L4 + vLLM %s learning lab (project %s, VM %s, zone %s)

  create [--spot|--on-demand] [--model %s] [--machine g2-standard-4]
         [--zone ZONE] [--disk-gb N] [--max-run-duration auto|none|4h]
                       Create the VM, bootstrap it, join the tailnet, start vLLM.
  up                   Start the stopped VM, sync /etc/vllm/api.env, and wait for vLLM.
  down                 Stop the VM overnight (disk kept).
  switch <model> [-- <vllm flags>]
                       Swap model or flags on the running VM and restart vLLM.
  sleep                Snapshot the disk, then delete VM and disk.
  wake [--spot|--on-demand] [--zone ZONE] [--max-run-duration auto|none|4h]
                       Recreate the VM from the newest snapshot and sync /etc/vllm/api.env.
  destroy [--yes]      Delete VM, disk and all %s-* snapshots ($0/mo).
  rotate-key           Rotate VLLM_API_KEY (live push, restart, and 401/200 verify when running).
  status               GCE state, time left before the max-run-duration stop, vLLM health.
  ssh [-- <cmd>]       IAP SSH to the VM.
  metrics              Summarise vLLM Prometheus metrics over Tailscale.
  bench <random|prefix> [--concurrency N] [-- <extra vllm bench serve flags>]
                       Run vllm bench serve inside the container.
  quotas               Show GPU/CPU/disk quotas for the zone's region.

Examples:
  vllm-lab create
  vllm-lab create --spot
  vllm-lab switch gemma4-12b-w4a16 -- --gpu-memory-utilization 0.92
  vllm-lab bench random --concurrency 4

Environment overrides: PROJECT_ID GCP_PROJECT ZONE VM_NAME MACHINE_TYPE DISK_GB MAX_RUN_DURATION
IMAGE_FAMILY IMAGE_PROJECT GCLOUD VLLM_IMAGE_TAG TS_HOST LAB_PORT TS_AUTH_KEY TS_API_KEY
Local secrets: %s (auto-generated), %s, %s, %s (optional)
`, a.VLLMImageTag, projectLabel, a.VMName, a.Zone, strings.Join(a.ModelKeys(), "|"),
		snapshotPrefix, a.APIKeyFile, a.TSAuthKeyFile, a.TSAPIKeyFile, a.HFTokenFile)
}
