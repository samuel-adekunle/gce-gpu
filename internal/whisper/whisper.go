package whisper

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/samuel-adekunle/gce-gpu/internal/execx"
	"github.com/samuel-adekunle/gce-gpu/internal/gce"
)

const (
	defaultModelID      = "base.en"
	defaultUpstreamPort = "8081"
	remoteAppDir        = "/tmp/whisper-app"
	whisperCPPImage     = "ghcr.io/ggml-org/whisper.cpp:main-cuda"
	whisperModelBaseURL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main"
)

var safeModelRe = regexp.MustCompile(`^[A-Za-z0-9._-]+$`)
var safeAPIKeyRe = regexp.MustCompile(`^[A-Za-z0-9._-]+$`)

// ModelDownloadURL resolves a whisper.cpp model name (e.g. base.en, large-v3-turbo)
// to its Hugging Face GGML download URL.
func ModelDownloadURL(model string) (string, error) {
	if model == "" || !safeModelRe.MatchString(model) || strings.Contains(model, "..") {
		return "", fmt.Errorf("invalid model name %q", model)
	}
	return fmt.Sprintf("%s/ggml-%s.bin", whisperModelBaseURL, model), nil
}

// App encapsulates whisper-gpu configuration and injectable dependencies.
type App struct {
	ProjectID      string
	VMName         string
	NetworkTag     string
	ImageFamily    string
	ImageProject   string
	DiskGB         int
	StorytellerURL string
	TunnelPort     string
	RemotePort     string
	UpstreamPort   string
	ConfigDir      string
	KeyFile        string
	CredsFile      string
	StateFile      string
	TunnelUnit     string
	TunnelPIDFile  string
	GcloudOverride string
	ExecutablePath string
	Runner         execx.Runner
	GCE            *gce.Client
	HTTPClient     *http.Client
	Stdout         io.Writer
	Stderr         io.Writer
	Getenv         func(string) string
	Sleep          func(time.Duration)
	SkipBinCheck   bool
}

// Options configures NewApp with optional overrides for tests.
type Options struct {
	Runner         execx.Runner
	HTTPClient     *http.Client
	Stdout         io.Writer
	Stderr         io.Writer
	Getenv         func(string) string
	Sleep          func(time.Duration)
	SkipBinCheck   bool
	ExecutablePath string
}

// NewApp constructs a whisper-gpu App from environment variables.
func NewApp(opts Options) (*App, error) {
	getenv := opts.Getenv
	if getenv == nil {
		getenv = os.Getenv
	}
	home, _ := os.UserHomeDir()
	configDir := envOr(getenv, "STORYTELLER_CONFIG_DIR", filepath.Join(home, ".config", "storyteller"))
	projectID := getenv("PROJECT_ID")
	if strings.TrimSpace(projectID) == "" {
		projectID = strings.TrimSpace(getenv("GCP_PROJECT"))
	} else {
		projectID = strings.TrimSpace(projectID)
	}
	diskGB := 50
	if raw := getenv("DISK_GB"); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil {
			return nil, fmt.Errorf("invalid DISK_GB %q: %w", raw, err)
		}
		diskGB = v
	}
	runner := opts.Runner
	if runner == nil {
		runner = execx.NewOSRunner()
	}
	stdout := opts.Stdout
	if stdout == nil {
		stdout = os.Stdout
	}
	stderr := opts.Stderr
	if stderr == nil {
		stderr = os.Stderr
	}
	httpClient := opts.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{Timeout: 15 * time.Second}
	}
	sleepFn := opts.Sleep
	if sleepFn == nil {
		sleepFn = time.Sleep
	}
	gcloudOverride := strings.TrimSpace(getenv("GCLOUD"))
	gcloudBin := gcloudOverride
	if gcloudBin == "" {
		if found, err := gce.ResolveGcloudBin(runner, getenv); err == nil {
			gcloudBin = found
		} else {
			gcloudBin = "gcloud"
		}
	}
	gceClient := gce.NewClient(runner, gcloudBin, projectID)
	gceClient.Sleep = sleepFn

	return &App{
		ProjectID:      projectID,
		VMName:         envOr(getenv, "VM_NAME", "whisper-l4"),
		NetworkTag:     envOr(getenv, "NETWORK_TAG", gce.DefaultNetworkTag),
		ImageFamily:    envOr(getenv, "IMAGE_FAMILY", gce.DefaultImageFamily),
		ImageProject:   envOr(getenv, "IMAGE_PROJECT", gce.DefaultImageProject),
		DiskGB:         diskGB,
		StorytellerURL: envOr(getenv, "STORYTELLER_URL", "http://127.0.0.1:8001"),
		TunnelPort:     envOr(getenv, "TUNNEL_PORT", "8090"),
		RemotePort:     envOr(getenv, "REMOTE_PORT", "8080"),
		UpstreamPort:   envOr(getenv, "UPSTREAM_PORT", defaultUpstreamPort),
		ConfigDir:      configDir,
		KeyFile:        filepath.Join(configDir, "whisper-cloud-api-key"),
		CredsFile:      filepath.Join(configDir, "credentials.json"),
		StateFile:      filepath.Join(configDir, "whisper-gpu.env"),
		TunnelUnit:     envOr(getenv, "TUNNEL_UNIT", "whisper-gpu-tunnel.service"),
		TunnelPIDFile:  fmt.Sprintf("/run/user/%d/whisper-gpu-tunnel.pid", os.Getuid()),
		GcloudOverride: gcloudOverride,
		Runner:         runner,
		GCE:            gceClient,
		HTTPClient:     httpClient,
		Stdout:         stdout,
		Stderr:         stderr,
		Getenv:         getenv,
		Sleep:          sleepFn,
		SkipBinCheck:   opts.SkipBinCheck,
		ExecutablePath: opts.ExecutablePath,
	}, nil
}

// Run executes the whisper-gpu CLI.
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

func (a *App) infof(format string, args ...any) {
	fmt.Fprintf(a.Stdout, "==> "+format+"\n", args...)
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

func (a *App) resolveGcloud() (string, error) {
	resolved, err := gce.ResolveGcloudBin(a.Runner, a.Getenv)
	if err != nil {
		return "", err
	}
	a.GCE.GcloudBin = resolved
	return resolved, nil
}

func (a *App) ensureProject(ctx context.Context) error {
	if strings.TrimSpace(a.ProjectID) != "" {
		a.GCE.ProjectID = a.ProjectID
		return nil
	}
	gcloudBin := a.GCE.GcloudBin
	if resolved, err := a.resolveGcloud(); err == nil {
		gcloudBin = resolved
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
	if _, err := a.resolveGcloud(); err != nil {
		return err
	}
	for _, bin := range []string{"podman", "systemctl", "systemd-run"} {
		if _, err := a.Runner.LookPath(bin); err != nil {
			return fmt.Errorf("missing required binary: %s", bin)
		}
	}
	return nil
}

func (a *App) ensureAPIKey() (string, error) {
	key, created, err := gce.EnsureKeyFile(a.KeyFile, 32)
	if err != nil {
		return "", err
	}
	if created {
		a.infof("generated Bearer key at %s", a.KeyFile)
	}
	return key, nil
}

func (a *App) saveState(zone, model, gpu, provisioning, bindIP string) error {
	return gce.SaveState(
		a.StateFile,
		[]string{"STATE_ZONE", "STATE_MODEL", "STATE_GPU", "STATE_PROVISIONING", "STATE_BIND_IP"},
		map[string]string{
			"STATE_ZONE":         zone,
			"STATE_MODEL":        model,
			"STATE_GPU":          gpu,
			"STATE_PROVISIONING": provisioning,
			"STATE_BIND_IP":      bindIP,
		},
	)
}

func (a *App) findExistingZone(ctx context.Context) (string, error) {
	instances, err := a.GCE.ListInstances(ctx, "name="+a.VMName)
	if err != nil {
		return "", err
	}
	if len(instances) == 0 {
		return "", nil
	}
	return instances[0].ShortZone(), nil
}

func (a *App) containerHostIP(ctx context.Context) (string, error) {
	out, err := a.Runner.Output(ctx, "podman", "exec", "storyteller", "getent", "hosts", "host.containers.internal")
	if err != nil {
		return "", fmt.Errorf("could not resolve host.containers.internal inside storyteller container: %w", err)
	}
	fields := strings.Fields(string(out))
	if len(fields) == 0 {
		return "", errors.New("could not resolve host.containers.internal inside storyteller container")
	}
	return fields[0], nil
}

// Execute dispatches a whisper-gpu subcommand.
func (a *App) Execute(ctx context.Context, args []string) error {
	cmd := "help"
	var rest []string
	if len(args) > 0 {
		cmd = args[0]
		rest = args[1:]
	}
	switch cmd {
	case "up":
		if err := a.ensureProject(ctx); err != nil {
			return err
		}
		return a.cmdUp(ctx, rest)
	case "status":
		if err := a.ensureProject(ctx); err != nil {
			return err
		}
		return a.cmdStatus(ctx, rest)
	case "down":
		if err := a.ensureProject(ctx); err != nil {
			return err
		}
		return a.cmdDown(ctx, rest)
	case "help", "-h", "--help":
		a.printHelp(a.Stdout)
		return nil
	default:
		return fmt.Errorf("unknown subcommand '%s' (run 'whisper-gpu help')", cmd)
	}
}

func validatePort(name, raw string) error {
	p, err := strconv.Atoi(strings.TrimSpace(raw))
	if err != nil || p < 1 || p > 65535 {
		return fmt.Errorf("invalid %s %q: must be a TCP port in 1..65535", name, raw)
	}
	return nil
}

func (a *App) cmdUp(ctx context.Context, args []string) error {
	model := defaultModelID
	reqZone := ""
	provisioning := "STANDARD"
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--model":
			if i+1 >= len(args) {
				return errors.New("--model needs a value")
			}
			i++
			model = args[i]
		case "--zone":
			if i+1 >= len(args) {
				return errors.New("--zone needs a value")
			}
			i++
			reqZone = args[i]
		case "--spot":
			provisioning = "SPOT"
		case "--on-demand":
			provisioning = "STANDARD"
		default:
			return fmt.Errorf("up: unknown option '%s'", args[i])
		}
	}
	modelURL, err := ModelDownloadURL(model)
	if err != nil {
		return err
	}
	for _, pf := range [][2]string{
		{"TUNNEL_PORT", a.TunnelPort},
		{"REMOTE_PORT", a.RemotePort},
		{"UPSTREAM_PORT", a.UpstreamPort},
	} {
		if err := validatePort(pf[0], pf[1]); err != nil {
			return err
		}
	}
	if err := a.requireBins(); err != nil {
		return err
	}
	if _, err := a.readStorytellerCreds(); err != nil {
		return err
	}
	apiKey, err := a.ensureAPIKey()
	if err != nil {
		return err
	}
	if strings.TrimSpace(apiKey) == "" {
		return fmt.Errorf("API key in %s is empty", a.KeyFile)
	}
	bindIP, err := a.containerHostIP(ctx)
	if err != nil {
		return err
	}
	existingZone, err := a.findExistingZone(ctx)
	if err != nil {
		return fmt.Errorf("check existing %s instances: %w", a.VMName, err)
	}
	if existingZone != "" {
		return fmt.Errorf("%s already exists in %s; run 'whisper-gpu status' or 'whisper-gpu down'", a.VMName, existingZone)
	}

	maxRunDuration := "none"
	if provisioning == "SPOT" {
		maxRunDuration = "4h"
	}
	baseSpec := gce.CreateSpec{
		VMName:            a.VMName,
		ProvisioningModel: provisioning,
		MaxRunDuration:    maxRunDuration,
		NetworkTag:        a.NetworkTag,
		ImageFamily:       a.ImageFamily,
		ImageProject:      a.ImageProject,
		BootDiskSizeGB:    a.DiskGB,
	}

	var candidates []gce.ZoneCandidate
	if reqZone != "" {
		candidates = []gce.ZoneCandidate{{
			Zone:        reqZone,
			GPU:         "L4",
			MachineType: "g2-standard-4",
		}}
	} else {
		candidates = gce.DefaultCandidates()
	}

	chosen, err := a.GCE.CreateInstanceWithFallback(ctx, baseSpec, candidates, func(c gce.ZoneCandidate) {
		if reqZone != "" {
			a.infof("creating %s (%s, 1x %s, %s) in %s", a.VMName, c.MachineType, c.GPU, provisioning, c.Zone)
		} else if c.GPU == "L4" {
			a.infof("trying L4 (%s, %s) in %s...", c.MachineType, provisioning, c.Zone)
		} else {
			a.infof("trying T4 fallback (%s, %s) in %s...", c.MachineType, provisioning, c.Zone)
		}
	})
	if err != nil {
		return err
	}

	if err := a.saveState(chosen.Zone, model, chosen.GPU, provisioning, bindIP); err != nil {
		return err
	}
	a.infof("created %s (%s) in %s", a.VMName, chosen.GPU, chosen.Zone)

	a.infof("waiting for IAP SSH...")
	if err := a.GCE.WaitForSSH(ctx, a.VMName, chosen.Zone, 24, 5*time.Second); err != nil {
		return fmt.Errorf("IAP SSH did not become ready on %s; run 'whisper-gpu down' to clean up: %w", a.VMName, err)
	}

	if err := a.GCE.SSH(ctx, a.VMName, chosen.Zone,
		"nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && mkdir -p "+remoteAppDir+" && chmod 700 "+remoteAppDir,
	); err != nil {
		return err
	}

	execPath := a.ExecutablePath
	if execPath == "" {
		execPath, err = os.Executable()
		if err != nil {
			return fmt.Errorf("resolve executable path: %w", err)
		}
	}
	serveBin, err := os.ReadFile(execPath)
	if err != nil {
		return fmt.Errorf("read executable %s: %w", execPath, err)
	}
	if err := a.GCE.WriteRemoteFile(ctx, a.VMName, chosen.Zone, remoteAppDir+"/whisper-serve", serveBin, gce.RemoteFileOpts{
		Mode:   "0755",
		Atomic: true,
	}); err != nil {
		return err
	}

	if !safeAPIKeyRe.MatchString(apiKey) {
		return fmt.Errorf("API key in %s contains unsupported characters (expected [A-Za-z0-9._-]+)", a.KeyFile)
	}
	apiEnv := fmt.Sprintf("WHISPER_API_KEY=%s\n", apiKey)
	if err := a.GCE.WriteRemoteFile(ctx, a.VMName, chosen.Zone, remoteAppDir+"/api.env", []byte(apiEnv), gce.RemoteFileOpts{
		Mode:   "0600",
		Atomic: true,
	}); err != nil {
		return err
	}

	modelFile := fmt.Sprintf("ggml-%s.bin", model)
	modelsDir := remoteAppDir + "/models"
	modelPath := modelsDir + "/" + modelFile
	a.infof("starting whisper.cpp CUDA server and whisper-serve (%s)...", model)
	setupScript := fmt.Sprintf(`
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
if ! command -v curl >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq --no-install-recommends curl ca-certificates >/dev/null
fi
if ! command -v docker >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq --no-install-recommends docker.io >/dev/null
fi
sudo systemctl enable --now docker.service >/dev/null
if ! command -v nvidia-ctk >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq --no-install-recommends gnupg >/dev/null
  keyring=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor --yes -o "$keyring"
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed "s#deb https://#deb [signed-by=${keyring}] https://#g" \
      | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  sudo apt-get update -qq
  sudo apt-get install -y -qq --no-install-recommends nvidia-container-toolkit >/dev/null
  sudo nvidia-ctk runtime configure --runtime=docker >/dev/null
  sudo systemctl restart docker.service
fi
mkdir -p %s && chmod 755 %s
if [ ! -s %s ]; then
  curl -fsSL -o %s.tmp %s && mv -f %s.tmp %s
fi

sudo docker rm -f whisper-server >/dev/null 2>&1 || true
sudo docker run -d --name whisper-server --gpus all --network host -v %s:/work --entrypoint whisper-server %s -m /work/%s --host 127.0.0.1 --port %s --convert

upstream_ok=0
for i in $(seq 1 90); do
  code=$(curl -s -o /dev/null -w '%%{http_code}' http://127.0.0.1:%s/health || echo 000)
  if [ "$code" = "200" ]; then
    upstream_ok=1
    break
  elif [ "$code" = "404" ] || [ "$code" = "405" ]; then
    if curl -sf http://127.0.0.1:%s/ >/dev/null; then
      upstream_ok=1
      break
    fi
  fi
  sleep 2
done
if [ "$upstream_ok" -ne 1 ]; then
  sudo docker logs --tail 40 whisper-server || true
  exit 1
fi

cat > %s/run.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
set -a
source %s/api.env
set +a
exec %s/whisper-serve --host 127.0.0.1 --port %s --upstream http://127.0.0.1:%s
EOF
chmod +x %s/run.sh

setsid nohup %s/run.sh > %s/server.log 2>&1 < /dev/null &
for i in $(seq 1 60); do
  if curl -sf http://127.0.0.1:%s/health; then
    echo ''
    exit 0
  fi
  sleep 2
done
tail -n 40 %s/server.log
exit 1
`,
		modelsDir, modelsDir,
		gce.ShellQuote(modelPath), gce.ShellQuote(modelPath), gce.ShellQuote(modelURL), gce.ShellQuote(modelPath), gce.ShellQuote(modelPath),
		modelsDir, whisperCPPImage, gce.ShellQuote(modelFile), a.UpstreamPort,
		a.UpstreamPort, a.UpstreamPort,
		remoteAppDir, remoteAppDir, remoteAppDir, a.RemotePort, a.UpstreamPort,
		remoteAppDir, remoteAppDir, remoteAppDir, a.RemotePort, remoteAppDir,
	)
	if err := a.GCE.SSH(ctx, a.VMName, chosen.Zone, setupScript); err != nil {
		return err
	}

	if err := a.startTunnel(ctx, chosen.Zone, bindIP); err != nil {
		return err
	}

	healthCmd := fmt.Sprintf("http://host.containers.internal:%s/health", a.TunnelPort)
	healthy := false
	for i := 0; i < 15; i++ {
		if _, err := a.Runner.Output(ctx, "podman", "exec", "storyteller", "curl", "-sf", healthCmd); err == nil {
			healthy = true
			break
		}
		a.sleep(2 * time.Second)
	}
	if !healthy {
		_ = a.Runner.Run(ctx, "journalctl", "--user", "-u", a.TunnelUnit, "-n", "20", "--no-pager")
		return errors.New("tunnel health check failed from storyteller; run 'whisper-gpu down' to clean up")
	}

	msg, err := a.storytellerSettingsUpdate(ctx, "up", model)
	if err != nil {
		return err
	}
	fmt.Fprintln(a.Stdout, msg)
	a.infof("READY: %s (%s) in %s wired to Storyteller (model=%s, parallelTranscribes=2, maxTrackLength=0.5h)", a.VMName, chosen.GPU, chosen.Zone, model)
	a.infof("Remember to run 'whisper-gpu down' right after alignment finishes.")
	return nil
}

func (a *App) cmdStatus(ctx context.Context, args []string) error {
	if len(args) != 0 {
		return errors.New("status takes no arguments")
	}
	if err := a.requireBins(); err != nil {
		return err
	}
	state, err := gce.LoadState(a.StateFile)
	if err != nil {
		return err
	}
	z, err := a.findExistingZone(ctx)
	if err != nil {
		return fmt.Errorf("check %s status: %w", a.VMName, err)
	}
	if z != "" {
		inst, dErr := a.GCE.DescribeInstance(ctx, a.VMName, z)
		if dErr != nil {
			if !errors.Is(dErr, gce.ErrNotFound) {
				return fmt.Errorf("describe %s in %s: %w", a.VMName, z, dErr)
			}
			a.infof("%s: absent", a.VMName)
		} else {
			a.infof("%s: %s in %s (gpu=%s, model=%s, provisioning=%s)",
				a.VMName, inst.Status, z,
				fallback(state["STATE_GPU"], "?"),
				fallback(state["STATE_MODEL"], "?"),
				fallback(state["STATE_PROVISIONING"], "?"))
		}
	} else {
		a.infof("%s: absent", a.VMName)
	}

	active, legacyPID := a.tunnelActive(ctx)
	if active && legacyPID == "" {
		health := "unhealthy"
		healthURL := fmt.Sprintf("http://host.containers.internal:%s/health", a.TunnelPort)
		if _, err := a.Runner.Output(ctx, "podman", "exec", "storyteller", "curl", "-sf", "--max-time", "3", healthURL); err == nil {
			health = "healthy"
		}
		a.infof("tunnel: running (%s, %s)", a.TunnelUnit, health)
	} else if active && legacyPID != "" {
		a.infof("tunnel: running (legacy pid %s)", legacyPID)
	} else {
		a.infof("tunnel: stopped")
	}

	summary, err := a.storytellerSettingsUpdate(ctx, "show", "")
	if err != nil {
		return err
	}
	a.infof("storyteller: %s", summary)
	return nil
}

func (a *App) cmdDown(ctx context.Context, args []string) error {
	if len(args) != 0 {
		return errors.New("down takes no arguments")
	}
	if err := a.requireBins(); err != nil {
		return err
	}
	state, err := gce.LoadState(a.StateFile)
	if err != nil {
		return err
	}
	a.infof("restoring Storyteller to local whisper.cpp...")
	if msg, err := a.storytellerSettingsUpdate(ctx, "down", ""); err != nil {
		a.warnf("failed to update Storyteller settings: %v", err)
	} else {
		fmt.Fprintln(a.Stdout, msg)
	}
	a.stopTunnel(ctx)

	z := state["STATE_ZONE"]
	var delErr error
	if z != "" {
		a.infof("deleting %s in %s...", a.VMName, z)
		if err := a.GCE.DeleteInstance(ctx, a.VMName, z, false); err != nil {
			foundZone, ferr := a.findExistingZone(ctx)
			if ferr != nil {
				return fmt.Errorf("delete %s in %s failed (%w) and zone lookup failed: %v", a.VMName, z, err, ferr)
			}
			if foundZone != "" && foundZone != z {
				a.infof("STATE_ZONE %s missed; deleting %s in %s...", z, a.VMName, foundZone)
				if err2 := a.GCE.DeleteInstance(ctx, a.VMName, foundZone, false); err2 != nil {
					delErr = fmt.Errorf("delete %s in %s: %w", a.VMName, foundZone, err2)
				}
			} else if foundZone != "" {
				delErr = fmt.Errorf("delete %s in %s: %w", a.VMName, z, err)
			}
		}
	} else {
		foundZone, ferr := a.findExistingZone(ctx)
		if ferr != nil {
			return fmt.Errorf("find %s: %w", a.VMName, ferr)
		}
		if foundZone != "" {
			a.infof("deleting %s in %s...", a.VMName, foundZone)
			if err := a.GCE.DeleteInstance(ctx, a.VMName, foundZone, false); err != nil {
				delErr = fmt.Errorf("delete %s in %s: %w", a.VMName, foundZone, err)
			}
		}
	}

	leftVMs, vmErr := a.GCE.ListInstances(ctx, "name="+a.VMName)
	if vmErr != nil {
		if delErr != nil {
			return fmt.Errorf("%w (also failed to verify instances: %v)", delErr, vmErr)
		}
		return fmt.Errorf("verify VM removal: %w", vmErr)
	}
	leftDisks, diskErr := a.GCE.ListDisks(ctx, "name="+a.VMName)
	if diskErr != nil {
		if delErr != nil {
			return fmt.Errorf("%w (also failed to verify disks: %v)", delErr, diskErr)
		}
		return fmt.Errorf("verify disk removal: %w", diskErr)
	}
	if len(leftVMs) > 0 {
		if delErr != nil {
			return fmt.Errorf("VM %s still present after delete (%w)", a.VMName, delErr)
		}
		return fmt.Errorf("VM %s still present after delete!", a.VMName)
	}
	if len(leftDisks) > 0 {
		if delErr != nil {
			return fmt.Errorf("disk %s still present after delete (%w)", a.VMName, delErr)
		}
		return fmt.Errorf("disk %s still present after delete!", a.VMName)
	}
	if delErr != nil {
		return delErr
	}
	if err := os.Remove(a.StateFile); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	a.infof("clean: %s VM and disk removed ($0 standing cost)", a.VMName)
	return nil
}

func fallback(v, def string) string {
	if v == "" {
		return def
	}
	return v
}

func (a *App) printHelp(w io.Writer) {
	fmt.Fprint(w, `whisper-gpu: ephemeral GCE L4/T4 whisper.cpp CUDA server for Storyteller forced alignment

Usage:
  whisper-gpu up [--model base.en] [--zone <zone>] [--spot|--on-demand]
  whisper-gpu status
  whisper-gpu down
  whisper-gpu help

Lifecycle:
  up      Create whisper-l4 (L4 zone sweep with T4 fallback), start whisper.cpp CUDA container
          on 127.0.0.1:8081 behind the Go whisper-serve adapter on 127.0.0.1:8080, open an
          IAP SSH tunnel to host.containers.internal:8090, and switch Storyteller to
          openai-cloud (parallelTranscribes=2, maxTrackLength=0.5h).
  status  Show VM state, tunnel status, and active Storyteller transcription settings.
  down    Restore Storyteller to local whisper.cpp, stop the tunnel, delete whisper-l4 + disk,
          and verify zero lingering compute resources before removing state.

Environment overrides: PROJECT_ID GCP_PROJECT VM_NAME NETWORK_TAG IMAGE_FAMILY IMAGE_PROJECT DISK_GB
STORYTELLER_URL STORYTELLER_CONFIG_DIR TUNNEL_PORT REMOTE_PORT UPSTREAM_PORT TUNNEL_UNIT GCLOUD
`)
}
