package whisper

import (
	"context"
	"fmt"
	"os"
	"strconv"
	"strings"
	"syscall"
	"time"
)

func (a *App) stopTunnel(ctx context.Context) {
	stateOut, stateErr := a.Runner.Output(ctx, "systemctl", "--user", "show", "-p", "ActiveState", "--value", a.TunnelUnit)
	state := strings.TrimSpace(string(stateOut))
	if stateErr != nil || (state != "inactive" && state != "failed") {
		if err := a.Runner.Run(ctx, "systemctl", "--user", "stop", a.TunnelUnit); err == nil && (state == "active" || state == "activating" || state == "reloading") {
			a.infof("stopped IAP SSH tunnel (%s)", a.TunnelUnit)
		}
	}
	_ = a.Runner.Run(ctx, "systemctl", "--user", "reset-failed", a.TunnelUnit)

	data, err := os.ReadFile(a.TunnelPIDFile)
	if err != nil {
		return
	}
	pidStr := strings.TrimSpace(string(data))
	if pid, pErr := strconv.Atoi(pidStr); pErr == nil && pid > 0 {
		if proc, fErr := os.FindProcess(pid); fErr == nil {
			if proc.Signal(syscall.Signal(0)) == nil {
				_ = proc.Signal(syscall.SIGTERM)
				a.sleep(1 * time.Second)
				if proc.Signal(syscall.Signal(0)) == nil {
					_ = proc.Signal(syscall.SIGKILL)
				}
				a.infof("stopped legacy IAP SSH tunnel (pid %d)", pid)
			}
		}
	}
	_ = os.Remove(a.TunnelPIDFile)
}

func (a *App) startTunnel(ctx context.Context, zone, bindIP string) error {
	a.stopTunnel(ctx)
	gcloudBin, err := a.resolveGcloud()
	if err != nil {
		return err
	}
	unitName := strings.TrimSuffix(a.TunnelUnit, ".service")
	args := []string{
		"--user",
		"--unit=" + unitName,
		fmt.Sprintf("--description=whisper-gpu IAP SSH tunnel (%s)", a.VMName),
		"--collect",
		"--property=KillMode=control-group",
		"--property=TimeoutStopSec=5",
		"--property=Restart=on-failure",
		"--property=RestartSec=2",
		"--property=StandardInput=null",
		"--",
		gcloudBin, "compute", "ssh", a.VMName,
		"--project=" + a.ProjectID,
		"--zone=" + zone,
		"--tunnel-through-iap",
		"--quiet",
		"--", "-T", "-N",
		"-o", "ExitOnForwardFailure=yes",
		"-o", "ServerAliveInterval=30",
		"-o", "ServerAliveCountMax=3",
		"-L", fmt.Sprintf("%s:%s:127.0.0.1:%s", bindIP, a.TunnelPort, a.RemotePort),
	}
	return a.Runner.Run(ctx, "systemd-run", args...)
}

func (a *App) tunnelActive(ctx context.Context) (active bool, legacyPID string) {
	if _, err := a.Runner.Output(ctx, "systemctl", "--user", "is-active", "--quiet", a.TunnelUnit); err == nil {
		return true, ""
	}
	data, err := os.ReadFile(a.TunnelPIDFile)
	if err != nil {
		return false, ""
	}
	pidStr := strings.TrimSpace(string(data))
	pid, err := strconv.Atoi(pidStr)
	if err != nil || pid <= 0 {
		return false, ""
	}
	proc, err := os.FindProcess(pid)
	if err != nil {
		return false, ""
	}
	if proc.Signal(syscall.Signal(0)) == nil {
		return true, pidStr
	}
	return false, ""
}
