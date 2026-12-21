package vllm

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/samuel-adekunle/gce-gpu/internal/gce"
)

var tsKeyRe = regexp.MustCompile(`^tskey-[A-Za-z0-9_-]+$`)

type tsStatus struct {
	BackendState string            `json:"BackendState"`
	Self         tsPeer            `json:"Self"`
	Peer         map[string]tsPeer `json:"Peer"`
}

type tsPeer struct {
	ID           string   `json:"ID"`
	HostName     string   `json:"HostName"`
	DNSName      string   `json:"DNSName"`
	Online       bool     `json:"Online"`
	TailscaleIPs []string `json:"TailscaleIPs"`
	Tags         []string `json:"Tags"`
}

type tsPeerSummary struct {
	ID     string
	Online bool
	IPs    []string
	Tags   []string
}

func (a *App) localTSStatus(ctx context.Context) (*tsStatus, error) {
	out, err := a.Runner.Output(ctx, "tailscale", "status", "--json")
	if err != nil {
		return nil, fmt.Errorf("local Tailscale is not running: %w", err)
	}
	var st tsStatus
	if err := json.Unmarshal(out, &st); err != nil {
		return nil, fmt.Errorf("parse tailscale status JSON: %w", err)
	}
	return &st, nil
}

func findTSPeer(st *tsStatus, vmName string) (tsPeerSummary, bool) {
	want := strings.ToLower(vmName)
	for _, p := range st.Peer {
		host := strings.ToLower(p.HostName)
		short := strings.ToLower(strings.Split(p.DNSName, ".")[0])
		if want == host || want == short {
			return tsPeerSummary{
				ID:     p.ID,
				Online: p.Online,
				IPs:    p.TailscaleIPs,
				Tags:   p.Tags,
			}, true
		}
	}
	return tsPeerSummary{}, false
}

func (a *App) tsAPIKey() (string, error) {
	key := strings.TrimSpace(a.Getenv("TS_API_KEY"))
	if key == "" {
		data, err := os.ReadFile(a.TSAPIKeyFile)
		if err == nil {
			key = strings.TrimRight(string(data), "\r\n")
		}
	}
	if key != "" && !tsKeyRe.MatchString(key) {
		return "", fmt.Errorf("Tailscale API key has unexpected characters")
	}
	return key, nil
}

func (a *App) deleteTSDevice(ctx context.Context) bool {
	st, err := a.localTSStatus(ctx)
	if err != nil {
		a.warnf("%v", err)
		return false
	}
	peer, found := findTSPeer(st, a.VMName)
	if !found {
		return true
	}
	key, err := a.tsAPIKey()
	if err != nil {
		a.warnf("%v", err)
		return false
	}
	ips := strings.Join(peer.IPs, ",")
	state := "offline"
	if peer.Online {
		state = "online"
	}
	if key == "" || peer.ID == "" {
		a.warnf("tailnet device '%s' (%s, %s) is still listed; delete it at https://login.tailscale.com/admin/machines (or provide %s)", a.VMName, state, ips, a.TSAPIKeyFile)
		return false
	}
	if peer.Online {
		a.warnf("tailnet device '%s' is online (%s); not deleting a live node", a.VMName, ips)
		return false
	}
	a.infof("deleting stale tailnet device '%s' (%s) via the Tailscale API", a.VMName, peer.ID)
	apiURL := strings.TrimRight(a.TSAPIBaseURL, "/") + "/api/v2/device/" + peer.ID
	req, err := http.NewRequestWithContext(ctx, http.MethodDelete, apiURL, nil)
	if err != nil {
		a.warnf("Tailscale API request build failed: %v", err)
		return false
	}
	req.Header.Set("Authorization", "Bearer "+key)
	resp, err := a.HTTPClient.Do(req)
	if err != nil {
		a.warnf("Tailscale API delete failed; remove '%s' at https://login.tailscale.com/admin/machines", a.VMName)
		return false
	}
	_ = resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		a.warnf("Tailscale API delete returned HTTP %d; remove '%s' at https://login.tailscale.com/admin/machines", resp.StatusCode, a.VMName)
		return false
	}
	return true
}

func (a *App) localTSPreflight(ctx context.Context) error {
	st, err := a.localTSStatus(ctx)
	if err != nil {
		return err
	}
	if st.BackendState != "Running" {
		return fmt.Errorf("local Tailscale BackendState is %s, expected Running", st.BackendState)
	}
	if !slices.Contains(st.Self.Tags, "tag:server") {
		tags := "none"
		if len(st.Self.Tags) > 0 {
			tags = fmt.Sprintf("%v", st.Self.Tags)
		}
		a.warnf("this host's tags are %s; the lab ACL expects src tag:server", tags)
	}
	if _, found := findTSPeer(st, a.VMName); found {
		if !a.deleteTSDevice(ctx) {
			return fmt.Errorf("a tailnet device named '%s' already exists; MagicDNS would point at the stale node", a.VMName)
		}
	}
	return nil
}

func (a *App) tailscaleJoin(ctx context.Context, authKey string) error {
	out, err := a.GCE.SSHOutput(ctx, a.VMName, a.Zone, "sudo tailscale status --json 2>/dev/null || true")
	if err == nil {
		var st tsStatus
		if json.Unmarshal(out, &st) == nil && st.BackendState == "Running" {
			a.infof("%s is already logged in to the tailnet", a.VMName)
			return nil
		}
	}
	a.infof("joining %s to the tailnet as %s", a.VMName, tsTag)
	remoteScript := fmt.Sprintf(
		`set -e; umask 077; trap "rm -f /run/ts-auth.key" EXIT; cat > /run/ts-auth.key && tailscale up --auth-key=file:/run/ts-auth.key --hostname=%s --advertise-tags=%s --accept-dns=false --accept-routes=false`,
		gce.ShellQuote(a.VMName), gce.ShellQuote(tsTag),
	)
	return a.GCE.SSHStdin(ctx, a.VMName, a.Zone, strings.NewReader(authKey), "sudo sh -c "+gce.ShellQuote(remoteScript))
}

func (a *App) verifyTSPeerTag(ctx context.Context) error {
	var lastOffline bool
	for i := 0; i < 24; i++ {
		st, err := a.localTSStatus(ctx)
		if err != nil {
			return err
		}
		peer, found := findTSPeer(st, a.VMName)
		if found {
			if !slices.Contains(peer.Tags, tsTag) {
				return fmt.Errorf("%s joined the tailnet with tags %v, expected %s; use an auth key scoped to %s (vLLM was not started)", a.VMName, peer.Tags, tsTag, tsTag)
			}
			if peer.Online {
				a.infof("%s is online on the tailnet as %v with %v", a.VMName, peer.IPs, peer.Tags)
				return nil
			}
			lastOffline = true
		}
		a.sleep(5 * time.Second)
	}
	if lastOffline {
		return fmt.Errorf("%s appeared on the tailnet but did not come online within 120 s; vLLM was not started", a.VMName)
	}
	return fmt.Errorf("%s did not appear as a tailnet peer within 120 s; vLLM was not started (check the auth key and tailnet policy)", a.VMName)
}

func (a *App) reversePathCheck(ctx context.Context) error {
	out, err := a.Runner.Output(ctx, "tailscale", "ip", "-4")
	if err != nil {
		return fmt.Errorf("could not determine this host's Tailscale IPv4: %w", err)
	}
	localIP := strings.TrimSpace(strings.Split(string(out), "\n")[0])
	if localIP == "" {
		return fmt.Errorf("could not determine this host's Tailscale IPv4")
	}
	a.infof("checking that %s cannot reach this host (%s) over the tailnet", a.VMName, localIP)
	cmd := fmt.Sprintf("command -v ping >/dev/null 2>&1 && { if ping -c 2 -W 2 %s >/dev/null 2>&1; then echo OPEN; else echo BLOCKED; fi; }", gce.ShellQuote(localIP))
	pingOut, err := a.GCE.SSHOutput(ctx, a.VMName, a.Zone, cmd)
	if err != nil {
		return fmt.Errorf("reverse path check failed (cannot verify isolation): %w", err)
	}
	result := strings.TrimSpace(string(pingOut))
	if result == "OPEN" {
		return fmt.Errorf("REVERSE PATH OPEN: %s can ping %s. Remove any allow-all rule from the tailnet policy so %s has zero outbound grants, then rerun 'vllm-lab create' (vLLM was not started)", a.VMName, localIP, tsTag)
	}
	if result != "BLOCKED" {
		return fmt.Errorf("reverse path check returned unexpected output %q (expected BLOCKED); aborting rather than failing open", result)
	}
	a.infof("reverse path blocked as expected")
	return nil
}
