package gce

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/samuel-adekunle/gce-gpu/internal/execx"
)

const testProjectID = "test-project"

func TestStateEnvRoundTripAndMode0600(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "cfg")
	path := filepath.Join(dir, "state.env")

	// Missing file returns empty map without error.
	empty, err := LoadState(path)
	if err != nil {
		t.Fatalf("LoadState missing: %v", err)
	}
	if len(empty) != 0 {
		t.Fatalf("expected empty state, got %v", empty)
	}

	want := map[string]string{
		"ZONE":         "europe-west4-b",
		"MACHINE_TYPE": "g2-standard-4",
		"MODEL":        "gemma4-12b-w4a16",
		"PROVISIONING": "SPOT",
	}
	keys := []string{"ZONE", "MACHINE_TYPE", "MODEL", "PROVISIONING"}
	if err := SaveState(path, keys, want); err != nil {
		t.Fatalf("SaveState: %v", err)
	}

	info, err := os.Stat(path)
	if err != nil {
		t.Fatalf("Stat state.env: %v", err)
	}
	if got := info.Mode().Perm(); got != 0o600 {
		t.Fatalf("state.env mode = %o, want 0600", got)
	}
	dirInfo, err := os.Stat(dir)
	if err != nil {
		t.Fatalf("Stat dir: %v", err)
	}
	if got := dirInfo.Mode().Perm(); got != 0o700 {
		t.Fatalf("config dir mode = %o, want 0700", got)
	}

	got, err := LoadState(path)
	if err != nil {
		t.Fatalf("LoadState: %v", err)
	}
	for k, w := range want {
		if got[k] != w {
			t.Fatalf("state[%s] = %q, want %q", k, got[k], w)
		}
	}
}

func TestEnsureKeyFileMode0600(t *testing.T) {
	path := filepath.Join(t.TempDir(), "keys", "api-key")
	k1, created, err := EnsureKeyFile(path, 48)
	if err != nil {
		t.Fatalf("EnsureKeyFile: %v", err)
	}
	if !created || len(k1) < 32 {
		t.Fatalf("unexpected generated key: created=%v len=%d", created, len(k1))
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatalf("Stat: %v", err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("mode = %o, want 0600", info.Mode().Perm())
	}
	k2, created2, err := EnsureKeyFile(path, 48)
	if err != nil {
		t.Fatalf("second EnsureKeyFile: %v", err)
	}
	if created2 || k2 != k1 {
		t.Fatalf("expected existing key reused: created=%v match=%v", created2, k2 == k1)
	}
}

func TestGenerateKeyAndWriteKeyFile(t *testing.T) {
	if _, err := GenerateKey(0); err == nil {
		t.Fatal("expected error for numBytes <= 0")
	}
	k1, err := GenerateKey(48)
	if err != nil {
		t.Fatalf("GenerateKey(48): %v", err)
	}
	k2, err := GenerateKey(48)
	if err != nil {
		t.Fatalf("second GenerateKey(48): %v", err)
	}
	if len(k1) != 64 || strings.ContainsAny(k1, "\r\n+/=") {
		t.Fatalf("unexpected generated key format: len=%d", len(k1))
	}
	if k1 == k2 {
		t.Fatal("expected distinct random keys")
	}

	dir := filepath.Join(t.TempDir(), "keys")
	path := filepath.Join(dir, "api-key")
	if err := WriteKeyFile(path, k1); err != nil {
		t.Fatalf("WriteKeyFile create: %v", err)
	}
	dirInfo, err := os.Stat(dir)
	if err != nil {
		t.Fatalf("Stat dir: %v", err)
	}
	if dirInfo.Mode().Perm() != 0o700 {
		t.Fatalf("dir mode = %o, want 0700", dirInfo.Mode().Perm())
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatalf("Stat file: %v", err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("file mode = %o, want 0600", info.Mode().Perm())
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	if string(got) != k1 {
		t.Fatalf("file content mismatch: len=%d want %d", len(got), len(k1))
	}

	if err := WriteKeyFile(path, k2); err != nil {
		t.Fatalf("WriteKeyFile overwrite: %v", err)
	}
	got2, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile overwrite: %v", err)
	}
	if string(got2) != k2 {
		t.Fatal("overwritten file content mismatch")
	}
}

func TestCreateInstanceWithFallbackOnStockout(t *testing.T) {
	fake := &execx.FakeRunner{
		Handler: func(call execx.Call) execx.FakeResponse {
			joined := strings.Join(call.Args, " ")
			if strings.Contains(joined, "europe-west2-a") {
				return execx.FakeResponse{
					Err:    errors.New("exit status 1"),
					Stderr: "ERROR: (gcloud.compute.instances.create) ZONE_RESOURCE_POOL_EXHAUSTED",
				}
			}
			if strings.Contains(joined, "europe-west2-b") {
				return execx.FakeResponse{
					Err:    errors.New("exit status 1"),
					Stderr: "ERROR: does not have enough resources available to fulfill the request",
				}
			}
			return execx.FakeResponse{}
		},
	}
	client := NewClient(fake, "/usr/bin/gcloud", testProjectID)
	candidates := []ZoneCandidate{
		{Zone: "europe-west2-a", GPU: "L4", MachineType: "g2-standard-4"},
		{Zone: "europe-west2-b", GPU: "L4", MachineType: "g2-standard-4"},
		{Zone: "europe-west4-b", GPU: "T4", MachineType: "n1-standard-4", Accelerator: "type=nvidia-tesla-t4,count=1"},
	}
	chosen, err := client.CreateInstanceWithFallback(context.Background(), CreateSpec{
		VMName:         "test-vm",
		NetworkTag:     DefaultNetworkTag,
		BootDiskSizeGB: 50,
	}, candidates, nil)
	if err != nil {
		t.Fatalf("CreateInstanceWithFallback: %v", err)
	}
	if chosen.Zone != "europe-west4-b" || chosen.GPU != "T4" {
		t.Fatalf("chosen = %+v, want europe-west4-b T4", chosen)
	}
	calls := fake.SnapshotCalls()
	if len(calls) != 3 {
		t.Fatalf("expected 3 create attempts, got %d", len(calls))
	}
	lastArgs := strings.Join(calls[2].Args, " ")
	if !strings.Contains(lastArgs, "--accelerator=type=nvidia-tesla-t4,count=1") {
		t.Fatalf("missing T4 accelerator flag in %s", lastArgs)
	}
}

func TestCreateInstanceFailsFastOnAuthError(t *testing.T) {
	fake := &execx.FakeRunner{
		Handler: func(call execx.Call) execx.FakeResponse {
			return execx.FakeResponse{
				Err:    errors.New("exit status 1"),
				Stderr: "PERMISSION_DENIED: missing compute.instances.create",
			}
		},
	}
	client := NewClient(fake, "/usr/bin/gcloud", testProjectID)
	_, err := client.CreateInstanceWithFallback(context.Background(), CreateSpec{
		VMName:         "test-vm",
		BootDiskSizeGB: 50,
	}, DefaultCandidates(), nil)
	if err == nil {
		t.Fatal("expected error")
	}
	if got := len(fake.SnapshotCalls()); got != 1 {
		t.Fatalf("expected fail-fast after 1 attempt, got %d", got)
	}

	// Unknown non-stockout error also fails fast.
	unknownFake := &execx.FakeRunner{
		Handler: func(call execx.Call) execx.FakeResponse {
			return execx.FakeResponse{
				Err:    errors.New("exit status 1"),
				Stderr: "INTERNAL: transient backend rpc error",
			}
		},
	}
	unknownClient := NewClient(unknownFake, "/usr/bin/gcloud", testProjectID)
	if _, err := unknownClient.CreateInstanceWithFallback(context.Background(), CreateSpec{
		VMName:         "test-vm",
		BootDiskSizeGB: 50,
	}, DefaultCandidates(), nil); err == nil {
		t.Fatal("expected error")
	}
	if got := len(unknownFake.SnapshotCalls()); got != 1 {
		t.Fatalf("expected fail-fast on non-stockout error, got %d attempts", got)
	}

	// Project/zone not-found must NOT be classified as instance ErrNotFound.
	projNotFound := &execx.FakeRunner{
		Handler: func(call execx.Call) execx.FakeResponse {
			return execx.FakeResponse{
				Err:    errors.New("exit status 1"),
				Stderr: "ERROR: The resource 'projects/bad-proj' was not found",
			}
		},
	}
	pnfClient := NewClient(projNotFound, "/usr/bin/gcloud", "bad-proj")
	if _, err := pnfClient.DescribeInstance(context.Background(), "gpu-lab", "europe-west2-a"); err == nil || errors.Is(err, ErrNotFound) {
		t.Fatalf("expected non-ErrNotFound error for missing project, got %v", err)
	}
}

func TestCreateInstanceRejectsSecretMetadata(t *testing.T) {
	fake := &execx.FakeRunner{}
	client := NewClient(fake, "/usr/bin/gcloud", testProjectID)
	err := client.CreateInstance(context.Background(), CreateSpec{
		VMName:         "test-vm",
		Zone:           "europe-west2-a",
		MachineType:    "g2-standard-4",
		BootDiskSizeGB: 150,
		ExtraMetadata:  map[string]string{"vllm-api-key": "super-secret"},
	})
	if err == nil {
		t.Fatal("expected error for secret-like metadata key")
	}
	if len(fake.SnapshotCalls()) != 0 {
		t.Fatal("gcloud must not be invoked when secret metadata is rejected")
	}
}

func TestWriteRemoteFilePipesSecretViaStdinOnly(t *testing.T) {
	fake := &execx.FakeRunner{}
	client := NewClient(fake, "/usr/bin/gcloud", testProjectID)
	secret := "VLLM_API_KEY=super_secret_token_1234567890123456\n"
	err := client.WriteRemoteFile(context.Background(), "gpu-lab", "europe-west2-a", "/etc/vllm/api.env", []byte(secret), RemoteFileOpts{
		UseSudo: true,
		Mode:    "0600",
		Atomic:  true,
	})
	if err != nil {
		t.Fatalf("WriteRemoteFile: %v", err)
	}
	calls := fake.SnapshotCalls()
	if len(calls) != 1 {
		t.Fatalf("expected 1 call, got %d", len(calls))
	}
	if calls[0].Method != "RunWithStdin" {
		t.Fatalf("expected RunWithStdin, got %s", calls[0].Method)
	}
	if string(calls[0].Stdin) != secret {
		t.Fatalf("stdin mismatch: got %q", string(calls[0].Stdin))
	}
	for _, arg := range calls[0].Args {
		if strings.Contains(arg, "super_secret_token") {
			t.Fatalf("secret leaked into argv: %q", arg)
		}
	}
}

func TestDescribeInstanceNotFoundAndFlexInt64(t *testing.T) {
	fake := &execx.FakeRunner{
		Handler: func(call execx.Call) execx.FakeResponse {
			if strings.Contains(strings.Join(call.Args, " "), "missing-vm") {
				return execx.FakeResponse{
					Err:    errors.New("exit status 1"),
					Stderr: "ERROR: The resource 'projects/p/zones/z/instances/missing-vm' was not found",
				}
			}
			return execx.FakeResponse{
				Stdout: []byte(`{
					"name": "gpu-lab",
					"status": "RUNNING",
					"machineType": "https://www.googleapis.com/compute/v1/projects/p/zones/z/machineTypes/g2-standard-4",
					"zone": "https://www.googleapis.com/compute/v1/projects/p/zones/europe-west2-a",
					"scheduling": {"provisioningModel": "SPOT", "maxRunDuration": {"seconds": "14400"}},
					"networkInterfaces": [{"accessConfigs": [{"natIP": "34.1.2.3"}]}]
				}`),
			}
		},
	}
	client := NewClient(fake, "/usr/bin/gcloud", testProjectID)
	client.Sleep = func(time.Duration) {}

	if _, err := client.DescribeInstance(context.Background(), "missing-vm", "europe-west2-a"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("expected ErrNotFound, got %v", err)
	}
	inst, err := client.DescribeInstance(context.Background(), "gpu-lab", "europe-west2-a")
	if err != nil {
		t.Fatalf("DescribeInstance: %v", err)
	}
	if inst.ShortMachineType() != "g2-standard-4" || inst.ShortZone() != "europe-west2-a" || inst.ExternalIP() != "34.1.2.3" {
		t.Fatalf("unexpected parsed instance: %+v", inst)
	}
	if inst.Scheduling.MaxRunDuration == nil || inst.Scheduling.MaxRunDuration.Seconds != 14400 {
		t.Fatalf("unexpected maxRunDuration: %+v", inst.Scheduling.MaxRunDuration)
	}
}

func TestSSHInteractiveJoinsCommandForRemoteShell(t *testing.T) {
	fake := &execx.FakeRunner{}
	client := NewClient(fake, "/usr/bin/gcloud", testProjectID)

	tests := []struct {
		name    string
		args    []string
		wantCmd string
		hasCmd  bool
	}{
		{
			name:   "interactive",
			args:   nil,
			hasCmd: false,
		},
		{
			name:    "multi-token command",
			args:    []string{"sudo", "journalctl", "-u", "vllm", "-n", "200", "--no-pager"},
			wantCmd: "sudo journalctl -u vllm -n 200 --no-pager",
			hasCmd:  true,
		},
		{
			name:    "compound shell command",
			args:    []string{"systemctl is-active vllm && echo ok"},
			wantCmd: "systemctl is-active vllm && echo ok",
			hasCmd:  true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			before := len(fake.SnapshotCalls())
			if err := client.SSHInteractive(context.Background(), "gpu-lab", "europe-west2-a", tc.args); err != nil {
				t.Fatalf("SSHInteractive: %v", err)
			}
			calls := fake.SnapshotCalls()
			if len(calls) != before+1 {
				t.Fatalf("expected 1 new call, got %d", len(calls)-before)
			}
			gotArgs := calls[len(calls)-1].Args
			cmdIdx := -1
			for i, a := range gotArgs {
				if a == "--command" {
					cmdIdx = i
					break
				}
			}
			if !tc.hasCmd {
				if cmdIdx != -1 {
					t.Fatalf("unexpected --command flag in %v", gotArgs)
				}
				return
			}
			if cmdIdx == -1 || cmdIdx+1 >= len(gotArgs) {
				t.Fatalf("missing --command value in %v", gotArgs)
			}
			if got := gotArgs[cmdIdx+1]; got != tc.wantCmd {
				t.Fatalf("--command = %q, want %q", got, tc.wantCmd)
			}
		})
	}
}
