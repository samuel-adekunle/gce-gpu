package gce

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/samuel-adekunle/gce-gpu/internal/execx"
)

const (
	DefaultNetworkTag   = "vllm-lab"
	DefaultImageFamily  = "ubuntu-accelerator-2404-amd64-with-nvidia-580"
	DefaultImageProject = "ubuntu-os-accelerator-images"
)

// ResolveGcloudBin resolves the gcloud executable via GCLOUD, PATH, then ~/.local/bin/gcloud.
func ResolveGcloudBin(runner execx.Runner, getenv func(string) string) (string, error) {
	if getenv == nil {
		getenv = os.Getenv
	}
	if override := strings.TrimSpace(getenv("GCLOUD")); override != "" {
		return runner.LookPath(override)
	}
	if found, err := runner.LookPath("gcloud"); err == nil {
		return found, nil
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		candidate := filepath.Join(home, ".local", "bin", "gcloud")
		if found, err := runner.LookPath(candidate); err == nil {
			return found, nil
		}
	}
	return "", errors.New("gcloud binary not found (install gcloud or set GCLOUD=...)")
}

// ResolveProjectID resolves the GCP project via PROJECT_ID, GCP_PROJECT, then gcloud config.
func ResolveProjectID(ctx context.Context, runner execx.Runner, gcloudBin string, getenv func(string) string) (string, error) {
	if getenv == nil {
		getenv = os.Getenv
	}
	for _, key := range []string{"PROJECT_ID", "GCP_PROJECT"} {
		if v := strings.TrimSpace(getenv(key)); v != "" {
			return v, nil
		}
	}
	if gcloudBin == "" {
		var err error
		gcloudBin, err = ResolveGcloudBin(runner, getenv)
		if err != nil {
			return "", fmt.Errorf("GCP project not set: set PROJECT_ID, GCP_PROJECT, or run 'gcloud config set project <id>' (%w)", err)
		}
	}
	out, err := runner.Output(ctx, gcloudBin, "config", "get-value", "project", "--quiet")
	if err != nil {
		return "", fmt.Errorf("failed reading gcloud project config (set PROJECT_ID, GCP_PROJECT, or run 'gcloud config set project <id>'): %w", err)
	}
	project := strings.TrimSpace(string(out))
	if project != "" && project != "(unset)" {
		return project, nil
	}
	return "", errors.New("GCP project not set: set PROJECT_ID, GCP_PROJECT, or run 'gcloud config set project <id>'")
}

// L4Zones defines the fallback sweep order for 1x L4 (g2-standard-4) VMs.
var L4Zones = []string{
	"europe-west2-a", "europe-west2-b",
	"europe-west4-b", "europe-west4-c",
	"europe-west1-b", "europe-west1-c",
	"europe-west3-b", "europe-west3-c",
	"us-east4-a", "us-east4-b",
	"us-central1-a", "us-central1-b",
}

// T4Zones defines the fallback sweep order for 1x T4 (n1-standard-4) VMs.
var T4Zones = []string{
	"europe-west2-a", "europe-west2-b",
	"europe-west4-b", "europe-west1-b",
	"us-central1-a",
}

// ErrNotFound is returned by DescribeInstance only when GCE reports the VM does not exist.
var ErrNotFound = errors.New("instance not found")

// FlexInt64 unmarshals JSON integers serialized as either strings or numbers.
type FlexInt64 int64

func (f *FlexInt64) UnmarshalJSON(data []byte) error {
	s := strings.TrimSpace(string(data))
	if s == "" || s == "null" {
		*f = 0
		return nil
	}
	if len(s) >= 2 && s[0] == '"' && s[len(s)-1] == '"' {
		unquoted, err := strconv.Unquote(s)
		if err != nil {
			return err
		}
		if unquoted == "" {
			*f = 0
			return nil
		}
		v, err := strconv.ParseInt(unquoted, 10, 64)
		if err != nil {
			return err
		}
		*f = FlexInt64(v)
		return nil
	}
	v, err := strconv.ParseInt(s, 10, 64)
	if err != nil {
		return err
	}
	*f = FlexInt64(v)
	return nil
}

// DurationObject mirrors GCE scheduling.maxRunDuration.
type DurationObject struct {
	Seconds FlexInt64 `json:"seconds"`
}

// Scheduling mirrors the relevant fields of GCE instance scheduling metadata.
type Scheduling struct {
	ProvisioningModel string          `json:"provisioningModel"`
	MaxRunDuration    *DurationObject `json:"maxRunDuration"`
	TerminationTime   string          `json:"terminationTime"`
}

// AccessConfig mirrors a network interface access configuration.
type AccessConfig struct {
	NatIP string `json:"natIP"`
}

// NetworkInterface mirrors a GCE network interface entry.
type NetworkInterface struct {
	AccessConfigs []AccessConfig `json:"accessConfigs"`
}

// Instance is the typed subset of `gcloud compute instances describe/list --format=json`.
type Instance struct {
	Name               string             `json:"name"`
	Status             string             `json:"status"`
	MachineType        string             `json:"machineType"`
	Zone               string             `json:"zone"`
	LastStartTimestamp string             `json:"lastStartTimestamp"`
	Scheduling         Scheduling         `json:"scheduling"`
	NetworkInterfaces  []NetworkInterface `json:"networkInterfaces"`
}

// ShortMachineType returns the basename of the machineType resource URL.
func (i Instance) ShortMachineType() string {
	return path.Base(i.MachineType)
}

// ShortZone returns the basename of the zone resource URL.
func (i Instance) ShortZone() string {
	return path.Base(i.Zone)
}

// ExternalIP returns the first NAT IP attached to the primary NIC, if any.
func (i Instance) ExternalIP() string {
	if len(i.NetworkInterfaces) == 0 {
		return ""
	}
	for _, ac := range i.NetworkInterfaces[0].AccessConfigs {
		if ac.NatIP != "" {
			return ac.NatIP
		}
	}
	return ""
}

// ProvisioningModelOrDefault returns the scheduling provisioning model or STANDARD.
func (i Instance) ProvisioningModelOrDefault() string {
	if i.Scheduling.ProvisioningModel != "" {
		return i.Scheduling.ProvisioningModel
	}
	return "STANDARD"
}

// Disk is the typed subset of `gcloud compute disks list --format=json`.
type Disk struct {
	Name string `json:"name"`
	Zone string `json:"zone"`
}

// ShortZone returns the basename of the disk zone URL.
func (d Disk) ShortZone() string {
	return path.Base(d.Zone)
}

// Snapshot is the typed subset of `gcloud compute snapshots list --format=json`.
type Snapshot struct {
	Name              string `json:"name"`
	CreationTimestamp string `json:"creationTimestamp"`
}

// Quota mirrors a single GCE quota entry.
type Quota struct {
	Metric string  `json:"metric"`
	Limit  float64 `json:"limit"`
	Usage  float64 `json:"usage"`
}

// QuotaReport mirrors `gcloud compute project-info describe` and `regions describe`.
type QuotaReport struct {
	Quotas []Quota `json:"quotas"`
}

// ZoneCandidate pairs a zone with the machine type and optional accelerator flag.
type ZoneCandidate struct {
	Zone        string
	GPU         string
	MachineType string
	Accelerator string
}

// DefaultCandidates returns the standard L4 sweep followed by T4 fallback.
func DefaultCandidates() []ZoneCandidate {
	out := make([]ZoneCandidate, 0, len(L4Zones)+len(T4Zones))
	for _, z := range L4Zones {
		out = append(out, ZoneCandidate{
			Zone:        z,
			GPU:         "L4",
			MachineType: "g2-standard-4",
		})
	}
	for _, z := range T4Zones {
		out = append(out, ZoneCandidate{
			Zone:        z,
			GPU:         "T4",
			MachineType: "n1-standard-4",
			Accelerator: "type=nvidia-tesla-t4,count=1",
		})
	}
	return out
}

// CreateSpec defines VM creation parameters. Secrets are intentionally absent
// from this struct and must always be delivered over IAP SSH stdin.
type CreateSpec struct {
	VMName            string
	Zone              string
	MachineType       string
	ProvisioningModel string
	MaxRunDuration    string
	NetworkTag        string
	Labels            string
	ImageFamily       string
	ImageProject      string
	BootDiskSizeGB    int
	BootDiskName      string
	Accelerator       string
	ExtraMetadata     map[string]string
}

// RemoteFileOpts configures WriteRemoteFile.
type RemoteFileOpts struct {
	UseSudo bool
	Mode    string
	Atomic  bool
}

// Client wraps gcloud CLI operations against a single GCP project.
type Client struct {
	Runner    execx.Runner
	GcloudBin string
	ProjectID string
	Sleep     func(time.Duration)
}

// NewClient constructs a Client with safe defaults.
func NewClient(runner execx.Runner, gcloudBin, projectID string) *Client {
	if gcloudBin == "" {
		gcloudBin = "gcloud"
	}
	return &Client{
		Runner:    runner,
		GcloudBin: gcloudBin,
		ProjectID: projectID,
		Sleep:     time.Sleep,
	}
}

func (c *Client) sleep(d time.Duration) {
	if c.Sleep != nil {
		c.Sleep(d)
		return
	}
	time.Sleep(d)
}

func (c *Client) projectArgs(args ...string) []string {
	out := make([]string, 0, len(args)+3)
	out = append(out, "--project", c.ProjectID, "--quiet")
	out = append(out, args...)
	return out
}

func (c *Client) sshArgs(vmName, zone string, extra ...string) []string {
	out := make([]string, 0, len(extra)+8)
	out = append(out, "compute", "ssh", vmName,
		"--project", c.ProjectID,
		"--zone", zone,
		"--tunnel-through-iap",
		"--quiet",
	)
	out = append(out, extra...)
	return out
}

// RegionOf strips the trailing zone suffix (e.g. europe-west2-a -> europe-west2).
func RegionOf(zone string) string {
	idx := strings.LastIndex(zone, "-")
	if idx <= 0 {
		return zone
	}
	return zone[:idx]
}

// ShellQuote escapes s for safe POSIX single-quoted interpolation.
func ShellQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", "'\"'\"'") + "'"
}

// ShellJoin quotes every argument and joins with single spaces.
func ShellJoin(args []string) string {
	if len(args) == 0 {
		return ""
	}
	quoted := make([]string, len(args))
	for i, a := range args {
		quoted[i] = ShellQuote(a)
	}
	return strings.Join(quoted, " ")
}

func isNotFoundError(err error) bool {
	msg := err.Error()
	var cmdErr *execx.CommandError
	if errors.As(err, &cmdErr) && cmdErr.Stderr != "" {
		msg = cmdErr.Stderr + " " + msg
	}
	lower := strings.ToLower(msg)
	return strings.Contains(lower, "/instances/") && strings.Contains(lower, "was not found")
}

// IsFatalCreateError reports whether a VM creation failure indicates a config,
// auth, or duplicate-resource error where trying another zone cannot succeed.
func IsFatalCreateError(err error) bool {
	msg := err.Error()
	var cmdErr *execx.CommandError
	if errors.As(err, &cmdErr) && cmdErr.Stderr != "" {
		msg = cmdErr.Stderr + " " + msg
	}
	lower := strings.ToLower(msg)
	for _, needle := range []string{
		"permission_denied",
		"unauthenticated",
		"invalid argument",
		"invalid value",
		"already exists",
	} {
		if strings.Contains(lower, needle) {
			return true
		}
	}
	return false
}

// IsStockoutError reports whether a VM creation failure looks like zone
// capacity exhaustion or GPU unavailability.
func IsStockoutError(err error) bool {
	msg := err.Error()
	var cmdErr *execx.CommandError
	if errors.As(err, &cmdErr) && cmdErr.Stderr != "" {
		msg = cmdErr.Stderr + " " + msg
	}
	lower := strings.ToLower(msg)
	for _, needle := range []string{
		"zone_resource_pool_exhausted",
		"stockout",
		"does not have enough resources",
		"not available in zone",
		"resource pool exhausted",
		"quota_exceeded",
		"quota exceeded",
		"unsupported accelerator",
		"not found in zone",
	} {
		if strings.Contains(lower, needle) {
			return true
		}
	}
	return false
}

var forbiddenMetadataKeyFragments = []string{
	"api_key", "apikey", "api-key",
	"secret", "token", "password", "authkey", "auth_key", "auth-key",
}

func validateMetadata(extra map[string]string) error {
	for k := range extra {
		lk := strings.ToLower(k)
		for _, frag := range forbiddenMetadataKeyFragments {
			if strings.Contains(lk, frag) {
				return fmt.Errorf("refusing to pass secret-like metadata key %q on GCE instance creation; pipe secrets over IAP SSH stdin instead", k)
			}
		}
	}
	return nil
}

// DescribeInstance returns the typed instance record for vmName in zone.
// It returns ErrNotFound only when GCE explicitly states the VM was not found.
func (c *Client) DescribeInstance(ctx context.Context, vmName, zone string) (*Instance, error) {
	out, err := c.Runner.Output(ctx, c.GcloudBin, c.projectArgs(
		"compute", "instances", "describe", vmName, "--zone", zone, "--format=json",
	)...)
	if err != nil {
		if isNotFoundError(err) {
			return nil, ErrNotFound
		}
		return nil, fmt.Errorf("gcloud could not describe %s in %s: %w", vmName, zone, err)
	}
	var inst Instance
	if err := json.Unmarshal(out, &inst); err != nil {
		return nil, fmt.Errorf("parse instance JSON for %s: %w", vmName, err)
	}
	return &inst, nil
}

// InstanceStatus returns the GCE instance status string, or "ABSENT".
func (c *Client) InstanceStatus(ctx context.Context, vmName, zone string) (string, error) {
	inst, err := c.DescribeInstance(ctx, vmName, zone)
	if err != nil {
		if errors.Is(err, ErrNotFound) {
			return "ABSENT", nil
		}
		return "", err
	}
	return inst.Status, nil
}

// ListInstances returns matching instances using --format=json.
func (c *Client) ListInstances(ctx context.Context, filter string) ([]Instance, error) {
	args := []string{"compute", "instances", "list", "--format=json"}
	if filter != "" {
		args = append(args, "--filter="+filter)
	}
	out, err := c.Runner.Output(ctx, c.GcloudBin, c.projectArgs(args...)...)
	if err != nil {
		return nil, fmt.Errorf("list instances (%s): %w", filter, err)
	}
	trimmed := bytes.TrimSpace(out)
	if len(trimmed) == 0 {
		return nil, nil
	}
	var items []Instance
	if err := json.Unmarshal(trimmed, &items); err != nil {
		return nil, fmt.Errorf("parse instances list JSON: %w", err)
	}
	return items, nil
}

// ListDisks returns matching disks using --format=json.
func (c *Client) ListDisks(ctx context.Context, filter string) ([]Disk, error) {
	args := []string{"compute", "disks", "list", "--format=json"}
	if filter != "" {
		args = append(args, "--filter="+filter)
	}
	out, err := c.Runner.Output(ctx, c.GcloudBin, c.projectArgs(args...)...)
	if err != nil {
		return nil, fmt.Errorf("list disks (%s): %w", filter, err)
	}
	trimmed := bytes.TrimSpace(out)
	if len(trimmed) == 0 {
		return nil, nil
	}
	var items []Disk
	if err := json.Unmarshal(trimmed, &items); err != nil {
		return nil, fmt.Errorf("parse disks list JSON: %w", err)
	}
	return items, nil
}

// ListSnapshots returns matching snapshots sorted newest-first by CreationTimestamp.
func (c *Client) ListSnapshots(ctx context.Context, filter string) ([]Snapshot, error) {
	args := []string{"compute", "snapshots", "list", "--format=json"}
	if filter != "" {
		args = append(args, "--filter="+filter)
	}
	out, err := c.Runner.Output(ctx, c.GcloudBin, c.projectArgs(args...)...)
	if err != nil {
		return nil, fmt.Errorf("list snapshots (%s): %w", filter, err)
	}
	trimmed := bytes.TrimSpace(out)
	if len(trimmed) == 0 {
		return nil, nil
	}
	var items []Snapshot
	if err := json.Unmarshal(trimmed, &items); err != nil {
		return nil, fmt.Errorf("parse snapshots list JSON: %w", err)
	}
	sort.Slice(items, func(i, j int) bool {
		return items[i].CreationTimestamp > items[j].CreationTimestamp
	})
	return items, nil
}

// BuildCreateArgs constructs the gcloud compute instances create argument list.
func (c *Client) BuildCreateArgs(spec CreateSpec) ([]string, error) {
	if err := validateMetadata(spec.ExtraMetadata); err != nil {
		return nil, err
	}
	tag := spec.NetworkTag
	if tag == "" {
		tag = DefaultNetworkTag
	}
	prov := spec.ProvisioningModel
	if prov == "" {
		prov = "STANDARD"
	}
	metadataParts := []string{"enable-oslogin=TRUE", "block-project-ssh-keys=TRUE"}
	if len(spec.ExtraMetadata) > 0 {
		keys := make([]string, 0, len(spec.ExtraMetadata))
		for k := range spec.ExtraMetadata {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			metadataParts = append(metadataParts, k+"="+spec.ExtraMetadata[k])
		}
	}
	args := []string{
		"compute", "instances", "create", spec.VMName,
		"--zone", spec.Zone,
		"--machine-type=" + spec.MachineType,
		"--maintenance-policy=TERMINATE",
		"--provisioning-model=" + prov,
		"--no-restart-on-failure",
		"--no-service-account", "--no-scopes",
		"--tags=" + tag,
	}
	if spec.Labels != "" {
		args = append(args, "--labels="+spec.Labels)
	}
	args = append(args,
		"--metadata="+strings.Join(metadataParts, ","),
		"--shielded-vtpm", "--shielded-integrity-monitoring",
	)
	if spec.MaxRunDuration != "" && spec.MaxRunDuration != "none" {
		args = append(args, "--instance-termination-action=STOP", "--max-run-duration="+spec.MaxRunDuration)
	} else if prov == "SPOT" {
		args = append(args, "--instance-termination-action=STOP")
	}
	if spec.Accelerator != "" {
		args = append(args, "--accelerator="+spec.Accelerator)
	}
	if spec.BootDiskName != "" {
		args = append(args, fmt.Sprintf("--disk=name=%s,boot=yes,auto-delete=yes", spec.BootDiskName))
	} else {
		imgFam := spec.ImageFamily
		if imgFam == "" {
			imgFam = DefaultImageFamily
		}
		imgProj := spec.ImageProject
		if imgProj == "" {
			imgProj = DefaultImageProject
		}
		args = append(args,
			"--image-family="+imgFam,
			"--image-project="+imgProj,
			fmt.Sprintf("--boot-disk-size=%dGB", spec.BootDiskSizeGB),
			"--boot-disk-type=pd-balanced",
			"--boot-disk-auto-delete",
		)
	}
	return c.projectArgs(args...), nil
}

// CreateInstance provisions a single GCE instance.
func (c *Client) CreateInstance(ctx context.Context, spec CreateSpec) error {
	args, err := c.BuildCreateArgs(spec)
	if err != nil {
		return err
	}
	return c.Runner.Run(ctx, c.GcloudBin, args...)
}

// CreateInstanceWithFallback tries each ZoneCandidate in order until one succeeds.
// Fatal auth/config errors abort immediately rather than sweeping remaining zones.
func (c *Client) CreateInstanceWithFallback(
	ctx context.Context,
	base CreateSpec,
	candidates []ZoneCandidate,
	onAttempt func(ZoneCandidate),
) (ZoneCandidate, error) {
	if len(candidates) == 0 {
		return ZoneCandidate{}, errors.New("no zone candidates configured")
	}
	var lastErr error
	for _, cand := range candidates {
		if ctx.Err() != nil {
			return ZoneCandidate{}, ctx.Err()
		}
		spec := base
		spec.Zone = cand.Zone
		spec.MachineType = cand.MachineType
		spec.Accelerator = cand.Accelerator
		if onAttempt != nil {
			onAttempt(cand)
		}
		err := c.CreateInstance(ctx, spec)
		if err == nil {
			return cand, nil
		}
		if ctx.Err() != nil || IsFatalCreateError(err) || !IsStockoutError(err) {
			return ZoneCandidate{}, err
		}
		lastErr = err
	}
	return ZoneCandidate{}, fmt.Errorf("no GPU capacity available in configured zones: %w", lastErr)
}

func (c *Client) StartInstance(ctx context.Context, vmName, zone string) error {
	return c.Runner.Run(ctx, c.GcloudBin, c.projectArgs("compute", "instances", "start", vmName, "--zone", zone)...)
}

func (c *Client) StopInstance(ctx context.Context, vmName, zone string) error {
	return c.Runner.Run(ctx, c.GcloudBin, c.projectArgs("compute", "instances", "stop", vmName, "--zone", zone)...)
}

func (c *Client) DeleteInstance(ctx context.Context, vmName, zone string, deleteDisksAll bool) error {
	args := []string{"compute", "instances", "delete", vmName, "--zone", zone}
	if deleteDisksAll {
		args = append(args, "--delete-disks=all")
	}
	return c.Runner.Run(ctx, c.GcloudBin, c.projectArgs(args...)...)
}

func (c *Client) CreateDiskFromSnapshot(ctx context.Context, name, zone, snapshot, diskType string, sizeGB int, labels string) error {
	args := []string{
		"compute", "disks", "create", name,
		"--zone", zone,
		"--source-snapshot=" + snapshot,
		"--type=" + diskType,
		fmt.Sprintf("--size=%dGB", sizeGB),
	}
	if labels != "" {
		args = append(args, "--labels="+labels)
	}
	return c.Runner.Run(ctx, c.GcloudBin, c.projectArgs(args...)...)
}

func (c *Client) DeleteDisk(ctx context.Context, name, zone string) error {
	return c.Runner.Run(ctx, c.GcloudBin, c.projectArgs("compute", "disks", "delete", name, "--zone", zone)...)
}

func (c *Client) CreateSnapshot(ctx context.Context, snapName, sourceDisk, sourceZone, storageLocation, labels string) error {
	args := []string{
		"compute", "snapshots", "create", snapName,
		"--source-disk=" + sourceDisk,
		"--source-disk-zone=" + sourceZone,
		"--storage-location=" + storageLocation,
	}
	if labels != "" {
		args = append(args, "--labels="+labels)
	}
	return c.Runner.Run(ctx, c.GcloudBin, c.projectArgs(args...)...)
}

func (c *Client) DeleteSnapshot(ctx context.Context, name string) error {
	return c.Runner.Run(ctx, c.GcloudBin, c.projectArgs("compute", "snapshots", "delete", name)...)
}

func (c *Client) DescribeProjectInfo(ctx context.Context) (*QuotaReport, error) {
	out, err := c.Runner.Output(ctx, c.GcloudBin, c.projectArgs("compute", "project-info", "describe", "--format=json")...)
	if err != nil {
		return nil, fmt.Errorf("describe project-info: %w", err)
	}
	var report QuotaReport
	if err := json.Unmarshal(out, &report); err != nil {
		return nil, fmt.Errorf("parse project-info JSON: %w", err)
	}
	return &report, nil
}

func (c *Client) DescribeRegion(ctx context.Context, region string) (*QuotaReport, error) {
	out, err := c.Runner.Output(ctx, c.GcloudBin, c.projectArgs("compute", "regions", "describe", region, "--format=json")...)
	if err != nil {
		return nil, fmt.Errorf("describe region %s: %w", region, err)
	}
	var report QuotaReport
	if err := json.Unmarshal(out, &report); err != nil {
		return nil, fmt.Errorf("parse region %s JSON: %w", region, err)
	}
	return &report, nil
}

// SSH runs a remote command over IAP SSH.
func (c *Client) SSH(ctx context.Context, vmName, zone, command string) error {
	return c.Runner.Run(ctx, c.GcloudBin, c.sshArgs(vmName, zone, "--command", command)...)
}

// SSHInteractive opens an interactive IAP SSH session (or runs a remote shell command).
func (c *Client) SSHInteractive(ctx context.Context, vmName, zone string, commandArgs []string) error {
	if len(commandArgs) == 0 {
		return c.Runner.Run(ctx, c.GcloudBin, c.sshArgs(vmName, zone)...)
	}
	return c.Runner.Run(ctx, c.GcloudBin, c.sshArgs(vmName, zone, "--command", strings.Join(commandArgs, " "))...)
}

// SSHOutput runs a remote command over IAP SSH and captures stdout.
func (c *Client) SSHOutput(ctx context.Context, vmName, zone, command string) ([]byte, error) {
	return c.Runner.Output(ctx, c.GcloudBin, c.sshArgs(vmName, zone, "--command", command)...)
}

// SSHStdin runs a remote command over IAP SSH with stdin piped directly to the process.
func (c *Client) SSHStdin(ctx context.Context, vmName, zone string, stdin io.Reader, command string) error {
	return c.Runner.RunWithStdin(ctx, stdin, c.GcloudBin, c.sshArgs(vmName, zone, "--command", command)...)
}

// WriteRemoteFile streams content over IAP SSH stdin into remotePath without ever
// exposing the content in CLI argv or GCE metadata.
func (c *Client) WriteRemoteFile(ctx context.Context, vmName, zone, remotePath string, content []byte, opts RemoteFileOpts) error {
	mode := opts.Mode
	if mode == "" {
		mode = "0600"
	}
	dir := path.Dir(remotePath)
	umask := "077"
	if mode == "0644" || mode == "0755" {
		umask = "022"
	}
	var script string
	if opts.Atomic {
		tmpPath := remotePath + ".new"
		script = fmt.Sprintf(
			"umask %s; mkdir -p %s; cat > %s && chmod %s %s && mv -f %s %s",
			umask, ShellQuote(dir), ShellQuote(tmpPath), mode, ShellQuote(tmpPath), ShellQuote(tmpPath), ShellQuote(remotePath),
		)
	} else {
		script = fmt.Sprintf(
			"umask %s; mkdir -p %s; cat > %s && chmod %s %s",
			umask, ShellQuote(dir), ShellQuote(remotePath), mode, ShellQuote(remotePath),
		)
	}
	var remoteCmd string
	if opts.UseSudo {
		remoteCmd = "sudo sh -c " + ShellQuote(script)
	} else {
		remoteCmd = "sh -c " + ShellQuote(script)
	}
	return c.SSHStdin(ctx, vmName, zone, bytes.NewReader(content), remoteCmd)
}

// WaitForSSH polls IAP SSH until `true` succeeds or attempts are exhausted.
func (c *Client) WaitForSSH(ctx context.Context, vmName, zone string, attempts int, interval time.Duration) error {
	for i := 0; i < attempts; i++ {
		probeCtx, cancel := context.WithTimeout(ctx, 60*time.Second)
		_, err := c.Runner.Output(probeCtx, c.GcloudBin, c.sshArgs(vmName, zone, "--command", "true")...)
		cancel()
		if err == nil {
			return nil
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		c.sleep(interval)
	}
	return fmt.Errorf("IAP SSH to %s in %s did not become ready after %d attempts", vmName, zone, attempts)
}

// LoadState parses a KEY=VALUE state file. A missing file yields an empty map and nil error.
func LoadState(filePath string) (map[string]string, error) {
	data, err := os.ReadFile(filePath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return map[string]string{}, nil
		}
		return nil, err
	}
	state := make(map[string]string)
	for _, raw := range strings.Split(string(data), "\n") {
		line := strings.TrimSpace(raw)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		k = strings.TrimSpace(k)
		v = strings.TrimSpace(v)
		if len(v) >= 2 && ((v[0] == '"' && v[len(v)-1] == '"') || (v[0] == '\'' && v[len(v)-1] == '\'')) {
			v = v[1 : len(v)-1]
		}
		state[k] = v
	}
	return state, nil
}

// SaveState atomically writes a KEY=VALUE state file with 0600 permissions inside a 0700 directory.
func SaveState(filePath string, orderedKeys []string, kv map[string]string) error {
	dir := filepath.Dir(filePath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	if err := os.Chmod(dir, 0o700); err != nil {
		return err
	}
	var buf bytes.Buffer
	seen := make(map[string]bool, len(orderedKeys))
	for _, k := range orderedKeys {
		seen[k] = true
		fmt.Fprintf(&buf, "%s=%s\n", k, kv[k])
	}
	var extra []string
	for k := range kv {
		if !seen[k] {
			extra = append(extra, k)
		}
	}
	sort.Strings(extra)
	for _, k := range extra {
		fmt.Fprintf(&buf, "%s=%s\n", k, kv[k])
	}
	return writeFileAtomic(filePath, buf.Bytes(), 0o600)
}

// GenerateKey generates a random URL-safe base64 key from numBytes random bytes
// with no trailing newline (for numBytes == 48, returns 64 chars of [A-Za-z0-9_-]).
func GenerateKey(numBytes int) (string, error) {
	if numBytes <= 0 {
		return "", fmt.Errorf("numBytes must be positive, got %d", numBytes)
	}
	raw := make([]byte, numBytes)
	if _, err := rand.Read(raw); err != nil {
		return "", err
	}
	return base64.RawURLEncoding.EncodeToString(raw), nil
}

// WriteKeyFile atomically writes key to filePath with 0600 permissions inside a 0700 directory.
func WriteKeyFile(filePath, key string) error {
	dir := filepath.Dir(filePath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	if info, err := os.Stat(dir); err != nil {
		return err
	} else if info.Mode().Perm()&0o077 != 0 {
		if err := os.Chmod(dir, 0o700); err != nil {
			return err
		}
	}
	return writeFileAtomic(filePath, []byte(key), 0o600)
}

// EnsureKeyFile ensures a random URL-safe base64 key exists at filePath with 0600 mode.
// It returns the key and whether a new key was generated.
func EnsureKeyFile(filePath string, numBytes int) (string, bool, error) {
	dir := filepath.Dir(filePath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return "", false, err
	}
	if err := os.Chmod(dir, 0o700); err != nil {
		return "", false, err
	}
	data, err := os.ReadFile(filePath)
	if err == nil && len(bytes.TrimSpace(data)) > 0 {
		if err := os.Chmod(filePath, 0o600); err != nil {
			return "", false, err
		}
		return string(bytes.TrimSpace(data)), false, nil
	}
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return "", false, err
	}
	key, err := GenerateKey(numBytes)
	if err != nil {
		return "", false, err
	}
	if err := WriteKeyFile(filePath, key); err != nil {
		return "", false, err
	}
	return key, true, nil
}

func writeFileAtomic(filePath string, content []byte, perm os.FileMode) error {
	dir := filepath.Dir(filePath)
	tmp, err := os.CreateTemp(dir, ".tmp-*")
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
	if _, err := tmp.Write(content); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Chmod(tmpPath, perm); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, filePath); err != nil {
		return err
	}
	cleanup = false
	return nil
}
