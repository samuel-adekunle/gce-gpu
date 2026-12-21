package execx

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strings"
)

// Runner abstracts external command execution so GCE, Tailscale, Podman, and
// systemd workflows can be unit tested without spawning real processes.
type Runner interface {
	Run(ctx context.Context, name string, args ...string) error
	RunWithStdin(ctx context.Context, stdin io.Reader, name string, args ...string) error
	Output(ctx context.Context, name string, args ...string) ([]byte, error)
	LookPath(file string) (string, error)
}

// CommandError wraps a failed command together with its captured stderr.
type CommandError struct {
	Name   string
	Args   []string
	Err    error
	Stderr string
}

func (e *CommandError) Error() string {
	detail := strings.TrimSpace(e.Stderr)
	if detail != "" {
		return fmt.Sprintf("%s %s: %v: %s", e.Name, strings.Join(e.Args, " "), e.Err, detail)
	}
	return fmt.Sprintf("%s %s: %v", e.Name, strings.Join(e.Args, " "), e.Err)
}

func (e *CommandError) Unwrap() error {
	return e.Err
}

// OSRunner executes real commands via os/exec.
type OSRunner struct {
	Stdin  io.Reader
	Stdout io.Writer
	Stderr io.Writer
}

// NewOSRunner returns an OSRunner wired to standard OS streams.
func NewOSRunner() *OSRunner {
	return &OSRunner{
		Stdin:  os.Stdin,
		Stdout: os.Stdout,
		Stderr: os.Stderr,
	}
}

func (r *OSRunner) stdin() io.Reader {
	if r.Stdin != nil {
		return r.Stdin
	}
	return os.Stdin
}

func (r *OSRunner) stdout() io.Writer {
	if r.Stdout != nil {
		return r.Stdout
	}
	return os.Stdout
}

func (r *OSRunner) stderr() io.Writer {
	if r.Stderr != nil {
		return r.Stderr
	}
	return os.Stderr
}

func (r *OSRunner) Run(ctx context.Context, name string, args ...string) error {
	cmd := exec.CommandContext(ctx, name, args...)
	cmd.Stdin = r.stdin()
	cmd.Stdout = r.stdout()
	var errBuf bytes.Buffer
	cmd.Stderr = io.MultiWriter(r.stderr(), &errBuf)
	if err := cmd.Run(); err != nil {
		return &CommandError{
			Name:   name,
			Args:   append([]string(nil), args...),
			Err:    err,
			Stderr: errBuf.String(),
		}
	}
	return nil
}

func (r *OSRunner) RunWithStdin(ctx context.Context, stdin io.Reader, name string, args ...string) error {
	cmd := exec.CommandContext(ctx, name, args...)
	cmd.Stdin = stdin
	cmd.Stdout = r.stdout()
	var errBuf bytes.Buffer
	cmd.Stderr = io.MultiWriter(r.stderr(), &errBuf)
	if err := cmd.Run(); err != nil {
		return &CommandError{
			Name:   name,
			Args:   append([]string(nil), args...),
			Err:    err,
			Stderr: errBuf.String(),
		}
	}
	return nil
}

func (r *OSRunner) Output(ctx context.Context, name string, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, name, args...)
	var outBuf, errBuf bytes.Buffer
	cmd.Stdout = &outBuf
	cmd.Stderr = &errBuf
	if err := cmd.Run(); err != nil {
		return outBuf.Bytes(), &CommandError{
			Name:   name,
			Args:   append([]string(nil), args...),
			Err:    err,
			Stderr: errBuf.String(),
		}
	}
	return outBuf.Bytes(), nil
}

func (r *OSRunner) LookPath(file string) (string, error) {
	return exec.LookPath(file)
}
