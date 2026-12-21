package execx

import (
	"bytes"
	"context"
	"errors"
	"strings"
	"testing"
)

func TestOSRunnerCapturesStderrInCommandError(t *testing.T) {
	var outBuf, errBuf bytes.Buffer
	runner := &OSRunner{
		Stdin:  strings.NewReader(""),
		Stdout: &outBuf,
		Stderr: &errBuf,
	}

	err := runner.Run(context.Background(), "sh", "-c", "echo boom-stderr >&2; exit 7")
	if err == nil {
		t.Fatal("expected error from failing command")
	}
	var cmdErr *CommandError
	if !errors.As(err, &cmdErr) {
		t.Fatalf("expected *CommandError, got %T (%v)", err, err)
	}
	if !strings.Contains(cmdErr.Stderr, "boom-stderr") || !strings.Contains(cmdErr.Error(), "boom-stderr") {
		t.Fatalf("CommandError missing stderr: stderr=%q err=%q", cmdErr.Stderr, cmdErr.Error())
	}
	if !strings.Contains(errBuf.String(), "boom-stderr") {
		t.Fatalf("expected stderr mirrored to runner.Stderr, got %q", errBuf.String())
	}

	err = runner.RunWithStdin(context.Background(), strings.NewReader("hello"), "sh", "-c", "cat >&2; exit 3")
	if !errors.As(err, &cmdErr) || !strings.Contains(cmdErr.Stderr, "hello") {
		t.Fatalf("RunWithStdin expected *CommandError with stdin echoed to stderr, got %v", err)
	}

	out, err := runner.Output(context.Background(), "sh", "-c", "echo stdout-val; echo stderr-val >&2; exit 5")
	if !errors.As(err, &cmdErr) || !strings.Contains(cmdErr.Stderr, "stderr-val") || !strings.Contains(string(out), "stdout-val") {
		t.Fatalf("Output mismatch: out=%q err=%v", string(out), err)
	}
}
