package execx

import (
	"context"
	"io"
	"os/exec"
	"sync"
)

// Call records a single invocation made against FakeRunner.
type Call struct {
	Method string
	Name   string
	Args   []string
	Stdin  []byte
}

// FakeResponse describes the canned outcome for a FakeRunner invocation.
type FakeResponse struct {
	Stdout []byte
	Stderr string
	Err    error
}

// FakeRunner is a thread-safe mock implementation of Runner for unit tests.
type FakeRunner struct {
	mu         sync.Mutex
	Calls      []Call
	Handler    func(call Call) FakeResponse
	LookPathFn func(file string) (string, error)
}

func (f *FakeRunner) record(call Call) FakeResponse {
	f.mu.Lock()
	f.Calls = append(f.Calls, call)
	handler := f.Handler
	f.mu.Unlock()
	if handler == nil {
		return FakeResponse{}
	}
	return handler(call)
}

func (f *FakeRunner) SnapshotCalls() []Call {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]Call, len(f.Calls))
	for i, c := range f.Calls {
		out[i] = Call{
			Method: c.Method,
			Name:   c.Name,
			Args:   append([]string(nil), c.Args...),
			Stdin:  append([]byte(nil), c.Stdin...),
		}
	}
	return out
}

func (f *FakeRunner) Run(_ context.Context, name string, args ...string) error {
	resp := f.record(Call{
		Method: "Run",
		Name:   name,
		Args:   append([]string(nil), args...),
	})
	if resp.Err != nil {
		return &CommandError{Name: name, Args: append([]string(nil), args...), Err: resp.Err, Stderr: resp.Stderr}
	}
	return nil
}

func (f *FakeRunner) RunWithStdin(_ context.Context, stdin io.Reader, name string, args ...string) error {
	var data []byte
	if stdin != nil {
		var err error
		data, err = io.ReadAll(stdin)
		if err != nil {
			return err
		}
	}
	resp := f.record(Call{
		Method: "RunWithStdin",
		Name:   name,
		Args:   append([]string(nil), args...),
		Stdin:  data,
	})
	if resp.Err != nil {
		return &CommandError{Name: name, Args: append([]string(nil), args...), Err: resp.Err, Stderr: resp.Stderr}
	}
	return nil
}

func (f *FakeRunner) Output(_ context.Context, name string, args ...string) ([]byte, error) {
	resp := f.record(Call{
		Method: "Output",
		Name:   name,
		Args:   append([]string(nil), args...),
	})
	if resp.Err != nil {
		return resp.Stdout, &CommandError{Name: name, Args: append([]string(nil), args...), Err: resp.Err, Stderr: resp.Stderr}
	}
	return resp.Stdout, nil
}

func (f *FakeRunner) LookPath(file string) (string, error) {
	f.mu.Lock()
	fn := f.LookPathFn
	f.mu.Unlock()
	if fn != nil {
		return fn(file)
	}
	return "/usr/bin/" + file, nil
}

// NotFoundErr returns a LookPath-style error.
func NotFoundErr(file string) error {
	return &exec.Error{Name: file, Err: exec.ErrNotFound}
}
