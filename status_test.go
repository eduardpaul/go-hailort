package hailort

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// These tests link libhailort but don't open a device.

func TestStatusError(t *testing.T) {
	t.Parallel()
	if got := StatusTimeout.Error(); !strings.Contains(got, "HAILO_TIMEOUT") || !strings.Contains(got, "(4)") {
		t.Fatalf("StatusTimeout.Error() = %q", got)
	}
	err := callErr("read output 0", 4)
	var ce *CallError
	if !errors.As(err, &ce) || ce.Op != "read output 0" || !errors.Is(err, StatusTimeout) {
		t.Fatalf("callErr = %#v", err)
	}
	if errors.Is(err, StatusInvalidArgument) {
		t.Fatal("matches the wrong status")
	}
	if callErr("ok", 0) != nil {
		t.Fatal("success is an error")
	}
}

func TestOpenRejectsOptions(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		opt  Options
	}{
		{"batch too large", Options{Batch: 70000, SkipVersionCheck: true}},
		{"queue below batch", Options{Batch: 4, Queue: 2, SkipVersionCheck: true}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			if _, err := Open("unused.hef", tt.opt); err == nil {
				t.Fatal("accepted")
			}
		})
	}
}

// Not parallel: it changes driverVersionPath.
func TestCheckVersions(t *testing.T) {
	lib, err := LibraryVersion()
	if err != nil {
		t.Fatal(err)
	}
	old := driverVersionPath
	t.Cleanup(func() { driverVersionPath = old })
	dir := t.TempDir()

	driverVersionPath = filepath.Join(dir, "missing")
	if err := checkVersions(); err == nil {
		t.Fatal("missing driver accepted")
	}
	driverVersionPath = filepath.Join(dir, "version")
	write := func(v string) {
		t.Helper()
		if err := os.WriteFile(driverVersionPath, []byte(v+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write(lib)
	if err := checkVersions(); err != nil {
		t.Fatalf("same version: %v", err)
	}
	write("0.0.1")
	if err := checkVersions(); !errors.Is(err, ErrVersionMismatch) {
		t.Fatalf("different version: %v", err)
	}
}
