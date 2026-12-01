//go:build hailo_device

// Tests that need a Hailo device and a HEF (and a second one for the shared device):
//
//	HAILORT_TEST_HEF=/path/to/yolov8s_h8.hef HAILORT_TEST_HEF2=/path/to/yolov8s_pose_h8.hef \
//	    go test -tags hailo_device ./...
package hailort

import (
	"errors"
	"os"
	"sync"
	"testing"
	"time"
)

func testHEF(t *testing.T) string {
	t.Helper()
	p := os.Getenv("HAILORT_TEST_HEF")
	if p == "" {
		t.Skip("HAILORT_TEST_HEF not set")
	}
	return p
}

func frames(md *Model, n int) [][]byte {
	out := make([][]byte, n)
	for i := range out {
		out[i] = make([]byte, md.Input().FrameSize)
		for j := range out[i] {
			out[i][j] = byte(i*7 + j)
		}
	}
	return out
}

func TestOpenInferClose(t *testing.T) {
	hef := testHEF(t)
	for range 3 { // open/close repeatedly: handles must be released
		md, err := Open(hef, Options{Batch: 2})
		if err != nil {
			t.Fatal(err)
		}
		if md.Input().FrameSize == 0 || len(md.Outputs()) == 0 {
			t.Fatalf("infos: %+v %+v", md.Input(), md.Outputs())
		}
		seen := 0
		// 5 frames with batch 2: two full batches and a partial one, in order.
		if err := md.Infer(frames(md, 5), func(i int, outs [][]float32) {
			if i != seen {
				t.Errorf("callback for frame %d, want %d", i, seen)
			}
			seen++
			if len(outs) != len(md.Outputs()) {
				t.Errorf("%d outputs, want %d", len(outs), len(md.Outputs()))
			}
		}); err != nil {
			t.Fatal(err)
		}
		if seen != 5 {
			t.Fatalf("%d callbacks, want 5", seen)
		}
		if err := md.Close(); err != nil {
			t.Fatal(err)
		}
		if err := md.Close(); err != nil { // twice is fine
			t.Fatal(err)
		}
		if err := md.Infer(frames(md, 1), func(int, [][]float32) {}); !errors.Is(err, ErrClosed) {
			t.Fatalf("Infer after Close: %v, want ErrClosed", err)
		}
	}
}

func TestBadFrameSize(t *testing.T) {
	md, err := Open(testHEF(t), Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer md.Close()
	if err := md.Infer([][]byte{make([]byte, 10)}, func(int, [][]float32) {}); err == nil {
		t.Fatal("short frame accepted")
	}
}

func TestMissingHEF(t *testing.T) {
	_, err := Open("/nonexistent.hef", Options{})
	var ce *CallError
	if !errors.As(err, &ce) || ce.Op != "load HEF" {
		t.Fatalf("got %v, want a CallError from load HEF", err)
	}
}

// Several goroutines share one Model for long enough that, without the signal mask in
// the shim, the Go runtime's preemption signals would break HailoRT's waits (EINTR →
// HAILO_INTERNAL_FAILURE). The spinning goroutines make preemption frequent.
func TestConcurrentLongRun(t *testing.T) {
	md, err := Open(testHEF(t), Options{Batch: 1})
	if err != nil {
		t.Fatal(err)
	}
	defer md.Close()
	stop := make(chan struct{})
	for range 4 {
		go func() { // CPU-bound goroutines: the runtime must preempt them with signals
			x := 0
			for {
				select {
				case <-stop:
					return
				default:
					x++
				}
			}
		}()
	}
	defer close(stop)
	var wg sync.WaitGroup
	deadline := time.Now().Add(20 * time.Second)
	for range 3 {
		wg.Go(func() {
			fr := frames(md, 1)
			for time.Now().Before(deadline) {
				if err := md.Infer(fr, func(int, [][]float32) {}); err != nil {
					t.Error(err)
					return
				}
			}
		})
	}
	wg.Wait()
}

// A callback that panics leaves the batch half read: the Model must refuse further work.
func TestPanicMarksBroken(t *testing.T) {
	md, err := Open(testHEF(t), Options{Batch: 2})
	if err != nil {
		t.Fatal(err)
	}
	defer md.Close()
	func() {
		defer func() {
			if recover() == nil {
				t.Fatal("panic swallowed")
			}
		}()
		_ = md.Infer(frames(md, 2), func(int, [][]float32) { panic("boom") })
	}()
	if err := md.Infer(frames(md, 1), func(int, [][]float32) {}); !errors.Is(err, ErrBroken) {
		t.Fatalf("after a panic: %v, want ErrBroken", err)
	}
}

// Two models on one Device, inferring from two goroutines; a second virtual device in the
// same process is refused; the Device can't close under open models.
func TestSharedDevice(t *testing.T) {
	hef := testHEF(t)
	hef2 := os.Getenv("HAILORT_TEST_HEF2")
	if hef2 == "" {
		hef2 = hef
	}
	dev, err := OpenDevice(false)
	if err != nil {
		t.Fatal(err)
	}
	a, err := dev.Open(hef, Options{})
	if err != nil {
		t.Fatal(err)
	}
	b, err := dev.Open(hef2, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Open(hef, Options{}); !errors.Is(err, StatusOutOfPhysicalDevices) {
		t.Errorf("a second virtual device: %v, want %v", err, StatusOutOfPhysicalDevices)
	}
	var wg sync.WaitGroup
	for _, md := range []*Model{a, b} {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 10 {
				if err := md.Infer(frames(md, 1), func(int, [][]float32) {}); err != nil {
					t.Error(err)
					return
				}
			}
		}()
	}
	wg.Wait()
	if err := dev.Close(); !errors.Is(err, ErrInUse) {
		t.Fatalf("close with open models: %v, want ErrInUse", err)
	}
	if err := errors.Join(a.Close(), b.Close(), a.Close()); err != nil {
		t.Fatal(err)
	}
	if err := dev.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := dev.Open(hef, Options{}); !errors.Is(err, ErrClosed) {
		t.Fatalf("open on a closed device: %v", err)
	}
	// The device is free again: a model of its own opens.
	md, err := Open(hef, Options{})
	if err != nil {
		t.Fatal(err)
	}
	md.Close()
}
