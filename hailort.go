// Package hailort runs compiled models (.hef) on Hailo accelerators (Hailo‑8, Hailo‑8L)
// through the HailoRT C API.
//
// A Model is one HEF configured on the device, with one UINT8 input and FLOAT32 outputs.
// Infer writes a batch of frames and hands back each frame's outputs, in order. A Model is
// safe for concurrent use: calls are serialized into whole batches.
//
//	md, err := hailort.Open("yolov8s_h8.hef", hailort.Options{})
//	if err != nil {
//		return err
//	}
//	defer md.Close()
//	err = md.Infer([][]byte{frame}, func(i int, outs [][]float32) { … })
//
// Decoders for the outputs of common detection models are in the postprocess package.
//
// Requires HailoRT 4.x (libhailort.so and hailort.h) and cgo. The library must be the
// same version as the host's hailo_pci driver; Open checks that first. Only one process
// can open a device.
package hailort

/*
#cgo LDFLAGS: -lhailort
#include <stdlib.h>
#include "shim.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"sync"
	"unsafe"
)

// FormatOrder is a hailo_format_order_t: how a buffer's values are laid out.
type FormatOrder int

// The orders package hailort hands out: raw outputs are always NHWC (the shim asks for
// it; FCR is a device order some outputs default to), NMS outputs NMS-by-class.
const (
	OrderNHWC       = FormatOrder(C.HAILO_FORMAT_ORDER_NHWC)
	OrderFCR        = FormatOrder(C.HAILO_FORMAT_ORDER_FCR)
	OrderNMSByClass = FormatOrder(C.HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS)
)

func (o FormatOrder) String() string {
	switch o {
	case OrderNHWC:
		return "NHWC"
	case OrderFCR:
		return "FCR"
	case OrderNMSByClass:
		return "NMS_BY_CLASS"
	default:
		return fmt.Sprintf("FormatOrder(%d)", int(o))
	}
}

// StreamInfo describes the model's input or one of its outputs, as the host sees it.
type StreamInfo struct {
	Name  string
	Order FormatOrder
	// NMS is true for an output in HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS: the HEF has a
	// post-process op and the output is a list of boxes per class (see postprocess).
	NMS bool
	// Image shape (input, and raw outputs). Raw outputs are FLOAT32 in NHWC order.
	Height, Width, Features int
	// NMS shape (NMS outputs).
	NMSClasses, NMSMaxPerClass int
	// FrameSize is the size of one frame's buffer in bytes.
	FrameSize int
	// The device's quantization: device value q means (q − QuantZero) × QuantScale. Outputs
	// come dequantized; this tells what range they can take (from (0 − QuantZero) ×
	// QuantScale up), e.g. whether a score output holds probabilities or logits.
	QuantZero, QuantScale float32
}

// Options for Open.
type Options struct {
	// Batch is how many frames the device runs together. Single-context models gain
	// nothing from it; multi-context ones (most Model Zoo models on a Hailo‑8) run
	// several times faster with one frame per source per batch. Default 1.
	Batch int
	// Queue is the depth of each vstream queue, at least Batch. Default max(4, 2 × Batch).
	Queue int
	// SkipVersionCheck skips comparing the library with the driver.
	SkipVersionCheck bool
}

// Model is one HEF configured on the device. Create it with Open, or with Device.Open to
// run several models.
type Model struct {
	mu      sync.Mutex
	m       *C.ghrt_model
	dev     *Device // the shared device it runs on (nil: a vdevice of its own)
	batch   int
	input   StreamInfo
	outputs []StreamInfo
	outBufs [][]float32
	broken  error // set when a batch failed half way: the queues are out of step
}

var (
	// ErrVersionMismatch is returned by Open when libhailort and the hailo_pci driver
	// have different versions. The device refuses to work then; install the same version.
	ErrVersionMismatch = errors.New("hailort: library and driver versions differ")
	// ErrClosed is returned by calls on a closed Model or Device.
	ErrClosed = errors.New("hailort: model is closed")
	// ErrInUse is returned by Device.Close while models opened on it are still open.
	ErrInUse = errors.New("hailort: device still has open models")
	// ErrBroken is returned by Infer after an earlier Infer failed part way through a
	// batch: outputs of that batch may still be queued, so later outputs would belong to
	// the wrong frames. Close the Model and open it again.
	ErrBroken = errors.New("hailort: model unusable after a failed batch")
)

// driverVersionPath is where the loaded driver reports its version (a variable for tests).
var driverVersionPath = "/sys/module/hailo_pci/version"

// Device is the accelerator as one virtual device that several models share. A process
// can create only one virtual device on a single Hailo‑8 (a second Open fails with
// StatusOutOfPhysicalDevices), so to run a detector and a pose model together, open a
// Device and load both with Device.Open; the round-robin scheduler interleaves them.
// Open (the function) is the shortcut for one model.
type Device struct {
	mu     sync.Mutex
	v      C.hailo_vdevice
	models int
}

// OpenDevice creates the virtual device. skipVersionCheck skips comparing the library
// with the driver (see Options).
func OpenDevice(skipVersionCheck bool) (*Device, error) {
	if !skipVersionCheck {
		if err := checkVersions(); err != nil {
			return nil, err
		}
	}
	d := &Device{}
	var op *C.char
	if rc := C.ghrt_device_open(&d.v, &op); rc != 0 {
		return nil, callErr(C.GoString(op), rc)
	}
	return d, nil
}

// Open loads the HEF at path onto the shared device. opt.SkipVersionCheck is ignored
// (OpenDevice checked).
func (d *Device) Open(path string, opt Options) (*Model, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.v == nil {
		return nil, ErrClosed
	}
	md, err := open(path, opt, d)
	if err != nil {
		return nil, err
	}
	md.dev = d // only now: open's own error path closes md under d.mu, without release
	d.models++
	return md, nil
}

// Close releases the device. Close every model opened on it first (else ErrInUse).
func (d *Device) Close() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.v == nil {
		return nil
	}
	if d.models > 0 {
		return fmt.Errorf("%w (%d)", ErrInUse, d.models)
	}
	rc := C.ghrt_device_close(d.v)
	d.v = nil
	return callErr("release vdevice", rc)
}

// Open loads the HEF at path onto the device, on a virtual device of its own.
func Open(path string, opt Options) (*Model, error) {
	if !opt.SkipVersionCheck {
		if err := checkVersions(); err != nil {
			return nil, err
		}
	}
	return open(path, opt, nil)
}

// open loads the HEF on dev (nil: a vdevice of its own). dev's lock is held.
func open(path string, opt Options, dev *Device) (*Model, error) {
	if opt.Batch < 1 {
		opt.Batch = 1
	}
	if opt.Batch > math.MaxUint16 {
		return nil, fmt.Errorf("hailort: batch %d is too large (max %d)", opt.Batch, math.MaxUint16)
	}
	if opt.Queue == 0 {
		opt.Queue = max(4, 2*opt.Batch)
	}
	if opt.Queue < opt.Batch || opt.Queue > math.MaxUint32 {
		return nil, fmt.Errorf("hailort: queue %d must be between the batch (%d) and %d", opt.Queue, opt.Batch, uint32(math.MaxUint32))
	}
	cm := (*C.ghrt_model)(C.calloc(1, C.sizeof_ghrt_model))
	if cm == nil {
		return nil, fmt.Errorf("hailort: %q: %w", path, StatusOutOfHostMemory)
	}
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	var op *C.char
	var rc C.int
	if dev != nil {
		rc = C.ghrt_open_on(dev.v, cpath, C.uint16_t(opt.Batch), C.uint32_t(opt.Queue), cm, &op)
	} else {
		rc = C.ghrt_open(cpath, C.uint16_t(opt.Batch), C.uint32_t(opt.Queue), cm, &op)
	}
	if rc != 0 {
		C.free(unsafe.Pointer(cm))
		return nil, fmt.Errorf("%q: %w", path, callErr(C.GoString(op), rc))
	}
	md := &Model{m: cm, batch: opt.Batch}

	var si C.ghrt_stream_info
	if err := callErr("input info", C.ghrt_input_info(cm, &si)); err != nil {
		return nil, errors.Join(err, md.Close())
	}
	md.input = goInfo(&si)
	for i := range int(cm.n_out) {
		if rc := C.ghrt_output_info(cm, C.size_t(i), &si); rc != 0 {
			return nil, errors.Join(callErr(fmt.Sprintf("output %d info", i), rc), md.Close())
		}
		info := goInfo(&si)
		md.outputs = append(md.outputs, info)
		md.outBufs = append(md.outBufs, make([]float32, info.FrameSize/4))
	}
	return md, nil
}

func goInfo(si *C.ghrt_stream_info) StreamInfo {
	return StreamInfo{
		Name:           C.GoString(&si.name[0]),
		Order:          FormatOrder(si.order),
		NMS:            si.is_nms != 0,
		Height:         int(si.height),
		Width:          int(si.width),
		Features:       int(si.features),
		NMSClasses:     int(si.nms_classes),
		NMSMaxPerClass: int(si.nms_max_per_class),
		FrameSize:      int(si.frame_size),
		QuantZero:      float32(si.qp_zp),
		QuantScale:     float32(si.qp_scale),
	}
}

// Input describes the model's input.
func (md *Model) Input() StreamInfo { return md.input }

// Outputs describes the model's outputs, in the order Infer hands them back (not the
// order hailortcli prints). The slice is a copy.
func (md *Model) Outputs() []StreamInfo { return slices.Clone(md.outputs) }

// Batch is the batch size the model was configured with.
func (md *Model) Batch() int { return md.batch }

// SetNMSScoreThreshold changes the minimum score of the NMS of output i (HEFs with a
// YOLOv8-style post-process op, which libhailort runs on the CPU). Boxes below it are not
// returned.
func (md *Model) SetNMSScoreThreshold(i int, th float32) error {
	md.mu.Lock()
	defer md.mu.Unlock()
	if md.m == nil {
		return ErrClosed
	}
	return callErr("set NMS score threshold", C.ghrt_set_nms_score_threshold(md.m, C.size_t(i), C.float(th)))
}

// Infer runs frames through the model and calls out once per frame, in order, with that
// frame's outputs (FLOAT32, in Outputs order). Each frame must be Input().FrameSize bytes
// (UINT8, NHWC). Up to Batch frames go to the device together; more are split into
// several batches.
//
// The slices passed to out are reused after it returns: copy what you keep. out runs
// with the Model locked: it must not call the Model.
//
// If a batch fails part way (or out panics), the Model is marked broken and every later
// call returns ErrBroken: reopen it.
func (md *Model) Infer(frames [][]byte, out func(i int, outputs [][]float32)) (err error) {
	md.mu.Lock()
	defer md.mu.Unlock()
	switch {
	case md.m == nil:
		return ErrClosed
	case md.broken != nil:
		return fmt.Errorf("%w: %w", ErrBroken, md.broken)
	}
	for i, f := range frames {
		if len(f) != md.input.FrameSize {
			return fmt.Errorf("hailort: frame %d is %d bytes, the model takes %d", i, len(f), md.input.FrameSize)
		}
	}
	// From here on, anything that stops half way leaves frames in the queues.
	defer func() {
		if r := recover(); r != nil {
			md.broken = fmt.Errorf("hailort: output callback panicked: %v", r)
			panic(r)
		}
		if err != nil {
			md.broken = err
		}
	}()
	outs := slices.Clone(md.outBufs) // the callback may change its slice, not ours
	for start := 0; start < len(frames); start += md.batch {
		chunk := frames[start:min(start+md.batch, len(frames))]
		// Write the whole batch, then read it back: the queues hold at least a batch.
		for _, f := range chunk {
			if rc := C.ghrt_write(md.m, unsafe.Pointer(&f[0]), C.size_t(len(f))); rc != 0 {
				return callErr("write", rc)
			}
		}
		for i := range chunk {
			for o, buf := range md.outBufs {
				rc := C.ghrt_read(md.m, C.size_t(o), unsafe.Pointer(&buf[0]), C.size_t(len(buf)*4))
				if rc != 0 {
					return callErr(fmt.Sprintf("read output %d", o), rc)
				}
				outs[o] = buf
			}
			out(start+i, outs)
		}
	}
	return nil
}

// Close releases the model and its device handle. It is safe to call more than once; it
// returns the first release that failed.
func (md *Model) Close() error {
	md.mu.Lock()
	defer md.mu.Unlock()
	if md.m == nil {
		return nil
	}
	rc := C.ghrt_close(md.m)
	C.free(unsafe.Pointer(md.m))
	md.m = nil
	md.release()
	return callErr("close", rc)
}

// release tells the shared device this model is gone.
func (md *Model) release() {
	if d := md.dev; d != nil {
		d.mu.Lock()
		d.models--
		d.mu.Unlock()
		md.dev = nil
	}
}

// LibraryVersion is the version of the libhailort in use, "major.minor.revision".
func LibraryVersion() (string, error) {
	var a, b, c C.uint32_t
	if err := callErr("get library version", C.ghrt_library_version(&a, &b, &c)); err != nil {
		return "", err
	}
	return fmt.Sprintf("%d.%d.%d", a, b, c), nil
}

// DriverVersion is the version of the loaded hailo_pci kernel driver, from
// /sys/module/hailo_pci/version.
func DriverVersion() (string, error) {
	b, err := os.ReadFile(driverVersionPath)
	if err != nil {
		return "", fmt.Errorf("hailort: hailo_pci driver not loaded: %w", err)
	}
	return strings.TrimSpace(string(b)), nil
}

func checkVersions() error {
	lib, err := LibraryVersion()
	if err != nil {
		return err
	}
	drv, err := DriverVersion()
	if err != nil {
		return err
	}
	if lib != drv {
		return fmt.Errorf("%w: libhailort %s, hailo_pci driver %s; "+
			"install the same HailoRT version for both (the host's driver and this program's library)",
			ErrVersionMismatch, lib, drv)
	}
	return nil
}
