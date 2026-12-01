# go-hailort: design

Go bindings for **HailoRT**, the runtime of Hailo AI accelerators, plus pure-Go decoders
for the output formats of common detection models.

Status: v0.2.0. The binding (one model or several on a shared Device), NMS parsing and
the YOLO26 and YOLOv8 pose decoders run on a Raspberry Pi 5 with a Hailo‑8 M.2 card (see
[Measured](#measured)); unit, fuzz and device tests pass.

## Why

HailoRT has a C API (`hailort.h`), a C++ API and Python bindings, but nothing for Go. Go
programs that want a Hailo today either shell out to Python or write their own cgo layer
and trip over the same problems (see [Signals](#signals)). This module is that layer,
done once, small and tested.

## Scope

In scope:

- Hailo‑8 and Hailo‑8L over PCIe, **HailoRT 4.x** (tested: 4.23.0).
- Loading a compiled model (`.hef`), configuring it with a batch size, and running
  frames through it from any number of goroutines.
- Describing inputs and outputs (shapes, formats, NMS layout) so callers can pick a
  decoder.
- Decoders, in pure Go, for the output layouts detection models actually produce on
  Hailo: libhailort's NMS-by-class buffers (YOLOv5/v8/11 HEFs) and raw YOLO26 tensors.

Not in scope:

- **Video decoding, resizing, colour conversion.** Callers hand in model-ready bytes
  (for example raw RGB from ffmpeg). Keeping pixels out of Go keeps the binding small and
  fast.
- **Compiling models.** That is Hailo's Dataflow Compiler (x86, Python). Models come
  precompiled from the Hailo Model Zoo or the user's own compiles.
- **Hailo‑10H / HailoRT 5.x.** It's a different runtime line with different packages
  (`h10-*`). The package layout leaves room for it later; it isn't promised.
- **GStreamer / TAPPAS.**
- **Shipping models.** Many popular detection models (Ultralytics YOLO) are AGPL‑3.0.
  This module only reads `.hef` files the user provides.

## Layout

```
go-hailort/
├── hailort.go               # package hailort: Open, Model, Infer, stream infos, versions
├── status.go                # hailo_status codes as Go errors (Status, CallError)
├── shim.c, shim.h           # the C side: handles, signal masking, union access
├── status_test.go           # needs libhailort, no device
├── hailort_device_test.go   # //go:build hailo_device: needs a card and a HEF
├── postprocess/             # pure Go, no cgo: runs and tests anywhere
│   ├── box.go               # Box, IoU, NMS
│   ├── nms.go               # HAILO_NMS_BY_CLASS buffers → boxes
│   ├── yolo26.go            # raw YOLO26 tensors → boxes (NMS-free)
│   └── coco.go              # COCO class names
├── examples/
│   └── bench/               # run a HEF on random frames, print fps and decode time
├── .golangci.yml            # from the golang-lint skill
├── .github/                 # CI for postprocess, dependabot
└── docs/main.md
```

Module path: `github.com/eduardpaul/go-hailort`. Package names: `hailort` and
`hailort/postprocess`.

## Architecture

Three layers, each usable without the one above it:

```
  your program
      │  [][]byte frames (model input size, UINT8 NHWC)
      ▼
  package hailort ─── Go API: Open, Infer, Close, infos; one mutex per Model
      │  cgo, a few calls per frame
      ▼
  shim.c ─────────── keeps HailoRT handles; blocks async signals around every call;
      │              flattens what cgo can't reach (anonymous unions)
      ▼
  libhailort.so (C API) ── vdevice with the round-robin scheduler, vstreams
      │
      ▼
  /dev/hailo0 (hailo_pci driver, from the host)

  package postprocess ── pure Go: []float32 outputs → boxes (normalized to the input)
```

### The model object

```go
md, err := hailort.Open("yolo26m.hef", hailort.Options{Batch: 3})
if err != nil {
    return err
}
defer md.Close()

md.Input()   // StreamInfo{Name, Width, Height, Features, FrameSize}
md.Outputs() // []StreamInfo{…, Order, NMS, NMSClasses, NMSMaxPerClass, QuantZero, QuantScale} (a copy)

err = md.Infer(frames, func(i int, outs [][]float32) {
    // outputs of frames[i], in Outputs() order; slices are reused after return
})
```

Several models (a detector and a pose model) share one **Device**:

```go
dev, err := hailort.OpenDevice(false) // false: check library and driver versions
det, err := dev.Open("yolo26m.hef", hailort.Options{Batch: 3})
pose, err := dev.Open("yolov8s_pose_h8.hef", hailort.Options{Batch: 3})
// … Infer on either, from any goroutine …
det.Close(); pose.Close()
dev.Close() // ErrInUse while a model opened on it is still open
```

Decisions:

- **A vdevice with HailoRT's round-robin scheduler.** Network groups activate
  themselves, so callers never call activate/deactivate. `Open` makes a vdevice for its
  one Model; a process can create only **one** vdevice on a single Hailo‑8 (a second
  fails with `HAILO_OUT_OF_PHYSICAL_DEVICES`, measured), so several HEFs go on one
  `Device` (`OpenDevice`, `Device.Open`), and the scheduler time-slices them. A Model
  on a Device doesn't release the vdevice when it closes; the Device does, once its
  Models are closed.
- **Input is UINT8, NHWC, exactly the model's input size.** The HEFs in the Model Zoo
  normalize on the device, so raw RGB bytes go straight in. Letterboxing is the
  caller's job, because only the caller knows the camera geometry.
- **Outputs are FLOAT32; HailoRT dequantizes them.** The cost is small, and every
  decoder works on plain floats.
  - NMS outputs keep Hailo's `NMS_BY_CLASS` order.
  - Raw outputs are forced to **NHWC**. Some default to FCR, a device-side order,
    and forcing NHWC on an NMS output is rejected, so the shim decides per output
    from the HEF's own vstream infos.
- **Batching.** The batch size is set at configure time. `Infer` writes the whole
  batch, then reads every output of every frame back in order. Vstream queues hold
  2 × batch, so writing never deadlocks against reading. Most Model Zoo models are
  multi-context on a Hailo‑8, and for them batching is the difference between 26 and
  45+ fps (see [Measured](#measured)).
- **One process per device.** Without HailoRT's multi-process service (`hailort_service`,
  `multi_process_service: true` in the vdevice params), a second process that opens the
  device gets `HAILO_OUT_OF_PHYSICAL_DEVICES`. Several Models in one process share a
  `Device`. Supporting the service is a later option (`Options.MultiProcess`).
- **Concurrency.** A Model is safe for concurrent use: `Infer` holds the Model's mutex,
  so frames from several goroutines are serialized into whole batches. Models on one
  Device run from separate goroutines (tested). A caller that wants pipelining (write
  batch N+1 while reading batch N) can open the same HEF twice on a Device; the
  scheduler interleaves them.
- **Quantization info.** Outputs come dequantized, and `QuantZero`/`QuantScale` tell
  their range: `(0 − QuantZero) × QuantScale` is the lowest value. A score output that
  can't go below 0 holds probabilities (the HEF ends in a sigmoid), one that can holds
  logits.
- **Buffers.** Output buffers are allocated once per Model and reused; the callback
  must copy what it keeps. Input frames are passed by pointer, with no copy.
- **Errors.** A failed HailoRT call is a `*CallError{Op, Status}`: `Op` names the step
  ("load HEF", "read output 1"), `Status` is the `hailo_status` with HailoRT's own name
  for it. `errors.Is(err, hailort.StatusTimeout)` works through it. Sentinels:
  `ErrClosed`, `ErrBroken`, `ErrVersionMismatch`.
- **A failed batch breaks the Model.** If a write or read fails part way through a
  batch, or the callback panics, outputs of that batch may still be queued, and the
  next call would hand them to the wrong frames. So the Model remembers the error and
  every later `Infer` returns `ErrBroken` (wrapping it): close it and open it again.

### Signals

The single most important line in the shim.

The Go runtime sends signals to its own threads (SIGURG for goroutine preemption, and
others). HailoRT waits on its queues with `poll()`, and treats an interrupted wait
(EINTR) as fatal: `poll failed with errno=4`, then `HAILO_INTERNAL_FAILURE`, and the
model is unusable. In the spike this killed inference within seconds.

The shim blocks every **asynchronous** signal on the calling thread for the duration
of each HailoRT call, and restores the mask before returning. The threads HailoRT
creates for itself are started inside `Open`, under that mask, so they inherit it.
Synchronous signals (SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGTRAP, SIGABRT) stay
deliverable, so a crash still produces a Go traceback. A blocked SIGURG only delays a
preemption request until the call returns, which the Go runtime tolerates.

### Version matching

The host's driver (`hailort-pcie-driver`, DKMS) and the `libhailort` the program loads
must be the **same version**, or the device refuses to open. The binding:

- builds against whatever `hailort.h` is installed (so a container image pins
  `hailort=<host version>`), and
- on `Open`, compares `hailo_get_library_version()` with the loaded driver's version
  (`/sys/module/hailo_pci/version`) and returns `ErrVersionMismatch` naming both if they
  differ (`Options.SkipVersionCheck` turns it off). The firmware version isn't checked:
  HailoRT itself refuses a firmware that doesn't match.

### Postprocess

Pure Go, no cgo, unit-tested on any machine. Boxes come out **normalized to the model
input** (0–1, top-left origin). Mapping back to the camera image (undoing a letterbox)
belongs to the caller.

```go
type Box struct {
    Class int
    Score float32
    X1, Y1, X2, Y2 float32
}

boxes := postprocess.NMSByClass(outs[0], info.NMSClasses, info.NMSMaxPerClass, minScore, keep)

dec, err := postprocess.NewYOLO26(640, shapesFrom(md.Outputs()))
boxes, err = dec.Decode(outs, minScore, keep) // error if outs don't match the shapes
```

- **NMS by class** (YOLOv5/v8/11 HEFs from the Model Zoo): the HEF carries a
  post-process op that libhailort runs on the CPU in C++. Per class, the buffer holds a
  float32 count followed by that many `{y_min, x_min, y_max, x_max, score}`. Parsing it
  costs microseconds. The NMS score threshold can be changed at runtime
  (`Model.SetNMSScoreThreshold`).
- **YOLO26** (Model Zoo v2.18+): the HEF ends at the raw convolutions, three box
  tensors (`H×W×4`) and three class tensors (`H×W×classes`) at strides 8, 16 and 32.
  The decoder follows the Model Zoo's own post-processing (`yolo.py`, meta_arch
  `yolo26`):
  - Box channels are distances (l, t, r, b) in grid cells from the cell centre,
    with no activation: `x1 = (col + 0.5 − l)·stride`, and so on.
  - Class channels are logits. The decoder compares them against `logit(minScore)`,
    so the sigmoid only runs on cells that pass, and only the requested classes
    are scanned.
  - Each cell keeps its best class, then the top‑k cells by score. There's no NMS
    (YOLO26 is NMS-free); an optional per-class NMS at IoU 0.7 is a safety net.
- **YOLOv8 pose** (`yolov8s_pose`, `yolov8m_pose`; Model Zoo and Raspberry Pi
  `hailo-models`): per stride a box tensor (`H×W×64`: 16 bins per side, distribution
  focal loss), a score tensor (`H×W×1`) and a keypoint tensor (`H×W×51`: x, y,
  visibility for the 17 COCO keypoints). Each box side is the expectation of a softmax
  over its bins (distances in cells, as in YOLO26); keypoint `x = (2·raw + col)·stride`;
  visibilities are logits. The Model Zoo HEFs end the score branch with a sigmoid
  (`yolov8s_pose_h8`: zero point 0, so no negative values; measured), so scores are
  compared as probabilities unless `ScoreLogits` is set. Top‑k, then NMS at IoU 0.7
  (YOLOv8 isn't NMS-free).

  ```go
  dec, err := postprocess.NewYOLOv8Pose(640, shapesFrom(pose.Outputs()))
  poses, err := dec.Decode(outs, 0.25) // []Pose{Box, Keypoints []Keypoint{X, Y, Score}}
  ```

  Checked on a device against `yolo26m` person boxes on Ultralytics' sample images:
  matched boxes at IoU 0.93–0.98, skeletons on the bodies.
- Tensors are matched by shape, not by name: box (C = 4) and class tensors pair up by
  grid size, and the stride is input size / grid width (for pose: 1 channel is the
  score, a multiple of 3 the keypoints, of 4 the box). Output order from HailoRT is
  not the order `hailortcli parse-hef` prints.

## Measured

Raspberry Pi 5 (16 GB), Hailo‑8 M.2 (26 TOPS) on PCIe, HailoRT 4.23.0, 2026‑12‑01.

`hailortcli benchmark`, fps:

| model (hailo8) | contexts | batch 1 | batch 4 | batch 8 | output |
|---|---|---|---|---|---|
| `yolov8s_h8` (Raspberry Pi `hailo-models`) | single | 281 | — | — | NMS by class |
| `yolov11s` (Model Zoo 2.17) | multi | 50 | | | NMS by class |
| `yolo26s` (Model Zoo 2.18) | multi | 49 | | | raw |
| `yolov8m` (Model Zoo 2.17) | multi | 31 | 70 | 89 | NMS by class |
| `yolov11m` (Model Zoo 2.17) | multi | 24 | 43 | 48 | NMS by class |
| `yolo26m` (Model Zoo 2.18) | multi | 26 | 45 | 52 | raw |

Through the binding, from Go (frames from ffmpeg, 640×640 RGB):

| run | per call | Go process CPU / RSS | decode in Go |
|---|---|---|---|
| `yolov8s_h8`, batch 1 | 10 ms | 3 % of a core, 63 MB | ~0.02 ms |
| `yolov11m`, batch 3 | 95 ms | 11 %, 117 MB | ~0.02 ms |
| `yolo26m`, batch 3 | 62 ms | 10.5 %, 115 MB | 0.5 ms (3 classes), 1.4 ms (80) |

Multi-context models cost more host CPU (context switching, host-side NMS) than the
single-context `yolov8s_h8`.

Two models on one Device, in goculus (three cameras at 5 fps of a scene with four
people, batch 3): `yolo26m` alone 92 ms per batch, 9.5 % CPU, 113 MB; with
`yolov8s_pose_h8` on the frames with people, 129 ms, 16.8 %, 169 MB, still 15 fps.

Throughput through `Infer` (`examples/bench`, random frames, one goroutine):
`yolov8s_h8` 95 fps (10.6 ms per frame), `yolo26m` batch 3 32 fps, `yolov11m` batch 3
30 fps. That's below `hailortcli benchmark` (281 / 45 / 43) because `Infer` is
synchronous: it writes a batch, then waits for its outputs, so the device idles while
the host writes and reads. Real use (a few cameras at 5 fps) needs 15 fps. Pipelining
(asynchronous inference) is on the roadmap for when it doesn't suffice.

## Testing

- `postprocess` (no cgo; runs in CI): table tests with synthetic tensors (box math,
  thresholds, the `keep` filter, wrong output shapes), runnable examples, and fuzz tests
  (`FuzzNMSByClass`, `FuzzYOLO26Decode`, `FuzzYOLOv8PoseDecode`: arbitrary buffers never
  panic). Golden tests from recorded real outputs are still to add.
- `hailort` without a device (needs libhailort): status errors, option checks, the
  version check against a fake driver version file.
- `hailort` on a device, behind the `hailo_device` build tag:
  `HAILORT_TEST_HEF=… [HAILORT_TEST_HEF2=…] go test -tags hailo_device ./...`. Open/close
  loops, batch order with a partial batch, closed and broken Models, a 20 s concurrent
  run with CPU-bound goroutines that would hit the EINTR bug without the signal mask, and
  two Models on one Device from two goroutines (a second vdevice refused, `ErrInUse`).
- `go test -race` doesn't run on Raspberry Pi 5 kernels (47-bit address space;
  ThreadSanitizer needs 48): run it in CI or on another machine.
- `examples/bench` reproduces the [Measured](#measured) numbers.
- Lint: `.golangci.yml` (from the golang-lint skill); not run yet, so not in CI.

## Requirements

- Linux on arm64 or amd64, cgo, a C compiler.
- HailoRT installed: `libhailort.so` and `hailort.h`. On Raspberry Pi OS:
  `sudo apt install hailort hailort-pcie-driver`, which gives the library, the
  DKMS driver and the firmware. Skip the `hailo-all` metapackage unless you also
  want TAPPAS and the camera-module tooling.
- In containers: pass `/dev/hailo0`, install the same `hailort` version as the host.

## Licences

go-hailort is MIT (LICENSE). HailoRT is MIT. Models are not included; most YOLO models
are AGPL‑3.0 (Ultralytics).

## Roadmap

1. ~~Move the spike code here: shim, `hailort` package, `postprocess` (NMS by class,
   YOLO26), typed errors, version check~~ (2026‑12‑01).
2. Device tests and `examples/bench`.
3. Golden tests from recorded outputs of real HEFs.
4. ~~Shared Device for several models; YOLOv8 pose decoding; quantization info~~
   (2026‑12‑01, v0.2.0).
5. Later, if needed: raw YOLOv8/11 detection decoding (the DFL code is there, in the pose
   decoder) for HEFs compiled without the NMS op; asynchronous inference (HailoRT's
   async API) for pipelining in one Model.
