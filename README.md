# go-hailort

Go bindings for [HailoRT](https://github.com/hailo-ai/hailort), the runtime of Hailo AI
accelerators (Hailo‑8, Hailo‑8L), plus pure-Go decoders for detection model outputs
(NMS-by-class buffers, raw YOLO26 tensors).

- Load a compiled model (`.hef`), run batches of frames from any goroutine.
- Safe under the Go runtime: HailoRT calls run with asynchronous signals blocked, so
  Go's preemption signals can't break HailoRT's waits.
- Decoders in `postprocess`, with no cgo, testable anywhere.

Status: v0.1.0, tested on a Raspberry Pi 5 with a Hailo‑8 (HailoRT 4.23). See
[docs/main.md](docs/main.md) for the design and measurements.

```
go get github.com/eduardpaul/go-hailort@v0.1.0
```

Requires HailoRT 4.x (`libhailort.so`, `hailort.h`) and cgo. Models are not included.

MIT licence (LICENSE).
