// Bench runs a HEF on synthetic frames and prints its inputs, outputs and speed.
//
//	go run ./examples/bench -hef yolov8s_h8.hef [-batch 3] [-n 300] [-workers 1]
//
// Frames are random bytes: enough to measure the device and the binding, not accuracy.
// With -workers > 1, that many goroutines call Infer at once (they share the Model).
package main

import (
	"errors"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"sync"
	"time"

	hailort "github.com/eduardpaul/go-hailort"
	"github.com/eduardpaul/go-hailort/postprocess"
)

func main() {
	hef := flag.String("hef", "", "compiled model")
	batch := flag.Int("batch", 1, "frames per batch")
	n := flag.Int("n", 300, "frames to run (per worker)")
	workers := flag.Int("workers", 1, "goroutines calling Infer")
	flag.Parse()
	if err := run(*hef, *batch, *n, *workers); err != nil {
		log.Fatal(err)
	}
}

func run(hef string, batch, n, workers int) error {
	if hef == "" || batch < 1 || n < 1 || workers < 1 {
		return errors.New("-hef is required; -batch, -n and -workers must be at least 1")
	}
	lib, _ := hailort.LibraryVersion()
	drv, _ := hailort.DriverVersion()
	t0 := time.Now()
	md, err := hailort.Open(hef, hailort.Options{Batch: batch})
	if err != nil {
		return err
	}
	defer md.Close()
	in := md.Input()
	fmt.Printf("libhailort %s, driver %s; opened in %s, batch %d\n",
		lib, drv, time.Since(t0).Round(time.Millisecond), md.Batch())
	fmt.Printf("input  %s %dx%dx%d (%d bytes)\n", in.Name, in.Width, in.Height, in.Features, in.FrameSize)

	decode, err := decoder(md)
	if err != nil {
		return err
	}
	frames := make([][]byte, md.Batch())
	for i := range frames {
		frames[i] = make([]byte, in.FrameSize)
		for j := range frames[i] {
			frames[i][j] = byte(rand.IntN(256))
		}
	}

	var wg sync.WaitGroup
	var mu sync.Mutex
	var decodeTime time.Duration
	errs := make([]error, workers)
	start := time.Now()
	for w := range workers {
		wg.Go(func() {
			for done := 0; done < n; done += md.Batch() {
				err := md.Infer(frames, func(_ int, outs [][]float32) {
					td := time.Now()
					decode(outs)
					mu.Lock()
					decodeTime += time.Since(td)
					mu.Unlock()
				})
				if err != nil {
					errs[w] = err
					return
				}
			}
		})
	}
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		return err
	}
	el := time.Since(start)
	calls := (n + md.Batch() - 1) / md.Batch() * workers
	total := calls * md.Batch()
	fmt.Printf("%d frames in %s: %.1f fps, %.1f ms per batch, decode %.2f ms per frame\n",
		total, el.Round(time.Millisecond), float64(total)/el.Seconds(),
		float64(el.Milliseconds())/float64(calls), float64(decodeTime.Microseconds())/1000/float64(total))
	return nil
}

// decoder prints the outputs and picks the decoder they call for.
func decoder(md *hailort.Model) (func([][]float32), error) {
	outputs := md.Outputs()
	var shapes []postprocess.Tensor
	for _, o := range outputs {
		if o.NMS {
			fmt.Printf("output %s NMS by class: %d classes, up to %d each (%d bytes)\n",
				o.Name, o.NMSClasses, o.NMSMaxPerClass, o.FrameSize)
			continue
		}
		fmt.Printf("output %s %dx%dx%d %s (%d bytes)\n", o.Name, o.Height, o.Width, o.Features, o.Order, o.FrameSize)
		shapes = append(shapes, postprocess.Tensor{Name: o.Name, H: o.Height, W: o.Width, C: o.Features})
	}
	if len(shapes) == 0 {
		o := outputs[0]
		return func(outs [][]float32) {
			postprocess.NMSByClass(outs[0], o.NMSClasses, o.NMSMaxPerClass, 0.25, nil)
		}, nil
	}
	y26, err := postprocess.NewYOLO26(md.Input().Width, shapes)
	if err != nil {
		fmt.Printf("raw outputs, not YOLO26 (%v): timing only\n", err)
		return func([][]float32) {}, nil
	}
	fmt.Println("decoder:", y26)
	return func(outs [][]float32) {
		if _, err := y26.Decode(outs, 0.25, nil); err != nil {
			log.Print(err)
		}
	}, nil
}
