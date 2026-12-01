package hailort_test

import (
	"fmt"
	"log"

	hailort "github.com/eduardpaul/go-hailort"
	"github.com/eduardpaul/go-hailort/postprocess"
)

// Run a detection model with a NMS-by-class output (YOLOv8/11 from the Hailo Model Zoo)
// on one frame. Needs a Hailo device, so it is compiled but not run by go test.
func ExampleOpen() {
	md, err := hailort.Open("yolov8s_h8.hef", hailort.Options{})
	if err != nil {
		log.Fatal(err)
	}
	defer md.Close()

	in := md.Input()
	frame := make([]byte, in.FrameSize) // in.Width × in.Height RGB, e.g. from ffmpeg
	nms := md.Outputs()[0]
	err = md.Infer([][]byte{frame}, func(_ int, outs [][]float32) {
		for _, b := range postprocess.NMSByClass(outs[0], nms.NMSClasses, nms.NMSMaxPerClass, 0.5, nil) {
			fmt.Println(postprocess.Label(b.Class), b.Score)
		}
	})
	if err != nil {
		log.Print(err)
	}
}
