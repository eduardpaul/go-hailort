package postprocess_test

import (
	"fmt"

	"github.com/eduardpaul/go-hailort/postprocess"
)

func ExampleNMSByClass() {
	// One frame of a 2-class NMS-by-class output (up to 2 boxes per class): class 0 has
	// one box, class 1 none. Boxes are {y_min, x_min, y_max, x_max, score}.
	buf := []float32{
		1, 0.2, 0.1, 0.8, 0.4, 0.92, 0, 0, 0, 0, 0,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	}
	for _, b := range postprocess.NMSByClass(buf, 2, 2, 0.5, nil) {
		fmt.Printf("%s %.2f x %.1f–%.1f y %.1f–%.1f\n", postprocess.Label(b.Class), b.Score, b.X1, b.X2, b.Y1, b.Y2)
	}
	// Output:
	// person 0.92 x 0.1–0.4 y 0.2–0.8
}

func ExampleYOLO26_Decode() {
	// A toy YOLO26 head: one 2×2 grid (stride 32 on a 64-pixel input), 5 classes.
	d, err := postprocess.NewYOLO26(64, []postprocess.Tensor{
		{Name: "boxes", H: 2, W: 2, C: 4},
		{Name: "scores", H: 2, W: 2, C: 5},
	})
	if err != nil {
		panic(err)
	}
	boxes := make([]float32, 2*2*4)
	scores := make([]float32, 2*2*5)
	for i := range scores {
		scores[i] = -9
	}
	scores[1*5+1] = 3                              // cell (row 0, col 1) scores class 1
	copy(boxes[4:], []float32{0.5, 0.5, 0.5, 0.5}) // half a cell each way
	dets, err := d.Decode([][]float32{boxes, scores}, 0.5, nil)
	if err != nil {
		panic(err)
	}
	for _, b := range dets {
		fmt.Printf("class %d %.2f x %.2f–%.2f y %.2f–%.2f\n", b.Class, b.Score, b.X1, b.X2, b.Y1, b.Y2)
	}
	// Output:
	// class 1 0.95 x 0.50–1.00 y 0.00–0.50
}
