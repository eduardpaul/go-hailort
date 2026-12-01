package postprocess

import (
	"strings"
	"testing"
)

const nc = 80

// yolo26Shapes is the order HailoRT returns yolo26m's outputs in (not parse-hef's).
func yolo26Shapes() []Tensor {
	return []Tensor{
		{Name: "conv101", H: 20, W: 20, C: 4}, {Name: "conv104", H: 20, W: 20, C: nc},
		{Name: "conv71", H: 80, W: 80, C: 4}, {Name: "conv74", H: 80, W: 80, C: nc},
		{Name: "conv87", H: 40, W: 40, C: 4}, {Name: "conv90", H: 40, W: 40, C: nc},
	}
}

// yolo26Outputs has one object on the stride-32 grid: cell (row 5, col 10), distances
// l=1 t=2 r=3 b=4 cells, scored person (logit 2) and cat (logit 1).
func yolo26Outputs() [][]float32 {
	shapes := yolo26Shapes()
	outs := make([][]float32, len(shapes))
	for i, s := range shapes {
		outs[i] = make([]float32, s.H*s.W*s.C)
		if s.C == nc {
			for j := range outs[i] {
				outs[i][j] = -10 // sigmoid ≈ 0
			}
		}
	}
	cell := 5*20 + 10
	copy(outs[0][cell*4:], []float32{1, 2, 3, 4})
	outs[1][cell*nc+0] = 2
	outs[1][cell*nc+15] = 1
	return outs
}

func TestYOLO26Decode(t *testing.T) {
	t.Parallel()
	d, err := NewYOLO26(640, yolo26Shapes())
	if err != nil {
		t.Fatal(err)
	}
	outs := yolo26Outputs()

	got, err := d.Decode(outs, 0.5, nil)
	if err != nil || len(got) != 1 {
		t.Fatalf("got %+v, %v; want 1 box", got, err)
	}
	g := got[0]
	// x1 = (10.5−1)·32 = 304, y1 = (5.5−2)·32 = 112, x2 = (10.5+3)·32 = 432, y2 = (5.5+4)·32 = 304
	if g.Class != 0 || !near(g.X1, 304.0/640) || !near(g.Y1, 112.0/640) || !near(g.X2, 432.0/640) || !near(g.Y2, 304.0/640) {
		t.Fatalf("got %+v", g)
	}
	if !near(g.Score, sigmoid(2)) {
		t.Fatalf("score %v", g.Score)
	}

	tests := []struct {
		name     string
		minScore float32
		keep     map[int]bool
		want     []int
	}{
		{"cat only", 0.5, map[int]bool{15: true}, []int{15}},
		{"false means drop", 0.5, map[int]bool{0: false, 15: true}, []int{15}},
		{"out of range keeps nothing", 0.5, map[int]bool{500: true}, nil},
		{"above every score", 0.95, nil, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			got, err := d.Decode(outs, tt.minScore, tt.keep)
			if err != nil || len(got) != len(tt.want) {
				t.Fatalf("got %+v, %v; want classes %v", got, err, tt.want)
			}
			for i, c := range tt.want {
				if got[i].Class != c {
					t.Fatalf("box %d class %d, want %d", i, got[i].Class, c)
				}
			}
		})
	}
}

func TestYOLO26DecodeRejectsWrongOutputs(t *testing.T) {
	t.Parallel()
	d, err := NewYOLO26(640, yolo26Shapes())
	if err != nil {
		t.Fatal(err)
	}
	outs := yolo26Outputs()
	if _, err := d.Decode(outs[:5], 0.5, nil); err == nil {
		t.Fatal("missing output accepted")
	}
	outs[3] = outs[3][:10]
	if _, err := d.Decode(outs, 0.5, nil); err == nil || !strings.Contains(err.Error(), "conv74") {
		t.Fatalf("short output: %v", err)
	}
}

func TestNewYOLO26BadShapes(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name   string
		shapes []Tensor
	}{
		{"box without class", []Tensor{{H: 20, W: 20, C: 4}}},
		{"mismatched grids", []Tensor{{H: 20, W: 20, C: 4}, {H: 40, W: 40, C: 80}}},
		{"classes disagree", []Tensor{{H: 20, W: 20, C: 4}, {H: 20, W: 20, C: 80}, {H: 40, W: 40, C: 4}, {H: 40, W: 40, C: 10}}},
		{"grid doesn't divide", []Tensor{{H: 21, W: 21, C: 4}, {H: 21, W: 21, C: 80}}},
		{"odd channels", []Tensor{{H: 20, W: 20, C: 3}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			if _, err := NewYOLO26(640, tt.shapes); err == nil {
				t.Fatal("accepted")
			}
		})
	}
}

func FuzzYOLO26Decode(f *testing.F) {
	shapes := []Tensor{{H: 2, W: 2, C: 4}, {H: 2, W: 2, C: 5}}
	f.Add([]byte{1, 2, 3}, float32(0.5))
	f.Fuzz(func(t *testing.T, raw []byte, minScore float32) {
		d, err := NewYOLO26(64, shapes)
		if err != nil {
			t.Fatal(err)
		}
		outs := [][]float32{make([]float32, 16), make([]float32, 20)}
		for i, b := range raw {
			o := outs[i%2]
			o[i%len(o)] = float32(int(b) - 128)
		}
		if len(raw)%7 == 0 { // sometimes a wrong length: must be an error, not a panic
			outs[1] = outs[1][:len(raw)%20]
		}
		d.Decode(outs, minScore, nil) //nolint:errcheck // only checking it doesn't panic
	})
}
