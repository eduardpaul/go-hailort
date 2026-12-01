package postprocess

import "testing"

// nmsBuffer builds a NMS-by-class frame: per class a count, then boxes as
// {y_min, x_min, y_max, x_max, score}, padded to the full frame size like libhailort.
func nmsBuffer(classes, maxPer int, perClass map[int][][5]float32) []float32 {
	var buf []float32
	for c := range classes {
		boxes := perClass[c]
		buf = append(buf, float32(len(boxes)))
		for _, b := range boxes {
			buf = append(buf, b[:]...)
		}
	}
	return append(buf, make([]float32, classes*(1+maxPer*5)-len(buf))...)
}

func TestNMSByClass(t *testing.T) {
	t.Parallel()
	const classes, maxPer = 3, 4
	buf := nmsBuffer(classes, maxPer, map[int][][5]float32{
		0: {{0.1, 0.2, 0.3, 0.4, 0.9}, {0.5, 0.5, 0.6, 0.6, 0.3}},
		2: {{0, 0, 1, 1, 0.7}},
	})
	tests := []struct {
		name    string
		keep    map[int]bool
		classes []int
	}{
		{"all", nil, []int{0, 2}},
		{"only class 2", map[int]bool{2: true}, []int{2}},
		{"false means drop", map[int]bool{0: false, 2: true}, []int{2}},
		{"empty keep keeps nothing", map[int]bool{}, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			got := NMSByClass(buf, classes, maxPer, 0.5, tt.keep)
			if len(got) != len(tt.classes) {
				t.Fatalf("got %+v, want classes %v", got, tt.classes)
			}
			for i, c := range tt.classes {
				if got[i].Class != c {
					t.Fatalf("box %d class %d, want %d", i, got[i].Class, c)
				}
			}
		})
	}
	// y_min, x_min, y_max, x_max order
	g := NMSByClass(buf, classes, maxPer, 0.5, nil)[0]
	if !near(g.Y1, 0.1) || !near(g.X1, 0.2) || !near(g.Y2, 0.3) || !near(g.X2, 0.4) || !near(g.Score, 0.9) {
		t.Fatalf("first box %+v", g)
	}
}

func FuzzNMSByClass(f *testing.F) {
	f.Add([]byte{0, 0, 0x80, 0x3f}, 3, 4) // count 1.0 then nothing
	f.Fuzz(func(t *testing.T, raw []byte, classes, maxPer int) {
		classes, maxPer = classes%200, maxPer%200
		buf := make([]float32, len(raw)/4)
		for i := range buf {
			buf[i] = float32(raw[i*4]) - 3 // counts may be negative or large
		}
		NMSByClass(buf, classes, maxPer, 0.1, nil) // must not panic
	})
}
