package postprocess

import "testing"

func TestIoU(t *testing.T) {
	t.Parallel()
	a := Box{X1: 0, Y1: 0, X2: 0.5, Y2: 0.5}
	tests := []struct {
		name string
		b    Box
		want float32
	}{
		{"same", a, 1},
		{"half overlap", Box{X1: 0.25, Y1: 0, X2: 0.75, Y2: 0.5}, 1.0 / 3},
		{"touching", Box{X1: 0.5, Y1: 0, X2: 1, Y2: 0.5}, 0},
		{"apart", Box{X1: 0.6, Y1: 0.6, X2: 1, Y2: 1}, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			if got := IoU(a, tt.b); !near(got, tt.want) {
				t.Errorf("IoU = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestNMS(t *testing.T) {
	t.Parallel()
	boxes := []Box{
		{Class: 0, Score: 0.6, X1: 0.1, Y1: 0.1, X2: 0.5, Y2: 0.5},
		{Class: 0, Score: 0.9, X1: 0.12, Y1: 0.1, X2: 0.5, Y2: 0.52},
		{Class: 1, Score: 0.8, X1: 0.1, Y1: 0.1, X2: 0.5, Y2: 0.5}, // other class: kept
	}
	got := NMS(boxes, 0.7)
	if len(got) != 2 || got[0].Score != 0.9 || got[1].Class != 1 {
		t.Fatalf("got %+v", got)
	}
	if boxes[0].Score != 0.6 {
		t.Fatal("NMS changed its input")
	}
}
