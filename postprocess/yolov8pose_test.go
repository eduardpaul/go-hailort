package postprocess

import (
	"fmt"
	"math"
	"testing"
)

// poseShapes is yolov8s_pose's outputs (as parse-hef lists them).
func poseShapes() []Tensor {
	return []Tensor{
		{Name: "conv70", H: 20, W: 20, C: 64}, {Name: "conv71", H: 20, W: 20, C: 1}, {Name: "conv72", H: 20, W: 20, C: 51},
		{Name: "conv57", H: 40, W: 40, C: 64}, {Name: "conv58", H: 40, W: 40, C: 1}, {Name: "conv59", H: 40, W: 40, C: 51},
		{Name: "conv43", H: 80, W: 80, C: 64}, {Name: "conv44", H: 80, W: 80, C: 1}, {Name: "conv45", H: 80, W: 80, C: 51},
	}
}

// oneHot sets a DFL side to (almost) exactly bin k.
func oneHot(side []float32, k int) {
	for i := range side {
		side[i] = -20
	}
	side[k] = 20
}

// poseOutputs has one person on the stride-16 grid at cell (row 10, col 20): distances
// l=2 t=6 r=3 b=7 cells, score 0.9, the nose at raw (0.25, −0.5) visible (logit 4), the
// left ankle hidden (logit −4). A weaker duplicate (0.6) sits on the cell below. With
// logits, the scores are logit(0.9) and logit(0.6) and the rest −10.
func poseOutputs(logits bool) [][]float32 {
	score := func(p float32) float32 {
		if logits {
			return float32(math.Log(float64(p / (1 - p))))
		}
		return p
	}
	shapes := poseShapes()
	outs := make([][]float32, len(shapes))
	for i, s := range shapes {
		outs[i] = make([]float32, s.H*s.W*s.C)
		if s.C == 1 && logits {
			for j := range outs[i] {
				outs[i][j] = -10
			}
		}
	}
	put := func(cell int, p float32) {
		box := outs[3][cell*64 : (cell+1)*64]
		for side, k := range []int{2, 6, 3, 7} {
			oneHot(box[side*16:(side+1)*16], k)
		}
		outs[4][cell] = score(p)
		kp := outs[5][cell*51 : (cell+1)*51]
		copy(kp[3*KpNose:], []float32{0.25, -0.5, 4})
		kp[3*KpLeftAnkle+2] = -4
	}
	put(10*40+20, 0.9)
	put(11*40+20, 0.6) // one row down: overlaps the first (13 cells tall: IoU 12/14 ≈ 0.86)
	return outs
}

func TestYOLOv8PoseDecode(t *testing.T) {
	t.Parallel()
	for _, logits := range []bool{false, true} {
		t.Run(fmt.Sprintf("logits %v", logits), func(t *testing.T) {
			t.Parallel()
			decodePose(t, logits)
		})
	}
}

func decodePose(t *testing.T, logits bool) {
	d, err := NewYOLOv8Pose(640, poseShapes())
	if err != nil {
		t.Fatal(err)
	}
	d.ScoreLogits = logits
	if d.Keypoints() != 17 {
		t.Fatalf("keypoints %d", d.Keypoints())
	}
	got, err := d.Decode(poseOutputs(logits), 0.5)
	if err != nil || len(got) != 1 {
		t.Fatalf("got %d poses, %v; want 1 (NMS removes the duplicate)", len(got), err)
	}
	g := got[0]
	// x1 = (20.5−2)·16 = 296, y1 = (10.5−6)·16 = 72, x2 = (20.5+3)·16 = 376, y2 = (10.5+7)·16 = 280
	if !near(g.X1, 296.0/640) || !near(g.Y1, 72.0/640) || !near(g.X2, 376.0/640) || !near(g.Y2, 280.0/640) {
		t.Fatalf("box %+v", g.Box)
	}
	if !near(g.Score, 0.9) || g.Class != 0 {
		t.Fatalf("score %v class %d", g.Score, g.Class)
	}
	// nose x = (2·0.25 + 20)·16 = 328, y = (2·(−0.5) + 10)·16 = 144
	n := g.Keypoints[KpNose]
	if !near(n.X, 328.0/640) || !near(n.Y, 144.0/640) || !near(n.Score, sigmoid(4)) {
		t.Fatalf("nose %+v", n)
	}
	if a := g.Keypoints[KpLeftAnkle]; a.Score > 0.05 {
		t.Fatalf("hidden ankle %+v", a)
	}

	d.NMSIoU = 0
	if got, _ := d.Decode(poseOutputs(logits), 0.5); len(got) != 2 {
		t.Fatalf("without NMS: %d poses, want 2", len(got))
	}
	if got, _ := d.Decode(poseOutputs(logits), 0.7); len(got) != 1 {
		t.Fatalf("min score 0.7: %d poses, want 1", len(got))
	}
	if got, _ := d.Decode(poseOutputs(logits), 0.95); len(got) != 0 {
		t.Fatalf("min score 0.95: %d poses", len(got))
	}
	if _, err := d.Decode(poseOutputs(logits)[:8], 0.5); err == nil {
		t.Fatal("missing output accepted")
	}
}

func TestDFL(t *testing.T) {
	t.Parallel()
	if v := dfl([]float32{0, 0, 0, 0}); !near(v, 1.5) {
		t.Fatalf("uniform over 4 bins: %v, want 1.5", v)
	}
	side := make([]float32, 16)
	oneHot(side, 9)
	if v := dfl(side); !near(v, 9) {
		t.Fatalf("one-hot 9: %v", v)
	}
}

func TestNewYOLOv8PoseBadShapes(t *testing.T) {
	t.Parallel()
	for name, shapes := range map[string][]Tensor{
		"none":        nil,
		"no keypoint": {{H: 2, W: 2, C: 64}, {H: 2, W: 2, C: 1}},
		"ambiguous":   {{H: 2, W: 2, C: 64}, {H: 2, W: 2, C: 1}, {H: 2, W: 2, C: 12}},
		"two scores":  {{H: 2, W: 2, C: 64}, {H: 2, W: 2, C: 1}, {H: 2, W: 2, C: 1}, {H: 2, W: 2, C: 51}},
		"grid":        {{H: 3, W: 3, C: 64}, {H: 3, W: 3, C: 1}, {H: 3, W: 3, C: 51}},
	} {
		if _, err := NewYOLOv8Pose(64, shapes); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func FuzzYOLOv8PoseDecode(f *testing.F) {
	shapes := []Tensor{{H: 2, W: 2, C: 16}, {H: 2, W: 2, C: 1}, {H: 2, W: 2, C: 51}}
	f.Add([]byte{1, 2, 3}, float32(0.5))
	f.Fuzz(func(t *testing.T, raw []byte, minScore float32) {
		d, err := NewYOLOv8Pose(64, shapes)
		if err != nil {
			t.Fatal(err)
		}
		outs := [][]float32{make([]float32, 64), make([]float32, 4), make([]float32, 204)}
		for i, b := range raw {
			o := outs[i%3]
			o[i%len(o)] = float32(int(b) - 128)
		}
		if len(raw)%7 == 0 { // sometimes a wrong length: must be an error, not a panic
			outs[2] = outs[2][:len(raw)%204]
		}
		d.Decode(outs, minScore) //nolint:errcheck // only checking it doesn't panic
	})
}
