package postprocess

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strings"
)

// Tensor describes one raw output: H×W cells with C values each (FLOAT32, NHWC, as package
// hailort returns raw outputs).
type Tensor struct {
	Name    string
	H, W, C int
}

// YOLO26 decodes the raw outputs of a YOLO26 HEF (Hailo Model Zoo v2.18+): per stride
// (8, 16, 32) one box tensor (C = 4) and one class tensor (C = number of classes). It
// follows the Model Zoo's own post-processing (core/postprocessing/detection/yolo.py,
// meta_arch yolo26: _yolo6_decode and yolo26_filter):
//
//   - box channels are distances (left, top, right, bottom) in grid cells from the cell
//     centre, with no activation: x1 = (col + 0.5 − l)·stride, y1 = (row + 0.5 − t)·stride,
//     x2 = (col + 0.5 + r)·stride, y2 = (row + 0.5 + b)·stride;
//   - class channels are logits (the HEF has no sigmoid);
//   - each cell keeps its best class; the top MaxDets cells by score are the detections.
//     YOLO26 is trained NMS-free (one-to-one head), so there is no NMS. A per-class NMS at
//     NMSIoU is applied afterwards as a safety net; 0 disables it.
//
// Create it with NewYOLO26. A YOLO26 is not changed by Decode and may be shared.
type YOLO26 struct {
	MaxDets int     // top-k (Model Zoo default 300); 0 = no limit
	NMSIoU  float32 // safety NMS; 0 = none

	size    int // model input side in pixels
	classes int
	shapes  []Tensor
	levels  []yoloLevel
}

type yoloLevel struct {
	box, cls int // indexes into the outputs
	stride   float32
	h, w     int
}

// NewYOLO26 pairs box and class tensors by grid size. size is the model input side in
// pixels; shapes are the model's outputs in the order Infer returns them (not the order
// hailortcli prints). Tensors are told apart by channels: 4 is a box tensor, more is a
// class tensor, so models with 4 classes or fewer can't be decoded.
func NewYOLO26(size int, shapes []Tensor) (*YOLO26, error) {
	boxes := map[[2]int]int{}
	clss := map[[2]int]int{}
	classes := 0
	for i, t := range shapes {
		k := [2]int{t.H, t.W}
		switch {
		case t.C == 4:
			boxes[k] = i
		case t.C > 4:
			if classes != 0 && classes != t.C {
				return nil, fmt.Errorf("yolo26: class tensors disagree (%d vs %d classes)", classes, t.C)
			}
			classes = t.C
			clss[k] = i
		default:
			return nil, fmt.Errorf("yolo26: unexpected output %s %dx%dx%d", t.Name, t.H, t.W, t.C)
		}
	}
	if len(boxes) == 0 || len(boxes) != len(clss) {
		return nil, fmt.Errorf("yolo26: want pairs of box (C=4) and class tensors, got %d and %d",
			len(boxes), len(clss))
	}
	d := &YOLO26{MaxDets: 300, NMSIoU: 0.7, size: size, classes: classes, shapes: slices.Clone(shapes)}
	for k, bi := range boxes {
		ci, ok := clss[k]
		if !ok {
			return nil, fmt.Errorf("yolo26: no class tensor for the %dx%d grid", k[0], k[1])
		}
		if k[1] == 0 || size%k[1] != 0 {
			return nil, fmt.Errorf("yolo26: grid %dx%d doesn't divide the input %d", k[0], k[1], size)
		}
		d.levels = append(d.levels, yoloLevel{box: bi, cls: ci, stride: float32(size / k[1]), h: k[0], w: k[1]})
	}
	slices.SortFunc(d.levels, func(a, b yoloLevel) int { return cmp.Compare(a.stride, b.stride) })
	return d, nil
}

// Classes is the number of classes the model scores.
func (d *YOLO26) Classes() int { return d.classes }

// String describes the decoder for logs.
func (d *YOLO26) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "YOLO26, %d classes, top-%d, safety NMS IoU %v, levels:", d.classes, d.MaxDets, d.NMSIoU)
	for _, lv := range d.levels {
		fmt.Fprintf(&b, " stride %v %dx%d (outputs %d, %d)", lv.stride, lv.h, lv.w, lv.box, lv.cls)
	}
	return b.String()
}

// Decode returns one frame's detections, highest score first. outs are the frame's
// outputs in model order, with the shapes given to NewYOLO26. Only classes with keep[c]
// true are considered (nil keeps all).
func (d *YOLO26) Decode(outs [][]float32, minScore float32, keep map[int]bool) ([]Box, error) {
	if len(outs) != len(d.shapes) {
		return nil, fmt.Errorf("yolo26: %d outputs, want %d", len(outs), len(d.shapes))
	}
	for i, t := range d.shapes {
		if want := t.H * t.W * t.C; len(outs[i]) != want {
			return nil, fmt.Errorf("yolo26: output %d (%s) has %d values, want %d", i, t.Name, len(outs[i]), want)
		}
	}

	// Compare logits, not probabilities: sigmoid(x) ≥ p  ⇔  x ≥ log(p / (1 − p)).
	p := math.Min(math.Max(float64(minScore), 1e-6), 1-1e-6)
	minLogit := float32(math.Log(p / (1 - p)))

	classList := make([]int, 0, d.classes)
	for c := range d.classes {
		if keep == nil || keep[c] {
			classList = append(classList, c)
		}
	}
	if len(classList) == 0 {
		return nil, nil
	}

	sz := float32(d.size)
	nc := d.classes
	var boxes []Box
	for _, lv := range d.levels {
		bx, cl := outs[lv.box], outs[lv.cls]
		for row := range lv.h {
			for col := range lv.w {
				cell := row*lv.w + col
				scores := cl[cell*nc : cell*nc+nc]
				best, bestC := minLogit, -1
				for _, c := range classList {
					if scores[c] >= best {
						best, bestC = scores[c], c
					}
				}
				if bestC < 0 {
					continue
				}
				b := bx[cell*4 : cell*4+4]
				cx, cy := float32(col)+0.5, float32(row)+0.5
				boxes = append(boxes, Box{
					Class: bestC,
					Score: sigmoid(best),
					X1:    (cx - b[0]) * lv.stride / sz,
					Y1:    (cy - b[1]) * lv.stride / sz,
					X2:    (cx + b[2]) * lv.stride / sz,
					Y2:    (cy + b[3]) * lv.stride / sz,
				})
			}
		}
	}
	slices.SortStableFunc(boxes, func(a, b Box) int { return cmp.Compare(b.Score, a.Score) })
	if d.MaxDets > 0 && len(boxes) > d.MaxDets {
		boxes = boxes[:d.MaxDets]
	}
	if d.NMSIoU > 0 {
		boxes = NMS(boxes, d.NMSIoU)
	}
	return boxes, nil
}

func sigmoid(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }
