package postprocess

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strings"
)

// Keypoint is one body point, normalized to the model input like boxes, with its
// visibility score (0–1).
type Keypoint struct {
	X, Y, Score float32
}

// COCO keypoints, in the order pose models return them.
const (
	KpNose = iota
	KpLeftEye
	KpRightEye
	KpLeftEar
	KpRightEar
	KpLeftShoulder
	KpRightShoulder
	KpLeftElbow
	KpRightElbow
	KpLeftWrist
	KpRightWrist
	KpLeftHip
	KpRightHip
	KpLeftKnee
	KpRightKnee
	KpLeftAnkle
	KpRightAnkle
	NumKeypoints
)

// Pose is one person: the box (Class 0) and its keypoints.
type Pose struct {
	Box
	Keypoints []Keypoint
}

// YOLOv8Pose decodes the raw outputs of a YOLOv8 pose HEF (Hailo Model Zoo yolov8s_pose,
// yolov8m_pose): per stride (8, 16, 32) one box tensor (4 × RegMax channels, distribution
// focal loss), one score tensor (1 channel: person) and one keypoint tensor (3 channels
// per keypoint: x, y, visibility). It follows Ultralytics' Pose head:
//
//   - each box side (left, top, right, bottom) is a distribution over RegMax bins; its
//     distance in grid cells is the softmax's expectation, and x1 = (col + 0.5 − l)·stride
//     and so on, as in YOLO26;
//   - the keypoint visibilities are logits (sigmoid applied here); the score is a
//     probability (Model Zoo HEFs end the score branch with a sigmoid), or a logit when
//     ScoreLogits is set;
//   - keypoint x = (2·raw + col)·stride, y = (2·raw + row)·stride;
//   - the top MaxDets cells by score, then NMS at NMSIoU (YOLOv8 is not NMS-free).
//
// Create it with NewYOLOv8Pose. A YOLOv8Pose is not changed by Decode and may be shared.
type YOLOv8Pose struct {
	MaxDets int     // top-k before NMS (300); 0 = no limit
	NMSIoU  float32 // (0.7); 0 = none
	// ScoreLogits: the score tensors hold logits, not probabilities (a HEF compiled
	// without the final sigmoid). Their quantization tells: a range that can't go below 0
	// holds probabilities.
	ScoreLogits bool

	size      int
	regMax    int
	keypoints int
	shapes    []Tensor
	levels    []poseLevel
}

type poseLevel struct {
	box, score, kpt int // indexes into the outputs
	stride          float32
	h, w            int
}

// NewYOLOv8Pose groups the box, score and keypoint tensors by grid size. size is the
// model input side in pixels; shapes are the outputs in the order Infer returns them.
// Tensors are told apart by channels: 1 is the score, a multiple of 3 the keypoints, a
// multiple of 4 the box (64 and 51 for COCO keypoints with RegMax 16).
func NewYOLOv8Pose(size int, shapes []Tensor) (*YOLOv8Pose, error) {
	type group struct{ box, score, kpt int }
	groups := map[[2]int]*group{}
	d := &YOLOv8Pose{MaxDets: 300, NMSIoU: 0.7, size: size, shapes: slices.Clone(shapes)}
	for i, t := range shapes {
		k := [2]int{t.H, t.W}
		g := groups[k]
		if g == nil {
			g = &group{-1, -1, -1}
			groups[k] = g
		}
		var slot *int
		switch {
		case t.C == 1:
			slot = &g.score
		case t.C%3 == 0 && t.C%4 != 0:
			if d.keypoints != 0 && d.keypoints != t.C/3 {
				return nil, fmt.Errorf("yolov8pose: keypoint tensors disagree (%d vs %d)", d.keypoints, t.C/3)
			}
			d.keypoints, slot = t.C/3, &g.kpt
		case t.C%4 == 0 && t.C%3 != 0:
			if d.regMax != 0 && d.regMax != t.C/4 {
				return nil, fmt.Errorf("yolov8pose: box tensors disagree (%d vs %d bins)", d.regMax, t.C/4)
			}
			d.regMax, slot = t.C/4, &g.box
		default:
			return nil, fmt.Errorf("yolov8pose: can't tell what output %s %dx%dx%d is", t.Name, t.H, t.W, t.C)
		}
		if *slot >= 0 {
			return nil, fmt.Errorf("yolov8pose: two outputs of %d channels for the %dx%d grid", t.C, t.H, t.W)
		}
		*slot = i
	}
	if len(groups) == 0 {
		return nil, fmt.Errorf("yolov8pose: no outputs")
	}
	for k, g := range groups {
		if g.box < 0 || g.score < 0 || g.kpt < 0 {
			return nil, fmt.Errorf("yolov8pose: the %dx%d grid needs a box, a score and a keypoint tensor", k[0], k[1])
		}
		if k[1] == 0 || size%k[1] != 0 {
			return nil, fmt.Errorf("yolov8pose: grid %dx%d doesn't divide the input %d", k[0], k[1], size)
		}
		d.levels = append(d.levels, poseLevel{box: g.box, score: g.score, kpt: g.kpt,
			stride: float32(size / k[1]), h: k[0], w: k[1]})
	}
	slices.SortFunc(d.levels, func(a, b poseLevel) int { return cmp.Compare(a.stride, b.stride) })
	return d, nil
}

// Keypoints is the number of keypoints per person (17 for COCO).
func (d *YOLOv8Pose) Keypoints() int { return d.keypoints }

// String describes the decoder for logs.
func (d *YOLOv8Pose) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "YOLOv8 pose, %d keypoints, %d DFL bins, top-%d, NMS IoU %v, levels:", d.keypoints, d.regMax, d.MaxDets, d.NMSIoU)
	for _, lv := range d.levels {
		fmt.Fprintf(&b, " stride %v %dx%d (outputs %d, %d, %d)", lv.stride, lv.h, lv.w, lv.box, lv.score, lv.kpt)
	}
	return b.String()
}

// Decode returns one frame's people, highest score first. outs are the frame's outputs in
// model order, with the shapes given to NewYOLOv8Pose.
func (d *YOLOv8Pose) Decode(outs [][]float32, minScore float32) ([]Pose, error) {
	if len(outs) != len(d.shapes) {
		return nil, fmt.Errorf("yolov8pose: %d outputs, want %d", len(outs), len(d.shapes))
	}
	for i, t := range d.shapes {
		if want := t.H * t.W * t.C; len(outs[i]) != want {
			return nil, fmt.Errorf("yolov8pose: output %d (%s) has %d values, want %d", i, t.Name, len(outs[i]), want)
		}
	}
	th := minScore
	if d.ScoreLogits { // compare logits: sigmoid(x) ≥ p ⇔ x ≥ log(p / (1 − p))
		p := math.Min(math.Max(float64(minScore), 1e-6), 1-1e-6)
		th = float32(math.Log(p / (1 - p)))
	}

	type cand struct {
		lv    *poseLevel
		cell  int
		score float32 // as in the tensor (logit or probability)
	}
	var cands []cand
	for li := range d.levels {
		lv := &d.levels[li]
		sc := outs[lv.score]
		for cell := range lv.h * lv.w {
			if sc[cell] >= th {
				cands = append(cands, cand{lv, cell, sc[cell]})
			}
		}
	}
	slices.SortStableFunc(cands, func(a, b cand) int { return cmp.Compare(b.score, a.score) })
	if d.MaxDets > 0 && len(cands) > d.MaxDets {
		cands = cands[:d.MaxDets]
	}

	sz := float32(d.size)
	rm, nk := d.regMax, d.keypoints
	poses := make([]Pose, 0, len(cands))
	for _, c := range cands {
		lv := c.lv
		row, col := c.cell/lv.w, c.cell%lv.w
		bx := outs[lv.box][c.cell*4*rm : (c.cell+1)*4*rm]
		var dist [4]float32
		for side := range 4 {
			dist[side] = dfl(bx[side*rm : (side+1)*rm])
		}
		cx, cy := float32(col)+0.5, float32(row)+0.5
		score := c.score
		if d.ScoreLogits {
			score = sigmoid(score)
		}
		pose := Pose{Box: Box{
			Score: score,
			X1:    (cx - dist[0]) * lv.stride / sz,
			Y1:    (cy - dist[1]) * lv.stride / sz,
			X2:    (cx + dist[2]) * lv.stride / sz,
			Y2:    (cy + dist[3]) * lv.stride / sz,
		}, Keypoints: make([]Keypoint, nk)}
		kp := outs[lv.kpt][c.cell*3*nk : (c.cell+1)*3*nk]
		for k := range nk {
			pose.Keypoints[k] = Keypoint{
				X:     (2*kp[3*k] + float32(col)) * lv.stride / sz,
				Y:     (2*kp[3*k+1] + float32(row)) * lv.stride / sz,
				Score: sigmoid(kp[3*k+2]),
			}
		}
		poses = append(poses, pose)
	}
	if d.NMSIoU > 0 {
		poses = nmsPoses(poses, d.NMSIoU)
	}
	return poses, nil
}

// dfl is the expectation of a distribution given as logits over bins 0..n−1.
func dfl(logits []float32) float32 {
	m := slices.Max(logits)
	var sum, exp float64
	for i, l := range logits {
		e := math.Exp(float64(l - m))
		sum += e
		exp += float64(i) * e
	}
	return float32(exp / sum)
}

// nmsPoses keeps the poses whose boxes don't overlap a higher-scored one by more than iou
// (poses come sorted by score).
func nmsPoses(poses []Pose, iou float32) []Pose {
	out := poses[:0:0]
	for _, p := range poses {
		if !slices.ContainsFunc(out, func(k Pose) bool { return IoU(k.Box, p.Box) > iou }) {
			out = append(out, p)
		}
	}
	return out
}
