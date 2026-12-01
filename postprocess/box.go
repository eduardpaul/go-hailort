// Package postprocess decodes the outputs of detection models run with package hailort
// into boxes. It is pure Go (no cgo) and works on the []float32 outputs Infer hands
// back, so it can be tested anywhere.
//
// Boxes are normalized to the model input (0–1, origin top-left). Mapping them back to
// the source image (undoing a letterbox, say) is the caller's job: only the caller knows
// how the input was made.
//
// In every decoder, keep selects classes: only classes c with keep[c] true are returned,
// and a nil keep returns all.
package postprocess

import (
	"cmp"
	"slices"
)

// Box is one detection, normalized to the model input.
type Box struct {
	Class int
	Score float32
	X1    float32
	Y1    float32
	X2    float32
	Y2    float32
}

// IoU of two boxes.
func IoU(a, b Box) float32 {
	ix := min(a.X2, b.X2) - max(a.X1, b.X1)
	iy := min(a.Y2, b.Y2) - max(a.Y1, b.Y1)
	if ix <= 0 || iy <= 0 {
		return 0
	}
	inter := ix * iy
	union := (a.X2-a.X1)*(a.Y2-a.Y1) + (b.X2-b.X1)*(b.Y2-b.Y1) - inter
	if union <= 0 {
		return 0
	}
	return inter / union
}

// NMS keeps, per class, the boxes that don't overlap a higher-scored one by more than
// iou. The result is sorted by score, highest first; boxes is not changed.
func NMS(boxes []Box, iou float32) []Box {
	sorted := slices.Clone(boxes)
	slices.SortStableFunc(sorted, func(a, b Box) int { return cmp.Compare(b.Score, a.Score) })
	out := sorted[:0:0]
	for _, b := range sorted {
		overlaps := slices.ContainsFunc(out, func(k Box) bool { return k.Class == b.Class && IoU(k, b) > iou })
		if !overlaps {
			out = append(out, b)
		}
	}
	return out
}
