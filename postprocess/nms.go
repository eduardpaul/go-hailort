package postprocess

// NMSByClass reads one frame's HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS output: for each of
// classes classes, a float32 box count followed by that many boxes of
// {y_min, x_min, y_max, x_max, score}, normalized to the model input. This is the output
// of HEFs with a post-process op (YOLOv5/v8/11 from the Hailo Model Zoo); libhailort has
// already run NMS. Only classes with keep[c] true are returned (nil keeps all). A buffer
// shorter than announced is read as far as it goes.
func NMSByClass(buf []float32, classes, maxPerClass int, minScore float32, keep map[int]bool) []Box {
	var boxes []Box
	off := 0
	for c := 0; c < classes && off < len(buf); c++ {
		n := min(int(buf[off]), maxPerClass)
		off++
		for b := 0; b < n && off+5 <= len(buf); b++ {
			y1, x1, y2, x2, sc := buf[off], buf[off+1], buf[off+2], buf[off+3], buf[off+4]
			off += 5
			if sc < minScore || (keep != nil && !keep[c]) {
				continue
			}
			boxes = append(boxes, Box{Class: c, Score: sc, X1: x1, Y1: y1, X2: x2, Y2: y2})
		}
	}
	return boxes
}
