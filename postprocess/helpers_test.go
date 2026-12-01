package postprocess

import "math"

func near(a, b float32) bool { return math.Abs(float64(a-b)) < 1e-4 }
