package postprocess

import "testing"

func TestLabels(t *testing.T) {
	t.Parallel()
	if Label(0) != "person" || Label(15) != "cat" || Label(16) != "dog" || Label(80) != "?" || Label(-1) != "?" {
		t.Fatal("COCO labels out of order")
	}
	if ClassID("dog") != 16 || ClassID("nope") != -1 {
		t.Fatal("ClassID")
	}
}
