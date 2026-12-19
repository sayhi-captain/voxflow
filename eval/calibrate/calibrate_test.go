package calibrate

import (
	"testing"

	"github.com/sayhi-captain/voxflow/eval/scorers"
)

func fp(v float64) *float64 { return &v }

func TestCompareG1PassAndFail(t *testing.T) {
	base := scorers.Summary{
		PauseSpans:     100,
		PIR:            fp(0.40),
		ResponseGapP50: fp(540.0),
	}

	passCand := scorers.Summary{
		PauseSpans:     100,
		PIR:            fp(0.18),  // 55% relative reduction >= 50%
		ResponseGapP50: fp(620.0), // +80 ms <= +100 ms
	}
	rep := CompareG1(base, passCand)
	if !rep.Passed {
		t.Fatalf("expected G1 pass, got %+v", rep)
	}

	failPIR := scorers.Summary{
		PauseSpans:     100,
		PIR:            fp(0.25), // 37.5% < 50%
		ResponseGapP50: fp(560.0),
	}
	if rep := CompareG1(base, failPIR); rep.Passed {
		t.Fatalf("expected G1 fail on PIR, got %+v", rep)
	}

	failGap := scorers.Summary{
		PauseSpans:     100,
		PIR:            fp(0.10),
		ResponseGapP50: fp(680.0), // +140 ms > +100 ms
	}
	if rep := CompareG1(base, failGap); rep.Passed {
		t.Fatalf("expected G1 fail on response gap, got %+v", rep)
	}
}
