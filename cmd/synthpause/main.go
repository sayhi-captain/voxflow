// Command synthpause writes a seeded synthetic pause set (see eval/synth).
package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/sayhi-captain/voxflow/eval/synth"
)

func main() {
	var p synth.Params
	flag.StringVar(&p.OutDir, "out", "out/pause-set", "output directory")
	flag.IntVar(&p.N, "n", 300, "number of files")
	flag.Int64Var(&p.Seed, "seed", 1, "RNG seed")
	flag.StringVar(&p.Lang, "lang", "en-US", "language tag recorded in the annotations")
	flag.IntVar(&p.MinPauseMs, "min-pause-ms", 250, "shortest within-turn pause")
	flag.IntVar(&p.MaxPauseMs, "max-pause-ms", 1600, "longest within-turn pause")
	flag.Parse()

	path, err := synth.Generate(p)
	if err != nil {
		_, _ = fmt.Fprintln(os.Stderr, "synthpause:", err)
		os.Exit(1)
	}
	fmt.Println(path)
}
