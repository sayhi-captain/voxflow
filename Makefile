GO      ?= go
OUT     ?= out
DATASET ?= $(OUT)/pause-set

.PHONY: all fmt fmt-check vet test race web-test bench-allocs smoke worker-load synth baseline clean

all: fmt-check vet race

fmt:
	gofmt -w .

fmt-check:
	@test -z "$$(gofmt -l .)" || (echo "gofmt needed on:"; gofmt -l .; exit 1)

vet:
	$(GO) vet ./...

test:
	$(GO) test ./...

race:
	$(GO) test -race ./...

# Browser-client logic that can run without a browser (needs node).
web-test:
	node web/pcm.test.js
	node web/player-worklet.test.js

# Zero-allocation guards for re-framer, ring and pacer (design 4.1 item 9).
bench-allocs:
	$(GO) test -run 'Allocs' -count=1 ./internal/audio ./internal/pacer ./internal/vad

# Tier-A smoke: N sessions with mock providers on the real clock (design 9, Phase 0).
smoke:
	$(GO) test -run TierASmoke -count=1 -v ./bench

# Live inference-worker concurrent load test (requires VOXFLOW_WORKER_LOAD_ADDR).
worker-load:
	$(GO) test -run TestWorkerLoad -count=1 -v ./bench

# Seeded synthetic pause set (stand-in until human recordings exist).
synth:
	$(GO) run ./cmd/synthpause -out $(DATASET) -n 300 -seed 1

# Fixed-silence baseline on the pause set: PIR + Response Gap before any model exists.
baseline: synth
	$(GO) run ./cmd/replay -dataset $(DATASET)/manifest.json -out $(OUT)/baseline-fixed500 -fixed-ms 500

clean:
	rm -rf $(OUT)
