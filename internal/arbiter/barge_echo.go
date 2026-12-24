package arbiter

import (
	"math"

	"github.com/sayhi-captain/voxflow/internal/clock"
)

const (
	maxEchoFloorBoostDB      = 14.0
	maxEchoRefMarginBoostDB  = 8.0
	maxAdaptiveFloorDB       = -16.0
	maxFalseBargeSteps       = 4
	onsetGateStepMs          = 32
	baseResidualEchoDB       = 14.0
	defaultLowEnergyResumeMs = 288
)

// OnMicBlock updates recent microphone block energy (dBFS) and the online
// ambient noise-floor estimate for the EchoGate.
func (b *BargeArbiter) OnMicBlock(pcm []int16) {
	if len(pcm) == 0 {
		return
	}
	db := blockRMSdBFS(pcm)
	b.lastMicDB = db
	b.hasMicEnergy = true
	if b.onsetActive && db > b.pendingPeakDB {
		b.pendingPeakDB = db
	}

	// Track ambient background noise floor strictly from quiet silence frames
	// when neither user nor agent is active, and track observed speech peak
	// energy so the EchoGate adapts via relative SNR rather than fixed dBFS.
	if !b.onsetActive && (!b.hasRefEnergy || b.lastRefDB < -35.0) {
		if db < b.cfg.EchoEnergyFloorDB-4.0 {
			clamped := math.Max(-75.0, math.Min(b.cfg.EchoEnergyFloorDB-4.0, db))
			if b.noiseFrames == 0 {
				b.noiseFloorDB = clamped
				b.noiseFrames = 1
			} else {
				b.noiseFloorDB = 0.95*b.noiseFloorDB + 0.05*clamped
				b.noiseFrames++
			}
		} else if db > b.cfg.EchoEnergyFloorDB+6.0 {
			if b.speechFrames == 0 {
				b.speechPeakDB = db
				b.speechFrames = 1
			} else {
				b.speechPeakDB = 0.90*b.speechPeakDB + 0.10*db
				b.speechFrames++
			}
		}
	}
}

// OnAgentAudio updates recent outbound agent PCM energy (dBFS) for the EchoGate.
func (b *BargeArbiter) OnAgentAudio(pcm []int16) {
	if len(pcm) == 0 {
		return
	}
	b.lastRefDB = blockRMSdBFS(pcm)
	b.hasRefEnergy = true
}

func blockRMSdBFS(pcm []int16) float64 {
	if len(pcm) == 0 {
		return -120.0
	}
	var sum float64
	for _, s := range pcm {
		v := float64(s) / 32768.0
		sum += v * v
	}
	rms := math.Sqrt(sum / float64(len(pcm)))
	if rms < 1e-6 {
		return -120.0
	}
	return 20.0 * math.Log10(rms)
}

func (b *BargeArbiter) baseEchoFloorDB() float64 {
	floor := b.cfg.EchoEnergyFloorDB
	if b.noiseFrames < 10 {
		return floor
	}
	// SNR-adaptive floor: require a clean margin above observed ambient noise,
	// capped so quiet headsets can lower sensitivity down to -42 dBFS and noisy
	// environments never exceed a safe midpoint below observed user speech.
	snrFloor := b.noiseFloorDB + 12.0
	if b.speechFrames >= 5 && b.speechPeakDB > b.noiseFloorDB+16.0 {
		mid := b.noiseFloorDB + 0.35*(b.speechPeakDB-b.noiseFloorDB)
		if mid < snrFloor {
			snrFloor = mid
		}
	}
	if snrFloor < -42.0 {
		snrFloor = -42.0
	}
	if snrFloor < floor {
		return snrFloor
	}
	return floor
}

func (b *BargeArbiter) effectiveEchoFloorDB() float64 {
	floor := b.baseEchoFloorDB() + b.echoFloorBoostDB
	if b.echoFloorBoostDB <= 0 {
		return floor
	}
	ceiling := maxAdaptiveFloorDB
	if b.speechFrames >= 5 && b.speechPeakDB-4.0 < ceiling {
		ceiling = b.speechPeakDB - 4.0
	}
	if floor > ceiling {
		floor = ceiling
	}
	return floor
}

func (b *BargeArbiter) effectiveOnsetGateSamples() int64 {
	steps := b.falseBargeCount
	if steps <= 0 {
		return b.onsetGateSamples
	}
	if steps > maxFalseBargeSteps {
		steps = maxFalseBargeSteps
	}
	return b.onsetGateSamples + clock.MsToSamples(int64(steps*onsetGateStepMs))
}

func (b *BargeArbiter) effectiveNoTextTimeoutSamples() int64 {
	base := b.noTextTimeoutSamples
	if b.falseBargeCount <= 0 {
		return base
	}
	// Dynamically tighten zero-text recovery after repeated false triggers,
	// never dropping below dLongSamples.
	cut := clock.MsToSamples(int64(b.falseBargeCount * 150))
	if base-cut < b.dLongSamples {
		return b.dLongSamples
	}
	return base - cut
}

// EchoDebugStats returns recent microphone energy, reference playback energy,
// and the effective EchoGate floor (dBFS) for structured barge-in diagnostics.
func (b *BargeArbiter) EchoDebugStats() (micDB, refDB, effFloorDB float64) {
	return b.lastMicDB, b.lastRefDB, b.effectiveEchoFloorDB()
}

// PendingPeakDB returns the peak microphone energy (dBFS) observed during the
// current or just-finished InterruptPending overlap window.
func (b *BargeArbiter) PendingPeakDB() float64 {
	return b.pendingPeakDB
}

// onFalseBarge tightens playback EchoGate thresholds after a zero-text
// false-interruption timeout (no_text_timeout / false_interrupt_timeout) so
// residual speaker bleed or steady room noise stops ducking subsequent speech.
func (b *BargeArbiter) onFalseBarge() {
	if b.falseBargeCount < maxFalseBargeSteps {
		b.falseBargeCount++
	}
	boost := b.echoFloorBoostDB + 3.0
	if b.pendingPeakDB > -100.0 {
		targetBoost := (b.pendingPeakDB + 2.0) - b.baseEchoFloorDB()
		if targetBoost > boost {
			boost = targetBoost
		}
	}
	b.echoFloorBoostDB = math.Max(0, math.Min(maxEchoFloorBoostDB, boost))
	b.echoRefMarginBoostDB = math.Min(maxEchoRefMarginBoostDB, b.echoRefMarginBoostDB+2.0)
}

// onRealBarge gently relaxes adaptive EchoGate boosts after a confirmed
// user interruption so sensitivity recovers if the environment quiets down.
func (b *BargeArbiter) onRealBarge() {
	if b.falseBargeCount > 0 {
		b.falseBargeCount--
	}
	b.echoFloorBoostDB = math.Max(0, b.echoFloorBoostDB-2.0)
	b.echoRefMarginBoostDB = math.Max(0, b.echoRefMarginBoostDB-1.5)
}

func (b *BargeArbiter) isEchoSuspected(now int64) (bool, string) {
	if b.aecWarmupSamples > 0 && now-b.sessionStartTs < b.aecWarmupSamples {
		return true, "aec_warmup"
	}
	if b.hasMicEnergy && b.lastMicDB < b.effectiveEchoFloorDB() {
		return true, "below_energy_floor"
	}
	// If agent is playing loudly and mic level is much weaker than ref,
	// treat as residual acoustic bleed rather than double-talk. Margin tightens
	// dynamically from 14 dB down to 6 dB after repeated zero-text false triggers.
	refMargin := baseResidualEchoDB - b.echoRefMarginBoostDB
	if b.hasMicEnergy && b.hasRefEnergy && b.lastRefDB > -28.0 && b.lastMicDB < b.lastRefDB-refMargin {
		return true, "residual_echo"
	}
	return false, ""
}

func (b *BargeArbiter) inStartBoundary(now int64) bool {
	return b.boundaryStartSamp > 0 && b.agentStartTs > 0 && (now-b.agentStartTs) < b.boundaryStartSamp
}

// OnVAD consumes a VAD block result while Speaking or InterruptPending.
