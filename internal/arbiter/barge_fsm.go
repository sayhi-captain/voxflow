package arbiter

import (
	"math"
	"strings"

	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

// OnVAD processes a VAD frame during Speaking or InterruptPending and returns
// the resulting barge-in decision.
func (b *BargeArbiter) OnVAD(r vad.Result, speaking, pending bool, now int64) BargeDecision {
	if !b.Enabled() || (!speaking && !pending) || !b.interruptible {
		return BargeDecision{}
	}

	switch r.Event {
	case vad.EventSpeechStart:
		if speaking {
			if suspect, reason := b.isEchoSuspected(now); suspect {
				b.echoBlockedActive = true
				return BargeDecision{Action: BargeEchoSuspected, Reason: reason, OnsetTs: r.EventTs}
			}
			b.echoBlockedActive = false
			b.onsetActive = true
			b.onsetStartTs = r.EventTs
			b.pendingPeakDB = b.lastMicDB
			b.speechEnded = false
			b.speechEndTs = 0
			return b.checkOnsetGate(now)
		}
		if pending {
			// User resumed speaking during InterruptPending.
			b.speechEnded = false
			b.speechEndTs = 0
		}

	case vad.EventSpeechEnd:
		if speaking {
			b.onsetActive = false
			b.echoBlockedActive = false
			return BargeDecision{}
		}
		if pending {
			b.speechEnded = true
			b.speechEndTs = r.EventTs
			speechMs := b.currentSpeechMs(r.EventTs)
			if b.cfg.Strategy == BargeTwoStage && !b.classifyDispatched {
				if b.pendingText != "" {
					b.classifyDispatched = true
					b.classifiedText = b.pendingText
					return BargeDecision{
						Action:   BargeClassify,
						Reason:   "speech_end_with_text",
						OnsetTs:  b.onsetStartTs,
						SpeechMs: speechMs,
						Text:     b.pendingText,
					}
				}
			}
		}

	default:
		if speaking && r.Speaking {
			if !b.onsetActive {
				// Recover if speech was already active when agent playback began,
				// or if an earlier soft/echo-blocked onset has now risen above the
				// EchoGate threshold.
				if suspect, _ := b.isEchoSuspected(now); suspect {
					b.echoBlockedActive = true
					return BargeDecision{}
				}
				b.echoBlockedActive = false
				b.onsetActive = true
				b.pendingPeakDB = b.lastMicDB
				if r.PtsSamples > b.agentStartTs {
					b.onsetStartTs = r.PtsSamples
				} else {
					b.onsetStartTs = now
				}
				b.speechEnded = false
				b.speechEndTs = 0
			}
			return b.checkOnsetGate(now)
		}
	}
	return BargeDecision{}
}

func (b *BargeArbiter) checkOnsetGate(now int64) BargeDecision {
	if !b.onsetActive {
		return BargeDecision{}
	}
	if now-b.onsetStartTs < b.effectiveOnsetGateSamples() {
		return BargeDecision{}
	}
	// Re-verify EchoGate at the end of the onset window so a single transient
	// click followed by quiet background noise does not enter InterruptPending.
	if suspect, reason := b.isEchoSuspected(now); suspect {
		b.onsetActive = false
		b.echoBlockedActive = true
		return BargeDecision{Action: BargeEchoSuspected, Reason: reason, OnsetTs: b.onsetStartTs}
	}
	b.pendingStartTs = now
	if b.cfg.Strategy == BargeVADOnly {
		return BargeDecision{
			Action:   BargeInterrupt,
			Reason:   "vad_only",
			OnsetTs:  b.onsetStartTs,
			SpeechMs: b.currentSpeechMs(now),
		}
	}
	return BargeDecision{
		Action:   BargeEnterPending,
		Reason:   "onset_gate",
		OnsetTs:  b.onsetStartTs,
		SpeechMs: b.currentSpeechMs(now),
	}
}

// OnASR consumes partial or final user ASR text received during Speaking or
// InterruptPending.
func (b *BargeArbiter) OnASR(text string, final, speaking, pending bool, now int64) BargeDecision {
	if !b.Enabled() || (!speaking && !pending) || !b.interruptible {
		return BargeDecision{}
	}
	// Ignore stale trailing ASR from the prior turn or speaker echo when no
	// echo-clean user speech onset is active in the current agent turn.
	if !pending && (!b.onsetActive || b.echoBlockedActive) {
		return BargeDecision{}
	}
	trimmed := strings.TrimSpace(text)
	if trimmed == "" {
		return BargeDecision{}
	}
	b.pendingText = trimmed

	// Stage 2 fast path: optional caller-supplied domain escape matcher.
	if b.cfg.EscapeMatcher != nil && b.cfg.EscapeMatcher(trimmed) {
		onset := b.onsetStartTs
		if onset == 0 {
			onset = now
		}
		b.onRealBarge()
		return BargeDecision{
			Action:      BargeInterrupt,
			Reason:      "escape_keyword",
			OnsetTs:     onset,
			SpeechMs:    b.currentSpeechMs(now),
			Text:        trimmed,
			Confidence:  0.97,
			IntentLabel: "escape_keyword",
		}
	}

	if !pending {
		return BargeDecision{}
	}

	// If sustained speech already passed DLongMs while waiting for the first
	// ASR transcript, interrupt immediately now that real speech is confirmed.
	if !b.speechEnded && b.onsetStartTs > 0 && now-b.onsetStartTs >= b.dLongSamples {
		b.onRealBarge()
		return BargeDecision{
			Action:   BargeInterrupt,
			Reason:   "d_long",
			OnsetTs:  b.onsetStartTs,
			SpeechMs: b.currentSpeechMs(now),
			Text:     trimmed,
		}
	}

	if b.cfg.Strategy == BargeTwoStage && !b.classifyDispatched {
		// Trigger classification when speech has ended, on final ASR, on
		// multi-unit speech, or on punctuated/substantive partials while
		// holding back brief single-unit partials until SpeechEnd or DVerify.
		if final || b.speechEnded || !isBriefSingleUnitPartial(trimmed) {
			b.classifyDispatched = true
			b.classifiedText = trimmed
			return BargeDecision{
				Action:   BargeClassify,
				Reason:   "asr_update",
				OnsetTs:  b.onsetStartTs,
				SpeechMs: b.currentSpeechMs(now),
				Text:     trimmed,
			}
		}
	}
	return BargeDecision{}
}

// Tick advances timers during Speaking (onset gate) and InterruptPending
// (DVerify / DLong / false-interruption recovery).
func (b *BargeArbiter) Tick(speaking, pending bool, now int64) BargeDecision {
	if !b.Enabled() || !b.interruptible {
		return BargeDecision{}
	}
	if speaking && b.onsetActive && !b.echoBlockedActive {
		return b.checkOnsetGate(now)
	}
	if !pending {
		return BargeDecision{}
	}

	// 0. Early low-energy recovery: if a transient spike or residual bleed
	// entered InterruptPending while VAD has not ended speech, yet mic energy
	// stays below the EchoGate floor with zero ASR transcript, resume promptly
	// instead of staying ducked until the full NoTextTimeoutMs ceiling. Once
	// speechEnded is set, defer to step 3's post-speech grace window so slow
	// streaming ASR partials for a finished command are not preempted by normal
	// post-speech silence.
	if b.speechEnded || b.pendingText != "" || !b.hasMicEnergy {
		b.lowEnergyStartTs = 0
	} else if suspect, reason := b.isEchoSuspected(now); suspect {
		if b.lowEnergyStartTs == 0 {
			b.lowEnergyStartTs = now
		} else if now-b.lowEnergyStartTs >= b.lowEnergyResumeSamples {
			b.onFalseBarge()
			return BargeDecision{
				Action:      BargeResume,
				Reason:      "low_energy_timeout",
				OnsetTs:     b.onsetStartTs,
				SpeechMs:    b.currentSpeechMs(now),
				IntentLabel: reason,
			}
		}
	} else {
		b.lowEnergyStartTs = 0
	}

	elapsed := now - b.onsetStartTs
	// 1. Sustained speech >= DLongMs -> mandatory hard interrupt once ASR has
	// confirmed real speech (when RequireTextForDLong is enabled). Continuous
	// ambient noise with zero ASR text must not kill playback; resume after
	// NoTextTimeoutMs so the agent is never stuck ducked.
	if !b.speechEnded && elapsed >= b.dLongSamples {
		if !b.cfg.RequireTextForDLong || b.pendingText != "" {
			if b.pendingText != "" {
				b.onRealBarge()
			}
			return BargeDecision{
				Action:   BargeInterrupt,
				Reason:   "d_long",
				OnsetTs:  b.onsetStartTs,
				SpeechMs: b.currentSpeechMs(now),
				Text:     b.pendingText,
			}
		}
		if elapsed >= b.effectiveNoTextTimeoutSamples() {
			b.onFalseBarge()
			return BargeDecision{
				Action:      BargeResume,
				Reason:      "no_text_timeout",
				OnsetTs:     b.onsetStartTs,
				SpeechMs:    b.currentSpeechMs(now),
				IntentLabel: "noise",
			}
		}
	}

	// 2. At DVerifyMs, if still speaking and no classifier has run yet, classify
	// once (avoid retrying every 32 ms on empty text; OnASR still triggers
	// classification immediately once non-empty text arrives).
	if !b.speechEnded && elapsed >= b.dVerifySamples && !b.classifyDispatched && !b.dVerifyDispatched {
		b.classifyDispatched = true
		b.dVerifyDispatched = true
		b.classifiedText = b.pendingText
		return BargeDecision{
			Action:   BargeClassify,
			Reason:   "d_verify",
			OnsetTs:  b.onsetStartTs,
			SpeechMs: b.currentSpeechMs(now),
			Text:     b.pendingText,
		}
	}

	// 3. False-interruption recovery: speech ended with no valid ASR text and
	// silence persisted -> resume agent playback. When the echo-clean speech
	// itself was already sustained (>= DLongMs, e.g. a real 700 ms phrase while
	// cross-region streaming ASR is still in flight), grant a wider 1000 ms grace
	// window before giving up and resuming.
	if b.speechEnded && b.pendingText == "" {
		resumeWait := b.falseResumeSamples
		if b.onsetStartTs > 0 && b.speechEndTs-b.onsetStartTs >= b.dLongSamples {
			if sustainedGrace := clock.MsToSamples(1000); sustainedGrace > resumeWait {
				resumeWait = sustainedGrace
			}
		}
		if now-b.speechEndTs >= resumeWait {
			b.onFalseBarge()
			return BargeDecision{
				Action:      BargeResume,
				Reason:      "false_interrupt_timeout",
				OnsetTs:     b.onsetStartTs,
				SpeechMs:    b.currentSpeechMs(b.speechEndTs),
				IntentLabel: "noise",
			}
		}
	}

	return BargeDecision{}
}

// OnBackchannelResult resolves an asynchronous ClassifyBackchannel response.
func (b *BargeArbiter) OnBackchannelResult(res provider.BackchannelResult, pending bool, now int64) BargeDecision {
	if !pending {
		return BargeDecision{}
	}
	if res.Err != nil {
		// Degrade conservatively: if user is still speaking past DVerify, interrupt;
		// otherwise let the false-interrupt recovery timer decide.
		if !b.speechEnded && now-b.onsetStartTs >= b.dVerifySamples {
			return BargeDecision{
				Action:   BargeInterrupt,
				Reason:   "classifier_degraded_speaking",
				OnsetTs:  b.onsetStartTs,
				SpeechMs: b.currentSpeechMs(now),
				Text:     b.pendingText,
			}
		}
		return BargeDecision{}
	}

	// Tighten backchannel suppression inside the turn start boundary so quick
	// corrections right after the agent opens are not mistakenly discarded.
	threshold := b.cfg.BCThreshold
	if b.inStartBoundary(now) {
		threshold = math.Max(threshold, 0.96)
	}

	if res.IsBackchannel {
		// Guard against stale classification: if newer ASR words arrived while
		// classification was in flight (e.g. "Okay" -> "Okay, bye"), never resume
		// on the stale backchannel decision — re-classify the updated text.
		if b.pendingText != "" && b.pendingText != b.classifiedText {
			b.classifiedText = b.pendingText
			return BargeDecision{
				Action:   BargeClassify,
				Reason:   "asr_updated_during_classify",
				OnsetTs:  b.onsetStartTs,
				SpeechMs: b.currentSpeechMs(now),
				Text:     b.pendingText,
			}
		}
		if res.Confidence >= threshold {
			// Never resume mid-utterance while the user is still speaking:
			// turn-initial discourse markers (e.g. "Okay, ...", "Yeah, ...",
			// "好的，...") must stay ducked until SpeechEnd, a subsequent
			// substantive ASR update, or DLongMs resolves the turn.
			if !b.speechEnded {
				if now-b.onsetStartTs >= b.dLongSamples {
					return BargeDecision{
						Action:   BargeInterrupt,
						Reason:   "d_long",
						OnsetTs:  b.onsetStartTs,
						SpeechMs: b.currentSpeechMs(now),
						Text:     b.pendingText,
					}
				}
				b.classifyDispatched = false
				return BargeDecision{}
			}
			return BargeDecision{
				Action:      BargeResume,
				Reason:      "backchannel_filtered",
				OnsetTs:     b.onsetStartTs,
				SpeechMs:    b.currentSpeechMs(now),
				Text:        b.pendingText,
				Confidence:  res.Confidence,
				IntentLabel: res.IntentLabel,
				InferMs:     res.InferMs,
			}
		}
		// Low-confidence backchannel/noise with no ASR text yet (e.g. DVerify fired
		// before ASR returned or on an echo/ambient-noise blip): stay ducked and let
		// incoming ASR, DLongMs, or false_interrupt_timeout resolve cleanly.
		if b.pendingText == "" {
			b.classifyDispatched = false
			return BargeDecision{}
		}
	}

	b.onRealBarge()
	return BargeDecision{
		Action:      BargeInterrupt,
		Reason:      "classifier_interrupt",
		OnsetTs:     b.onsetStartTs,
		SpeechMs:    b.currentSpeechMs(now),
		Text:        b.pendingText,
		Confidence:  res.Confidence,
		IntentLabel: res.IntentLabel,
		InferMs:     res.InferMs,
	}
}

func (b *BargeArbiter) currentSpeechMs(now int64) uint32 {
	if b.onsetStartTs <= 0 || now <= b.onsetStartTs {
		return 0
	}
	end := now
	if b.speechEnded && b.speechEndTs > b.onsetStartTs && b.speechEndTs < end {
		end = b.speechEndTs
	}
	return uint32(math.Round(clock.SamplesToMs(end - b.onsetStartTs)))
}
