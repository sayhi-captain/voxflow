package state

// IDs tracks the two ID spaces of design 4.6.
//
//	turn_id: user side. Bumps when a user turn is committed/closed and a new
//	         one opens, or a confirmed barge-in starts a new user turn.
//	gen_id:  agent side. Bumps for every new LLM/TTS generation (speculative
//	         or committed).
//
// Cancelling a speculative generation invalidates only that gen_id; turn_id
// is untouched, so ASR results for the user's continuing speech are accepted.
type IDs struct {
	turn uint64
	gen  uint64
	live uint64 // committed generation (possibly audible)
	spec uint64 // speculative generation in flight, not yet audible

	// StaleUser / StaleAgent count messages dropped by the ingress
	// validators (reported as StaleDropped{kind}).
	StaleUser  uint64
	StaleAgent uint64
}

// Turn is the current user turn id (0 before the first turn opens).
func (i *IDs) Turn() uint64 { return i.turn }

// Gen is the most recently allocated generation id.
func (i *IDs) Gen() uint64 { return i.gen }

// Live is the committed generation id, or 0.
func (i *IDs) Live() uint64 { return i.live }

// Spec is the in-flight speculative generation id, or 0.
func (i *IDs) Spec() uint64 { return i.spec }

// NextTurn opens a new user turn and returns its id.
func (i *IDs) NextTurn() uint64 {
	i.turn++
	return i.turn
}

// StartGen allocates a generation id. A committed generation becomes live; a
// speculative one becomes the (single) in-flight speculation.
func (i *IDs) StartGen(speculative bool) uint64 {
	i.gen++
	if speculative {
		i.spec = i.gen
	} else {
		i.live = i.gen
	}
	return i.gen
}

// Promote makes the in-flight speculative generation the live one. It
// returns false if none is in flight.
func (i *IDs) Promote() bool {
	if i.spec == 0 {
		return false
	}
	i.live, i.spec = i.spec, 0
	return true
}

// CancelGen invalidates gen (and only gen). Turn ids are never touched.
func (i *IDs) CancelGen(gen uint64) {
	if gen == 0 {
		return
	}
	if i.live == gen {
		i.live = 0
	}
	if i.spec == gen {
		i.spec = 0
	}
}

// AcceptUser reports whether a user-side result (ASR, Turn, intent,
// backchannel) is for the current turn, counting drops.
func (i *IDs) AcceptUser(turn uint64) bool {
	if turn == i.turn {
		return true
	}
	i.StaleUser++
	return false
}

// AcceptAgent reports whether agent-side output (LLM tokens, TTS chunks,
// playout frames) belongs to the live generation or to the speculative one in
// flight, counting drops.
func (i *IDs) AcceptAgent(gen uint64) bool {
	if gen != 0 && (gen == i.live || gen == i.spec) {
		return true
	}
	i.StaleAgent++
	return false
}
