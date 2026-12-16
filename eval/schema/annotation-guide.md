# Annotation guide

Ground truth is a list of typed spans per audio file (`annotation.schema.json`).
All times are integer milliseconds from the first sample of the 16 kHz mono file.

| Type | Span meaning | `start_ms` / `end_ms` |
| :-- | :-- | :-- |
| `eot` | The user has truly finished their turn and expects a reply. | A point: `start_ms == end_ms` = the end of the last word's acoustic energy (the instant a human would say "they're done"). |
| `pause` | A within-turn silence after which the user *will* keep talking (thinking, dictating digits, hesitation). | `start_ms` = end of the preceding speech, `end_ms` = start of the next speech. The pause length is `end_ms - start_ms`. |
| `backchannel` | Short acknowledgement while the agent speaks ("uh-huh", "right"). Must not stop the agent. | Extent of the user sound. |
| `interrupt` | The user genuinely takes the floor while the agent speaks ("wait, that's wrong"). Must stop the agent. | Extent of the user speech. |
| `noise` | Non-speech sound while the agent speaks (cough, knock, TV). Must not stop the agent. | Extent of the sound. |

Rules

1. Annotate acoustic truth, not ASR output: place boundaries where sound starts and stops.
2. A silence is a `pause` only if the speaker resumes the *same* thought; if the thought is complete, mark `eot` instead, even if they later speak again.
3. Ambiguous pauses (the annotator would not bet either way) are marked `pause` and flagged with `"text": "ambiguous"`; they are reported separately when inter-annotator agreement is computed.
4. Spans of different types may not overlap, except `noise` over `backchannel`/`interrupt` speech.
5. Each file must have at most one `eot`, and it must come after every other span unless the file contains several turns (then each turn ends with its own `eot`).

Inter-annotator agreement (Cohen's kappa over span types at matched positions) is reported for the pause and backchannel sets before they are used to calibrate thresholds.

Synthetic data produced by `cmd/synthpause` follows the same schema and sets `"synthetic": true` in the dataset manifest; it is a plumbing and regression fixture, not a substitute for human recordings.
