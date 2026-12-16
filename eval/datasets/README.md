# Dataset manifests

Audio is stored **outside git** and identified by hash. A manifest lists
annotation files; each annotation points at its WAV.

```json
{
  "name": "pause-set-synth-en",
  "lang": "en-US",
  "synthetic": true,
  "items": [{"id": "case-0001", "annotation": "case-0001.json"}]
}
```

`dataset.LoadManifest` validates every annotation against the schema rules and
computes a dataset hash over all annotation and audio bytes. The hash is
written to `run_manifest.json`, so a score can always be tied to exact data.

Generate the synthetic stand-in set with `make synth`.
