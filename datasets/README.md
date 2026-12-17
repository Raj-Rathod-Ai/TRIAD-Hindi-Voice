# Training data

Provide authorized Hindi recordings with accurate transcriptions. Start with one consistent speaker and clean audio. Use distinct train and validation recordings. Recordings are not bundled.

Create UTF-8 JSON Lines manifests, one object per line:

```json
{"audio":"audio/example.wav","text":"नमस्कार! आज मौसम अच्छा है।"}
```

Paths are relative to the manifest location or absolute. Audio is converted to mono and resampled to 24 kHz by default. Clips exceeding the configured maximum duration or text length are rejected. Do not commit private recordings, secrets or model weights. Use licensed datasets only under their applicable terms.
