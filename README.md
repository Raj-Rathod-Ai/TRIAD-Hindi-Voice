# TRIAD Hindi Voice V1

Use **TRIAD_V1_Kaggle.ipynb** in a private Kaggle notebook with Internet, a GPU and a write-enabled HF_TOKEN secret scoped to the intended account. Accept the conditions for FRIDAY1 via the source listed in registry.json. Keep Kaggle outputs private.

The notebook installs dependencies in an isolated Python 3.11 environment, audits 24 candidate records and uses two models. FRIDAY1 provides the Hindi voice and JARVIS2 transcribes audio. Speech-to-speech is a transcription followed by resynthesis, with a selectable output voice. Speaker identity and original prosody are not preserved. No desktop agent is included.

## Training modes
- **demo** uses 10 synthetic training clips and 2 validation clips for a smoke test.
- **prompts** takes a UTF-8 text file with one authorized Hindi sentence per line. It generates teacher codec targets from up to 50,000 unique normalized lines and splits by text. Synthetic self-training does not establish quality gains.
- **manifest** takes source_manifest.jsonl with relative audio paths below the manifest directory. Use keys audio, text, speaker_id, gender (male/female), emotion (CONV, HAPPY, SAD, ANGER, FEAR, DISGUST, SURPRISE), source, license, commercial_use_allowed, speaker_use_authorized and split (train, validation, test). The two authorization fields must be booleans. Prepare speaker-disjoint splits. Supply actual permissions and consistent speaker IDs. The loader caps each gender and emotion group. It checks exact file duplicates, not near duplicates.

The code trains rank-16 updates to decoder query and value projections. Each checkpoint contains optimizer, scaler, random state, current and best updates. Run the same settings and inputs to resume. Keep storage for the base, Python environment, cached training features and final weights. A large synthetic run can require multiple sessions. The private backup excludes raw audio, teacher codes and datasets. Reattaching inputs and regenerating missing teacher codes can take time.

## Testing
The prototype saves audio every epoch, periodically during training and at the end. Listen to samples and review CER, WER and real-time factor on identical prompts. Evaluate more speakers and texts before shipping. Latency excludes model loading. Model weights and recordings are excluded from this public repository. Review upstream licenses, attribution and voice rights before distribution.
