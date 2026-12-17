# TRIAD Hindi Voice AI

A native Hindi text-to-speech research project maintained by Raj Rathod.

The current source tree contains TRIAD's own tokenizer, neural acoustic model, training loop, checkpoint format and waveform generation. It does not clone or import a pretrained speech model. It uses PyTorch, NumPy and SoundFile as general-purpose libraries.

## Architecture

Hindi Unicode text → character IDs → bidirectional GRU encoder → additive attention → autoregressive GRU decoder → log magnitude spectrogram → Griffin-Lim waveform reconstruction → WAV.

This is an experimental baseline using standard neural speech techniques, not a claim of a novel research architecture. The model is randomly initialized and needs training. Natural speech quality, emotion control, streaming and speaker consistency are not established.

## Getting started

Use an existing CUDA-enabled PyTorch environment for GPU training.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests
python -m triad_voice train --train-manifest /path/train.jsonl --val-manifest /path/val.jsonl
python -m triad_voice speak --checkpoint models/native/best.pt --text "नमस्कार! मैं ट्रायड हूँ।" --output output.wav
```

For Kaggle, use [the four-cell notebook](notebooks/TRIAD_Native_Hindi.ipynb). Provide authorized Hindi recordings and separate train/validation manifests as described in [datasets/README.md](datasets/README.md). The empty templates are not a dataset.

The baseline uses one GPU when available. Model-only checkpoints are written atomically after each epoch. Resume with `--resume models/native/latest.pt` to warm-start; optimizer state is not saved. Edit [configs/native_hindi.json](configs/native_hindi.json) for training settings.

## Previous model and attribution

The earlier fine-tuned adaptation based on Indic Parler-TTS is preserved in [Git history](https://github.com/Raj-Rathod-Ai/TRIAD-Hindi-Voice/tree/981efc3ad25d21c9698f937a25f674760055bd20) and its existing private model repository. Its weights are incompatible with this native architecture. Its original attribution and licenses remain in history; this branch does not use that code or those weights.

Native code is distributed under [Apache 2.0](LICENSE). General-purpose dependencies and training datasets retain their own licenses. Use recordings with authorization and disclose synthetic speech where appropriate.

## V2 — Expressive female and male voices

The V2 source adds learned gender and dataset-style embeddings, spectral refinement, mild class-balanced sampling, scheduled sampling, dual-GPU DDP, per-class validation metrics and checkpoint backups. V1 remains supported. The V2 configuration defaults to 50 epochs, early stopping after eight non-improving epochs, and 24 kHz audio.

Use only recordings authorized for training. The Rasa preparation script preserves the real gender and style labels, filters 1–6 second clips, and excludes exact decoded-audio duplicates across splits. It scans both genders, not just the first shards. No pretrained TTS dependencies are used.

```bash
pip install -r requirements-v2.txt
python -m unittest discover -s tests
python -m triad_voice.v2_prepare --output /path/v2_dataset
torchrun --standalone --nproc_per_node=2 -m triad_voice.v2_train --dataset /path/v2_dataset --output /path/v2_models --warm-start /path/v1/latest.pt
python -m triad_voice.v2_speak --checkpoint /path/v2_models/best.pt --gender female --style HAPPY --text "नमस्कार!" --output happy.wav
```

Set HF_TOKEN securely through environment or notebook secrets. Add `--hub-repo owner/private-repo` for periodic private backups. To continue a V2 run, pass `--resume /path/v2_models/latest.pt` instead of `--warm-start`; the configured number of epochs is additional. Optimizer state is restored, but exact RNG/sampler state continuation is not guaranteed.

The V2 architecture still uses Griffin-Lim waveform reconstruction, not a learned vocoder. The style labels come from the dataset (e.g. CONV, HAPPY, SAD, ANGER, FEAR, SURPRISE, DISGUST, BOOK, NEWS). Warm/gentle and storytelling are not verified emotion labels, and multiple consistent speaker identities are not supported because speaker IDs were not available. Speed is approximate spectrogram-time interpolation. Naturalness and emotion recognition must be evaluated on generated audio. The new training path requires GPU runtime verification.
