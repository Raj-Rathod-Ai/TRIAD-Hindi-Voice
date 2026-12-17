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
