# TRIAD Hindi Voice AI

Hindi neural speech generation and fine-tuning project developed by Raj Rathod.

TRIAD provides its own project configuration, Hindi dataset pipeline, training launcher, model export and voice generation interface. The pretrained speech architecture is a dependency, not a copied source tree on this branch.

## Project layout

- `triad_voice/` — TRIAD Python application and CLI
- `configs/hindi.json` — editable training configuration
- `notebooks/TRIAD_Hindi_Voice.ipynb` — four-cell GPU workflow
- `models/` — model storage instructions
- `tests/` — local checks for checkpoint patching
- `.work/` — ignored runtime downloads and generated files

## Getting started

On Kaggle use a GPU notebook, enable Internet and attach your `HF_TOKEN` secret. On Colab use a GPU runtime and the same secret. Run the four-cell notebook in `notebooks/`. Alternatively, from a terminal with an existing CUDA-enabled PyTorch installation:

```bash
git clone https://github.com/Raj-Rathod-Ai/TRIAD-Hindi-Voice.git
cd TRIAD-Hindi-Voice
python -m triad_voice setup
# Set HF_TOKEN securely in your environment before the next commands.
python -m triad_voice prepare
python -m triad_voice train
python -m triad_voice export --upload
python -m triad_voice speak --text "नमस्कार! मैं ट्रायड हूँ।" --voice female
```

The setup command downloads the exact previously working backend revision into the ignored runtime directory and applies the model-only checkpoint fix. It does not copy the upstream repository into TRIAD's visible project tree. The `parler_tts` import remains an implementation dependency for compatibility with saved model weights.

## Model

- [Private TRIAD model repository](https://huggingface.co/Raj1908/triad-hindi-v1)
- Starting architecture: AI4Bharat Indic Parler-TTS
- Training data: AI4Bharat Rasa Hindi subset
- Output: 44.1 kHz speech
- Initial fine-tuning: 20 completed steps
- Recovered weights: 100 additional steps from the extended run, backed up in `recovery/step-100`
- Default next run: 100 additional steps, fresh optimizer

The 200-step extended run failed to save its final full checkpoint because storage was exhausted. Do not confuse the recovered 100-step checkpoint with that unsaved final state. This project defaults to the pinned recovered model, not the original base weights. After a verified new export, set `revision` to the new Hugging Face commit and `subfolder` to an empty string in the configuration to advance the starting model.

Voice descriptions guide the model but do not guarantee emotion or speaker consistency. Naturalness, pronunciation, quality and the refactored GPU pipeline still require evaluation.

## Source and licensing

TRIAD-specific contributions are project organization, dataset preparation, training configuration, compatibility fixes, storage-aware training, export and inference workflow. The underlying architecture and pretrained Hindi weights come from [Parler-TTS](https://github.com/huggingface/parler-tts) and [AI4Bharat](https://huggingface.co/ai4bharat/indic-parler-tts). Original source history and tested fixes are preserved on [archive/parler-backend](https://github.com/Raj-Rathod-Ai/TRIAD-Hindi-Voice/tree/archive/parler-backend).

The source retains the Apache 2.0 license and upstream notices. Model weights and datasets retain their separate terms and access requirements. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No credentials, private model weights or raw speech data should be committed here.
