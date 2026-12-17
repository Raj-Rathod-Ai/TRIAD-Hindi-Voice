# TRIAD native model

Training creates `models/native/latest.pt` and `models/native/best.pt`. These contain model weights, tokenizer vocabulary, configuration, epoch and validation loss. No trained native checkpoint is included. Only load trusted checkpoints. The previous fine-tuned checkpoint cannot initialize this architecture.
