"""TRIAD text-to-speech inference and model export."""
import json
from pathlib import Path

VOICES = {
    "male": "A calm male Hindi speaker with natural pacing and very clear audio.",
    "female": "A female Hindi speaker with natural pacing and very clear audio.",
    "happy": "A cheerful Hindi speaker with animated, energetic delivery and clear audio.",
    "sad": "A soft-spoken Hindi speaker with slow, subdued delivery and clear audio.",
    "professional": "A confident Hindi narrator with clear pronunciation and natural pauses.",
    "storytelling": "An expressive Hindi storyteller with varied intonation and clear audio.",
}

def verify_weights(start, output):
    import torch
    from safetensors import safe_open
    import contextlib
    with contextlib.ExitStack() as stack:
        if (start / "model.safetensors").exists():
            before = stack.enter_context(safe_open(str(start / "model.safetensors"), framework="pt", device="cpu"))
            old_keys, old_get = before.keys(), before.get_tensor
        else:
            before = torch.load(start / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True)
            old_keys, old_get = before.keys(), before.__getitem__
        after = stack.enter_context(safe_open(str(output / "model.safetensors"), framework="pt", device="cpu"))
        keys = sorted(k for k in old_keys if k in after.keys() and k.startswith("decoder.")
                      and ".layers." in k and k.endswith(".weight"))
        if not keys:
            raise RuntimeError("No matching decoder weight tensors")
        changed = 0
        for k in keys[::max(1, len(keys)//24)]:
            a, b = old_get(k), after.get_tensor(k)
            if a.shape != b.shape or not torch.isfinite(b).all().item():
                raise RuntimeError("Invalid decoder weights: " + k)
            changed += int(not torch.equal(a.to(b.dtype), b))
        if not changed:
            raise RuntimeError("No changes detected in sampled decoder weights")
        return changed

def export(config, work, upload=False):
    from transformers import AutoTokenizer, AutoFeatureExtractor
    from huggingface_hub import HfApi
    output = work / "output"
    run = json.loads((work / "completed.json").read_text())
    if run["config"] != config:
        raise RuntimeError("Configuration differs from completed run")
    changed = verify_weights(Path(run["starting_model"]), output)
    AutoTokenizer.from_pretrained(config["base_model"], token=True).save_pretrained(output)
    AutoTokenizer.from_pretrained(config["description_tokenizer"]).save_pretrained(output / "description_tokenizer")
    AutoFeatureExtractor.from_pretrained(config["base_model"], token=True).save_pretrained(output)
    metadata = {"project": "TRIAD Hindi Voice AI", "base_model": config["base_model"],
                "dataset": config["dataset"], "starting_revision": config["revision"],
                "starting_subfolder": config["subfolder"], "training_steps_this_run": config["steps"],
                "cumulative_steps": config["prior_steps"] + config["steps"],
                "training_samples": config["train_samples"], "changed_decoder_tensors": changed,
                "training_minutes": run["minutes"], "warm_started": True}
    (output / "training_metadata.json").write_text(json.dumps(metadata, indent=2))
    if upload:
        api = HfApi()
        if not api.model_info(config["model_repo"], token=True).private:
            raise RuntimeError("Refusing to upload to a non-private model repository")
        result = api.upload_folder(repo_id=config["model_repo"], folder_path=str(output),
                                   ignore_patterns=["checkpoint-*/**", "runs/**", "wandb/**"],
                                   commit_message=f"TRIAD Hindi: {config['steps']} additional steps")
        print("Uploaded:", result.commit_url)
        print("Revision:", result.oid)
    print("Export verified; changed sampled decoder tensors:", changed)

def speak(config, work, text, voice, description=None):
    import torch
    import soundfile as sf
    import numpy as np
    from transformers import AutoTokenizer, AutoFeatureExtractor
    from parler_tts import ParlerTTSForConditionalGeneration
    from .train import download_start
    output = work / "output"
    model_path = output if (output / "training_metadata.json").exists() else download_start(config)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = ParlerTTSForConditionalGeneration.from_pretrained(str(model_path)).to(device).eval()
    prompt_tokenizer = AutoTokenizer.from_pretrained(config["base_model"], token=True)
    desc_tokenizer = AutoTokenizer.from_pretrained(config["description_tokenizer"])
    rate = AutoFeatureExtractor.from_pretrained(config["base_model"], token=True).sampling_rate
    prompt = prompt_tokenizer(text, return_tensors="pt").to(device)
    desc = desc_tokenizer(description or VOICES[voice], return_tensors="pt").to(device)
    torch.manual_seed(config["seed"])
    with torch.inference_mode():
        audio = model.generate(input_ids=desc.input_ids, attention_mask=desc.attention_mask,
                               prompt_input_ids=prompt.input_ids, prompt_attention_mask=prompt.attention_mask,
                               do_sample=True, temperature=1.0, max_new_tokens=1024)
    arr = audio.float().cpu().numpy().squeeze()
    if arr.size == 0 or not np.isfinite(arr).all():
        raise RuntimeError("Invalid audio output")
    target = work / "audio"
    target.mkdir(parents=True, exist_ok=True)
    path = target / (voice + "_hindi.wav")
    sf.write(str(path), arr, rate)
    print(path)
