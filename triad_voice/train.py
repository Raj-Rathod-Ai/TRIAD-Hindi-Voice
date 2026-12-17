"""Storage-aware single-node GPU fine-tuning."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

def download_start(config):
    from huggingface_hub import snapshot_download
    sub = config["subfolder"].strip("/")
    patterns = [sub + "/*"] if sub else [
        "config.json", "generation_config.json", "*.safetensors",
        "pytorch_model.bin", "*.index.json", "training_metadata.json"]
    root = Path(snapshot_download(repo_id=config["model_repo"],
                                  revision=config["revision"], token=True,
                                  allow_patterns=patterns))
    return root / sub if sub else root

def train(config, work):
    import torch
    from huggingface_hub import HfApi
    if not HfApi().model_info(config["model_repo"], token=True).private:
        raise RuntimeError("Expected a private model repository")
    backend = work / "backend"
    dataset = work / "dataset"
    output = work / "output"
    if output.exists() and any(output.iterdir()):
        raise RuntimeError("Output already exists. Back it up and use a new work directory.")
    for split in ("train", "test"):
        if not (dataset / (split + ".parquet")).is_file():
            raise RuntimeError("Run prepare before training")
    expected = {k: config[k] for k in ("dataset","train_samples","eval_samples","min_duration","max_duration","seed")}
    if json.loads((dataset / "settings.json").read_text()) != expected:
        raise RuntimeError("Dataset settings changed. Run prepare again.")
    start_model = download_start(config)
    if not (start_model / "config.json").exists():
        raise RuntimeError("Starting model config missing")
    free = shutil.disk_usage(work).free / 1024**3
    if free < config["min_free_gib"]:
        raise RuntimeError(f"Only {free:.2f} GiB free after downloads; need {config['min_free_gib']} GiB")
    gpus = torch.cuda.device_count()
    if gpus < 1:
        raise RuntimeError("Enable a CUDA GPU")
    for gpu in range(gpus):
        x = torch.ones(1, device=f"cuda:{gpu}")
        assert (x + 1).item() == 2
        del x
    steps = int(config["steps"])
    if steps < 1:
        raise ValueError("steps must be positive")
    args = {
        "model_name_or_path": str(start_model),
        "prompt_tokenizer_name": config["base_model"],
        "description_tokenizer_name": config["description_tokenizer"],
        "feature_extractor_name": config["base_model"],
        "train_dataset_name": str(dataset),
        "train_dataset_config_name": "default",
        "train_split_name": "train",
        "eval_dataset_name": str(dataset),
        "eval_dataset_config_name": "default",
        "eval_split_name": "test",
        "target_audio_column_name": "audio",
        "prompt_column_name": "text",
        "description_column_name": "description",
        "output_dir": str(output),
        "save_to_disk": str(work / "processed"),
        "temporary_save_to_disk": str(work / "codec_cache"),
        "do_train": True, "do_eval": True,
        "max_steps": steps, "learning_rate": config["learning_rate"],
        "per_device_train_batch_size": 1, "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": max(1, 8 // gpus),
        "gradient_checkpointing": True, "freeze_text_encoder": True,
        "dtype": "float16", "attn_implementation": "sdpa",
        "torch_compile": False,
        "min_duration_in_seconds": config["min_duration"],
        "max_duration_in_seconds": config["max_duration"],
        "audio_encoder_per_device_batch_size": 1,
        "preprocessing_num_workers": 1, "dataloader_num_workers": 0,
        "logging_steps": 5, "save_steps": steps, "save_total_limit": 1,
        "eval_steps": steps, "save_codec_steps": 100,
        "predict_with_generate": False, "compute_clap_similarity_metric": False,
        "compute_noise_level_metric": False, "warmup_steps": min(20, steps // 10),
        "lr_scheduler_type": "constant_with_warmup", "max_grad_norm": 1.0,
        "report_to": [], "push_to_hub": False, "seed": config["seed"],
    }
    path = work / "training_config.json"
    path.write_text(json.dumps(args, indent=2))
    command = [sys.executable, "-m", "accelerate.commands.launch",
               "--num_machines", "1", "--num_processes", str(gpus),
               "--mixed_precision", "fp16", "--dynamo_backend", "no"]
    if gpus > 1:
        command.append("--multi_gpu")
    command.extend(["training/run_parler_tts_training.py", str(path)])
    env = os.environ.copy()
    env["PYTHONPATH"] = str(backend) + os.pathsep + env.get("PYTHONPATH", "")
    env.update(USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false")
    start = time.monotonic()
    print("Starting model:", start_model, "GPUs:", gpus, "free GiB:", round(free, 2), flush=True)
    subprocess.run(command, cwd=backend, env=env, check=True)
    if not (output / "model.safetensors").is_file():
        raise RuntimeError("Expected final weights were not exported")
    (work / "completed.json").write_text(json.dumps({
        "starting_model": str(start_model), "config": config,
        "minutes": (time.monotonic() - start) / 60
    }, indent=2))
    print("Training complete:", output)
