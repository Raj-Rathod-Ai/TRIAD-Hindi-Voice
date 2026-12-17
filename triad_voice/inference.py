import math
from pathlib import Path
import soundfile as sf
import torch
from .audio import reconstruct
from .model import TriadTTS
from .tokenizer import Tokenizer

@torch.inference_mode()
def speak(checkpoint, text, output):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = state["config"]
    tokenizer = Tokenizer(state["vocab"])
    ids = tokenizer.encode(text)
    if len(ids) > cfg["max_chars"]:
        raise ValueError("Text exceeds maximum length")
    if 1 in ids:
        raise ValueError("Text includes characters absent from training vocabulary")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TriadTTS(len(tokenizer), cfg).to(device).eval()
    model.load_state_dict(state["weights"])
    torch.manual_seed(cfg["seed"])
    limit = math.ceil(cfg["max_seconds"] * cfg["sample_rate"] / cfg["hop"] / cfg["reduction"])
    spec = model.generate(torch.tensor([ids], device=device), torch.tensor([len(ids)], device=device),
                          limit, cfg["stop_threshold"])
    audio = reconstruct(spec, cfg).cpu().numpy()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), audio, cfg["sample_rate"])
    print(output)
