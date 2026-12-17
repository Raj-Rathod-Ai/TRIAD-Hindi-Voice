"""Conditioned native model, with compatible V1 acoustic weights."""
import torch
from torch import nn
from .model import TriadTTS

class ExpressiveTTS(TriadTTS):
    def __init__(self, vocab_size, cfg, n_gender, n_style):
        super().__init__(vocab_size, cfg)
        d, h, p = cfg["condition_dim"], cfg["hidden"], cfg["postnet_channels"]
        self.gender = nn.Embedding(n_gender, d)
        self.style = nn.Embedding(n_style, d)
        self.condition_memory = nn.Linear(2*d, 2*h)
        self.condition_state = nn.Linear(2*d, h)
        self.postnet = nn.Sequential(
            nn.Conv1d(self.bins, p, 5, padding=2), nn.Tanh(),
            nn.Conv1d(p, p, 5, padding=2), nn.Tanh(),
            nn.Conv1d(p, self.bins, 5, padding=2))
        # Start with the original acoustic behavior for warm starts.
        for layer in (self.condition_memory, self.condition_state, self.postnet[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def conditioned(self, ids, lengths, gender, style):
        memory, _, mask = super().encode(ids, lengths)
        c = torch.cat([self.gender(gender), self.style(style)], dim=-1)
        memory = memory + self.condition_memory(c)[:, None, :]
        return memory, self.memory(memory), mask, self.condition_state(c)

    def refine(self, spec, frames=None):
        if frames is not None:
            mask = torch.arange(spec.shape[1], device=spec.device)[None, :] < frames[:,None]
            spec = spec * mask[:,:,None]
        result = (spec + self.postnet(spec.transpose(1,2)).transpose(1,2)).clamp(0,1)
        return result if frames is None else result * mask[:,:,None]

    def forward(self, ids, lengths, target, gender, style, frames, sampling=0.0):
        memory, keys, mask, state = self.conditioned(ids,lengths,gender,style)
        previous = memory.new_zeros(ids.shape[0], self.group)
        groups = target.reshape(ids.shape[0],-1,self.group)
        specs, stops, attentions = [], [], []
        for t in range(groups.shape[1]):
            pred, stop, att, state = self.step(previous,state,memory,keys,mask)
            specs.append(pred)
            stops.append(stop)
            attentions.append(att)
            previous = groups[:,t]
            if self.training and sampling > 0:
                choose = torch.rand(ids.shape[0],1,device=ids.device) < sampling
                previous = torch.where(choose,pred.detach().to(previous.dtype),previous)
        raw = torch.stack(specs,1).reshape_as(target)
        return raw,self.refine(raw,frames),torch.stack(stops,1),torch.stack(attentions,1)

    @torch.no_grad()
    def generate(self, ids, lengths, gender, style, max_steps, threshold):
        if ids.shape[0] != 1:
            raise ValueError("Generate one utterance at a time")
        memory,keys,mask,state = self.conditioned(ids,lengths,gender,style)
        previous = memory.new_zeros(1,self.group)
        frames = []
        for t in range(max_steps):
            previous,stop,_,state = self.step(previous,state,memory,keys,mask)
            frames.append(previous)
            if t >= 3 and stop.sigmoid().item() >= threshold:
                break
        return self.refine(torch.stack(frames,1).reshape(1,-1,self.bins))[0]

def warm_start(model, old, vocab):
    current = model.state_dict()
    copied = []
    for key,value in old["weights"].items():
        if key != "embedding.weight" and key in current and current[key].shape == value.shape:
            current[key] = value.to(current[key].dtype)
            copied.append(key)
    if not copied:
        raise ValueError("No compatible native weights")
    lookup = {c:i for i,c in enumerate(old["vocab"])}
    for i,c in enumerate(vocab):
        if c in lookup:
            current["embedding.weight"][i] = old["weights"]["embedding.weight"][lookup[c]]
    model.load_state_dict(current)
    return len(copied),sum(c in lookup for c in vocab)
