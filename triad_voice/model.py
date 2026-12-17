"""Native attention-based acoustic model."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class TriadTTS(nn.Module):
    def __init__(self, vocab_size, cfg):
        super().__init__()
        h, a = cfg["hidden"], cfg["attention"]
        self.r = cfg["reduction"]
        self.bins = cfg["n_fft"] // 2 + 1
        self.group = self.r * self.bins
        self.embedding = nn.Embedding(vocab_size, h, padding_idx=0)
        self.encoder = nn.GRU(h, h, batch_first=True, bidirectional=True)
        self.memory = nn.Linear(2 * h, a, bias=False)
        self.query = nn.Linear(h, a, bias=False)
        self.energy = nn.Linear(a, 1, bias=False)
        self.prenet = nn.Sequential(nn.Linear(self.group, h), nn.ReLU(),
                                    nn.Dropout(cfg["dropout"]))
        self.decoder = nn.GRUCell(h + 2 * h, h)
        self.spectral = nn.Linear(3 * h, self.group)
        self.stop = nn.Linear(3 * h, 1)
        self.hidden = h

    def encode(self, ids, lengths):
        packed = pack_padded_sequence(self.embedding(ids), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        memory, _ = self.encoder(packed)
        memory, _ = pad_packed_sequence(memory, batch_first=True, total_length=ids.shape[1])
        mask = torch.arange(ids.shape[1], device=ids.device)[None, :] < lengths.to(ids.device)[:, None]
        return memory, self.memory(memory), mask

    def step(self, previous, state, memory, keys, mask):
        scores = self.energy(torch.tanh(keys + self.query(state)[:, None, :])).squeeze(-1)
        attention = scores.masked_fill(~mask, -1e4).softmax(-1)
        context = torch.bmm(attention[:, None, :], memory).squeeze(1)
        state = self.decoder(torch.cat((self.prenet(previous), context), -1), state)
        combined = torch.cat((state, context), -1)
        return self.spectral(combined).sigmoid(), self.stop(combined).squeeze(-1), attention, state

    def forward(self, ids, lengths, target):
        memory, keys, mask = self.encode(ids, lengths)
        state = memory.new_zeros(ids.shape[0], self.hidden)
        previous = memory.new_zeros(ids.shape[0], self.group)
        groups = target.reshape(ids.shape[0], -1, self.group)
        specs, stops, attentions = [], [], []
        for t in range(groups.shape[1]):
            pred, stop, att, state = self.step(previous, state, memory, keys, mask)
            specs.append(pred)
            stops.append(stop)
            attentions.append(att)
            previous = groups[:, t]
        return (torch.stack(specs, 1).reshape_as(target),
                torch.stack(stops, 1), torch.stack(attentions, 1))

    @torch.no_grad()
    def generate(self, ids, lengths, max_steps, threshold):
        if ids.shape[0] != 1:
            raise ValueError("Inference expects one sentence")
        memory, keys, mask = self.encode(ids, lengths)
        state = memory.new_zeros(1, self.hidden)
        previous = memory.new_zeros(1, self.group)
        frames = []
        for t in range(max_steps):
            previous, stop, _, state = self.step(previous, state, memory, keys, mask)
            frames.append(previous)
            if t >= 3 and stop.sigmoid().item() >= threshold:
                break
        return torch.stack(frames, 1).reshape(-1, self.bins)
