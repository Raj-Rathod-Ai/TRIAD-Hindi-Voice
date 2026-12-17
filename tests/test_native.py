import unittest
import torch
from triad_voice.tokenizer import Tokenizer
from triad_voice.model import TriadTTS
from triad_voice.audio import spectrogram, reconstruct
from triad_voice.data import collate
from triad_voice.train import loss_fn

class NativeTests(unittest.TestCase):
    def test_tokenizer(self):
        t = Tokenizer.fit(["नमस्कार"])
        self.assertNotIn(1, t.encode("नमस्कार"))
        self.assertEqual(t.encode("नमस्कार")[0], 2)

    def test_training_and_audio(self):
        c = {"n_fft":64,"hop":16,"reduction":2,"hidden":16,
             "attention":8,"dropout":0.0,"griffin_lim_iters":2}
        t = Tokenizer.fit(["नमस्कार"])
        ids = torch.tensor(t.encode("नमस्कार"))
        spec = spectrogram(torch.randn(256) * 0.1, c)
        batch = collate([(ids, spec)], c["reduction"])
        model = TriadTTS(len(t), c)
        loss = loss_fn(model, batch, "cpu", 0.15)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(model.spectral.weight.grad)
        generated = model.eval().generate(ids[None], torch.tensor([len(ids)]), 4, 0.99)
        wave = reconstruct(generated, c)
        self.assertTrue(torch.isfinite(wave).all().item())
        self.assertGreater(wave.numel(), 0)

if __name__ == "__main__":
    unittest.main()
