import unittest
import torch
from triad_voice.vocoder import NeuralVocoder,MultiScaleDiscriminator,spectral_loss

class VocoderTests(unittest.TestCase):
    def test_shape_and_gradients(self):
        cfg={"n_fft":64,"hop":16,"channels":32,"upsample":[4,4]}
        g=NeuralVocoder(cfg)
        s=torch.rand(2,64,33)
        wave=g(s)
        self.assertEqual(tuple(wave.shape),(2,1,1024))
        real=torch.rand_like(wave)*2-1
        loss=spectral_loss(wave,real)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(g.out.weight.grad)
        self.assertEqual(len(MultiScaleDiscriminator()(wave.detach())),2)

if __name__=="__main__": unittest.main()
