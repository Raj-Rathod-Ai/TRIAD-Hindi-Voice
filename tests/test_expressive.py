import unittest
import torch
from triad_voice.model import TriadTTS
from triad_voice.v2_model import ExpressiveTTS,warm_start
from triad_voice.v2_data import BalancedSampler,collate_v2
from triad_voice.v2_train import per_example_loss

class ExpressiveTests(unittest.TestCase):
    def test_warm_start_and_training(self):
        c=dict(n_fft=64,hop=16,reduction=2,hidden=16,attention=8,dropout=0.0,
               condition_dim=8,postnet_channels=12)
        v=["<pad>","<unk>","<bos>","<eos>","न","म"]
        old=TriadTTS(len(v),c)
        model=ExpressiveTTS(len(v)+1,c,2,3)
        n,k=warm_start(model,{"weights":old.state_dict(),"vocab":v},v+["स"])
        self.assertGreater(n,0)
        self.assertEqual(k,len(v))
        self.assertTrue(torch.equal(model.embedding.weight[:len(v)],old.embedding.weight))
        ids=torch.tensor([2,4,5,3])
        spec=torch.rand(8,33)
        batch=collate_v2([(ids,spec,0,1),(ids,spec,1,2)],2)
        loss=per_example_loss(model,batch,"cpu",0.15).mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.condition_memory.weight.grad)
        self.assertIsNotNone(model.postnet[-1].weight.grad)
        result=model.eval().generate(ids[None],torch.tensor([len(ids)]),torch.tensor([0]),
                                    torch.tensor([1]),4,0.99)
        self.assertEqual(result.shape,(8,33))
        self.assertTrue(torch.isfinite(result).all())
    def test_sampler(self):
        a=BalancedSampler([1,2,3,4,5],0,2,42)
        b=BalancedSampler([1,2,3,4,5],1,2,42)
        self.assertEqual(len(list(a)),3)
        self.assertEqual(len(list(b)),3)

if __name__=="__main__":
    unittest.main()
