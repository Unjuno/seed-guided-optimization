import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import torch
from norm_match_engine import proposal_update,NormEngine

class TestNormEngine(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_matched_proposal_has_prespecified_exact_norm(self):
        muon=torch.tensor([[.06,.08],[.03,.04]],dtype=torch.float32)
        adam=torch.tensor([[-.03,.02],[.07,.06]],dtype=torch.float32)
        for alpha in (0.,.5):
            z=proposal_update(muon,adam,alpha=alpha,match_norm=True,target_norm=.0825)
            self.assertAlmostEqual(float(z.norm()),.0825,places=7)

    def test_raw_half_is_arithmetic_mean(self):
        m=torch.tensor([[.06,.08],[-.02,.04]])
        a=torch.tensor([[.02,.04],[.06,.08]])
        self.assertTrue(torch.equal(proposal_update(m,a,alpha=.5,match_norm=False,target_norm=.0825),.5*m+.5*a))

    def test_invalid_zero_norm_and_alpha_rejected(self):
        with self.assertRaises(ValueError):
            proposal_update(torch.zeros(2,2),torch.zeros(2,2),alpha=.5,match_norm=True,target_norm=.0825)
        with self.assertRaises(ValueError):
            proposal_update(torch.ones(2,2),torch.ones(2,2),alpha=1.1,match_norm=True,target_norm=.0825)

    def test_first_80_updates_all_policies_exactly_equal(self):
        torch.manual_seed(4)
        x=torch.randn(6,8,8)
        y=torch.tensor([0,1,2,3,4,5])
        vals=[]
        for policy in ('Mraw','B50raw','Mmatch','B50match'):
            eng=NormEngine(12345)
            for t in range(1,81):
                diag=eng.step(x,y,policy,t)
            vals.append([t.clone() for t in eng.state_dict()['model'].values()])
        for v in vals[1:]:
            for a,b in zip(vals[0],v):self.assertTrue(torch.equal(a,b))

    def test_matched_applied_hidden_norm_after_80(self):
        torch.manual_seed(5)
        x=torch.randn(8,8,8)
        y=torch.arange(8,dtype=torch.long)
        for policy in ('Mmatch','B50match'):
            eng=NormEngine(12346)
            for t in range(1,82): d=eng.step(x,y,policy,t)
            self.assertAlmostEqual(d['applied_norm'],.0825,places=5)

if __name__=='__main__':unittest.main()
