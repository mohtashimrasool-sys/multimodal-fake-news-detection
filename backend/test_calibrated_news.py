import unittest
from pathlib import Path
import torch
from calibrated_news import refine, load_checked

class CalibrationTests(unittest.TestCase):
    def test_routing(self):
        x = torch.tensor([[-1.], [.5], [2.]])
        base = torch.zeros(3,6)
        state = dict(router=((0,torch.tensor([1.,0.]),0),0), width=1,
                     mean=0,std=1,members=[(torch.zeros(6,2),torch.arange(6.))],
                     mix=1,temperature=1,expert_temp=1)
        y = refine(state,x,x,base,2)
        self.assertTrue(torch.equal(y[0],base[0]))
        expected = torch.arange(6.).softmax(0)
        torch.testing.assert_close((y[1]/2).softmax(0), (expected+1/6)/2)
        torch.testing.assert_close((y[2]/2).softmax(0),expected)
        for i in range(3):
            z=x[i:i+1]
            torch.testing.assert_close(y[i:i+1],refine(state,z,z,base[i:i+1],2))
    def test_weights(self):
        with self.assertRaises(ValueError):
            load_checked(Path(__file__))
        p=Path(__file__).parent/'models/clip_ensemble/calibrated_news.pt'
        if p.exists():
            state=load_checked(p)
            self.assertEqual(state['members'][0][0].shape,(6,1024))

if __name__ == '__main__':
    unittest.main()
