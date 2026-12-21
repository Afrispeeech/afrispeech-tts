import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from continue_separate_pocket_language import check_config


class ContinuationPolicy(unittest.TestCase):
    def setUp(self):
        self.source={'max_steps':1000,'run_dir':'old','data':{'train_jsonl':'frozen-train'},'optim':{'lr':.0002},'batch_size':8,'rl':{'enabled':False}}
        self.candidate=copy.deepcopy(self.source)
        self.candidate.update(run_dir='new',max_steps=5000,log_freq=20,valid_freq=500,ckpt_freq=500,num_ckpt_keep=5)

    def test_only_bounds_and_recording_settings_change(self):
        check_config(self.source,self.candidate)
        for key,value in [('batch_size',16),('data',{'train_jsonl':'different'}),('optim',{'lr':.0001}),('max_steps',10000)]:
            changed=copy.deepcopy(self.candidate);changed[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):check_config(self.source,changed)

    def test_reinforcement_learning_is_rejected(self):
        self.source['rl']['enabled']=True;self.candidate['rl']['enabled']=True
        with self.assertRaises(ValueError):check_config(self.source,self.candidate)


if __name__=='__main__':unittest.main()
