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

    def test_10000_requires_5000_source_and_preserves_settings(self):
        source=copy.deepcopy(self.candidate)
        candidate=copy.deepcopy(source);candidate.update(run_dir='ten-thousand',max_steps=10000)
        check_config(source,candidate,target_step=10000)
        with self.assertRaises(ValueError):check_config(self.source,candidate,target_step=10000)
        candidate['optim']['lr']=.0001
        with self.assertRaises(ValueError):check_config(source,candidate,target_step=10000)

    def test_unsupported_target_is_rejected(self):
        with self.assertRaises(ValueError):check_config(self.source,self.candidate,target_step=15000)

    def test_20000_requires_verified_transition_from_10000(self):
        source=copy.deepcopy(self.candidate);source['max_steps']=10000
        candidate=copy.deepcopy(source);candidate.update(run_dir='twenty-thousand',max_steps=20000)
        check_config(source,candidate,target_step=20000)
        for wrong_step in [1000,5000,20000]:
            wrong=copy.deepcopy(source);wrong['max_steps']=wrong_step
            with self.subTest(source_step=wrong_step),self.assertRaises(ValueError):check_config(wrong,candidate,target_step=20000)
        candidate['data']['train_jsonl']='changed-data'
        with self.assertRaises(ValueError):check_config(source,candidate,target_step=20000)


if __name__=='__main__':unittest.main()
