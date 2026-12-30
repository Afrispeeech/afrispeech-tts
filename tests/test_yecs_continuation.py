import copy,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from continue_yecs_pilot import check_config

class ContinuationContract(unittest.TestCase):
    def source(self):return {'max_steps':12000,'run_dir':'old','log_freq':10,'valid_freq':250,'ckpt_freq':250,'num_ckpt_keep':5,'optim':{'lr':2e-5},'data':{'train_jsonl':'train','valid_jsonl':'valid','final_punct_dropout':0.},'reset_text_embedding':False,'seed':20261223,'rl':{'enabled':False}}
    def candidate(self,s):
        c=copy.deepcopy(s);c.update(max_steps=20000,run_dir='new',log_freq=20,valid_freq=500,ckpt_freq=500,num_ckpt_keep=5);return c
    def test_bounded_continuation(self):
        s=self.source();check_config(s,self.candidate(s))
    def test_rejects_changed_data_learning_rate_or_seed(self):
        for key in ['data','optim','seed']:
            s=self.source();c=self.candidate(s)
            if key=='data':c['data']['train_jsonl']='different'
            elif key=='optim':c['optim']['lr']=2e-4
            else:c['seed']=7
            with self.assertRaises(ValueError):check_config(s,c)
    def test_rejects_reinforcement_learning(self):
        s=self.source();c=self.candidate(s);c['rl']['enabled']=True
        with self.assertRaises(ValueError):check_config(s,c)
if __name__=='__main__':unittest.main()
