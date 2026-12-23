import json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from prepare_yecs_pilot import alignment_word,eligible,text_key

class YECSPreparation(unittest.TestCase):
    def row(self):
        words=[('yo','Ẹ'),('yo','jọ̀ọ́'),('en','send'),('yo','ìwé'),('yo','náà'),('en','tomorrow.')]
        return {'prompt':' '.join(w for _,w in words),'duration':'4.2','language_tags':str([{'language':l,'word':w} for l,w in words])}
    def test_timing_view_does_not_modify_training_text(self):
        row=self.row();original=row['prompt'];self.assertIsNone(eligible(row))
        self.assertEqual(alignment_word('jọ̀ọ́'),'joo');self.assertEqual(row['prompt'],original)
        self.assertIsNone(alignment_word('2026'))
    def test_tone_and_missing_word_disagreement_is_quarantined(self):
        row=self.row();row['prompt']=row['prompt'].replace('ìwé','iwe')
        self.assertEqual(eligible(row),'unresolved_transcript_tag_difference')
        row=self.row();row['prompt']=row['prompt'].replace('náà ','')
        self.assertEqual(eligible(row),'unresolved_transcript_tag_difference')
    def test_overlap_key_ignores_punctuation_case_but_keeps_tones(self):
        self.assertEqual(text_key('Ẹ jọ̀ọ́, send!'),text_key('ẹ jọ̀ọ́ send.'))
        self.assertNotEqual(text_key('ìwé'),text_key('iwe'))

if __name__=='__main__':unittest.main()
