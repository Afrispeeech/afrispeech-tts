import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from export_codeswitch_listening import cases_for, sentence, CASES


class PromptConstruction(unittest.TestCase):
    def test_native_characters_and_switch_order_are_preserved(self):
        a='ọ́ ị̀ ń ǹ';b='ɓ ɗ ƙ ƴ';english='Please confirm the meeting.'
        cases=cases_for(a,b,english,'native')
        self.assertEqual(set(cases),set(CASES))
        self.assertEqual(cases['native_a'],[('native',a+'.')])
        self.assertEqual(cases['native_en_native'],[('native',a+'.'),('en',english),('native',b+'.')])
        self.assertEqual(cases['en_native'],[('en',english),('native',a+'.')])
        self.assertEqual(cases['english'],[('en',english)])

    def test_existing_terminal_punctuation_is_not_duplicated(self):
        for text in ['ọ́.','ọ́?','ọ́!']:
            self.assertEqual(sentence(text),text)


if __name__=='__main__':unittest.main()
