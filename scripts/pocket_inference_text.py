"""Opt-in reproduction of the period repair supported by one owner-reviewed probe."""
import re

INTERNAL_EXCLAMATION_PERIOD = re.compile(r'!\.(?=\s+\S)')
WORD = re.compile(r'[\w\u0300-\u036f]+')


def normalize_inference_text(text, policy='off'):
    """Return (model input, edit trace), keeping the original string unchanged.

    `reviewed_period` changes only internal `!.` before another token to `.`.
    This intentionally changes phrasing punctuation and is disabled by default.
    It is not a global Yoruba orthography correction or a training-data repair.
    """
    if policy == 'off':return text, []
    if policy != 'reviewed_period':raise ValueError('Unknown inference punctuation policy')
    edits = [{'start': m.start(), 'end': m.end(), 'original': m.group(), 'replacement': '.'}
             for m in INTERNAL_EXCLAMATION_PERIOD.finditer(text)]
    result = INTERNAL_EXCLAMATION_PERIOD.sub('.', text)
    if WORD.findall(result) != WORD.findall(text):raise ValueError('Repair changed words or tone marks')
    return result, edits
