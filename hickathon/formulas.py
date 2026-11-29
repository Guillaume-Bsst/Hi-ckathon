# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and
# Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center. Licence: GNU LGPL v3 (see LICENSE).
"""Corrections of the lexicon teacher's valence on short, formulaic speeches.

The NRC lexicon is applied by the organisers to the English translation of each speech. On the very short speeches
that fill French sittings (median 9 to 11 lexicon words, about 40% with 5 or fewer), the score depends on one or
two words and on the translation: "Exactement !" gets the neutral fallback 0.5, "Exact !" 0.74; "Défendu !" (an
amendment is moved) 0.25 because it becomes "defended"; "La parole est à M. X" varies with the name; in the
Commons "Order." gets 0.78 because "order" is a positive word.

Two hand-written, language-aware corrections (no pre-trained model, no label):
- PROCEDURAL: chairing and procedure formulas carry no emotion; they get one neutral value (the median teacher score
  of the training speeches), instead of a value that depends on names or on the translation;
- APPROVAL / DISAPPROVAL: short interjections ("Très bien !", "C'est faux !", "Hear, hear!", "Shame!") are raised
  to at least a high value, or lowered to at most a low value (upper and lower quantiles of the teacher): only the
  neutral or wrong-way scores are moved ("Exactement !" 0.5, "Mais non !" 0.5), the clearly polar ones are kept.
  They are only applied to speeches of a few words, where the lexicon has almost nothing to read.
Polar procedural opinions ("Favorable", "Défavorable", "indicated assent / dissent") are left to the lexicon.
"""

import re
from dataclasses import dataclass

import numpy as np
import polars as pl

from .config import TEXT

_SPEAKER = r"^(?:(?:mr|mrs|ms|miss|madam|dr)\.? [a-z'\- ]{1,40}\. )?"  # "Mr. Reid. " prefix of Congress speeches
PROCEDURAL = [
    # French sittings
    r"la parole est à ", r"quel est l'avis ", r"(?:l'amendement |le sous-amendement |cet amendement |il )?est (?:défendu|retiré)",
    r"défendu", r"(?:je le retire|je les retire|je retire|retiré)", r"même avis", r"sagesse",
    r"(?:il s'agit d'un )?amendements? (?:rédactionnels?|de coordination|de précision)",
    r"personne ne demande plus", r"je mets aux voix", r"le scrutin est (?:ouvert|clos)",
    r"la séance est (?:ouverte|levée|suspendue|reprise)", r"(?:je demande la parole pour un )?rappel au règlement",
    r"(?:l'amendement|l'article|le sous-amendement|l'ensemble)[^.!?]{0,60} (?:est|n'est pas|sont|ne sont pas) adoptés?",
    r"nous passons à ", r"nous en venons à ",
    # Commons and Congress
    r"will (?:the|my|he|she) [^?]{0,60}(?:give way|yield)\?", r"order[.!]", r"on a point of order",
    r"(?:mr|madam)\.? (?:president|speaker), (?:i ask unanimous consent|i suggest the absence of a quorum)",
    r"i (?:ask unanimous consent|suggest the absence of a quorum)", r"i beg to move", r"i yield (?:back|the balance)",
    r"(?:mr|madam)\.? (?:president|speaker), i yield", r"the clerk will (?:call the roll|report)",
    r"i refer (?:my|the) [^.]{0,60} to the (?:reply|answer)", r"question put", r"the question is on ",
]
APPROVAL = [
    r"très bien", r"bravo", r"exact(?:ement)?", r"absolument", r"tout à fait", r"(?:il|elle|vous) a(?:vez)? raison",
    r"excellent", r"parfait", r"très juste", r"heureusement", r"bien sûr", r"c'est (?:vrai|sûr|juste)", r"merci",
    r"hear,? hear", r"of course", r"absolutely", r"exactly", r"well said", r"quite right", r"(?:mr\.? \w+\. )?yes",
]
DISAPPROVAL = [
    r"c'est faux", r"mais non", r"(?:c'est )?scandaleux", r"(?:quelle )?honte", r"c'est honteux",
    r"(?:c'est )?n'importe quoi", r"(?:c'est )?ridicule", r"(?:c'est )?lamentable", r"(?:c'est )?inadmissible",
    r"(?:c'est )?inacceptable", r"menteurs?", r"mensonges?", r"démission", r"c'est grave", r"pas du tout",
    r"shame", r"rubbish", r"nonsense", r"disgraceful", r"outrageous", r"(?:that is|that's) not true",
]


def _rule(patterns: list[str], prefix: str = "^") -> str:
    return prefix + "(?:" + "|".join(patterns) + ")"


def normalised(df: pl.DataFrame) -> pl.Series:
    """Lower-case text with straight apostrophes and single spaces, stripped."""
    return (df.get_column(TEXT).str.to_lowercase().str.replace_all("[’`]", "'")
            .str.replace_all(r"\s+", " ").str.strip_chars())


@dataclass
class FormulaCorrection:
    """Replace the lexicon teacher's valence on procedural formulas and short interjections (see module doc)."""

    procedural_max_words: int = 40
    interjection_max_words: int = 8
    high_quantile: float = 0.95
    low_quantile: float = 0.05
    neutral: float | None = None
    high: float | None = None
    low: float | None = None

    def fit(self, valence: np.ndarray) -> "FormulaCorrection":
        """Neutral, high and low values from the teacher's distribution on the training speeches."""
        self.neutral = float(np.median(valence))
        self.high = float(np.quantile(valence, self.high_quantile))
        self.low = float(np.quantile(valence, self.low_quantile))
        return self

    def masks(self, df: pl.DataFrame) -> dict[str, np.ndarray]:
        text = normalised(df)
        words = text.str.count_matches(r"\S+").to_numpy()
        interjection = words <= self.interjection_max_words
        # the whole short speech must be the interjection, possibly repeated or followed by punctuation
        tail = r"[\s!.?…,]*$"
        approve = text.str.contains(_rule(APPROVAL, _SPEAKER) + tail).to_numpy() & interjection
        disapprove = text.str.contains(_rule(DISAPPROVAL, _SPEAKER + r"(?:(?:mais|oh|ah|eh|non|no)[ ,!]+)?") + tail).to_numpy() & interjection
        procedural = text.str.contains(_rule(PROCEDURAL, _SPEAKER)).to_numpy() & (words <= self.procedural_max_words)
        both = approve & disapprove
        return {"approval": approve & ~both, "disapproval": disapprove & ~both,
                "procedural": procedural & ~approve & ~disapprove}

    def apply(self, df: pl.DataFrame, valence: np.ndarray, procedural: bool = True,
              interjections: bool = True) -> np.ndarray:
        out = np.asarray(valence, dtype=np.float32).copy()
        m = self.masks(df)
        if procedural:
            out[m["procedural"]] = self.neutral
        if interjections:
            out[m["approval"]] = np.maximum(out[m["approval"]], self.high)
            out[m["disapproval"]] = np.minimum(out[m["disapproval"]], self.low)
        return out


def check_patterns() -> None:
    """Fail early on a malformed regular expression."""
    for p in PROCEDURAL + APPROVAL + DISAPPROVAL:
        re.compile(p)
