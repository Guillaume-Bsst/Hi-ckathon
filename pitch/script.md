# Video script (about 2 min 40, about 380 words)

Rules for the video: 2 min 30 to 3 min, one take, no editing, speakers on screen when they speak.
Numbers in [brackets] come from `paper/results.tex` after the final run. Plain delivery, no slides needed: the web
page can be shown behind the speakers.

## 0:00 to 0:30, the question (speaker 1)

We are team 31. Our question: are some parliaments more emotional than others, and has political speech become more
heated? We looked at 1.7 million speeches from the French Assemblée and Sénat, the UK Commons, the US Congress, and
Italy.

## 0:30 to 1:20, how we measured it (speaker 2)

The contest gives no emotion labels. So we built the measure without any.
An emotion lexicon gives a first score for each speech. A text model, trained from scratch and never shown that
lexicon, learns to reproduce it from the original French or English text; the two agree at r = [0.95].
We then trust the lexicon in long speeches and the text model in short ones, with a weight estimated from the data.
No pre-trained model, about [40] minutes on one GPU, and 15 seconds to score 10,000 speeches on a laptop.
For the contest scores we improved the starting point: a latent factor of punctuation and lexicon for arousal,
neutral values for procedure formulas and clear ones for short interjections for valence; averaging it with the
text model gives 0.33 for valence and 0.52 for arousal, against 0.29 and 0.13 for the raw lexicon.

## 1:20 to 2:10, what we found (speaker 3)

First, transcripts are not neutral. [17.7] percent of speeches at the Assemblée contain an exclamation mark, against
[0.2] percent in the House of Commons: French reporters write exclamations down, British ones do not.
Second, even the contest's reference arousal scores follow punctuation: exclamation and question marks alone predict
them better than an emotion lexicon. Such a measure would call French deputies the most agitated for the wrong reason.
Third, once we compare speeches of the same topic, period and length, the gaps between chambers change: the arousal
gap between the Assemblée and the Commons goes from [raw] to [adjusted].

## 2:10 to 2:40, limits and takeaway (speaker 1)

Our measure is anchored on a lexicon and scores French speeches through an English version, so we read it as a
comparison tool, not a final verdict. It describes chambers and periods, never individual members.
Our takeaway: before saying a parliament is angrier, compare like with like, and read the transcript rules.
Thank you.
