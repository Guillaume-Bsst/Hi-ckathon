# Pitch / video script (3 minutes, about 420 words)

Rules for the video: 2 min 30 to 3 min, one take, no editing, speakers on screen when they speak.
Show the web page behind you if possible. Numbers in [brackets] come from `paper/results.tex` after the final run.

## 0:00 to 0:25, hook (speaker 1)

Are French deputies angrier than British MPs? If you count exclamation marks, the answer is a clear yes:
[17.7] percent of speeches at the Assemblée nationale contain one, against [0.2] percent in the House of Commons.
But that is not a difference in mood. French reporters write the exclamations down. Hansard does not.
This is the whole problem with measuring emotion in politics.

## 0:25 to 0:55, why it matters (speaker 1)

Everyone says politics is getting angrier. Researchers like Yann Algan show it on social media and in parliament.
To check that claim across countries, we need a measure that compares like with like: same topic, same period, same
kind of speech, and that does not mistake a transcription rule for an emotion.

## 0:55 to 1:45, what we built (speaker 2)

We are team 31, Feeling the Chamber.
First, a measure of the valence and arousal of a speech, with a twist: we were given no emotion labels at all. So an
emotion lexicon plays the teacher, and a text model trained from scratch, which never sees that lexicon, plays the
student: it reads the original French or English and agrees with the lexicon at r = [r]. We then trust the lexicon
in long speeches, where it averages many words, and the student in short ones. No pre-trained model, no annotation,
[N] minutes on a single GPU, [X] kWh.
Second, a comparison protocol. We tag every speech with one of ten policy themes, in French, English and Italian, and
we compare parliaments only between speeches of the same theme, period and length.
Third, an audit: we retrain the model without any punctuation or stage direction. If a gap survives, it is not a
transcription artefact.

## 1:45 to 2:30, what we found (speaker 3)

Once we compare like with like, the arousal gap between the Assemblée and the Commons shrinks from [raw] to
[adjusted]. Part of what looks like national temperament is agenda and speech length.
Over thirty years, arousal rises slowly in the British and American chambers.
And some themes heat up faster than the rest of the debate: [theme] in [chamber].
We even found a break in the French Senate records in 2003 that no topic explains: a change in how debates are written
down, not in how senators speak.

## 2:30 to 3:00, use and takeaway (speaker 2 or 3)

We turn this into a Chamber Thermometer, an open web tool. Journalists can check if "the most heated debate of the
term" really is. Parliamentary services can see which topics heat up. Researchers can rerun it on new parliaments, as
we did for Italy. It describes chambers, never individuals.
Our takeaway: before saying a parliament is angrier, compare like with like, and read the transcript rules.
Thank you.
