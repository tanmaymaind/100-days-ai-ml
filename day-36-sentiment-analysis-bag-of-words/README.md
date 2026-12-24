# Day 36: Sentiment Analysis with Bag of Words

## Idea
Can a computer guess if a movie review is positive or negative,
just by counting words?

Bag of words means we forget the order of words.
We only count how many times each word comes.

## How it works
1. Take 24 training reviews. 12 positive, 12 negative.
2. Count words in positive reviews and in negative reviews.
3. Score of a word = positive count - negative count.
   Example: "great" came 3 times in positive and 0 times in
   negative, so its score is +3. "boring" score is -4.
4. For a new review, add the scores of all its words.
   Total more than 0 means positive. Otherwise negative.

## How to run
```
python3 sentiment_analysis.py
```
It prints the test results and saves `word_scores.svg`.

## Results (measured)
- Training reviews: 24
- Test reviews: 10 (model did not see these before)
- Words learned: 45
- Train accuracy: 1.00 (24 out of 24 correct)
- Test accuracy: 0.90 (9 out of 10 correct)

Most positive words: great (+3), fun (+3), loved (+3), good (+3)
Most negative words: boring (-4), bad (-3), terrible (-3), hated (-3)

The one wrong test review was "bad start but great ending".
Its total score was 0, so the model guessed negative.
Mixed reviews are hard for simple word counting, because
the model does not understand word order or meaning of "but".

## What I learned
- Simple counting can work well when words are clear.
- Words like "movie" and "film" come in both types,
  so their score stays near 0. They do not help much.
- Real sentiment models need much more data and better methods,
  but this is the basic idea behind them.
