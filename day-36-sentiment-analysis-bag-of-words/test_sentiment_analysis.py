# Small checks for Day 36
# Run: python3 test_sentiment_analysis.py

import re


def get_words(text):
    return re.findall(r"[a-z]+", text.lower())


# check 1: words are lower case and clean
assert get_words("Great Movie!") == ["great", "movie"]

# check 2: simple score logic
word_score = {"great": 3, "boring": -4, "movie": 0}


def predict(review):
    total = 0
    for word in get_words(review):
        total = total + word_score.get(word, 0)
    return 1 if total > 0 else 0


assert predict("great movie") == 1
assert predict("boring movie") == 0
assert predict("unknown words only") == 0

print("All checks passed")
