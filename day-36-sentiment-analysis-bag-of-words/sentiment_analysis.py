# Day 36: Sentiment Analysis with Bag of Words
# Idea: count which words come in positive reviews and which words
# come in negative reviews. Then use those counts to guess a new review.

import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# small data: (review, label)  label 1 = positive, 0 = negative
data = [
    ("this movie was great and fun", 1),
    ("i loved this film very good story", 1),
    ("amazing acting and beautiful music", 1),
    ("best movie of the year excellent", 1),
    ("very happy with this wonderful film", 1),
    ("good story and great acting", 1),
    ("i enjoyed every minute fun film", 1),
    ("beautiful movie loved the ending", 1),
    ("excellent work amazing direction", 1),
    ("happy and fun movie for family", 1),
    ("great music and good acting", 1),
    ("wonderful story i loved it", 1),
    ("this film was boring and slow", 0),
    ("i hated this movie very bad story", 0),
    ("terrible acting and poor music", 0),
    ("worst movie of the year awful", 0),
    ("very sad with this boring film", 0),
    ("bad story and terrible acting", 0),
    ("i wasted my time boring film", 0),
    ("poor movie hated the ending", 0),
    ("awful work terrible direction", 0),
    ("sad and slow movie for family", 0),
    ("bad music and poor acting", 0),
    ("boring story i hated it", 0),
    # test reviews are kept separate below, these 24 are training
]

test_data = [
    ("great fun movie loved it", 1),
    ("excellent and beautiful film", 1),
    ("good acting happy story", 1),
    ("amazing wonderful movie", 1),
    ("boring bad movie hated it", 0),
    ("terrible and awful film", 0),
    ("poor acting sad story", 0),
    ("slow boring waste", 0),
    ("good movie but slow ending", 1),   # mixed words, hard one
    ("bad start but great ending", 1),   # mixed words, hard one
]


def get_words(text):
    # lower case, keep only letters, split into words
    text = text.lower()
    words = re.findall(r"[a-z]+", text)
    return words


# step 1: count words in positive and negative reviews
pos_count = {}
neg_count = {}

for review, label in data:
    for word in get_words(review):
        if label == 1:
            pos_count[word] = pos_count.get(word, 0) + 1
        else:
            neg_count[word] = neg_count.get(word, 0) + 1


# step 2: score of a word = positive count - negative count
word_score = {}
all_words = set(pos_count) | set(neg_count)
for word in all_words:
    word_score[word] = pos_count.get(word, 0) - neg_count.get(word, 0)


# step 3: predict a review by adding scores of its words
def predict(review):
    total = 0
    for word in get_words(review):
        total = total + word_score.get(word, 0)
    if total > 0:
        return 1, total
    else:
        return 0, total


# check on training data
correct = 0
for review, label in data:
    guess, score = predict(review)
    if guess == label:
        correct = correct + 1
train_accuracy = correct / len(data)

# check on test data (reviews model has not seen)
correct = 0
print("Test reviews:")
for review, label in test_data:
    guess, score = predict(review)
    result = "correct" if guess == label else "wrong"
    if guess == label:
        correct = correct + 1
    print(f"  score={score:+d}  guess={guess}  true={label}  {result}  | {review}")
test_accuracy = correct / len(test_data)

print()
print("Training reviews:", len(data))
print("Test reviews:", len(test_data))
print("Words learned:", len(word_score))
print(f"Train accuracy: {train_accuracy:.2f}")
print(f"Test accuracy: {test_accuracy:.2f}")

# most positive and most negative words
sorted_words = sorted(word_score.items(), key=lambda item: item[1], reverse=True)
print()
print("Most positive words:", sorted_words[:5])
print("Most negative words:", sorted_words[-5:])

# plot: top positive and negative word scores
top = sorted_words[:6]
bottom = sorted_words[-6:]
words = [w for w, s in bottom] + [w for w, s in top]
scores = [s for w, s in bottom] + [s for w, s in top]
colors = ["tomato" if s < 0 else "seagreen" for s in scores]

plt.figure(figsize=(8, 5))
plt.barh(words, scores, color=colors)
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("Word score (positive count - negative count)")
plt.title("Day 36: Word scores learned from movie reviews")
plt.tight_layout()
plt.savefig("word_scores.svg")
print()
print("Saved plot: word_scores.svg")
