"""
Day 22 — Word2Vec (skip-gram with negative sampling) from scratch.

Trains word embeddings on a small hand-written corpus using only NumPy.
No sklearn, no gensim: the model is two weight matrices (input and output
embeddings) updated with stochastic gradient descent on the negative-sampling
objective.

The maths (brief):
  * Skip-gram predicts context words from a centre word.
  * With negative sampling, for each (centre, context) pair we maximise
        log sigmoid(u_o . v_c) + sum_{negatives} log sigmoid(-u_n . v_c)
    where v_c is the centre word's input vector and u_o / u_n are output
    vectors. This is a binary logistic-regression problem per pair, so the
    gradients are the familiar (sigmoid(x) - label) * other_vector.
  * After training, words that appear in similar contexts end up close in
    cosine similarity, and vector arithmetic works ("king - man + woman").

Run:  python3 word2vec.py
Outputs: loss_curve.svg, embeddings_pca.svg, and a printed evaluation.
"""

import re

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
EMBED_DIM = 50
WINDOW = 2
NEGATIVES = 5
EPOCHS = 200
LEARNING_RATE = 0.025
MIN_COUNT = 1

# A small hand-written corpus (~80 sentences, 6 topics) so the vocabulary is
# rich enough for real nearest-neighbour structure to appear.
CORPUS = """
The king ruled the kingdom from his castle. The queen stood beside the king
and advised him on matters of the kingdom. The prince was the son of the king
and the queen. The princess lived in the castle with the king and queen.
The man walked to the market to buy bread. The woman carried a basket of fruit
from the market. The boy ran home after school. The girl read a book in the garden.
The dog barked at the cat in the yard. The cat slept on the warm windowsill all
afternoon. The horse galloped across the field. The cow grazed in the meadow.
The bird sang in the tree at dawn. The fish swam in the river near the bridge.
The lion roared in the jungle. The elephant walked slowly through the forest.
The sun rose over the mountains in the morning. The moon shone brightly at night.
The stars appeared in the dark sky. The rain fell on the roof of the house.
The river flowed through the valley to the sea. The sea waves crashed on the shore.
The farmer planted wheat in the field. The baker baked bread in the oven.
The teacher taught the students in the classroom. The doctor treated the patient
in the hospital. The soldier guarded the castle gate. The cook prepared dinner
in the kitchen. The gardener watered the flowers in the garden.
The car drove fast on the road. The train travelled along the railway track.
The boat sailed across the sea. The bicycle rolled down the street. The aeroplane
flew high above the clouds. The bus stopped at the station for passengers.
The book told a story of adventure and magic. The poem described the beauty of
the moon and the stars. The song was sung by the singer on the stage. The painting
hung on the wall of the museum. The letter was written by the king to the queen.
The sword belonged to the brave soldier. The shield protected the soldier in battle.
The crown was worn by the king at the ceremony. The ring was given by the prince
to the princess. The horse carried the soldier into battle.
The apple fell from the tree in the garden. The orange grew on the tree in the
orchard. The mango was sweet and ripe. The banana was eaten by the boy for breakfast.
The milk was poured into a glass. The tea was served hot in a cup. The coffee was
strong and bitter. The water flowed from the tap into the bucket.
The winter was cold and the snow covered the mountains. The summer was hot and
the sun shone all day. The spring brought flowers to the garden. The autumn leaves
fell from the trees in the forest.
The happy child played with the dog in the garden. The sad woman cried alone in
her room. The angry man shouted at the boy. The brave soldier fought for the kingdom.
The wise queen listened to the people of the kingdom. The kind teacher helped the
students with their lessons. The rich merchant sold silk in the market. The poor
farmer worked hard in the field every day.
The river is wide and deep. The mountain is tall and steep. The forest is dark and
dense. The desert is dry and hot. The island is small and green.
The king and the queen loved their kingdom. The prince and the princess played in
the garden of the castle. The man and the woman worked in the field together.
The dog and the cat slept near the fire. The bird and the fish lived in the forest
and the river.
""".strip()


def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


def build_vocab(tokens, min_count=MIN_COUNT):
    counts = {}
    for tok in tokens:
        counts[tok] = counts.get(tok, 0) + 1
    vocab = sorted(tok for tok, c in counts.items() if c >= min_count)
    word_to_id = {w: i for i, w in enumerate(vocab)}
    ids = [word_to_id[t] for t in tokens if t in word_to_id]
    return vocab, word_to_id, np.array(ids, dtype=np.int64), counts


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -10, 10)))


def train_skipgram(ids, vocab_size, rng):
    """Skip-gram with negative sampling, SGD over (centre, context) pairs.

    Vectors are copied before each pair update (never alias the live rows),
    and negative samples are scored in one vectorised step.
    """
    W_in = (rng.random((vocab_size, EMBED_DIM)) - 0.5) / EMBED_DIM
    W_out = np.zeros((vocab_size, EMBED_DIM))

    # Unigram distribution ^ 0.75 for drawing negative samples.
    freq = np.bincount(ids, minlength=vocab_size).astype(np.float64)
    neg_dist = freq ** 0.75
    neg_dist /= neg_dist.sum()

    losses = []
    for epoch in range(EPOCHS):
        total_loss = 0.0
        n_pairs = 0
        for pos, centre in enumerate(ids):
            lo = max(0, pos - WINDOW)
            hi = min(len(ids), pos + WINDOW + 1)
            for j in range(lo, hi):
                if j == pos:
                    continue
                context = ids[j]
                negatives = rng.choice(
                    vocab_size, size=NEGATIVES, replace=True, p=neg_dist
                )
                v_c = W_in[centre].copy()          # centre input vector
                u_o = W_out[context].copy()        # positive output vector
                u_n = W_out[negatives].copy()      # negative output vectors

                # Positive pair: label 1.
                prob = sigmoid(np.dot(u_o, v_c))
                total_loss -= np.log(prob + 1e-10)
                grad = LEARNING_RATE * (prob - 1.0)
                W_in[centre] -= grad * u_o
                W_out[context] -= grad * v_c

                # Negative pairs: label 0, vectorised.
                scores_n = u_n @ v_c
                probs_n = sigmoid(scores_n)
                total_loss -= np.log(1.0 - probs_n + 1e-10).sum()
                grads_n = LEARNING_RATE * probs_n
                W_in[centre] -= grads_n @ u_n
                np.add.at(W_out, negatives, -(grads_n[:, None] * v_c))
                n_pairs += 1
        losses.append(total_loss / n_pairs)
    return W_in, losses


def cosine_similarities(vec, matrix):
    norms = np.linalg.norm(matrix, axis=1)
    norms[norms == 0] = 1.0
    return (matrix @ vec) / (norms * (np.linalg.norm(vec) + 1e-10))


def nearest(word, vocab, word_to_id, embeddings, topn=5):
    if word not in word_to_id:
        return []
    sims = cosine_similarities(embeddings[word_to_id[word]], embeddings)
    sims[word_to_id[word]] = -1.0
    best = np.argsort(-sims)[:topn]
    return [(vocab[i], round(float(sims[i]), 3)) for i in best]


def analogy(a, b, c, vocab, word_to_id, embeddings, topn=3):
    """a is to b as c is to ?  ->  vec = emb(b) - emb(a) + emb(c)."""
    if not all(w in word_to_id for w in (a, b, c)):
        return []
    vec = (
        embeddings[word_to_id[b]]
        - embeddings[word_to_id[a]]
        + embeddings[word_to_id[c]]
    )
    sims = cosine_similarities(vec, embeddings)
    for w in (a, b, c):
        sims[word_to_id[w]] = -1.0
    best = np.argsort(-sims)[:topn]
    return [(vocab[i], round(float(sims[i]), 3)) for i in best]


def plot_loss(losses, path):
    plt.figure(figsize=(7, 4))
    plt.plot(losses, color="#1f77b4")
    plt.xlabel("Epoch")
    plt.ylabel("Mean negative-sampling loss per pair")
    plt.title("Skip-gram training loss (200 epochs)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, format="svg")
    plt.close()


def plot_pca(vocab, embeddings, path):
    """2-D PCA projection (eigendecomposition, like Day 4) of the embeddings."""
    X = embeddings - embeddings.mean(axis=0)
    cov = np.cov(X, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(-eigvals)
    top2 = eigvecs[:, order[:2]]
    proj = X @ top2
    plt.figure(figsize=(8, 6))
    plt.scatter(proj[:, 0], proj[:, 1], s=18, color="#1f77b4", alpha=0.7)
    # Label only a readable subset of interesting words.
    highlight = [
        "king", "queen", "prince", "princess", "man", "woman", "boy", "girl",
        "dog", "cat", "horse", "bird", "fish", "sun", "moon", "river", "sea",
        "kingdom", "castle", "garden", "market", "bread", "book", "teacher",
        "soldier", "winter", "summer",
    ]
    for w in highlight:
        if w in vocab:
            i = vocab.index(w)
            plt.annotate(w, (proj[i, 0], proj[i, 1]), fontsize=8)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Word embeddings projected to 2-D (PCA)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, format="svg")
    plt.close()


def main():
    rng = np.random.default_rng(SEED)
    tokens = tokenize(CORPUS)
    vocab, word_to_id, ids, counts = build_vocab(tokens)
    print(f"Tokens: {len(tokens)}, vocab (count >= {MIN_COUNT}): {len(vocab)}")

    W_in, losses = train_skipgram(ids, len(vocab), rng)
    print(f"Final loss: {losses[-1]:.4f} (started at {losses[0]:.4f})")

    print("\nNearest neighbours (cosine similarity):")
    probe_words = ["king", "dog", "river", "teacher", "sun", "book"]
    for w in probe_words:
        print(f"  {w:8s} -> {nearest(w, vocab, word_to_id, W_in)}")

    print("\nAnalogies (a : b :: c : ?):")
    tests = [
        ("man", "king", "woman"),      # expect queen
        ("king", "queen", "man"),      # expect woman
        ("boy", "man", "girl"),        # expect woman
        ("prince", "king", "princess"),  # expect queen
    ]
    for a, b, c in tests:
        print(f"  {a} : {b} :: {c} : ?  -> {analogy(a, b, c, vocab, word_to_id, W_in)}")

    plot_loss(losses, "loss_curve.svg")
    plot_pca(vocab, W_in, "embeddings_pca.svg")
    print("\nSaved: loss_curve.svg, embeddings_pca.svg")


if __name__ == "__main__":
    main()
