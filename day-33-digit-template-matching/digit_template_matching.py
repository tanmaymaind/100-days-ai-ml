# Day 33: Digit recognition with template matching
# Idea: keep one clean picture (template) of every digit 0-9.
# A new digit picture is compared with all 10 templates.
# The template with the smallest difference is our answer.

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Each digit is a small 7 rows x 5 columns picture.
# 1 means a filled pixel, 0 means an empty pixel.
DIGITS = {
    0: ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    1: ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    2: ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    3: ["11111", "00010", "00100", "00010", "00001", "10001", "01110"],
    4: ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    5: ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    6: ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    7: ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    8: ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    9: ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
}


def make_templates():
    # Turn the text pictures into number arrays.
    templates = []
    for digit in range(10):
        rows = []
        for row in DIGITS[digit]:
            rows.append([int(pixel) for pixel in row])
        templates.append(np.array(rows))
    return templates


def add_noise(picture, noise_level, rng):
    # Flip each pixel with probability = noise_level.
    # This is like dust or bad handwriting in a scanned picture.
    flip = rng.random(picture.shape) < noise_level
    noisy = picture.copy()
    noisy[flip] = 1 - noisy[flip]
    return noisy


def predict(picture, templates):
    # Count how many pixels are different from each template.
    # The smallest count wins.
    best_digit = 0
    best_difference = 1000
    for digit in range(10):
        difference = np.sum(picture != templates[digit])
        if difference < best_difference:
            best_difference = difference
            best_digit = digit
    return best_digit


def test_at_noise_level(templates, noise_level, samples_per_digit, rng):
    correct = 0
    total = 0
    for digit in range(10):
        for i in range(samples_per_digit):
            noisy = add_noise(templates[digit], noise_level, rng)
            guess = predict(noisy, templates)
            if guess == digit:
                correct = correct + 1
            total = total + 1
    return correct / total


def main():
    rng = np.random.default_rng(42)
    templates = make_templates()

    noise_levels = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    accuracies = []

    print("Digit template matching results")
    print("200 noisy pictures per digit at each noise level")
    for noise_level in noise_levels:
        accuracy = test_at_noise_level(templates, noise_level, 200, rng)
        accuracies.append(accuracy)
        print("noise", noise_level, "accuracy", round(accuracy, 4))

    # Save a plot: accuracy curve + a few noisy example pictures.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(noise_levels, accuracies, marker="o")
    axes[0].set_xlabel("noise level (pixel flip chance)")
    axes[0].set_ylabel("accuracy")
    axes[0].set_title("Accuracy falls as noise grows")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(True)

    # Show 5 noisy digits (15% noise) with true and guessed labels.
    example_rng = np.random.default_rng(7)
    examples = []
    for digit in [2, 4, 6, 8, 9]:
        noisy = add_noise(templates[digit], 0.15, example_rng)
        guess = predict(noisy, templates)
        examples.append((digit, guess, noisy))

    strip = np.hstack([item[2] for item in examples])
    axes[1].imshow(strip, cmap="gray_r")
    axes[1].set_title("Noisy digits, 15% noise")
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    labels = ""
    for digit, guess, noisy in examples:
        labels = labels + "true " + str(digit) + " guess " + str(guess) + "   "
    axes[1].set_xlabel(labels, fontsize=8)

    plt.tight_layout()
    plt.savefig("accuracy.svg")
    print("saved accuracy.svg")


if __name__ == "__main__":
    main()
