# Day 39: Image compression with SVD
# Idea: one image is just a table of numbers.
# SVD breaks that table into simple parts.
# If we keep only the biggest parts, the image still looks close,
# but we store far fewer numbers.

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_image(size=64):
    # Make a simple grey image by hand.
    # 0 means black, 1 means white.
    image = np.zeros((size, size))

    # Soft background gradient from left to right.
    for col in range(size):
        image[:, col] = col / size * 0.3

    # Draw a bright circle in the middle.
    center = size // 2
    for row in range(size):
        for col in range(size):
            distance = np.sqrt((row - center) ** 2 + (col - center) ** 2)
            if distance < 16:
                image[row, col] = 0.9

    # Draw a dark square in the top-left corner.
    image[6:20, 6:20] = 0.1

    # Draw a medium rectangle at the bottom.
    image[48:58, 10:54] = 0.6

    # Add a soft wave pattern and a little noise.
    # Real photos are not perfectly simple, so this makes the test fair.
    rng = np.random.default_rng(42)
    for row in range(size):
        for col in range(size):
            image[row, col] += 0.05 * np.sin(row / 5) * np.cos(col / 5)
    image = image + rng.normal(0, 0.02, image.shape)

    return np.clip(image, 0, 1)


def compress(image, rank):
    # rank = how many parts we keep.
    # More parts means better image, but more numbers to store.
    U, S, Vt = np.linalg.svd(image, full_matrices=False)
    result = U[:, :rank] @ np.diag(S[:rank]) @ Vt[:rank, :]
    return result, S


def main():
    image = make_image()
    rows, cols = image.shape
    total_numbers = rows * cols

    print("Image size:", rows, "x", cols)
    print("Numbers in full image:", total_numbers)
    print()

    ranks = [1, 2, 5, 10, 20, 40]
    errors = []
    stored_list = []

    for rank in ranks:
        small, S = compress(image, rank)

        # Mean squared error: average squared difference per pixel.
        error = np.mean((image - small) ** 2)
        errors.append(error)

        # Numbers we must store for this rank.
        stored = rank * (rows + cols + 1)
        stored_list.append(stored)

        percent = stored / total_numbers * 100
        print("Rank", rank, "- error:", round(float(error), 6),
              "- stored numbers:", stored,
              "- storage:", round(float(percent), 1), "%")

    # How much of the image energy do the first parts hold?
    U, S, Vt = np.linalg.svd(image, full_matrices=False)
    energy = S ** 2
    total_energy = np.sum(energy)
    for rank in [1, 2, 5, 10]:
        part = np.sum(energy[:rank]) / total_energy * 100
        print("First", rank, "parts hold", round(float(part), 2), "% of energy")

    # Plot 1: original image and some compressed versions.
    show_ranks = [1, 5, 10, 20]
    fig, axes = plt.subplots(1, 5, figsize=(12, 3))
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original")
    axes[0].axis("off")

    for i, rank in enumerate(show_ranks):
        small, S = compress(image, rank)
        axes[i + 1].imshow(small, cmap="gray", vmin=0, vmax=1)
        axes[i + 1].set_title("Rank " + str(rank))
        axes[i + 1].axis("off")

    plt.tight_layout()
    plt.savefig("compressed_images.svg")
    plt.close()

    # Plot 2: error goes down when rank goes up.
    plt.figure(figsize=(6, 4))
    plt.plot(ranks, errors, marker="o")
    plt.xlabel("Rank (parts kept)")
    plt.ylabel("Mean squared error")
    plt.title("More parts = smaller error")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("error_vs_rank.svg")
    plt.close()

    print()
    print("Saved compressed_images.svg and error_vs_rank.svg")


if __name__ == "__main__":
    main()
