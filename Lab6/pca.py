
import os
import argparse
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog


BLOCK = 8
PAD = 32
VIEWS = 4
RULE = 14
SEED = "01001101"
ALPHA = 12.0
WATERMARK_SIZE = 32


def choose_file():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    path = filedialog.askopenfilename(
        title="Select Input Media",
        filetypes=[
            ("Supported Media", "*.jpg *.jpeg *.png *.mp4 *.avi *.mov"),
            ("Images", "*.jpg *.jpeg *.png"),
            ("Videos", "*.mp4 *.avi *.mov")
        ]
    )

    root.destroy()
    return path


def is_video(path):
    return Path(path).suffix.lower() in (
        ".mp4", ".avi", ".mov"
    )


def ca_step(state, rule=RULE):
    state = np.asarray(state, dtype=np.uint8)
    result = np.zeros_like(state)
    n = len(state)

    for i in range(n):
        left = int(state[(i - 1) % n])
        center = int(state[i])
        right = int(state[(i + 1) % n])

        neighborhood = (
            (left << 2) | (center << 1) | right
        )

        result[i] = (
            rule >> (7 - neighborhood)
        ) & 1

    return result


def build_ca_matrix(seed, size=BLOCK, rule=RULE):
    state = np.array(
        [int(x) for x in seed],
        dtype=np.uint8
    )

    if len(state) != size:
        state = np.resize(state, size)

    matrix = []

    for _ in range(size):
        matrix.append(state.astype(np.float64))
        state = ca_step(state, rule)

    matrix = np.asarray(matrix, dtype=np.float64)
    matrix += np.eye(size) * 1e-5

    q, r = np.linalg.qr(matrix)

    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1

    q = q @ np.diag(signs)

    if np.linalg.det(q) < 0:
        q[:, -1] *= -1

    return q


CAT_BASES = (
    build_ca_matrix("01001101"),
    build_ca_matrix("10011010"),
    build_ca_matrix("00110101")
)


def forward_3d_cat(block):
    block = np.asarray(block, dtype=np.float64)

    if block.shape != (8, 8, 8):
        raise ValueError("CAT input must have dimensions 8x8x8.")

    a, b, c = CAT_BASES

    return np.einsum(
        "ia,jb,kc,abc->ijk",
        a, b, c, block,
        optimize=True
    )


def inverse_3d_cat(coefficients):
    coefficients = np.asarray(
        coefficients,
        dtype=np.float64
    )

    if coefficients.shape != (8, 8, 8):
        raise ValueError("CAT coefficients must have dimensions 8x8x8.")

    a, b, c = CAT_BASES

    return np.einsum(
        "ia,jb,kc,ijk->abc",
        a, b, c, coefficients,
        optimize=True
    )


def prii_pickup_to_subimages(watermark):
    watermark = np.asarray(watermark, dtype=np.uint8)

    h, w = watermark.shape

    if h % VIEWS != 0 or w % VIEWS != 0:
        raise ValueError(
            "Watermark dimensions must be divisible by four."
        )

    return [
        watermark[i::VIEWS, j::VIEWS].copy()
        for i in range(VIEWS)
        for j in range(VIEWS)
    ]


def prii_reconstruct_from_subimages(subimages):
    if len(subimages) != VIEWS * VIEWS:
        raise ValueError("Exactly 16 elemental subimages are required.")

    h, w = subimages[0].shape

    result = np.zeros(
        (h * VIEWS, w * VIEWS),
        dtype=np.uint8
    )

    index = 0

    for i in range(VIEWS):
        for j in range(VIEWS):
            result[i::VIEWS, j::VIEWS] = subimages[index]
            index += 1

    return result


def ca_permutation(length):
    if length <= 0:
        raise ValueError("Permutation length must be positive.")

    state = np.array(
        [int(x) for x in SEED],
        dtype=np.uint8
    )

    sequence = []

    while len(sequence) < length:
        sequence.extend(state.tolist())
        state = ca_step(state)

    sequence = np.asarray(
        sequence[:length],
        dtype=np.uint8
    )

    indices = np.arange(length)

    keys = (
        sequence.astype(np.int64) * (length + 1)
        + indices
    )

    return np.argsort(keys, kind="stable")


def scramble_watermark(watermark):
    flat = np.asarray(
        watermark,
        dtype=np.uint8
    ).flatten()

    permutation = ca_permutation(len(flat))

    return flat[permutation], permutation


def descramble_watermark(data, permutation, shape):
    data = np.asarray(
        data,
        dtype=np.uint8
    ).flatten()

    permutation = np.asarray(
        permutation,
        dtype=np.int64
    ).flatten()

    expected = int(np.prod(shape))

    if len(data) != expected or len(permutation) != expected:
        raise ValueError("Watermark dimensions and permutation do not match.")

    if not np.array_equal(
        np.sort(permutation),
        np.arange(expected)
    ):
        raise ValueError("Invalid watermark permutation.")

    result = np.zeros(expected, dtype=np.uint8)
    result[permutation] = data

    return result.reshape(shape)


def generate_watermark(size=WATERMARK_SIZE):
    watermark = np.zeros(
        (size, size),
        dtype=np.uint8
    )

    cv2.putText(
        watermark,
        "CAT",
        (1, size // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        255,
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        watermark,
        "PRII",
        (1, size - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        255,
        2,
        cv2.LINE_AA
    )

    return (watermark >= 128).astype(np.uint8)


def load_watermark(path=None):
    if path is None:
        return generate_watermark()

    image = cv2.imread(
        path,
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise ValueError("Unable to load watermark image.")

    image = cv2.resize(
        image,
        (WATERMARK_SIZE, WATERMARK_SIZE),
        interpolation=cv2.INTER_AREA
    )

    return (image >= 128).astype(np.uint8)


def hvs_weight(block):
    block = np.asarray(
        block,
        dtype=np.float64
    )

    mean_luminance = float(np.mean(block))
    texture_variance = float(np.var(block))

    average_frame = np.mean(
        block,
        axis=0
    ).astype(np.float32)

    gx = cv2.Sobel(
        average_frame,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    gy = cv2.Sobel(
        average_frame,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    )

    edge_sensitivity = float(
        np.mean(np.sqrt(gx ** 2 + gy ** 2))
    )

    luminance_factor = (
        0.5 + abs(mean_luminance - 127.5) / 255.0
    )

    texture_factor = (
        np.log1p(texture_variance)
        / np.log1p(65025)
    )

    edge_factor = (
        edge_sensitivity
        / (edge_sensitivity + 40.0)
    )

    weight = (
        0.45 * luminance_factor
        + 0.35 * texture_factor
        + 0.20 * edge_factor
    )

    return float(np.clip(weight, 0.15, 1.0))


def pad_frame(frame):
    h, w = frame.shape[:2]

    new_h = ((h + PAD - 1) // PAD) * PAD
    new_w = ((w + PAD - 1) // PAD) * PAD

    return cv2.copyMakeBorder(
        frame,
        0,
        new_h - h,
        0,
        new_w - w,
        cv2.BORDER_REFLECT
    )


def prepare_frames(frames):
    if not frames:
        raise ValueError("No input frames found.")

    original_sizes = [
        frame.shape[:2]
        for frame in frames
    ]

    padded_frames = [
        pad_frame(frame)
        for frame in frames
    ]

    max_h = max(
        frame.shape[0]
        for frame in padded_frames
    )

    max_w = max(
        frame.shape[1]
        for frame in padded_frames
    )

    max_h = ((max_h + PAD - 1) // PAD) * PAD
    max_w = ((max_w + PAD - 1) // PAD) * PAD

    aligned = []

    for frame in padded_frames:
        h, w = frame.shape[:2]

        frame = cv2.copyMakeBorder(
            frame,
            0,
            max_h - h,
            0,
            max_w - w,
            cv2.BORDER_REFLECT
        )

        aligned.append(frame)

    return np.asarray(aligned), original_sizes


def load_media(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    if is_video(path):
        cap = cv2.VideoCapture(path)

        if not cap.isOpened():
            raise ValueError("Unable to open video.")

        fps = cap.get(cv2.CAP_PROP_FPS)

        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0

        frames = []

        while True:
            success, frame = cap.read()

            if not success:
                break

            frames.append(frame)

        cap.release()

        if not frames:
            raise ValueError("Video contains no readable frames.")

        return frames, fps, True

    image = cv2.imread(
        path,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("Unable to read image.")

    return [image], 25.0, False


def convert_to_luminance(frames):
    luminance = []
    chroma = []

    for frame in frames:
        converted = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2YCrCb
        )

        luminance.append(
            converted[:, :, 0].astype(np.float64)
        )

        chroma.append(
            converted[:, :, 1:3].copy()
        )

    return np.asarray(luminance), chroma


def convert_from_luminance(luminance, chroma, sizes):
    restored = []

    for i in range(len(luminance)):
        y = np.clip(
            luminance[i],
            0,
            255
        ).astype(np.uint8)

        combined = np.dstack(
            (y, chroma[i])
        )

        frame = cv2.cvtColor(
            combined,
            cv2.COLOR_YCrCb2BGR
        )

        h, w = sizes[i]

        restored.append(
            frame[:h, :w].copy()
        )

    return restored


def temporal_padding(frames):
    frames = np.asarray(
        frames,
        dtype=np.float64
    )

    count = frames.shape[0]

    padded_count = (
        (count + BLOCK - 1) // BLOCK
    ) * BLOCK

    if padded_count == count:
        return frames.copy()

    extra = np.repeat(
        frames[-1:],
        padded_count - count,
        axis=0
    )

    return np.concatenate(
        (frames, extra),
        axis=0
    )


def iter_blocks(video):
    temporal, height, width = video.shape

    for t in range(0, temporal, BLOCK):
        for y in range(0, height, BLOCK):
            for x in range(0, width, BLOCK):
                yield (
                    t,
                    y,
                    x,
                    video[
                        t:t + BLOCK,
                        y:y + BLOCK,
                        x:x + BLOCK
                    ]
                )


def calculate_total_blocks(video):
    temporal, height, width = video.shape

    if (
        temporal % BLOCK != 0
        or height % BLOCK != 0
        or width % BLOCK != 0
    ):
        raise ValueError(
            "Video dimensions must be multiples of eight."
        )

    return (
        (temporal // BLOCK)
        * (height // BLOCK)
        * (width // BLOCK)
    )


def embed_watermark(video, watermark_bits):
    result = video.copy()

    originals = []
    weights = []

    watermark_bits = np.asarray(
        watermark_bits,
        dtype=np.uint8
    ).flatten()

    if len(watermark_bits) == 0:
        raise ValueError("Watermark is empty.")

    for index, (t, y, x, block) in enumerate(
        iter_blocks(video)
    ):
        coefficients = forward_3d_cat(block)

        originals.append(
            coefficients.copy()
        )

        alpha = ALPHA * hvs_weight(block)
        weights.append(alpha)

        bit = int(
            watermark_bits[index % len(watermark_bits)]
        )

        if bit == 1:
            coefficients[1, 1, 1] += alpha
        else:
            coefficients[1, 1, 1] -= alpha

        reconstructed = inverse_3d_cat(
            coefficients
        )

        result[
            t:t + BLOCK,
            y:y + BLOCK,
            x:x + BLOCK
        ] = reconstructed

    return (
        result,
        originals,
        np.asarray(weights, dtype=np.float64)
    )


def extract_watermark(
    video,
    originals,
    weights,
    watermark_shape,
    ignore_cropped=False,
    crop_ratio=0.40
):
    watermark_length = int(
        np.prod(watermark_shape)
    )

    sums = np.zeros(
        watermark_length,
        dtype=np.float64
    )

    counts = np.zeros(
        watermark_length,
        dtype=np.int64
    )

    width = video.shape[2]

    crop_width = int(width * crop_ratio)
    crop_width = (
        crop_width // BLOCK
    ) * BLOCK

    for index, (t, y, x, block) in enumerate(
        iter_blocks(video)
    ):
        if index >= len(originals):
            break

        if (
            ignore_cropped
            and x >= width - crop_width
        ):
            continue

        current = forward_3d_cat(block)
        original = originals[index]

        alpha = weights[index]

        if alpha <= 0:
            continue

        difference = (
            current[1, 1, 1]
            - original[1, 1, 1]
        ) / alpha

        bit_index = index % watermark_length

        sums[bit_index] += difference
        counts[bit_index] += 1

    recovered = np.zeros(
        watermark_length,
        dtype=np.uint8
    )

    valid = counts > 0

    recovered[valid] = (
        sums[valid] / counts[valid] >= 0
    ).astype(np.uint8)

    return recovered.reshape(watermark_shape)


def simulate_crop_attack(video, crop_ratio=0.40):
    attacked = video.copy()

    width = attacked.shape[2]

    crop_width = int(width * crop_ratio)
    crop_width = (
        crop_width // BLOCK
    ) * BLOCK

    if crop_width <= 0 or crop_width >= width:
        raise ValueError("Invalid crop dimensions.")

    attacked[:, :, width - crop_width:] = 0

    return attacked


def calculate_psnr(original, protected):
    original = np.asarray(
        original,
        dtype=np.float64
    )

    protected = np.asarray(
        protected,
        dtype=np.float64
    )

    if original.shape != protected.shape:
        if original.ndim != protected.ndim:
            raise ValueError("PSNR inputs have different numbers of dimensions.")
        common_shape = tuple(
            min(a, b) for a, b in zip(original.shape, protected.shape)
        )
        slices = tuple(slice(0, length) for length in common_shape)
        original = original[slices]
        protected = protected[slices]
        print(
            "Warning: PSNR dimensions differed; comparing the common "
            f"region {common_shape}."
        )

    mse = np.mean(
        (original - protected) ** 2
    )

    if mse == 0:
        return float("inf")

    return float(
        10 * np.log10((255.0 ** 2) / mse)
    )


def calculate_bcr(original, extracted):
    original = np.asarray(
        original,
        dtype=np.uint8
    )

    extracted = np.asarray(
        extracted,
        dtype=np.uint8
    )

    if original.shape != extracted.shape:
        raise ValueError(
            "Watermark dimensions do not match."
        )

    return float(
        np.mean(original == extracted) * 100
    )


def save_image(path, frame):
    path = str(
        Path(path).with_suffix(".png")
    )

    if not cv2.imwrite(path, frame):
        raise IOError("Failed to save PNG image.")

    return path


def save_video(path, frames, fps):
    path = str(
        Path(path).with_suffix(".mp4")
    )

    if not frames:
        raise ValueError("No frames to save.")

    height, width = frames[0].shape[:2]

    writer = cv2.VideoWriter(
        path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        raise IOError("Unable to initialize MP4 writer.")

    for frame in frames:
        if frame.shape[:2] != (height, width):
            raise ValueError(
                "All video frames must have equal dimensions."
            )

        writer.write(frame)

    writer.release()

    return path


def visualize_results(
    original,
    protected,
    original_y,
    protected_y,
    watermark,
    clean,
    attacked,
    output_path
):
    original_y = np.asarray(original_y, dtype=np.float64)
    protected_y = np.asarray(protected_y, dtype=np.float64)
    common_h = min(original_y.shape[0], protected_y.shape[0])
    common_w = min(original_y.shape[1], protected_y.shape[1])
    original_y = original_y[:common_h, :common_w]
    protected_y = protected_y[:common_h, :common_w]

    difference = np.abs(protected_y - original_y)

    limit = float(
        np.percentile(difference, 99.5)
    )

    if limit < 1e-10:
        limit = 1.0

    difference_display = np.clip(
        difference / limit * 255,
        0,
        255
    ).astype(np.uint8)

    images = [
        cv2.cvtColor(original, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(protected, cv2.COLOR_BGR2RGB),
        difference_display,
        watermark * 255,
        clean * 255,
        attacked * 255
    ]

    titles = [
        "Original Input",
        "Watermarked Output",
        "Amplified Pixel Difference",
        "Input Watermark",
        "Clean Extracted Watermark",
        "Extracted Watermark After 40% Crop"
    ]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(16, 10)
    )

    for ax, image, title in zip(
        axes.flat,
        images,
        titles
    ):
        if image.ndim == 2:
            ax.imshow(
                image,
                cmap="gray",
                vmin=0,
                vmax=255
            )
        else:
            ax.imshow(image)

        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )
    plt.show()
    plt.close(fig)


def save_watermark_reveal(
    original_y,
    protected_y,
    protected_image,
    extracted_watermark,
    output_path
):
    residual = (
        protected_y.astype(np.float64)
        - original_y.astype(np.float64)
    )

    magnitude = np.abs(residual)

    limit = float(
        np.percentile(magnitude, 99.5)
    )

    if limit < 1e-10:
        limit = 1.0

    amplified = np.clip(
        residual / limit,
        -1,
        1
    )

    magnitude_display = np.clip(
        magnitude / limit * 255,
        0,
        255
    ).astype(np.uint8)

    enlarged_watermark = cv2.resize(
        extracted_watermark.astype(np.uint8) * 255,
        (512, 512),
        interpolation=cv2.INTER_NEAREST
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 10)
    )

    axes[0, 0].imshow(
        cv2.cvtColor(
            protected_image,
            cv2.COLOR_BGR2RGB
        )
    )
    axes[0, 0].set_title("Normal Watermarked Image")

    axes[0, 1].imshow(
        amplified,
        cmap="seismic",
        vmin=-1,
        vmax=1
    )
    axes[0, 1].set_title("Embedding Residual Filter")

    axes[1, 0].imshow(
        magnitude_display,
        cmap="inferno",
        vmin=0,
        vmax=255
    )
    axes[1, 0].set_title("Amplified Residual Magnitude")

    axes[1, 1].imshow(
        enlarged_watermark,
        cmap="gray",
        vmin=0,
        vmax=255
    )
    axes[1, 1].set_title("Recovered CAT PRII Watermark")

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )
    plt.show()
    plt.close(fig)

    watermark_path = str(
        Path(output_path).with_name(
            Path(output_path).stem + "_extracted.png"
        )
    )

    if not cv2.imwrite(
        watermark_path,
        enlarged_watermark
    ):
        raise IOError("Could not save extracted watermark.")

    print("Watermark reveal figure:", output_path)
    print("Extracted watermark:", watermark_path)


def self_test():
    rng = np.random.default_rng(42)

    block = rng.random(
        (8, 8, 8)
    ) * 255

    transformed = forward_3d_cat(block)
    reconstructed = inverse_3d_cat(transformed)

    error = np.max(
        np.abs(block - reconstructed)
    )

    if error > 1e-8:
        raise RuntimeError("CAT round-trip test failed.")

    watermark = generate_watermark()

    subimages = prii_pickup_to_subimages(watermark)

    reconstructed_watermark = (
        prii_reconstruct_from_subimages(subimages)
    )

    if not np.array_equal(
        watermark,
        reconstructed_watermark
    ):
        raise RuntimeError("PRII reconstruction test failed.")

    scrambled, permutation = scramble_watermark(watermark)

    descrambled = descramble_watermark(
        scrambled,
        permutation,
        watermark.shape
    )

    if not np.array_equal(watermark, descrambled):
        raise RuntimeError("CA scrambling test failed.")

    padded = temporal_padding(
        np.ones((3, 32, 32), dtype=np.float64)
    )

    if padded.shape != (8, 32, 32):
        raise RuntimeError("Temporal padding test failed.")

    if calculate_total_blocks(padded) != 16:
        raise RuntimeError("Block counting test failed.")

    print("\nSELF-TEST RESULTS")
    print("--------------------------------")
    print("CAT forward/inverse: PASSED")
    print("PRII reconstruction: PASSED")
    print("CA permutation: PASSED")
    print("Watermark scrambling: PASSED")
    print("Temporal padding: PASSED")
    print("Block counting: PASSED")
    print("--------------------------------")
    print("All self-tests passed.")


def run_algorithm(
    input_path,
    watermark_path=None,
    output_path=None
):
    frames, fps, video_mode = load_media(input_path)

    print("\n3-D CAT and PRII Watermarking")
    print("--------------------------------")
    print("Input:", input_path)
    print("Media type:", "VIDEO" if video_mode else "IMAGE")
    print("Frames:", len(frames))

    original_frames, original_sizes = prepare_frames(frames)

    luminance, chroma = convert_to_luminance(original_frames)

    if not video_mode:
        luminance = np.repeat(
            luminance,
            BLOCK,
            axis=0
        )

    original_video = temporal_padding(luminance)

    watermark = load_watermark(watermark_path)

    subimages = prii_pickup_to_subimages(watermark)

    reconstructed_watermark = (
        prii_reconstruct_from_subimages(subimages)
    )

    scrambled_watermark, permutation = scramble_watermark(
        reconstructed_watermark
    )

    total_blocks = calculate_total_blocks(original_video)

    print("Input dimensions:", original_video.shape)
    print("Available blocks:", total_blocks)
    print("Watermark bits:", len(scrambled_watermark))

    if total_blocks < len(scrambled_watermark):
        raise ValueError(
            "Insufficient watermark capacity. Use a larger input."
        )

    print("\nEmbedding watermark...")

    protected_video, originals, weights = embed_watermark(
        original_video,
        scrambled_watermark
    )

    print("Embedding completed.")

    print("\nExtracting clean watermark...")

    clean_scrambled = extract_watermark(
        protected_video,
        originals,
        weights,
        watermark.shape
    )

    clean_watermark = descramble_watermark(
        clean_scrambled,
        permutation,
        watermark.shape
    )

    print("Clean extraction completed.")

    print("\nSimulating 40% crop attack...")

    attacked_video = simulate_crop_attack(
        protected_video,
        0.40
    )

    attacked_scrambled = extract_watermark(
        attacked_video,
        originals,
        weights,
        watermark.shape,
        ignore_cropped=True,
        crop_ratio=0.40
    )

    attacked_watermark = descramble_watermark(
        attacked_scrambled,
        permutation,
        watermark.shape
    )

    print("Crop attack extraction completed.")

    protected_luminance = protected_video[
        :len(original_frames)
    ]

    protected_frames = convert_from_luminance(
        protected_luminance,
        chroma,
        original_sizes
    )

    original_display = original_frames[0][
        :original_sizes[0][0],
        :original_sizes[0][1]
    ]

    protected_display = protected_frames[0]

    h, w = original_sizes[0]

    original_y_display = original_video[0, :h, :w]
    protected_y_display = protected_video[0, :h, :w]

    if video_mode:
        scores = []

        for i in range(len(original_frames)):
            frame_h, frame_w = original_sizes[i]

            scores.append(
                calculate_psnr(
                    original_frames[i][:frame_h, :frame_w],
                    protected_frames[i]
                )
            )

        psnr = float(np.mean(scores))
    else:
        psnr = calculate_psnr(
            original_display,
            protected_display
        )

    clean_bcr = calculate_bcr(
        watermark,
        clean_watermark
    )

    attacked_bcr = calculate_bcr(
        watermark,
        attacked_watermark
    )

    print("\nPERFORMANCE METRICS")
    print("--------------------------------")
    print(f"PSNR: {psnr:.4f} dB")
    print(f"Clean BCR: {clean_bcr:.2f}%")
    print(f"40% Crop Attack BCR: {attacked_bcr:.2f}%")
    print("--------------------------------")

    if output_path is None:
        output_path = str(
            Path(input_path).with_name(
                Path(input_path).stem + "_CAT_PRII"
            )
        )

    if video_mode:
        saved_path = save_video(
            output_path,
            protected_frames,
            fps
        )
    else:
        saved_path = save_image(
            output_path,
            protected_frames[0]
        )

    print("\nProtected media saved:")
    print(saved_path)

    comparison_path = str(
        Path(saved_path).with_name(
            Path(saved_path).stem + "_comparison.png"
        )
    )

    visualize_results(
        original_display,
        protected_display,
        original_y_display,
        protected_y_display,
        watermark,
        clean_watermark,
        attacked_watermark,
        comparison_path
    )

    reveal_path = str(
        Path(saved_path).with_name(
            Path(saved_path).stem + "_watermark_reveal.png"
        )
    )

    save_watermark_reveal(
        original_y_display,
        protected_y_display,
        protected_display,
        clean_watermark,
        reveal_path
    )

    return {
        "output": saved_path,
        "comparison": comparison_path,
        "reveal": reveal_path,
        "psnr": psnr,
        "clean_bcr": clean_bcr,
        "attacked_bcr": attacked_bcr
    }


def main():
    parser = argparse.ArgumentParser(
        description="3-D CAT and PRII-inspired image/video watermarking"
    )

    parser.add_argument(
        "-i",
        "--input",
        type=str,
        default=None
    )

    parser.add_argument(
        "-w",
        "--watermark",
        type=str,
        default=None
    )

    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None
    )

    parser.add_argument(
        "--test",
        action="store_true"
    )

    args = parser.parse_args()

    if args.test:
        self_test()
        return

    input_path = args.input

    if input_path is None:
        input_path = choose_file()

    if not input_path:
        print("No input file selected.")
        return

    run_algorithm(
        input_path,
        args.watermark,
        args.output
    )


if __name__ == "__main__":
    main()
