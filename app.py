"""
Animal Vision – AI Animal Classifier
====================================
A beginner-friendly Streamlit web app that identifies animals in photos using
a pretrained MobileNetV2 network (ImageNet weights, Keras / TensorFlow).

How it works (short version)
----------------------------
1. The user uploads a JPG / PNG / WEBP image.
2. The image is validated, rotated using EXIF data, converted to RGB and
   resized to 224 x 224 pixels.
3. MobileNetV2 returns a probability for each of the 1000 ImageNet classes.
4. ImageNet classes 0-397 are animals (except two extinct ones, see below),
   so we use that list as our "supported animal" allowlist.
5. A configurable confidence threshold decides whether the answer is shown
   as a confident identification or as "unable to identify".

Nothing in this file is hard-coded or random: every label and percentage
shown to the user comes directly from the neural network.
"""

import csv
import hashlib
import html
import io
import logging
import os
from collections import Counter
from dataclasses import dataclass
from datetime import datetime

# Make TensorFlow less chatty in the terminal (must be set BEFORE importing TF).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

# ---------------------------------------------------------------------------
# Logging: technical details go to the terminal, friendly text goes to the UI
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("animal_vision")

# ---------------------------------------------------------------------------
# Configuration (change these values to tune the app)
# ---------------------------------------------------------------------------
APP_TITLE = "Animal Vision – AI Animal Classifier"
APP_SUBTITLE = "Discover the animal behind every image using Machine Learning."

ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png", "webp"]
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}  # real format detected from file content
EXTENSION_TO_FORMAT = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG", "webp": "WEBP"}

MAX_FILE_MB = 10                      # reject uploads larger than this
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024
MAX_PIXELS = 40_000_000               # reject images with more pixels than this (width x height)
MIN_SIDE = 32                         # reject images smaller than this (pixels) on any side
LOW_RES_SIDE = 128                    # warn if the smaller side is below this
MAX_STORED_SIDE = 1600                # keep at most this many pixels on the long side in memory
EXTREME_ASPECT_RATIO = 2.0            # above this ratio the image is padded instead of squashed

INPUT_SIZE = (224, 224)               # MobileNetV2 input size
DEFAULT_CONFIDENCE_THRESHOLD = 0.35   # fraction (0.35 = 35 %); users can change it in the sidebar

# Pillow protects against "decompression bomb" images. Anything above this
# many pixels raises an error instead of eating all memory.
Image.MAX_IMAGE_PIXELS = MAX_PIXELS * 2

# ---------------------------------------------------------------------------
# Animal allowlist
# ---------------------------------------------------------------------------
# ImageNet-1k class indices 0-397 are animals. Two of them are NOT living
# animals we want to claim: 51 (triceratops, a dinosaur) and 69 (trilobite,
# a fossil). They are excluded. The ranges below also give each class a
# human-friendly category that is used for the "animal information" card.
CATEGORY_RANGES = [
    (0, 1, "Fish"),
    (2, 6, "Sharks & Rays"),
    (7, 24, "Birds"),
    (25, 32, "Amphibians"),
    (33, 50, "Reptiles"),
    (52, 68, "Reptiles"),
    (70, 79, "Arachnids & Myriapods"),
    (80, 100, "Birds"),
    (101, 101, "Elephants"),
    (102, 106, "Mammals"),
    (107, 117, "Other Invertebrates"),
    (118, 126, "Crustaceans"),
    (127, 146, "Birds"),
    (147, 150, "Marine Mammals"),
    (151, 268, "Dogs"),
    (269, 275, "Wild Canines"),
    (276, 276, "Mammals"),
    (277, 280, "Wild Canines"),
    (281, 285, "Cats"),
    (286, 293, "Wild Cats"),
    (294, 297, "Bears"),
    (298, 299, "Mammals"),
    (300, 326, "Insects"),
    (327, 329, "Other Invertebrates"),
    (330, 338, "Rabbits & Rodents"),
    (339, 355, "Hoofed Mammals"),
    (356, 364, "Mammals"),
    (365, 384, "Primates"),
    (385, 386, "Elephants"),
    (387, 388, "Pandas"),
    (389, 397, "Fish"),
]

CLASS_CATEGORY = {}  # ImageNet index -> category name (only for supported animals)
for _start, _end, _category in CATEGORY_RANGES:
    for _index in range(_start, _end + 1):
        CLASS_CATEGORY[_index] = _category

ANIMAL_MASK = np.zeros(1000, dtype=bool)  # True for every supported animal class
ANIMAL_MASK[list(CLASS_CATEGORY.keys())] = True
CATEGORY_COUNTS = Counter(CLASS_CATEGORY.values())

# category -> (emoji, example classes, short general information)
CATEGORY_INFO = {
    "Dogs": ("🐕", "Golden retriever, Beagle, Siberian husky",
             "Domestic dogs were bred from wolves over thousands of years. ImageNet splits dogs into "
             "many breed classes, so similar-looking breeds are sometimes confused."),
    "Wild Canines": ("🐺", "Timber wolf, Red fox, Coyote",
                     "Wolves, foxes, coyotes and their relatives are wild members of the dog family "
                     "(Canidae) and live on most continents."),
    "Cats": ("🐈", "Tabby, Persian, Siamese",
             "Domestic cats are small carnivorous mammals that have lived alongside people for thousands "
             "of years and are kept as pets worldwide."),
    "Wild Cats": ("🦁", "Lion, Tiger, Leopard, Cheetah",
                  "Wild cats are skilled predators. Most are solitary hunters; lions are the social "
                  "exception and live in groups called prides."),
    "Bears": ("🐻", "Brown bear, Ice bear, Sloth bear",
              "Bears (family Ursidae) are large, powerful mammals. Most species are omnivores and eat "
              "both plants and animals."),
    "Pandas": ("🐼", "Giant panda, Lesser panda",
               "Giant pandas feed almost entirely on bamboo and live in mountain forests of central China. "
               "Lesser (red) pandas are a separate, smaller species."),
    "Elephants": ("🐘", "Indian elephant, African elephant, Tusker",
                  "Elephants are the largest living land animals. They are highly social and live in "
                  "family herds."),
    "Primates": ("🐒", "Chimpanzee, Gorilla, Orangutan, Baboon",
                 "Primates include monkeys, apes and lemurs. They are intelligent animals, and many of "
                 "them live in trees."),
    "Birds": ("🦜", "Macaw, Bald eagle, King penguin, Flamingo",
              "Birds are feathered, egg-laying vertebrates. Most can fly, but some, such as ostriches and "
              "penguins, cannot."),
    "Reptiles": ("🐍", "Snakes, Lizards, Turtles, Alligators",
                 "Reptiles are cold-blooded (ectothermic) vertebrates with scaly skin. They rely on their "
                 "surroundings to regulate body temperature."),
    "Amphibians": ("🐸", "Tree frog, Bullfrog, Newt",
                   "Amphibians such as frogs, newts and salamanders typically start life in water and can "
                   "absorb some oxygen through their skin."),
    "Fish": ("🐟", "Goldfish, Lionfish, Sturgeon, Puffer",
             "Fish are gill-breathing aquatic vertebrates. They are the most diverse group of vertebrates."),
    "Sharks & Rays": ("🦈", "Great white shark, Hammerhead, Stingray",
                      "Sharks and rays are cartilaginous fish: their skeletons are made of cartilage "
                      "rather than bone."),
    "Marine Mammals": ("🐋", "Grey whale, Killer whale, Sea lion",
                       "Marine mammals breathe air and nurse their young with milk, but spend most of "
                       "their lives in the water."),
    "Insects": ("🦋", "Bee, Ladybug, Monarch butterfly, Dragonfly",
                "Insects are six-legged invertebrates and the most numerous group of animals on Earth."),
    "Arachnids & Myriapods": ("🕷️", "Spiders, Scorpion, Tick, Centipede",
                              "Arachnids (spiders, scorpions, ticks) have eight legs. Centipedes belong "
                              "to a different group called myriapods."),
    "Crustaceans": ("🦀", "Crabs, Lobster, Crayfish",
                    "Crustaceans are mostly aquatic arthropods with a hard outer shell."),
    "Other Invertebrates": ("🪼", "Jellyfish, Snail, Starfish",
                            "Invertebrates are animals without a backbone, such as jellyfish, snails, "
                            "slugs, starfish and sea urchins."),
    "Rabbits & Rodents": ("🐇", "Wood rabbit, Hare, Hamster, Beaver",
                          "Rabbits, hares and rodents are small mammals; many have front teeth that keep "
                          "growing throughout their lives."),
    "Hoofed Mammals": ("🦓", "Zebra, Bison, Ibex, Gazelle, Camel",
                       "This group covers horses, zebras, wild boars, hippos, cattle-like animals, "
                       "antelope, sheep-like animals and camels."),
    "Mammals": ("🦘", "Koala, Platypus, Meerkat, Otter, Sloth",
                "Mammals are warm-blooded vertebrates that nurse their young with milk. This group holds "
                "marsupials, hyenas, mongooses, sloths and other ImageNet animals."),
}

DISCLAIMER = (
    "Predictions are estimates made by a neural network, not guaranteed identifications. "
    "The confidence value is the model's own probability score for its answer; it is not the same "
    "as accuracy, and the model can be confidently wrong."
)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
class ImageValidationError(Exception):
    """Raised when an uploaded file cannot be used. The message is safe to show to users."""


@dataclass
class Prediction:
    index: int
    label: str
    probability: float  # 0.0 - 1.0

    @property
    def category(self):
        return CLASS_CATEGORY.get(self.index)

    @property
    def is_animal(self):
        return self.index in CLASS_CATEGORY


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def format_size(num_bytes):
    """Turn a byte count into a readable string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def pretty_label(raw_label):
    """'Egyptian_cat' -> 'Egyptian cat'."""
    text = raw_label.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


# ---------------------------------------------------------------------------
# Image handling
# ---------------------------------------------------------------------------
def convert_to_rgb(img):
    """Convert any Pillow image mode to a plain 3-channel RGB image.

    * Transparent pixels are placed on a white background (otherwise they
      would become black and confuse the model).
    * 16-bit grayscale images are scaled down to 8 bit.
    * Grayscale / palette / CMYK images are converted normally.
    """
    has_alpha = img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info)
    if has_alpha:
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")

    if img.mode in ("I", "I;16", "I;16L", "I;16B"):
        try:
            data = np.asarray(img, dtype=np.float32)
            scale = 65535.0 if data.max() > 255 else 255.0
            data = np.clip(data / scale * 255.0, 0, 255).astype(np.uint8)
            return Image.fromarray(data).convert("RGB")
        except Exception:  # fall back to Pillow's own conversion
            return img.convert("L").convert("RGB")

    return img.convert("RGB")


def load_and_prepare_image(data, filename):
    """Validate the uploaded bytes and return (rgb_image, metadata, notes).

    Raises ImageValidationError with a user-friendly message when the file
    is empty, corrupted, not a real image, an unsupported format, too small
    or too large.
    """
    notes = []

    if not data:
        raise ImageValidationError("The uploaded file is empty. Please choose a valid image.")

    # Step 1 - integrity check. verify() reads the file structure without decoding all pixels.
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        img = Image.open(io.BytesIO(data))  # re-open: verify() makes the first object unusable
    except Image.DecompressionBombError:
        raise ImageValidationError("This image has too many pixels and was rejected for safety. "
                                   "Please upload a smaller image.")
    except UnidentifiedImageError:
        raise ImageValidationError("This file is not a readable image. It may be corrupted, or it may not "
                                   "be a real image even though its name ends in .jpg, .png or .webp.")
    except (OSError, SyntaxError, ValueError):
        raise ImageValidationError("This image appears to be corrupted and could not be read.")

    # Step 2 - check the REAL format (from file content), not just the extension.
    real_format = img.format
    if real_format not in ALLOWED_FORMATS:
        raise ImageValidationError(f"Unsupported image format ({real_format or 'unknown'}). "
                                   "Please upload a JPG, PNG or WEBP image.")

    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    expected_format = EXTENSION_TO_FORMAT.get(extension)
    if expected_format and expected_format != real_format:
        notes.append(f"The file name ends in .{extension} but the content is really {real_format}. "
                     "It was opened using its real format.")

    # Step 3 - dimension limits (width / height are known without decoding the pixels).
    width, height = img.size
    if min(width, height) < MIN_SIDE:
        raise ImageValidationError(f"The image is too small ({width} x {height} px). "
                                   f"Each side must be at least {MIN_SIDE} pixels.")
    if width * height > MAX_PIXELS:
        raise ImageValidationError(f"The image is too large ({width} x {height} px). "
                                   f"Please use an image with fewer than {MAX_PIXELS // 1_000_000} "
                                   "million pixels.")

    # Step 4 - animated images: only the first frame is analysed.
    if getattr(img, "n_frames", 1) > 1:
        notes.append("This is an animated image. Only the first frame was analysed.")
        img.seek(0)

    # Step 5 - decode pixels. For JPEG, draft mode decodes at reduced size (saves memory/time).
    try:
        if real_format == "JPEG":
            img.draft("RGB", (MAX_STORED_SIDE, MAX_STORED_SIDE))
        img.load()
    except Image.DecompressionBombError:
        raise ImageValidationError("This image has too many pixels and was rejected for safety.")
    except (OSError, SyntaxError, ValueError):
        raise ImageValidationError("This image appears to be corrupted (the picture data is incomplete).")

    # Step 6 - fix rotation stored in EXIF metadata (phone photos are often "sideways" internally).
    img = ImageOps.exif_transpose(img)

    # Step 7 - convert to RGB (handles grayscale, transparency, palette, CMYK, 16-bit).
    rgb = convert_to_rgb(img)

    # Keep memory use small: the model only needs 224 x 224 pixels anyway.
    rgb.thumbnail((MAX_STORED_SIDE, MAX_STORED_SIDE), Image.Resampling.LANCZOS)

    metadata = {
        "format": real_format,
        "original_size": (width, height),
        "file_size": len(data),
    }
    return rgb, metadata, notes


def assess_image_quality(img, original_size):
    """Simple heuristics that warn about hard-to-classify images (not part of the ML model)."""
    messages = []
    width, height = original_size

    if min(width, height) < LOW_RES_SIDE:
        messages.append("The image has a low resolution, so details are limited and results may be less reliable.")
    if max(width, height) / max(min(width, height), 1) > EXTREME_ASPECT_RATIO:
        messages.append("The image has unusual proportions. It was padded (not stretched) before analysis.")

    thumb = ImageOps.contain(img, (256, 256))
    gray = np.asarray(thumb.convert("L"), dtype=np.float32)

    brightness = float(gray.mean())
    if brightness < 45:
        messages.append("The image is very dark. A brighter photo should give better results.")
    elif brightness > 215:
        messages.append("The image is very bright / washed out. A photo with better exposure should work better.")

    # Blur check: variance of a Laplacian filter. Sharp images have strong edges (high variance).
    if gray.shape[0] >= 3 and gray.shape[1] >= 3:
        laplacian = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
                     - 4.0 * gray[1:-1, 1:-1])
        if float(laplacian.var()) < 40.0:
            messages.append("The image may be blurry or have very little detail (this is a rough estimate).")

    return messages


def build_model_input(img_rgb, preprocess_input):
    """Turn a Pillow RGB image into the (1, 224, 224, 3) array MobileNetV2 expects."""
    width, height = img_rgb.size
    ratio = max(width, height) / max(min(width, height), 1)

    if ratio > EXTREME_ASPECT_RATIO:
        # Very wide / tall images: shrink to fit and pad with neutral grey instead of distorting.
        fitted = ImageOps.contain(img_rgb, INPUT_SIZE, Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", INPUT_SIZE, (128, 128, 128))
        canvas.paste(fitted, ((INPUT_SIZE[0] - fitted.width) // 2, (INPUT_SIZE[1] - fitted.height) // 2))
        resized = canvas
    else:
        resized = img_rgb.resize(INPUT_SIZE, Image.Resampling.BILINEAR)

    array = np.asarray(resized, dtype=np.float32).copy()
    # MobileNetV2 preprocessing: scales pixel values from [0, 255] to [-1, 1].
    array = preprocess_input(array)
    return np.expand_dims(array, axis=0)  # add the "batch" dimension


# ---------------------------------------------------------------------------
# Model loading and prediction
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_classifier():
    """Load MobileNetV2 (ImageNet weights) once and reuse it for every prediction.

    st.cache_resource keeps the model in memory. If loading fails, the exception
    is NOT cached, so the user can simply press "Analyze" again to retry.
    TensorFlow is imported here (not at the top) so the page opens quickly.
    """
    # Transfer learning: the weights were trained on ImageNet (1.28 million images,
    # 1000 classes). They are downloaded automatically on first use (~14 MB).
    from tensorflow.keras.applications.mobilenet_v2 import (
        MobileNetV2,
        decode_predictions,
        preprocess_input,
    )

    logger.info("Loading MobileNetV2 with ImageNet weights ...")
    model = MobileNetV2(weights="imagenet", input_shape=(224, 224, 3))

    # Official class names: feeding a one-hot vector for class i into decode_predictions
    # returns the real ImageNet label of class i (so we never type labels by hand).
    decoded = decode_predictions(np.eye(1000, dtype=np.float32), top=1)
    labels = [pretty_label(item[0][1]) for item in decoded]

    # Warm-up call so the first user prediction is fast.
    model(np.zeros((1, 224, 224, 3), dtype=np.float32), training=False)
    logger.info("Model ready.")
    return {"model": model, "preprocess": preprocess_input, "labels": labels}


def predict(bundle, img_rgb):
    """Run the model and return the top-5 predictions plus the total animal probability."""
    batch = build_model_input(img_rgb, bundle["preprocess"])
    probabilities = np.asarray(bundle["model"](batch, training=False))[0].astype(np.float64)

    top_indices = np.argsort(probabilities)[::-1][:5]  # highest probability first
    top5 = [Prediction(int(i), bundle["labels"][int(i)], float(probabilities[i])) for i in top_indices]

    # Sum of probabilities over all animal classes: "how much of the model's belief is 'some animal'".
    animal_probability = float(probabilities[ANIMAL_MASK].sum())
    return {"top5": top5, "animal_probability": animal_probability}


def decide_status(top1, animal_probability, threshold):
    """Turn the raw model output into a clear status for the user."""
    if top1.is_animal and top1.probability >= threshold:
        return {"key": "success", "title": "Supported animal identified",
                "message": "The model is reasonably confident about this prediction."}
    if (not top1.is_animal) and top1.probability >= threshold:
        return {"key": "warning", "title": "Probably not a supported animal",
                "message": "The image does not appear to contain a supported animal. "
                           "The model's strongest match is a non-animal ImageNet class."}
    return {"key": "uncertain", "title": "Not confident enough",
            "message": "Unable to identify this image confidently. Please try another clear animal image."}


def animal_likelihood_text(animal_probability):
    if animal_probability >= 0.5:
        return "Likely yes"
    if animal_probability <= 0.2:
        return "Likely no"
    return "Unsure"


# ---------------------------------------------------------------------------
# Report downloads
# ---------------------------------------------------------------------------
def build_txt_report(result, prepared, threshold, status):
    top1 = result["top5"][0]
    lines = [
        "ANIMAL VISION - PREDICTION REPORT",
        "=" * 36,
        f"Generated      : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"File name      : {prepared['filename']}",
        f"File size      : {format_size(prepared['meta']['file_size'])}",
        f"Image size     : {prepared['meta']['original_size'][0]} x {prepared['meta']['original_size'][1]} px",
        "Model          : MobileNetV2 (ImageNet pretrained weights)",
        f"Threshold      : {threshold * 100:.0f}%",
        "",
        f"Status         : {status['title']}",
        f"Message        : {status['message']}",
        f"Top label      : {top1.label}",
        f"Confidence     : {top1.probability * 100:.2f}%",
        f"Category       : {top1.category or 'Non-animal / unsupported class'}",
        f"Animal-class probability (sum): {result['animal_probability'] * 100:.2f}%",
        "",
        "Top 5 predictions:",
    ]
    for rank, pred in enumerate(result["top5"], start=1):
        kind = pred.category or "non-animal class"
        lines.append(f"  {rank}. {pred.label:<32} {pred.probability * 100:6.2f}%   [{kind}]")
    lines += ["", "Disclaimer:", DISCLAIMER, ""]
    return "\n".join(lines)


def build_csv_report(result, status):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["rank", "label", "confidence_percent", "category", "supported_animal_class",
                     "accepted_as_prediction"])
    for rank, pred in enumerate(result["top5"], start=1):
        accepted = (rank == 1 and status["key"] == "success")
        writer.writerow([rank, pred.label, f"{pred.probability * 100:.2f}", pred.category or "",
                         "yes" if pred.is_animal else "no", "yes" if accepted else "no"])
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
CSS = """
<style>
.stApp { background: #F7F4EC; color: #2F3E34; }
.block-container { padding-top: 1.6rem; max-width: 1180px; }
footer { visibility: hidden; }
[data-testid="stSidebar"] { background: #EFE9D8; }
h1, h2, h3, h4, p, li, label, .stMarkdown { color: #2F3E34; }

.hero { background: linear-gradient(135deg, #FFFFFF 0%, #EEF3E8 100%); border: 1px solid #E3DDC8;
        border-radius: 22px; padding: 30px 34px; margin-bottom: 18px;
        box-shadow: 0 4px 18px rgba(80, 100, 70, 0.08); }
.hero h1 { margin: 0 0 6px 0; font-size: 2.1rem; letter-spacing: -0.5px; color: #2F4A36; }
.hero p { margin: 0; font-size: 1.08rem; color: #5C6B5F; }

.card { background: #FFFFFF; border: 1px solid #E8E2CF; border-radius: 18px; padding: 20px 22px;
        margin-bottom: 14px; box-shadow: 0 2px 10px rgba(80, 100, 70, 0.06); }
.card h3, .card h4 { margin-top: 0; color: #2F4A36; }
.card p { margin-bottom: 0.4rem; }
.muted { color: #6B7A6E; font-size: 0.92rem; }

.chip-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(215px, 1fr)); gap: 12px; }
.chip { background: #FFFFFF; border: 1px solid #E3DDC8; border-radius: 16px; padding: 14px 16px; }
.chip .emoji { font-size: 1.5rem; }
.chip .name { font-weight: 650; color: #2F4A36; }
.chip .count { font-size: 0.8rem; color: #8A957C; }
.chip .examples { font-size: 0.85rem; color: #6B7A6E; margin-top: 4px; }

.badge { display: inline-block; padding: 5px 14px; border-radius: 999px; font-weight: 650; font-size: 0.9rem; }
.badge-success { background: #DCEBD6; color: #2F5A34; }
.badge-warning { background: #F6E7C8; color: #7A5A12; }
.badge-uncertain { background: #ECE6D6; color: #5E5846; }
.category-tag { display: inline-block; background: #EFE7D2; color: #5E5846; padding: 3px 12px;
                border-radius: 999px; font-size: 0.85rem; margin-left: 6px; }

.result-name { font-size: 2rem; font-weight: 750; color: #2F4A36; margin: 8px 0 0 0; line-height: 1.2; }
.result-conf { font-size: 1.15rem; color: #5C6B5F; margin: 2px 0 10px 0; }

.bar-row { margin-bottom: 12px; }
.bar-head { display: flex; justify-content: space-between; font-size: 0.93rem; margin-bottom: 4px; }
.bar-head em { color: #8A957C; font-style: normal; font-size: 0.8rem; }
.bar-track { background: #EFEBDD; border-radius: 999px; height: 11px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 999px; }
.bar-animal { background: linear-gradient(90deg, #9DBB95, #6B9A72); }
.bar-other { background: linear-gradient(90deg, #DCCBA3, #C9B27F); }

.file-meta { display: grid; grid-template-columns: auto 1fr; gap: 3px 14px; font-size: 0.9rem; }
.file-meta span:nth-child(odd) { color: #8A957C; }

.stButton > button, .stDownloadButton > button { border-radius: 12px; border: 1px solid #CFD8C4;
        background: #FFFFFF; color: #2F4A36; font-weight: 600; padding: 0.5rem 1.2rem; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: #6B9A72; color: #2F5A34; }
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {
        background: #6B9A72; color: #FFFFFF; border: 1px solid #6B9A72; }
.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
        background: #5A8761; color: #FFFFFF; }
[data-testid="stFileUploader"] section { background: #FBF9F2; border: 2px dashed #B9C9AE; border-radius: 16px; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { border-radius: 12px 12px 0 0; padding: 8px 18px; }
</style>
"""


def card(inner_html):
    """Wrap HTML in a white rounded card. (No blank lines, otherwise Markdown breaks the HTML.)"""
    return f'<div class="card">{inner_html}</div>'


# ---------------------------------------------------------------------------
# UI sections
# ---------------------------------------------------------------------------
def render_header():
    st.markdown(
        f'<div class="hero"><h1>🐾 Animal Vision – AI Animal Classifier</h1><p>{APP_SUBTITLE}</p></div>',
        unsafe_allow_html=True,
    )


def render_sidebar():
    """Sidebar: confidence threshold, tips and limits. Returns the threshold as a fraction."""
    with st.sidebar:
        st.markdown("## 🐾 Animal Vision")
        percent = st.slider(
            "Confidence threshold (%)", min_value=10, max_value=90,
            value=int(DEFAULT_CONFIDENCE_THRESHOLD * 100), step=5,
            help="A prediction is only accepted when the model's top probability reaches this value. "
                 "Higher = stricter, lower = more permissive.",
        )
        st.caption("Predictions below this value are shown as 'Not confident enough'.")
        st.markdown("### 📸 Tips for best results")
        st.markdown(
            "- Use one clear, well-lit animal.\n"
            "- Make the animal fill a good part of the frame.\n"
            "- Avoid heavy blur, filters and very dark photos.\n"
            "- Try a photo of a **dog, cat, lion, elephant, parrot or zebra** as a first test."
        )
        st.markdown("### 📏 Upload limits")
        st.markdown(
            f"- Formats: JPG, JPEG, PNG, WEBP\n"
            f"- Max file size: {MAX_FILE_MB} MB\n"
            f"- Max resolution: {MAX_PIXELS // 1_000_000} megapixels\n"
            f"- Min side: {MIN_SIDE} px"
        )
    return percent / 100.0


def render_home():
    st.markdown(card(
        "<h3>Welcome 👋</h3>"
        "<p>Animal Vision looks at a photo and tells you which animal the pretrained deep-learning "
        "model <b>thinks</b> it contains. It uses <b>MobileNetV2</b> trained on the ImageNet dataset, so "
        "no training and no dataset download are needed.</p>"
        "<p class='muted'>Open the <b>Classify</b> tab, upload a picture and press <b>Analyze Image</b>.</p>"
    ), unsafe_allow_html=True)

    st.markdown("#### How image classification works")
    steps = [
        ("1️⃣ Upload", "You choose a JPG, PNG or WEBP photo."),
        ("2️⃣ Prepare", "The image is checked, rotated correctly, converted to RGB and resized to 224 × 224."),
        ("3️⃣ Predict", "MobileNetV2 gives a probability for each of 1000 ImageNet classes."),
        ("4️⃣ Explain", "The top 5 results are filtered with an animal allowlist and a confidence threshold."),
    ]
    columns = st.columns(4)
    for column, (title, text) in zip(columns, steps):
        with column:
            st.markdown(card(f"<h4>{title}</h4><p class='muted'>{text}</p>"), unsafe_allow_html=True)

    st.markdown(f"#### Supported animal categories ({sum(CATEGORY_COUNTS.values())} ImageNet animal classes)")
    chips = []
    for name, (emoji, examples, _info) in CATEGORY_INFO.items():
        chips.append(
            f'<div class="chip"><span class="emoji">{emoji}</span> <span class="name">{html.escape(name)}</span>'
            f'<div class="count">{CATEGORY_COUNTS.get(name, 0)} classes</div>'
            f'<div class="examples">{html.escape(examples)}</div></div>'
        )
    st.markdown('<div class="chip-grid">' + "".join(chips) + "</div>", unsafe_allow_html=True)

    st.info(
        "**Honest note:** the model only knows the 1000 ImageNet classes. Some animals have no class of their "
        "own (for example **deer, goats and dolphins**), and some are only covered through related classes "
        "(for example *ox* for cattle, *ram* and *bighorn* for sheep, *killer whale* for orcas). "
        "Not every species can be recognised."
    )


def process_upload(uploaded):
    """Validate the uploaded file. Returns a 'prepared' dict or None (an error is shown to the user)."""
    # Cheap checks first, before reading the whole file into memory.
    if uploaded.size == 0:
        _clear_analysis_state()
        st.error("The uploaded file is empty. Please choose a valid image.")
        return None
    if uploaded.size > MAX_FILE_BYTES:
        _clear_analysis_state()
        st.error(f"This file is {format_size(uploaded.size)}. The maximum allowed size is {MAX_FILE_MB} MB.")
        return None

    extension = uploaded.name.rsplit(".", 1)[-1].lower() if "." in uploaded.name else ""
    if extension not in ALLOWED_EXTENSIONS:
        _clear_analysis_state()
        st.error("Unsupported file type. Please upload a JPG, JPEG, PNG or WEBP image.")
        return None

    data = uploaded.getvalue()
    file_id = hashlib.sha256(data).hexdigest()

    cached = st.session_state.get("prepared")
    if cached and cached["file_id"] == file_id:
        return cached  # same file as before: no need to process again

    _clear_analysis_state()  # a new file was selected: forget the old image and result
    try:
        image, meta, notes = load_and_prepare_image(data, uploaded.name)
        quality = assess_image_quality(image, meta["original_size"])
    except ImageValidationError as exc:
        st.error(str(exc))
        return None
    except MemoryError:
        logger.exception("MemoryError while reading image")
        st.error("This image needs too much memory to process. Please upload a smaller image.")
        return None
    except Exception:
        logger.exception("Unexpected error while reading image")
        st.error("Something went wrong while reading this image. Please try a different file.")
        return None

    prepared = {"file_id": file_id, "filename": uploaded.name, "image": image, "meta": meta,
                "notes": notes, "quality": quality}
    st.session_state["prepared"] = prepared
    return prepared


def run_analysis(prepared):
    """Load the model (cached) and run the prediction. Stores the result in session state."""
    try:
        with st.spinner("Loading the AI model… the first run downloads about 14 MB of weights."):
            bundle = load_classifier()
    except ImportError:
        logger.exception("TensorFlow import failed")
        st.error("TensorFlow is not installed correctly. Run `pip install -r requirements.txt` and restart the app.")
        return
    except Exception:
        logger.exception("Model could not be loaded / downloaded")
        st.error("The pretrained model could not be loaded. This is usually caused by a missing internet "
                 "connection while downloading the ImageNet weights. Please check your connection and "
                 "press **Analyze Image** again.")
        return

    try:
        with st.spinner("Analyzing image…"):
            raw = predict(bundle, prepared["image"])
    except MemoryError:
        logger.exception("MemoryError during prediction")
        st.error("Not enough memory to analyze this image. Please try a smaller image.")
        return
    except Exception:
        logger.exception("Prediction failed")
        st.error("The prediction failed unexpectedly. Please try another image.")
        return

    raw["file_id"] = prepared["file_id"]
    st.session_state["result"] = raw


def _clear_analysis_state():
    st.session_state.pop("prepared", None)
    st.session_state.pop("result", None)


def reset_app():
    """Callback for the reset button: clears the image and result and empties the uploader."""
    _clear_analysis_state()
    st.session_state["uploader_key"] += 1


def render_confidence_bars(top5):
    rows = []
    for rank, pred in enumerate(top5, start=1):
        percent = pred.probability * 100
        css_class = "bar-animal" if pred.is_animal else "bar-other"
        kind = "animal" if pred.is_animal else "non-animal class"
        rows.append(
            f'<div class="bar-row"><div class="bar-head"><span>{rank}. {html.escape(pred.label)} '
            f'<em>({kind})</em></span><strong>{percent:.1f}%</strong></div>'
            f'<div class="bar-track"><div class="bar-fill {css_class}" style="width:{max(percent, 0.6):.1f}%">'
            f'</div></div></div>'
        )
    st.markdown(card("<h4>Top 5 predictions</h4>" + "".join(rows)), unsafe_allow_html=True)


def render_results(result, prepared, threshold):
    top1 = result["top5"][0]
    status = decide_status(top1, result["animal_probability"], threshold)

    heading = "Predicted animal" if status["key"] == "success" else "Model's closest match (not accepted)"
    category_tag = f'<span class="category-tag">{html.escape(top1.category)}</span>' if top1.category else ""
    st.markdown(card(
        f'<span class="badge badge-{status["key"]}">{html.escape(status["title"])}</span>{category_tag}'
        f'<p class="muted" style="margin-top:12px">{heading}</p>'
        f'<p class="result-name">{html.escape(top1.label)}</p>'
        f'<p class="result-conf">Confidence: <b>{top1.probability * 100:.1f}%</b> '
        f'(threshold {threshold * 100:.0f}%)</p>'
        f'<p>{html.escape(status["message"])}</p>'
    ), unsafe_allow_html=True)

    if status["key"] != "success":
        st.caption("Note: ImageNet has no 'person' class, so photos of people, faces or objects can produce "
                   "unrelated labels. This is a limitation of the model.")

    st.markdown(card(
        "<h4>Does the image appear to contain a supported animal?</h4>"
        f"<p><b>{animal_likelihood_text(result['animal_probability'])}</b> "
        f"<span class='muted'>(total probability on animal classes: "
        f"{result['animal_probability'] * 100:.1f}%)</span></p>"
    ), unsafe_allow_html=True)

    render_confidence_bars(result["top5"])

    if status["key"] == "success" and top1.category in CATEGORY_INFO:
        emoji, _examples, info = CATEGORY_INFO[top1.category]
        st.markdown(card(
            f"<h4>{emoji} About this animal group: {html.escape(top1.category)}</h4>"
            f"<p>{html.escape(info)}</p>"
            "<p class='muted'>This is general information about the animal group, not about this exact photo.</p>"
        ), unsafe_allow_html=True)

    st.markdown("##### Download prediction report")
    col_txt, col_csv = st.columns(2)
    with col_txt:
        st.download_button("⬇️ Download TXT report", data=build_txt_report(result, prepared, threshold, status),
                           file_name="animal_vision_report.txt", mime="text/plain")
    with col_csv:
        st.download_button("⬇️ Download CSV report", data=build_csv_report(result, status),
                           file_name="animal_vision_report.csv", mime="text/csv")
    st.caption(DISCLAIMER)


def render_classifier(threshold):
    left, right = st.columns(2, gap="large")
    prepared = None

    with left:
        st.markdown("### 1 · Upload an image")
        uploaded = st.file_uploader(
            "Drag and drop an animal image here, or browse",
            type=ALLOWED_EXTENSIONS,
            key=f"uploader_{st.session_state['uploader_key']}",
            help=f"JPG, JPEG, PNG or WEBP – up to {MAX_FILE_MB} MB.",
        )

        if uploaded is not None:
            prepared = process_upload(uploaded)
        else:
            _clear_analysis_state()  # file removed: free memory and hide old results

        if prepared is not None:
            preview = prepared["image"].copy()
            preview.thumbnail((640, 640))
            st.image(preview, width=min(preview.width, 440))

            meta = prepared["meta"]
            st.markdown(card(
                '<div class="file-meta">'
                f'<span>File name</span><span>{html.escape(prepared["filename"])}</span>'
                f'<span>File size</span><span>{format_size(meta["file_size"])}</span>'
                f'<span>Dimensions</span><span>{meta["original_size"][0]} × {meta["original_size"][1]} px</span>'
                f'<span>Format</span><span>{meta["format"]}</span></div>'
            ), unsafe_allow_html=True)

            for note in prepared["notes"]:
                st.info(note)
            for warning in prepared["quality"]:
                st.warning(warning)

        analyze_col, reset_col = st.columns(2)
        with analyze_col:
            analyze = st.button("🔍 Analyze Image", type="primary", disabled=prepared is None)
        with reset_col:
            st.button("↺ Upload Another Image", on_click=reset_app)

        if analyze and prepared is not None:
            run_analysis(prepared)

        with st.expander("📖 Example instructions"):
            st.markdown(
                "1. Click **Browse files** (or drag a picture into the box).\n"
                "2. Check the preview, then press **Analyze Image**.\n"
                "3. Read the prediction, the confidence and the top 5 list.\n"
                "4. Download the report if you like, or press **Upload Another Image**.\n\n"
                "*Photos with a single, clearly visible animal work best. Images with several animals "
                "or an animal far in the background may return only one of them – or a non-animal label.*"
            )

    with right:
        st.markdown("### 2 · Prediction results")
        result = st.session_state.get("result")
        if result is not None and prepared is not None and result["file_id"] == prepared["file_id"]:
            render_results(result, prepared, threshold)
        else:
            st.markdown(card(
                "<h4>Waiting for an image</h4>"
                "<p class='muted'>Upload a photo on the left and press <b>Analyze Image</b>. "
                "Your results will appear here.</p>"
            ), unsafe_allow_html=True)


def render_how_it_works():
    st.markdown(card(
        "<h3>How It Works</h3>"
        "<p>The app follows the same 14 steps for every image:</p>"
        "<ol>"
        "<li>Accept the uploaded image.</li>"
        "<li>Validate file type, size and dimensions.</li>"
        "<li>Check that the image is really readable (not corrupted, not a disguised file).</li>"
        "<li>Correct rotation using EXIF data.</li>"
        "<li>Convert to RGB (transparent areas become white).</li>"
        "<li>Resize to 224 × 224 pixels.</li>"
        "<li>Apply MobileNetV2 preprocessing (pixel values scaled to −1 … 1).</li>"
        "<li>Pass the image through the pretrained network.</li>"
        "<li>Obtain 1000 probabilities (one per ImageNet class).</li>"
        "<li>Decode the official ImageNet class names.</li>"
        "<li>Take the 5 most probable classes.</li>"
        "<li>Check whether the best class is in the animal allowlist (ImageNet classes 0–397 without "
        "the extinct triceratops and trilobite).</li>"
        "<li>Compare the probability with the confidence threshold.</li>"
        "<li>Display the result, the status and the downloadable report.</li>"
        "</ol>"
    ), unsafe_allow_html=True)

    st.markdown(card(
        "<h4>What is MobileNetV2 and transfer learning?</h4>"
        "<p>MobileNetV2 is a compact convolutional neural network designed to run on modest hardware. "
        "It was already trained by researchers on ImageNet (about 1.28 million labelled images in 1000 "
        "classes). Re-using such a trained network instead of training a new one is called "
        "<b>transfer learning</b>. It is fast, accurate for common objects and needs no dataset from you.</p>"
        "<h4>Confidence ≠ accuracy</h4>"
        "<p>The confidence percentage is how strongly the model prefers one class over the others for "
        "<i>this</i> image. It does not guarantee that the answer is correct.</p>"
    ), unsafe_allow_html=True)


def render_about():
    st.markdown(card(
        "<h3>About This Project</h3>"
        "<p><b>Animal Vision</b> is a college mini-project that demonstrates image classification with "
        "transfer learning and a simple web interface.</p>"
        "<p><b>Technologies:</b> Python · TensorFlow / Keras · MobileNetV2 (ImageNet weights) · Streamlit · "
        "Pillow · NumPy</p>"
        "<h4>Limitations</h4>"
        "<ul>"
        "<li>Only the 1000 ImageNet classes are known; many species (and animals such as deer, goats or "
        "dolphins) have no dedicated class.</li>"
        "<li>The model returns one main label per image, even if several animals are visible.</li>"
        "<li>Dog breeds are split into many classes, so the probability is shared between similar breeds.</li>"
        "<li>Photos of people or ordinary objects can produce unrelated labels.</li>"
        "<li>The 'animal information' card describes the animal group in general terms.</li>"
        "</ul>"
        f"<p class='muted'>{html.escape(DISCLAIMER)}</p>"
    ), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🐾", layout="wide")
    if "uploader_key" not in st.session_state:
        st.session_state["uploader_key"] = 0

    st.markdown(CSS, unsafe_allow_html=True)
    threshold = render_sidebar()
    render_header()

    tab_home, tab_classify, tab_how, tab_about = st.tabs(["🏠 Home", "🔍 Classify", "⚙️ How It Works", "ℹ️ About"])
    with tab_home:
        render_home()
    with tab_classify:
        render_classifier(threshold)
    with tab_how:
        render_how_it_works()
    with tab_about:
        render_about()


if __name__ == "__main__":
    main()
