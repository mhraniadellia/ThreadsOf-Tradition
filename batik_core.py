"""Inference and artifact utilities for Threads of Tradition."""
from pathlib import Path
from io import BytesIO
import json
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_NAMES = {"cnn": "Custom CNN", "resnet50": "ResNet50"}
REQUIRED = (
    "cnn.keras", "resnet50.keras", "class_names.json", "class_mapping.json",
    "dataset_summary.json", "comparison.csv", "recommended_model.json",
)
LABELS = {
    "bali barong": "Bali · Barong",
    "bali merak": "Bali · Merak",
    "jakarta ondelondel": "Jakarta · Ondel-Ondel",
    "jakarta tumpal": "Jakarta · Tumpal",
    "jawabarat megamendung": "Jawa Barat · Megamendung",
    "jawatengah jlamprang": "Jawa Tengah · Jlamprang",
    "jawatengah kembangsepatu": "Jawa Tengah · Kembang Sepatu",
    "jawatengah kemukus": "Jawa Tengah · Kemukus",
    "jawatengah naga": "Jawa Tengah · Naga",
    "jawatengah parangkusumo": "Jawa Tengah · Parang Kusumo",
    "jawatengah sidoluhur": "Jawa Tengah · Sidoluhur",
    "jawatengah truntum": "Jawa Tengah · Truntum",
    "lampung bledheg": "Lampung · Bledheg",
    "lampung gajah": "Lampung · Gajah",
    "yogyakarta kawung": "Yogyakarta · Kawung",
}

def display_label(label: str) -> str:
    return LABELS.get(str(label), str(label).title())


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def artifact_status(root: Path = ARTIFACTS):
    return [name for name in REQUIRED if not (root / name).is_file()]


def read_metadata(root: Path = ARTIFACTS):
    missing = artifact_status(root)
    if missing:
        raise FileNotFoundError(", ".join(missing))
    summary = read_json(root / "dataset_summary.json")
    classes = read_json(root / "class_names.json")
    mapping = read_json(root / "class_mapping.json")
    expected = [row["label"] for row in sorted(mapping, key=lambda row: row["class_id"])]
    if len(classes) != 15 or len(set(classes)) != 15 or classes != expected:
        raise ValueError("Daftar kelas dan mapping tidak konsisten atau bukan 15 kelas.")
    if summary.get("class_names") != classes:
        raise ValueError("Urutan kelas pada dataset_summary berbeda dengan class_names.")
    if list(summary.get("image_size", [])) != [224,224]:
        raise ValueError("Input model tidak sesuai dengan resolusi 224 × 224.")
    comparison = pd.read_csv(root / "comparison.csv")
    if set(comparison["key"]) != set(MODEL_NAMES):
        raise ValueError("comparison.csv harus berisi CNN dan ResNet50.")
    recommended = read_json(root / "recommended_model.json")
    if recommended.get("key") not in MODEL_NAMES:
        raise ValueError("Model rekomendasi tidak dikenali.")
    return summary, classes, comparison, recommended


def open_user_image(data: bytes) -> Image.Image:
    """Orient, decode, and return an RGB image from an uploaded image."""
    if not data or len(data) > 20 * 1024 * 1024:
        raise ValueError("Pilih file gambar dengan ukuran maksimum 20 MB.")
    with Image.open(BytesIO(data)) as image:
        if image.width * image.height > 40_000_000:
            raise ValueError("Resolusi gambar terlalu besar. Gunakan gambar di bawah 40 megapiksel.")
        return ImageOps.exif_transpose(image).convert("RGB").copy()


def to_model_array(image: Image.Image) -> np.ndarray:
    # Same preprocessing as the notebook. Model itself normalizes RGB 0-255.
    resized = image.convert("RGB").resize((224,224), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def load_model_file(path: Path):
    import tensorflow as tf
    model = tf.keras.models.load_model(path, compile=False)
    if tuple(model.input_shape[1:]) != (224,224,3) or int(model.output_shape[-1]) != 15:
        raise ValueError("Model harus menerima RGB 224 x 224 x 3 dan menghasilkan 15 probabilitas.")
    return model


def top_predictions(probabilities, classes, count=5):
    p = np.asarray(probabilities, dtype=float)
    if p.shape != (len(classes),) or not np.all(np.isfinite(p)):
        raise ValueError("Output prediksi tidak sesuai dengan jumlah kelas.")
    idx = np.argsort(p)[::-1][:count]
    return [(classes[i], float(p[i])) for i in idx]


def gradcam(model, array, pred_id):
    """Compute a class-score Grad-CAM heatmap with the named training layers."""
    import tensorflow as tf
    grad_model = tf.keras.Model(model.inputs, [
        model.get_layer("cam_features").output, model.get_layer("logits").output
    ])
    x = tf.convert_to_tensor(array[None,...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(x)
        feature, logits = grad_model(x, training=False)
        score = logits[:, pred_id]
    grads = tape.gradient(score, feature)
    if grads is None:
        raise ValueError("Gradient tidak tersedia pada model.")
    weights = tf.reduce_mean(grads, axis=(0,1,2))
    heat = tf.nn.relu(tf.reduce_sum(feature[0]*weights, axis=-1))
    heat = tf.math.divide_no_nan(heat, tf.reduce_max(heat))
    return tf.image.resize(heat[...,None], (224,224))[...,0].numpy()


def heatmap_overlay(array, heat):
    from matplotlib import colormaps
    h = np.clip(np.asarray(heat, dtype=np.float32),0,1)
    if h.shape != (224,224):
        raise ValueError("Ukuran heatmap tidak sesuai.")
    color = colormaps["turbo"](h)[...,:3] * 255
    alpha = (0.55 * h)[...,None]
    output = array*(1-alpha)+color*alpha
    return Image.fromarray(np.uint8(np.clip(output,0,255)))


# Conservative demo thresholds, not calibrated probabilities of being out of scope.
MIN_SIMILARITY = 0.45
MAX_REFERENCE_GAP = 0.20
MIN_CONFIDENCE = {"resnet50": 0.60, "cnn": 0.50}
REFERENCE_DIR = ROOT / "assets" / "contoh"


def unit_rows(features):
    vectors = np.asarray(features, dtype=np.float32)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Ciri visual tidak valid.")
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-8)


def build_screen(resnet, classes):
    """Build an in-memory reference bank. Only local catalog images are cached."""
    import tensorflow as tf
    if list(classes) != list(LABELS):
        raise ValueError("Urutan kelas harus sesuai dengan berkas contoh 0–14.")
    encoder = tf.keras.Model(resnet.inputs[0], [
        resnet.get_layer("global_average_pooling2d").output, resnet.outputs[0]
    ])
    refs = []
    for start in range(0, len(classes), 5):
        batch = np.stack([to_model_array(open_user_image((REFERENCE_DIR / f"{i}.png").read_bytes()))
                          for i in range(start, min(start+5, len(classes)))])
        vectors, _ = encoder(batch, training=False)
        refs.append(unit_rows(vectors))
    return encoder, np.concatenate(refs)


def screen_image(screen, image):
    """Extract once per submission, also when comparing the two classifiers."""
    encoder, references = screen
    array = to_model_array(image)
    vectors, probabilities = encoder(array[None, ...], training=False)
    cosine = np.clip(references @ unit_rows(vectors)[0], -1, 1)
    return array, cosine, np.asarray(probabilities[0])


def rejection_reason(key, probs, similarities):
    if not np.isfinite(similarities).all() or similarities.shape != probs.shape:
        raise ValueError("Perbandingan ciri visual tidak valid.")
    idx = int(np.argmax(probs))
    if similarities[idx] < MIN_SIMILARITY:
        return "Pola pada foto kurang mirip dengan contoh motif yang dipilih model."
    if similarities.max() - similarities[idx] > MAX_REFERENCE_GAP:
        return "Prediksi model berbeda jauh dari pola yang paling mirip di katalog."
    if probs[idx] < MIN_CONFIDENCE[key]:
        return "Skor prediksi terlalu rendah untuk menentukan motif dengan yakin."
    return None


def predict_with_model(key, model, screened, classes, with_cam=True):
    array, similarities, resnet_probs = screened
    probs = (resnet_probs if key == "resnet50"
             else np.asarray(model(array[None, ...], training=False)[0]))
    ranked = top_predictions(probs, classes)
    pred_idx = int(np.argmax(probs))
    reason = rejection_reason(key, probs, similarities)
    if reason:
        return {"label": "Unknown", "reason": reason, "ranked": [],
                "overlay": None, "explanation_error": None}
    overlay = None
    explanation_error = None
    if with_cam:
        try:
            overlay = heatmap_overlay(array, gradcam(model, array, pred_idx))
        except Exception as exc:
            explanation_error = str(exc)
    return {"label": classes[pred_idx], "reason": None, "ranked": ranked,
            "overlay": overlay, "explanation_error": explanation_error}
