"""Run from the project directory with the Python environment used by Streamlit."""
from PIL import Image
from batik_core import (ARTIFACTS, MODEL_NAMES, REFERENCE_DIR, read_metadata, load_model_file,
                        open_user_image, build_screen, screen_image, predict_with_model)

_, classes, _, _ = read_metadata()
models = {key: load_model_file(ARTIFACTS / f"{key}.keras") for key in MODEL_NAMES}
screen = build_screen(models["resnet50"], classes)
empty = screen_image(screen, Image.new("RGB", (224, 224), (110, 75, 45)))
sample = screen_image(screen, open_user_image((REFERENCE_DIR / "1.png").read_bytes()))
for key, model in models.items():
    unknown = predict_with_model(key, model, empty, classes)
    assert unknown["label"] == "Unknown" and not unknown["ranked"] and unknown["overlay"] is None
    result = predict_with_model(key, model, sample, classes)
    assert result["label"] == classes[1] and len(result["ranked"]) == 5
    assert result["overlay"] is not None, result["explanation_error"]
    print(f"{MODEL_NAMES[key]} berhasil. Foto polos → Unknown, contoh Merak → Merak, Grad-CAM tersedia.")
