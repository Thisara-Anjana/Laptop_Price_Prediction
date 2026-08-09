import pickle
import re
from pathlib import Path

import pandas as pd
from flask import Flask, request, render_template_string

app = Flask(__name__)
app.secret_key = "laptop-price-predictor"

MODEL_PATH = Path(__file__).resolve().parents[2] / "Model" / "predictor.pickle"
MODEL = None
FEATURE_NAMES = None


def load_model():
    global MODEL, FEATURE_NAMES
    if MODEL is None:
        with MODEL_PATH.open("rb") as handle:
            MODEL = pickle.load(handle)
        FEATURE_NAMES = list(getattr(MODEL, "feature_names_in_", []))
    return MODEL


def _parse_number(value):
    if value is None:
        return 0.0
    text = str(value).strip().lower()
    if not text:
        return 0.0
    cleaned = re.sub(r"[^0-9.\-]", "", text)
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def _normalize_company(name):
    company = str(name or "").strip().title()
    if company in {"Acer", "Apple", "Asus", "Dell", "Hp", "Lenovo", "Msi", "Toshiba"}:
        return company
    return "Other"


def _normalize_type(name):
    type_name = str(name or "").strip().lower()
    mapping = {
        "2 in 1 convertible": "2 in 1 Convertible",
        "2in1": "2 in 1 Convertible",
        "gaming": "Gaming",
        "netbook": "Netbook",
        "notebook": "Notebook",
        "ultrabook": "Ultrabook",
        "workstation": "Workstation",
    }
    return mapping.get(type_name, "Notebook")


def _normalize_os(name):
    text = str(name or "").strip().lower()
    if "mac" in text:
        return "Mac"
    if "linux" in text:
        return "Linux"
    if "windows" in text:
        return "Windows"
    return "Other"


def _normalize_cpu(name):
    text = str(name or "").strip().lower()
    if "core i7" in text:
        return "Intel Core i7"
    if "core i5" in text:
        return "Intel Core i5"
    if "core i3" in text:
        return "Intel Core i3"
    if "amd" in text:
        return "AMD"
    return "Other"


def _normalize_gpu(name):
    text = str(name or "").strip().lower()
    if "nvidia" in text or "geforce" in text:
        return "Nvidia"
    if "intel" in text:
        return "Intel"
    if "amd" in text or "radeon" in text:
        return "AMD"
    return "Other"


def _build_feature_frame(payload):
    if not FEATURE_NAMES:
        load_model()

    features = {name: 0.0 for name in FEATURE_NAMES}
    features["Ram"] = _parse_number(payload.get("ram", ""))
    features["Weight"] = _parse_number(payload.get("weight", ""))

    screen_text = str(payload.get("screen_resolution", "") or "").lower()
    features["Touchscreen"] = 1.0 if "touchscreen" in screen_text else 0.0
    features["Ips"] = 1.0 if "ips" in screen_text else 0.0

    company = _normalize_company(payload.get("company", ""))
    type_name = _normalize_type(payload.get("type_name", ""))
    os_name = _normalize_os(payload.get("operating_system", ""))
    cpu_name = _normalize_cpu(payload.get("cpu", ""))
    gpu_name = _normalize_gpu(payload.get("gpu", ""))

    for feature_name in FEATURE_NAMES:
        if feature_name.startswith("Company_"):
            features[feature_name] = 1.0 if feature_name == f"Company_{company}" else 0.0
        elif feature_name.startswith("TypeName_"):
            features[feature_name] = 1.0 if feature_name == f"TypeName_{type_name}" else 0.0
        elif feature_name.startswith("OpSys_"):
            features[feature_name] = 1.0 if feature_name == f"OpSys_{os_name}" else 0.0
        elif feature_name.startswith("cpu_name_"):
            features[feature_name] = 1.0 if feature_name == f"cpu_name_{cpu_name}" else 0.0
        elif feature_name.startswith("gpu_name_"):
            features[feature_name] = 1.0 if feature_name == f"gpu_name_{gpu_name}" else 0.0

    return pd.DataFrame([features], columns=FEATURE_NAMES)


def predict_price(payload):
    model = load_model()
    feature_frame = _build_feature_frame(payload)
    prediction = model.predict(feature_frame)[0]
    return round(float(prediction), 2)


HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Laptop Price Predictor</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; background: #f5f7fb; color: #1f2937; }
        .card { max-width: 700px; margin: 0 auto; background: white; padding: 24px; border-radius: 12px; box-shadow: 0 8px 24px rgba(0,0,0,0.08); }
        form { display: grid; gap: 12px; }
        .row { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
        label { font-weight: bold; }
        input, select { padding: 10px; border: 1px solid #d1d5db; border-radius: 8px; }
        button { padding: 12px 16px; border: none; border-radius: 8px; background: #2563eb; color: white; cursor: pointer; }
        .result { margin-top: 16px; padding: 12px; background: #ecfdf3; border-radius: 8px; color: #065f46; }
    </style>
</head>
<body>
    <div class="card">
        <h1>Laptop Price Predictor</h1>
        <p>Enter a few laptop details to estimate the price.</p>
        <form method="post">
            <div class="row">
                <div>
                    <label for="company">Company</label>
                    <select id="company" name="company" required>
                        <option value="Apple">Apple</option>
                        <option value="Dell">Dell</option>
                        <option value="HP">HP</option>
                        <option value="Lenovo">Lenovo</option>
                        <option value="Acer">Acer</option>
                        <option value="Asus">Asus</option>
                        <option value="MSI">MSI</option>
                        <option value="Toshiba">Toshiba</option>
                        <option value="Other">Other</option>
                    </select>
                </div>
                <div>
                    <label for="type_name">Type</label>
                    <select id="type_name" name="type_name" required>
                        <option value="Ultrabook">Ultrabook</option>
                        <option value="Notebook">Notebook</option>
                        <option value="Gaming">Gaming</option>
                        <option value="Netbook">Netbook</option>
                        <option value="2 in 1 Convertible">2 in 1 Convertible</option>
                        <option value="Workstation">Workstation</option>
                    </select>
                </div>
            </div>
            <div class="row">
                <div>
                    <label for="ram">RAM</label>
                    <input id="ram" name="ram" placeholder="e.g. 8GB" required>
                </div>
                <div>
                    <label for="weight">Weight</label>
                    <input id="weight" name="weight" placeholder="e.g. 1.37kg" required>
                </div>
            </div>
            <div class="row">
                <div>
                    <label for="screen_resolution">Screen</label>
                    <input id="screen_resolution" name="screen_resolution" placeholder="e.g. IPS Full HD 1920x1080" required>
                </div>
                <div>
                    <label for="operating_system">Operating system</label>
                    <input id="operating_system" name="operating_system" placeholder="e.g. Windows 10" required>
                </div>
            </div>
            <div class="row">
                <div>
                    <label for="cpu">CPU</label>
                    <input id="cpu" name="cpu" placeholder="e.g. Intel Core i5" required>
                </div>
                <div>
                    <label for="gpu">GPU</label>
                    <input id="gpu" name="gpu" placeholder="e.g. Nvidia GeForce MX150" required>
                </div>
            </div>
            <button type="submit">Predict Price</button>
        </form>
        {% if prediction is not none %}
            <div class="result">
                <strong>Estimated Price:</strong> €{{ prediction }}
            </div>
        {% endif %}
    </div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        payload = {
            "company": request.form.get("company", ""),
            "type_name": request.form.get("type_name", ""),
            "ram": request.form.get("ram", ""),
            "weight": request.form.get("weight", ""),
            "screen_resolution": request.form.get("screen_resolution", ""),
            "operating_system": request.form.get("operating_system", ""),
            "cpu": request.form.get("cpu", ""),
            "gpu": request.form.get("gpu", ""),
        }
        prediction = predict_price(payload)
    return render_template_string(HTML_TEMPLATE, prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)
