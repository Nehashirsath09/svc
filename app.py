"""
SVM Prediction Web App — ready for Render.

Put your saved model (e.g. svm_model.pkl / model.joblib) in the same folder
as this file. The app finds it automatically and builds the input form from it.

Optional environment variables (set them in Render > Environment):
  MODEL_PATH     path to the model file          (default: auto-detect)
  SCALER_PATH    path to a separate scaler file  (default: auto-detect scaler.pkl)
  FEATURE_NAMES  comma-separated input names     (e.g. "age,bmi,glucose")
  CLASS_LABELS   comma-separated output labels   (e.g. "Not Diabetic,Diabetic")
  APP_TITLE      heading shown on the page
"""
import glob
import os

import joblib
import numpy as np
from flask import Flask, jsonify, render_template_string, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)


# ----------------------------------------------------------------- loading --
def find_file(env_var, preferred, exclude=()):
    path = os.environ.get(env_var)
    if path:
        return path if os.path.isabs(path) else os.path.join(BASE_DIR, path)
    for name in preferred:
        p = os.path.join(BASE_DIR, name)
        if os.path.exists(p):
            return p
    for ext in ("*.pkl", "*.joblib", "*.sav", "*.pickle"):
        for p in sorted(glob.glob(os.path.join(BASE_DIR, ext))):
            if not any(x in os.path.basename(p).lower() for x in exclude):
                return p
    return None


MODEL_PATH = find_file(
    "MODEL_PATH",
    ["svm_model.pkl", "svm.pkl", "model.pkl", "svm_model.joblib", "model.joblib", "svm_model.sav"],
    exclude=("scaler", "encoder", "vectorizer"),
)
SCALER_PATH = find_file("SCALER_PATH", ["scaler.pkl", "scaler.joblib"], exclude=("",)) \
    if os.environ.get("SCALER_PATH") or any(
        os.path.exists(os.path.join(BASE_DIR, n)) for n in ("scaler.pkl", "scaler.joblib")
    ) else None

model, scaler, load_error = None, None, None
try:
    if not MODEL_PATH:
        raise FileNotFoundError("No model file (.pkl / .joblib / .sav) found next to app.py.")
    model = joblib.load(MODEL_PATH)
    if SCALER_PATH and os.path.exists(SCALER_PATH):
        scaler = joblib.load(SCALER_PATH)
except Exception as e:  # show the error on the page instead of crashing
    load_error = str(e)


def get_feature_names():
    env = os.environ.get("FEATURE_NAMES")
    if env:
        return [f.strip() for f in env.split(",") if f.strip()]
    if model is None:
        return []
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        return [str(n) for n in names]
    n = getattr(model, "n_features_in_", None)
    if n is None and hasattr(model, "steps"):  # Pipeline
        n = getattr(model.steps[-1][1], "n_features_in_", None)
    return [f"Feature {i + 1}" for i in range(int(n or 4))]


FEATURES = get_feature_names()
CLASS_LABELS = [c.strip() for c in os.environ.get("CLASS_LABELS", "").split(",") if c.strip()]
APP_TITLE = os.environ.get("APP_TITLE", "SVM Predictor")


def label_for(pred):
    classes = list(getattr(model, "classes_", []))
    if CLASS_LABELS and classes and pred in classes:
        idx = classes.index(pred)
        if idx < len(CLASS_LABELS):
            return CLASS_LABELS[idx]
    return str(pred)


def run_prediction(values):
    X = np.array(values, dtype=float).reshape(1, -1)
    if scaler is not None:
        X = scaler.transform(X)
    pred = model.predict(X)[0]
    result = {"prediction": label_for(pred), "raw": str(pred), "confidence": None, "probs": []}

    if hasattr(model, "predict_proba"):
        try:  # only works if trained with probability=True
            probs = model.predict_proba(X)[0]
            result["confidence"] = round(float(max(probs)) * 100, 1)
            result["probs"] = [
                {"label": label_for(c), "value": round(float(p) * 100, 1)}
                for c, p in zip(model.classes_, probs)
            ]
        except Exception:
            pass
    return result


# -------------------------------------------------------------------- page --
PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root{
    --bg:#0b0d17; --card:rgba(255,255,255,.05); --border:rgba(255,255,255,.10);
    --text:#eef0ff; --muted:#9aa0c3; --accent:#7c5cff; --accent2:#22d3ee; --ok:#34d399; --err:#fb7185;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{
    font-family:Inter,system-ui,sans-serif;color:var(--text);background:var(--bg);
    min-height:100vh;display:flex;align-items:center;justify-content:center;padding:40px 18px;
    overflow-x:hidden;
  }
  .blob{position:fixed;border-radius:50%;filter:blur(90px);opacity:.45;z-index:0;animation:float 14s ease-in-out infinite}
  .b1{width:420px;height:420px;background:var(--accent);top:-120px;left:-100px}
  .b2{width:380px;height:380px;background:var(--accent2);bottom:-140px;right:-80px;animation-delay:-7s}
  @keyframes float{50%{transform:translate(40px,30px) scale(1.08)}}
  .wrap{position:relative;z-index:1;width:100%;max-width:760px}
  header{text-align:center;margin-bottom:28px}
  .badge{display:inline-flex;gap:8px;align-items:center;font-size:12px;letter-spacing:.12em;text-transform:uppercase;
    color:var(--muted);border:1px solid var(--border);padding:6px 14px;border-radius:999px;background:var(--card)}
  .dot{width:7px;height:7px;border-radius:50%;background:{{ 'var(--ok)' if ready else 'var(--err)' }};box-shadow:0 0 10px currentColor}
  h1{font-family:'Space Grotesk',sans-serif;font-size:clamp(2rem,5vw,3rem);margin:16px 0 8px;
    background:linear-gradient(120deg,#fff 20%,var(--accent2) 60%,var(--accent));-webkit-background-clip:text;background-clip:text;color:transparent}
  header p{color:var(--muted)}
  .card{background:var(--card);border:1px solid var(--border);border-radius:22px;padding:30px;
    backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);box-shadow:0 30px 80px rgba(0,0,0,.35)}
  .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:16px}
  label{display:block;font-size:13px;font-weight:500;color:var(--muted);margin-bottom:7px;text-transform:capitalize}
  input{width:100%;padding:13px 14px;border-radius:12px;border:1px solid var(--border);background:rgba(0,0,0,.25);
    color:var(--text);font:inherit;font-size:15px;transition:.2s}
  input:focus{outline:none;border-color:var(--accent);box-shadow:0 0 0 4px rgba(124,92,255,.2)}
  .actions{display:flex;gap:12px;margin-top:24px}
  button{flex:1;padding:15px;border:0;border-radius:14px;font:600 16px Inter,sans-serif;cursor:pointer;transition:.2s}
  .primary{color:#fff;background:linear-gradient(120deg,var(--accent),var(--accent2));box-shadow:0 10px 30px rgba(124,92,255,.35)}
  .primary:hover{transform:translateY(-2px);box-shadow:0 14px 36px rgba(124,92,255,.5)}
  .primary:disabled{opacity:.6;transform:none;cursor:wait}
  .ghost{flex:0 0 auto;padding:15px 22px;background:transparent;color:var(--muted);border:1px solid var(--border)}
  .ghost:hover{color:var(--text);border-color:var(--muted)}
  #result{margin-top:22px;display:none;border-radius:18px;padding:24px;border:1px solid var(--border);
    background:linear-gradient(135deg,rgba(124,92,255,.15),rgba(34,211,238,.10));animation:pop .4s ease}
  @keyframes pop{from{opacity:0;transform:translateY(10px)}}
  .r-label{font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted)}
  .r-value{font-family:'Space Grotesk',sans-serif;font-size:2.2rem;margin:6px 0 2px}
  .r-conf{color:var(--muted);font-size:14px}
  .bar{margin-top:14px}
  .bar-top{display:flex;justify-content:space-between;font-size:13px;margin-bottom:6px}
  .track{height:8px;border-radius:99px;background:rgba(255,255,255,.08);overflow:hidden}
  .fill{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--accent),var(--accent2));width:0;transition:width .8s ease}
  .error{color:var(--err);background:rgba(251,113,133,.1);border:1px solid rgba(251,113,133,.3);padding:14px;border-radius:12px;font-size:14px}
  footer{text-align:center;color:var(--muted);font-size:12px;margin-top:22px}
  .spinner{display:inline-block;width:16px;height:16px;border:2px solid #fff;border-right-color:transparent;border-radius:50%;
    animation:spin .7s linear infinite;vertical-align:-3px;margin-right:8px}
  @keyframes spin{to{transform:rotate(360deg)}}
</style>
</head>
<body>
<div class="blob b1"></div><div class="blob b2"></div>
<main class="wrap">
  <header>
    <span class="badge"><span class="dot"></span>{{ 'Model loaded' if ready else 'Model not loaded' }}</span>
    <h1>{{ title }}</h1>
    <p>Enter the values below and let the Support Vector Machine classify them instantly.</p>
  </header>

  <section class="card">
    {% if not ready %}
      <div class="error"><b>Couldn't load the model:</b> {{ error }}</div>
    {% else %}
    <form id="form">
      <div class="grid">
        {% for f in features %}
        <div>
          <label for="f{{ loop.index0 }}">{{ f.replace('_',' ') }}</label>
          <input id="f{{ loop.index0 }}" name="f{{ loop.index0 }}" type="number" step="any" required placeholder="0.0">
        </div>
        {% endfor %}
      </div>
      <div class="actions">
        <button type="submit" class="primary" id="btn">Predict</button>
        <button type="reset" class="ghost" onclick="hideResult()">Reset</button>
      </div>
    </form>
    <div id="result"></div>
    {% endif %}
  </section>
  <footer>Powered by scikit-learn SVM · Flask</footer>
</main>

<script>
const form = document.getElementById('form');
const box = document.getElementById('result');
const btn = document.getElementById('btn');
function hideResult(){ box.style.display='none'; }
function esc(s){ return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

form && form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const values = [...form.querySelectorAll('input')].map(i => parseFloat(i.value));
  btn.disabled = true; btn.innerHTML = '<span class="spinner"></span>Predicting…';
  try {
    const res = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'},
                                         body: JSON.stringify({features: values})});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Prediction failed');
    let html = `<div class="r-label">Prediction</div><div class="r-value">${esc(data.prediction)}</div>`;
    if (data.confidence !== null) html += `<div class="r-conf">Confidence: ${data.confidence}%</div>`;
    data.probs.forEach(p => {
      html += `<div class="bar"><div class="bar-top"><span>${esc(p.label)}</span><span>${p.value}%</span></div>
               <div class="track"><div class="fill" data-w="${p.value}"></div></div></div>`;
    });
    box.innerHTML = html;
    box.style.display = 'block';
    requestAnimationFrame(() => box.querySelectorAll('.fill').forEach(f => f.style.width = f.dataset.w + '%'));
  } catch (err) {
    box.innerHTML = `<div class="error">${esc(err.message)}</div>`;
    box.style.display = 'block';
  } finally {
    btn.disabled = false; btn.textContent = 'Predict';
  }
});
</script>
</body>
</html>
"""


# ------------------------------------------------------------------ routes --
@app.route("/")
def home():
    return render_template_string(
        PAGE, title=APP_TITLE, features=FEATURES, ready=model is not None, error=load_error
    )


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify(error=f"Model not loaded: {load_error}"), 500
    data = request.get_json(silent=True) or {}
    values = data.get("features")
    if not isinstance(values, list) or len(values) != len(FEATURES):
        return jsonify(error=f"Expected {len(FEATURES)} numeric values."), 400
    try:
        return jsonify(run_prediction(values))
    except Exception as e:
        return jsonify(error=str(e)), 400


@app.route("/health")
def health():
    return jsonify(status="ok", model_loaded=model is not None, features=FEATURES)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
