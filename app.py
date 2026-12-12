"""
Aplikasi web lokal: klasifikasi penyakit daun (TLMViT / baseline)

Tidak perlu training ulang dan tidak perlu install library tambahan.
Memakai bobot hasil tlmvit_fast.py (hasil_fast_*/best.weights.h5).

Jalankan dari folder FinalProject:
    python app.py
Lalu buka di browser Windows:  http://localhost:7860
Hentikan dengan Ctrl+C di terminal.

Opsi:  --port 7860   --host 127.0.0.1
       --conf 0.60  --margin 0.15  --ood 80   (ambang peringatan)
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
# Harus di-set SEBELUM import tensorflow (sama seperti tlmvit_fast.py).
# oneDNN pada TF 2.22/Windows membuat konvolusi VGG19 ~1000x lebih lambat.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG19
from tensorflow.keras.applications.vgg19 import preprocess_input

# Urutan kelas HARUS sama dengan saat pelatihan (folder diurutkan alfabet).
CLASS_NAMES = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy",
]
NUM_CLASSES = len(CLASS_NAMES)
FEAT_SHAPE = (8, 8, 512)
IMG_SIZE = (256, 256)
MAX_UPLOAD = 20 * 1024 * 1024

# Harus sama persis dengan tlmvit_fast.py
PATCH_GRID = 2
PROJ_DIM = 64
NUM_HEADS = 4
NUM_LAYERS = 8
TRANSFORMER_MLP = [128, 64]
CLASSIFIER_MLP = [1024, 512]

MODE_LABEL = {"baseline": "VGG19 saja (baseline)", "tlmvit": "VGG19 + ViT (TLMViT)"}

# Ambang peringatan keyakinan rendah. Ini heuristik pada softmax, bukan
# deteksi out-of-distribution yang sebenarnya: citra non-daun masih bisa
# memperoleh probabilitas tinggi. Peringatan hanya membantu pengguna waspada.
CONF_MIN = 0.60      # probabilitas kelas teratas minimum
MARGIN_MIN = 0.15    # selisih probabilitas top-1 dan top-2 minimum
WARNING_TEXT = (
    "Keyakinan model rendah. Gambar mungkin bukan daun tanaman atau tidak "
    "termasuk dalam 15 kelas PlantVillage. Hasil di bawah hanyalah perkiraan "
    "terbaik dan sebaiknya tidak dipakai sebagai diagnosis."
)

# Detektor out-of-distribution: jarak Mahalanobis fitur VGG19 (512-d) terhadap
# sebaran citra latih. Statistik dibuat oleh buat_ood_stats.py.
OOD_STATS_PATH = "ood_stats.npz"
OOD_MIN_DIST = 80.0   # validasi: maks 222,7 (1/2064); uji: maks 57,8; non-daun: >= 238
OOD_WARNING = (
    "Gambar tampaknya bukan daun tanaman atau berada di luar 15 kelas "
    "PlantVillage (skor OOD {dist:.1f}, ambang {ambang:g}). Hasil prediksi di "
    "bawah tidak dapat dipercaya."
)


class ClassTokenAndPosition(layers.Layer):
    def build(self, input_shape):
        n_tokens, dim = input_shape[1], input_shape[2]
        self.cls = self.add_weight(
            name="cls_token", shape=(1, 1, dim), initializer="random_normal")
        self.pos = self.add_weight(
            name="pos_embedding", shape=(1, n_tokens + 1, dim), initializer="random_normal")
        super().build(input_shape)

    def call(self, x):
        batch = tf.shape(x)[0]
        cls = tf.tile(self.cls, [batch, 1, 1])
        return tf.concat([cls, x], axis=1) + self.pos


def transformer_block(x):
    h = layers.LayerNormalization(epsilon=1e-6)(x)
    h = layers.MultiHeadAttention(num_heads=NUM_HEADS, key_dim=PROJ_DIM)(h, h)
    x = layers.Add()([h, x])
    h = layers.LayerNormalization(epsilon=1e-6)(x)
    for units in TRANSFORMER_MLP:
        h = layers.Dense(units, activation="gelu")(h)
    return layers.Add()([h, x])


def split_into_patches(x, channels):
    g = PATCH_GRID
    ps = 8 // g
    x = layers.Reshape((g, ps, g, ps, channels))(x)
    x = layers.Permute((1, 3, 2, 4, 5))(x)
    return layers.Reshape((g * g, ps * ps * channels))(x)


def build_head(mode):
    inputs = layers.Input(shape=FEAT_SHAPE, dtype="float16")
    x = layers.Rescaling(1.0)(inputs)
    x = layers.LayerNormalization(axis=-1, epsilon=1e-6)(x)
    channels = FEAT_SHAPE[-1]

    if mode == "tlmvit":
        x = split_into_patches(x, channels)
        x = layers.Dense(PROJ_DIM)(x)
        x = ClassTokenAndPosition()(x)
        for _ in range(NUM_LAYERS):
            x = transformer_block(x)
        x = layers.LayerNormalization(epsilon=1e-6)(x)
        x = layers.Flatten()(x)
        x = layers.Dropout(0.3)(x)
    else:
        x = layers.Flatten()(x)

    for units in CLASSIFIER_MLP:
        x = layers.Dense(units, activation="relu")(x)
        x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return models.Model(inputs, outputs, name=mode)


# ----------------------------------------------------------------------
# Memuat model (sekali, saat server dinyalakan)
# ----------------------------------------------------------------------
HEADS = {}
BASE = None
LOCK = threading.Lock()
OOD_MEAN = None
OOD_INV = None


def load_models():
    global BASE, OOD_MEAN, OOD_INV
    for mode in ["baseline", "tlmvit"]:
        wpath = os.path.join(f"hasil_fast_{mode}", "best.weights.h5")
        if not os.path.exists(wpath):
            print(f"[!] Bobot tidak ditemukan, dilewati: {wpath}")
            continue
        tf.keras.backend.clear_session()     # samakan penamaan layer dengan saat latih
        head = build_head(mode)
        head.load_weights(wpath)
        HEADS[mode] = head
        print(f"[ok] Model dimuat: {MODE_LABEL[mode]}  <-  {wpath}")
    if not HEADS:
        raise SystemExit("Tidak ada bobot yang bisa dimuat. Jalankan dari folder FinalProject.")
    BASE = VGG19(include_top=False, weights="imagenet", input_shape=IMG_SIZE + (3,))
    BASE.trainable = False
    print("[ok] VGG19 dimuat")
    if os.path.exists(OOD_STATS_PATH):
        stats = np.load(OOD_STATS_PATH)
        OOD_MEAN, OOD_INV = stats["mean"], stats["inv_cov"]
        print(f"[ok] Detektor OOD dimuat (ambang jarak {OOD_MIN_DIST:g})")
    else:
        print(f"[!] {OOD_STATS_PATH} tidak ada, peringatan OOD nonaktif "
              "(jalankan buat_ood_stats.py)")


def predict_bytes(data, modes, topk):
    img = tf.io.decode_image(data, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    x = preprocess_input(img)[None, ...]
    with LOCK:
        feats = BASE(x, training=False).numpy().astype(np.float16)
        ood_dist = None
        if OOD_MEAN is not None:
            gap = feats.astype(np.float32).mean(axis=(1, 2))[0]
            diff = gap - OOD_MEAN
            ood_dist = float(np.sqrt(diff @ OOD_INV @ diff))
        out = []
        for mode in modes:
            probs = HEADS[mode](feats, training=False).numpy()[0]
            order = np.argsort(probs)[::-1]
            top1 = float(probs[order[0]])
            top2 = float(probs[order[1]]) if NUM_CLASSES > 1 else 0.0
            margin = top1 - top2
            soft_low = top1 < CONF_MIN or margin < MARGIN_MIN
            ood = ood_dist is not None and ood_dist > OOD_MIN_DIST
            warning = None
            if ood:
                warning = OOD_WARNING.format(dist=ood_dist, ambang=OOD_MIN_DIST)
            elif soft_low:
                warning = WARNING_TEXT
            out.append({
                "model": mode,
                "label": MODE_LABEL[mode],
                "confidence": top1,
                "margin": margin,
                "low_confidence": bool(soft_low or ood),
                "ood_distance": None if ood_dist is None else round(ood_dist, 2),
                "ood_flagged": bool(ood),
                "warning": warning,
                "top": [{"class": CLASS_NAMES[i], "prob": float(probs[i])}
                        for i in order[:topk]],
            })
    return out


# ----------------------------------------------------------------------
# Halaman web
# ----------------------------------------------------------------------
PAGE = r"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Deteksi Penyakit Daun</title>
<style>
  :root {
    --bg: #f5f7f4; --card: #ffffff; --text: #1d2a22; --muted: #62706a;
    --line: #dfe5df; --accent: #2f7d4f; --accent-soft: #e3f1e8; --bar: #cfe3d6;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #151a17; --card: #1e2521; --text: #e8efe9; --muted: #9aa8a0;
      --line: #2f3933; --accent: #5cc184; --accent-soft: #23362b; --bar: #2c4436;
    }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  main { max-width: 920px; margin: 0 auto; padding: 28px 18px 48px; }
  h1 { font-size: 1.5rem; margin: 0 0 4px; }
  .sub { color: var(--muted); margin: 0 0 22px; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  @media (max-width: 720px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--line);
          border-radius: 14px; padding: 18px; }
  #drop { border: 2px dashed var(--line); border-radius: 12px; min-height: 280px;
          display: flex; align-items: center; justify-content: center; text-align: center;
          cursor: pointer; color: var(--muted); padding: 12px; transition: .15s; }
  #drop.over { border-color: var(--accent); background: var(--accent-soft); }
  #drop img { max-width: 100%; max-height: 320px; border-radius: 8px; }
  label { font-size: .85rem; color: var(--muted); display: block; margin: 14px 0 6px; }
  select { width: 100%; padding: 10px; border-radius: 8px; border: 1px solid var(--line);
           background: var(--card); color: var(--text); font-size: 1rem; }
  button { margin-top: 14px; width: 100%; padding: 12px; border: 0; border-radius: 8px;
           background: var(--accent); color: #fff; font-size: 1rem; cursor: pointer; }
  button:disabled { opacity: .5; cursor: default; }
  .res h2 { font-size: 1rem; margin: 0 0 10px; }
  .res + .res { margin-top: 18px; padding-top: 16px; border-top: 1px solid var(--line); }
  .row { position: relative; margin: 8px 0; border-radius: 8px; overflow: hidden;
         background: var(--accent-soft); }
  .bar { position: absolute; inset: 0 auto 0 0; background: var(--bar); }
  .row.top .bar { background: var(--accent); opacity: .85; }
  .row span { position: relative; display: flex; justify-content: space-between;
              gap: 10px; padding: 8px 10px; font-size: .92rem; }
  .row.top span { color: #fff; font-weight: 600; }
  .res.low .row.top .bar { background: #d99a2b; }
  .warn { background: #fff4e0; border: 1px solid #e8b64c; color: #7a4a00;
          border-radius: 8px; padding: 10px 12px; font-size: .86rem;
          line-height: 1.45; margin: 0 0 12px; }
  @media (prefers-color-scheme: dark) {
    .warn { background: #3a2e14; border-color: #8a6a1f; color: #f0d18a; }
  }
  .empty, .err { color: var(--muted); }
  .err { color: #c0392b; }
  .note { font-size: .8rem; color: var(--muted); margin-top: 16px; }
</style>
</head>
<body>
<main>
  <h1>Deteksi Penyakit Daun</h1>
  <p class="sub">Unggah foto daun tomat, kentang, atau paprika. Model mengenali 15 kelas PlantVillage.</p>
  <div class="grid">
    <section class="card">
      <div id="drop" tabindex="0">
        <div id="dropText">Seret gambar ke sini<br>atau klik untuk memilih file</div>
      </div>
      <input id="file" type="file" accept="image/*" hidden>
      <label for="model">Model</label>
      <select id="model">__OPTIONS__</select>
      <button id="go" disabled>Prediksi</button>
    </section>
    <section class="card" id="out">
      <p class="empty">Hasil prediksi akan tampil di sini.</p>
    </section>
  </div>
  <p class="note">Model hanya mengenal 15 kelas. Aplikasi menandai gambar yang keyakinannya rendah atau yang tidak cocok dengan sebaran citra daun PlantVillage, lalu menampilkan peringatan bahwa gambar mungkin bukan daun tanaman.</p>
</main>
<script>
const drop = document.getElementById('drop');
const fileInput = document.getElementById('file');
const go = document.getElementById('go');
const out = document.getElementById('out');
const modelSel = document.getElementById('model');
let current = null;

function pretty(s) { return s.replace(/_+/g, ' ').trim(); }

function setFile(f) {
  if (!f || !f.type.startsWith('image/')) return;
  current = f;
  const img = document.createElement('img');
  img.src = URL.createObjectURL(f);
  drop.replaceChildren(img);
  go.disabled = false;
  predict();
}

drop.addEventListener('click', () => fileInput.click());
drop.addEventListener('keydown', e => { if (e.key === 'Enter') fileInput.click(); });
fileInput.addEventListener('change', () => setFile(fileInput.files[0]));
['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => {
  e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => {
  e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => setFile(e.dataTransfer.files[0]));
go.addEventListener('click', predict);
modelSel.addEventListener('change', () => { if (current) predict(); });

async function predict() {
  if (!current) return;
  go.disabled = true;
  out.replaceChildren(Object.assign(document.createElement('p'),
    { className: 'empty', textContent: 'Memproses...' }));
  try {
    const r = await fetch('/predict?model=' + encodeURIComponent(modelSel.value) + '&topk=5',
      { method: 'POST', body: current });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || 'Gagal memproses gambar');
    render(data.results);
  } catch (e) {
    out.replaceChildren(Object.assign(document.createElement('p'),
      { className: 'err', textContent: 'Error: ' + e.message }));
  } finally {
    go.disabled = false;
  }
}

function render(results) {
  out.replaceChildren();
  results.forEach(res => {
    const box = document.createElement('div');
    box.className = 'res';
    const h = document.createElement('h2');
    h.textContent = res.label;
    box.appendChild(h);
    if (res.low_confidence) {
      box.classList.add('low');
      const w = document.createElement('p');
      w.className = 'warn';
      w.textContent = res.warning;
      box.appendChild(w);
    }
    res.top.forEach((t, i) => {
      const row = document.createElement('div');
      row.className = 'row' + (i === 0 ? ' top' : '');
      const bar = document.createElement('div');
      bar.className = 'bar';
      bar.style.width = (t.prob * 100).toFixed(1) + '%';
      const span = document.createElement('span');
      const a = document.createElement('b');
      a.style.fontWeight = 'inherit';
      a.textContent = pretty(t.class);
      const b = document.createElement('b');
      b.style.fontWeight = 'inherit';
      b.textContent = (t.prob * 100).toFixed(2) + '%';
      span.append(a, b);
      row.append(bar, span);
      box.appendChild(row);
    });
    out.appendChild(box);
  });
}
</script>
</body>
</html>
"""


def build_page():
    opts = []
    if "baseline" in HEADS:
        opts.append(f'<option value="baseline">{MODE_LABEL["baseline"]}</option>')
    if "tlmvit" in HEADS:
        opts.append(f'<option value="tlmvit">{MODE_LABEL["tlmvit"]}</option>')
    if len(HEADS) == 2:
        opts.append('<option value="both">Bandingkan kedua model</option>')
    return PAGE.replace("__OPTIONS__", "".join(opts)).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj).encode("utf-8"))

    def do_GET(self):
        if urlparse(self.path).path == "/":
            self._send(200, build_page(), "text/html; charset=utf-8")
        else:
            self._json(404, {"error": "tidak ditemukan"})

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/predict":
            return self._json(404, {"error": "tidak ditemukan"})
        qs = parse_qs(url.query)
        mode = qs.get("model", ["baseline"])[0]
        try:
            topk = max(1, min(int(qs.get("topk", ["5"])[0]), NUM_CLASSES))
        except ValueError:
            topk = 5
        modes = list(HEADS) if mode == "both" else [mode]
        if any(m not in HEADS for m in modes):
            return self._json(400, {"error": "model tidak tersedia"})
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0 or length > MAX_UPLOAD:
            return self._json(400, {"error": "ukuran gambar tidak valid (maks 20 MB)"})
        data = self.rfile.read(length)
        try:
            results = predict_bytes(data, modes, topk)
        except Exception as e:
            return self._json(400, {"error": f"gambar tidak bisa dibaca: {type(e).__name__}"})
        self._json(200, {"results": results})

    def log_message(self, fmt, *a):
        pass   # terminal tetap bersih


def main():
    global CONF_MIN, MARGIN_MIN, OOD_MIN_DIST
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--conf", type=float, default=CONF_MIN,
                        help="ambang probabilitas top-1 untuk peringatan")
    parser.add_argument("--margin", type=float, default=MARGIN_MIN,
                        help="ambang selisih top-1 dan top-2 untuk peringatan")
    parser.add_argument("--ood", type=float, default=OOD_MIN_DIST,
                        help="ambang jarak Mahalanobis untuk peringatan non-daun")
    args = parser.parse_args()
    CONF_MIN, MARGIN_MIN, OOD_MIN_DIST = args.conf, args.margin, args.ood

    print("Memuat model, mohon tunggu...")
    load_models()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"\nSiap. Buka di browser Windows: http://localhost:{args.port}")
    print("Hentikan dengan Ctrl+C.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDihentikan.")


if __name__ == "__main__":
    main()
