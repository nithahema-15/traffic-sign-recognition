# SignVision Lab
Deep Learning Traffic Sign Recognition project with TensorFlow training, evaluation, ONNX export, Streamlit prediction, and a static React/Tailwind landing page.

## Masterplan
- Build an end-to-end traffic sign recognition pipeline runnable locally from VS Code with `python src/train.py`.
- Target users are ML students, demo builders, and developers who need a complete transfer-learning image classification workflow.
- Automate dataset download, extraction, train/validation/test splitting, preprocessing, training, evaluation, and model export.
- Provide two user-facing entry points: a Streamlit predictor in `app.py` and a static project overview UI in `index.html`.
- Keep terminal output minimal: epoch metrics, final evaluation metrics, export completion, and prediction result.

## Tech Stack & Architecture
- **Python ML pipeline:** TensorFlow 2.15, Keras MobileNetV2, scikit-learn, Matplotlib, Seaborn, gdown, tf2onnx.
- **Inference app:** Streamlit in `app.py`, loading TensorFlow SavedModel from `models/saved_model` and labels from `models/class_names.json`.
- **Static web UI:** `index.html` loads Tailwind from CDN and ES module React from `esm.sh`.
- **Frontend rendering:** `src/main.js` mounts `App` into `#root`; `src/mainProviders.js` owns dark-mode state; `src/App.js` renders project flow cards; `src/components/Header.js` renders branding and theme toggle.
- **JSX without build tooling:** Components use `htm` via `src/jsx.js`, so template literals are written as `html\`...\`` instead of compiled JSX.
- **Styling:** Tailwind utility classes plus app-specific CSS variables and reusable `.card` / `.soft-grid` classes in `styles/main.css`.
- **State management:** No global store. Frontend only tracks `dark` boolean in `Providers`; ML pipeline persists state through generated folders/files.
- **Generated artifacts:** Training creates `data/`, `models/`, and `reports/`. These are runtime outputs and are required by Streamlit after training.

## File Structure
```text
app.py                      Streamlit image upload predictor using models/saved_model and models/class_names.json.
index.html                  Static landing page shell; loads Tailwind CDN, styles/main.css, and src/main.js.
requirements.txt            Python dependencies for training, evaluation, export, and Streamlit inference.
src/App.js                  Static landing page content, command snippets, and pipeline step cards.
src/components/Header.js    SignVision Lab header and dark/light toggle.
src/evaluate.py             Computes accuracy, precision, recall, F1; saves confusion_matrix.png and accuracy_plot.png.
src/jsx.js                  React + htm binding from esm.sh; enables JSX-like templates without a bundler.
src/main.js                 React entry point for the static page.
src/mainProviders.js        Provides dark-mode state and toggles .dark on documentElement.
src/model.py                Builds frozen MobileNetV2 classifier head.
src/preprocess.py           Creates TensorFlow datasets, augmentation, MobileNetV2 preprocessing.
src/train.py                Main training/export pipeline; run with python src/train.py.
src/utils.py                Google Drive download, archive extraction, class-root detection, 80/10/10 split, path helpers.
styles/main.css             Theme tokens, dark mode variables, cards, background treatment.
```

## Key Features

### Dataset Handling
Implemented in `src/utils.py`.

- Downloads dataset from Google Drive file ID `1AwchGoBqK0G0zgRIzhJJTDTYt2ooh5qy` using `gdown`.
- Stores download at `data/dataset_download`.
- Extracts supported archives:
  - ZIP via `zipfile`
  - TAR/TAR-like via `tarfile`
  - Non-archive files are copied into `data/extracted`
- Skips download/extraction if `data/extracted` already contains files.
- Finds the dataset class root dynamically by scanning `data/extracted` for a directory with at least two class folders containing images.
- Splits images per class into:
  - `data/split/train`
  - `data/split/validation`
  - `data/split/test`
- Split ratio is 80/10/10 using `train_test_split(..., random_state=42)`.
- Supported image extensions are `.jpg`, `.jpeg`, `.png`, `.bmp`, `.ppm`, `.webp`.
- Classes with fewer than 3 images are skipped.
- If split output already exists and `data/split/train` has files, `split_dataset()` returns without rebuilding.

Gotcha: `DATASET_ARCHIVE` has no file extension. `zipfile.is_zipfile()` and `tarfile.is_tarfile()` still inspect file contents, but if Google Drive returns an HTML/error page, extraction will fail or copy the invalid file into `data/extracted`.

### Preprocessing and Augmentation
Implemented in `src/preprocess.py`.

- Input image size is fixed at `224x224`.
- Batch size is fixed at `32`.
- Uses `tf.keras.utils.image_dataset_from_directory` with `label_mode="categorical"`.
- Training dataset is shuffled; validation and test datasets are not.
- Training augmentation:
  - `RandomRotation(0.12)`
  - `RandomFlip("horizontal")`
  - `RandomZoom(0.15)`
  - `RandomBrightness(0.18)`
- All datasets use `tensorflow.keras.applications.mobilenet_v2.preprocess_input`.
- Datasets are prefetched with `tf.data.AUTOTUNE`.

Gotcha: `RandomFlip("horizontal")` may be questionable for some traffic signs because left/right orientation can alter meaning. Keep it only if dataset/classes tolerate mirrored signs.

### Model
Implemented in `src/model.py`.

- Base model: `tf.keras.applications.MobileNetV2`
  - `input_shape=(224, 224, 3)`
  - `include_top=False`
  - `weights="imagenet"`
  - frozen with `base_model.trainable = False`
- Classification head:
  - `GlobalAveragePooling2D`
  - `Dense(128, activation="relu")`
  - `Dropout(0.5)`
  - `Dense(num_classes, activation="softmax")`
- Compilation:
  - Optimizer: Adam
  - Loss: `categorical_crossentropy`
  - Metric: `accuracy`

### Training
Implemented in `src/train.py`.

Run:

```bash
python src/train.py
```

Pipeline order:

1. `split_dataset()`
2. `get_paths()`
3. `get_datasets(...)`
4. `build_model(len(class_names))`
5. Train for up to 25 epochs
6. Load best checkpoint
7. Evaluate
8. Save reports
9. Export SavedModel
10. Convert to ONNX
11. Write class labels

Training callbacks:

- `EssentialLogger`: prints one concise line per epoch.
- `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)`
- `ModelCheckpoint(models/best_model.keras, monitor="val_accuracy", save_best_only=True)`

Generated model files:

```text
models/best_model.keras
models/saved_model/
models/traffic_sign_model.onnx
models/class_names.json
```

Terminal output intentionally uses `verbose=0` in `model.fit()` and prints only essential epoch metrics through `EssentialLogger`.

### Evaluation
Implemented in `src/evaluate.py`.

- Predicts over `test_ds`.
- Computes:
  - Accuracy
  - Weighted precision
  - Weighted recall
  - Weighted F1 score
- Saves:
  - `reports/confusion_matrix.png`
  - `reports/accuracy_plot.png`
- Prints final metric values.

Gotcha: confusion matrix labels use `class_names` from the training directory. Keep split folder class names stable between training and inference.

### ONNX Export
Implemented in `src/train.py` as `export_onnx()`.

- Loads TensorFlow SavedModel from `models/saved_model`.
- Converts with `tf2onnx.convert.from_keras`.
- Input signature is `[None, 224, 224, 3]` float32 named `"input"`.
- Writes `models/traffic_sign_model.onnx`.

### Streamlit Prediction
Implemented in `app.py`.

Run after training:

```bash
streamlit run app.py
```

Requirements:

- `models/saved_model` must exist.
- `models/class_names.json` must exist.

Behavior:

- Accepts uploaded `.jpg`, `.jpeg`, `.png`, `.bmp`, `.ppm`, `.webp`.
- Converts image to RGB.
- Displays uploaded image.
- Resizes to `224x224`.
- Applies MobileNetV2 `preprocess_input`.
- Runs `model.predict(..., verbose=0)`.
- Displays predicted class and confidence.
- Prints prediction and confidence to terminal.

No backend API routes exist; Streamlit directly loads local model artifacts.

### Static Landing Page
Implemented by `index.html`, `src/main.js`, `src/App.js`, `src/components/Header.js`, and `styles/main.css`.

- Presents the project as a visual dashboard with run commands and pipeline steps.
- Does not call the Python pipeline.
- Does not perform prediction.
- Requires browser support for ES modules and CDN access to:
  - `https://cdn.tailwindcss.com`
  - `https://esm.sh/react@19.2.0`
  - `https://esm.sh/react-dom@19.2.0`
  - `https://esm.sh/htm@3.1.1`

## Design Guidelines
- Brand identity: traffic-signal ML lab, using the 🚦 icon and “SignVision Lab” label.
- Theme colors are CSS HSL tokens in `styles/main.css`.
  - Light background: `210 40% 98%`
  - Dark background: `224 48% 8%`
  - Primary orange/red: `14 95% 55%` light, `18 100% 62%` dark
  - Secondary blue: `220 70% 45%` light, `199 95% 58%` dark
- Typography uses system sans stack with Inter preferred when available.
- Layout:
  - Centered max width: `max-w-6xl`
  - Hero card uses a two-column layout on large screens.
  - Step cards are one column on mobile, two on small screens, three on large screens.
- Reusable CSS:
  - `.card` applies card background, border, radius, and shadow.
  - `.soft-grid` applies radial background highlights.
- Dark mode is controlled by adding/removing `.dark` on `<html>` from `src/mainProviders.js`.

## App Flow

### Training Journey
1. Developer installs Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Developer runs:
   ```bash
   python src/train.py
   ```
3. `src/utils.py` creates required directories.
4. Dataset is downloaded and extracted unless already present.
5. Dataset is split unless `data/split/train` already exists with files.
6. TensorFlow datasets are created from split directories.
7. MobileNetV2 model is trained with frozen base layers.
8. Best model checkpoint is saved to `models/best_model.keras`.
9. Best model is evaluated on test split.
10. Reports are written to `reports/`.
11. SavedModel, ONNX model, and class names are written to `models/`.

Edge cases:
- If the dataset does not contain folder-per-class structure, `find_class_root()` raises `RuntimeError("Dataset must contain class folders with images")`.
- Re-running training will reuse existing split data. Delete `data/split` to force a fresh split.
- Re-running after a bad or partial extraction may require deleting `data/extracted` and `data/dataset_download`.

### Prediction Journey
1. Train first so `models/saved_model` and `models/class_names.json` exist.
2. Run:
   ```bash
   streamlit run app.py
   ```
3. Upload a supported image.
4. App displays image, prediction, and confidence.
5. Terminal prints:
   ```text
   Prediction: <class> confidence=<score>
   ```

Edge cases:
- If model artifacts are missing, Streamlit fails when `load_model()` or `load_classes()` executes.
- Class labels are loaded by index from `class_names.json`; do not manually reorder this file after training.

### Static Page Journey
1. Open `index.html` through a local static server or compatible browser.
2. User sees run commands and six-step project pipeline.
3. User can toggle light/dark mode.
4. No training or prediction is triggered from the page.

## Conventions
- Python modules live in `src/`; executable pipeline entry is `src/train.py`.
- Keep generated artifacts out of source edits:
  - `data/`
  - `models/`
  - `reports/`
- Use `Path` objects for filesystem paths, following `src/utils.py` and `src/train.py`.
- Preserve the current import strategy in `src/train.py`:
  ```python
  sys.path.append(str(Path(__file__).resolve().parents[1]))
  ```
  This allows `python src/train.py` from the project root.
- Use categorical labels throughout training and evaluation; model loss expects one-hot labels.
- For new Python pipeline functionality:
  - Put data/path helpers in `src/utils.py`.
  - Put dataset transformations in `src/preprocess.py`.
  - Put architecture changes in `src/model.py`.
  - Put metrics/plots in `src/evaluate.py`.
  - Orchestrate only from `src/train.py`.
- For new static UI sections:
  - Add presentational components under `src/components/`.
  - Import them into `src/App.js`.
  - Use `html` from `src/jsx.js`; do not write uncompiled JSX syntax.
  - Prefer existing CSS variables and Tailwind utilities.
- Do not add noisy training logs unless they are essential; `model.fit(..., verbose=0)` and `EssentialLogger` are intentional.
- If changing image size or preprocessing, update all three places together:
  - `src/preprocess.py`
  - `src/model.py`
  - `app.py`
  - ONNX input signature in `src/train.py`

## Platform (GenMB)

This app is built and hosted on GenMB.

**Runtime:** Browser sandbox (iframe) or Cloud Run. No Node.js server — all code runs client-side unless `backend/` exists.

**Dependencies:** CDN-only (esm.sh, cdn.tailwindcss.com, unpkg). Use ES module imports with full CDN URLs. No `npm install` at runtime.

**Entry point:** `index.html` must include all CDN script tags. Tailwind via CDN with inline config.

**Built-in services (relative API paths only, never hardcode domains):**
- `/api/ai/completion` — AI proxy | `/api/data/{appId}/*` — PostgreSQL (DataConnect SDK)
- `/api/storage/{appId}/*` — File uploads (GCS) | `/api/auth/google/*` — Google OAuth
- `/api/contact/submit` — Contact form | SDKs: `window.genmb.db`, `.storage`, `.auth`

**File structure:** `index.html` (entry), `src/` (source), `styles/` (CSS), `backend/` (optional FastAPI), `CLAUDE.md` (this file).

**Cannot:** Install npm packages at runtime, access filesystem, make direct server-side calls from frontend, modify infra.
