# 🐾 Animal Vision – AI Animal Classifier

> Discover the animal behind every image using Machine Learning.

Animal Vision is a web app built with **Python, TensorFlow/Keras and Streamlit**. You upload a photo, and a
pretrained **MobileNetV2** neural network (ImageNet weights) tells you which animal it thinks is in the picture,
how confident it is, and what the next four best guesses are.

No dataset download, no training and no API keys are needed. The model weights (~14 MB) download automatically
the first time you press **Analyze Image**.

---

## ✨ Features

- Upload JPG, JPEG, PNG or WEBP images (drag & drop or browse)
- Image preview with file name, size, dimensions and format
- Predicted animal, confidence percentage and **top 5 predictions** with confidence bars
- Short information about the predicted animal group
- Clear status: *Supported animal identified*, *Probably not a supported animal*, or *Not confident enough*
- Configurable confidence threshold (sidebar)
- Download prediction report (**TXT** or **CSV**)
- Reset / Upload Another Image button
- Safe handling of corrupted, empty, oversized, tiny, disguised or unsupported files
- EXIF rotation fix, transparent-PNG handling, grayscale / CMYK / 16-bit conversion to RGB
- Warnings for dark, bright, blurry, low-resolution and oddly shaped images
- Model cached with `st.cache_resource`; friendly errors in the UI, technical details in the terminal

## 🧰 Technologies Used

| Purpose | Library |
|---|---|
| Web interface | Streamlit |
| Deep learning | TensorFlow / Keras (MobileNetV2) |
| Image processing | Pillow |
| Numerical operations | NumPy |

## 🧠 ML Model Explanation

- **Model:** MobileNetV2, a compact convolutional neural network (CNN).
- **Weights:** trained on **ImageNet** (about 1.28 million images, 1000 classes) and downloaded by Keras.
- **Transfer learning:** instead of training a model from scratch, we reuse a network that already learned to
  recognise edges, textures, shapes and objects.
- **Pipeline:** upload → validate → fix orientation → RGB → resize 224×224 → MobileNetV2 preprocessing (pixels
  scaled to −1…1) → model → 1000 probabilities → top 5 → animal allowlist → confidence threshold → result.
- **Animal allowlist:** ImageNet classes **0–397** are animals. Two of them (51 *triceratops*, 69 *trilobite*) are
  extinct and are removed, leaving **396 supported animal classes**.
- **Labels:** the class names come from Keras' official ImageNet index. Nothing is hard-coded or random.
- **Confidence ≠ accuracy:** the percentage is the model's own probability for its top class. It can be
  confidently wrong.

### Important limitations (please read)

- The model knows only the 1000 ImageNet classes. **Some animals have no class of their own**, for example
  **deer, goats and dolphins**. Others are covered only through related classes (*ox* for cattle, *ram*/*bighorn*
  for sheep, *killer whale* for orcas, *cock*/*hen* for chickens, *drake* for ducks).
- It returns **one** main label even when several animals are visible.
- ImageNet has **no "person" class**, so human faces give unrelated labels; the app then shows a warning or
  "not confident enough".
- Dog breeds are split into 118 classes, so probability is shared between similar breeds.

---

## 📁 Project Structure

```
animal-vision/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 💻 Installation (Windows)

1. Install **Python 3.11 or 3.12** from https://www.python.org/downloads/ (tick **"Add Python to PATH"**).
   TensorFlow does not yet support every newest Python version, so avoid 3.13+ unless your installed TensorFlow
   release supports it.
2. Open **Command Prompt** (or the VS Code terminal) in the project folder and run:

```bat
cd path\to\animal-vision
py -3.12 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

(Use `py -3.11` if you installed Python 3.11.)

> PowerShell shows *"running scripts is disabled"*? Run
> `Set-ExecutionPolicy -Scope Process RemoteSigned` first, or use Command Prompt instead.

## ▶️ How to Run

```bat
venv\Scripts\activate
streamlit run app.py
```

The app opens at http://localhost:8501. Stop it with `Ctrl + C`.

### Run in VS Code

1. Install VS Code and the **Python** extension.
2. `File → Open Folder…` and choose `animal-vision`.
3. `Ctrl + Shift + P` → **Python: Select Interpreter** → choose the one inside `venv`.
4. `Terminal → New Terminal`, then run `streamlit run app.py`.

## 🐙 Upload to GitHub

1. Create a free account at https://github.com and click **New repository** (name: `animal-vision`, Public).
   Do **not** tick "Add README" (you already have one).
2. Install Git from https://git-scm.com/download/win, then in the project folder run:

```bat
git init
git add app.py requirements.txt README.md .gitignore
git commit -m "Initial commit: Animal Vision classifier"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/animal-vision.git
git push -u origin main
```

Never upload the `venv` folder (it is ignored by `.gitignore`).

## 🌐 Deploy on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io with your GitHub account.
2. Click **Create app** → choose your repository, branch `main`, main file path `app.py`.
3. Open **Advanced settings** and select **Python 3.11 or 3.12**.
4. Click **Deploy**. The first start takes a few minutes (TensorFlow installs, then the weights download on the
   first prediction).
5. Share the generated `https://….streamlit.app` link.

The free tier has limited memory. If the app restarts when you analyze an image, reboot it from the dashboard
and try a smaller image.

---

## 🧪 Test Cases and Expected Outputs

Run these manually in the app. (They are a checklist; nothing here claims they have all been executed on your
machine.)

| # | Test | Expected result |
|---|---|---|
| 1 | Clear photo of a dog (JPG) | Status *Supported animal identified*, category **Dogs** or **Wild Canines**, a breed-style label, confidence shown |
| 2 | Clear photo of a cat (PNG) | Label like *Tabby*, *Tiger cat* or *Egyptian cat*, category **Cats** |
| 3 | Lion / tiger / elephant photo (WEBP) | Matching label, categories **Wild Cats** / **Elephants** |
| 4 | Parrot or eagle photo | Category **Birds**, bird label such as *macaw* |
| 5 | Photo of a car, chair or building | Warning *Probably not a supported animal* (or *Not confident enough*) |
| 6 | Human face photo | Warning or *Not confident enough*; note that ImageNet has no person class |
| 7 | Empty (0-byte) file renamed `x.jpg` | Error: *The uploaded file is empty* |
| 8 | Text file renamed `x.png` | Error: *not a readable image… not a real image even though its name ends in…* |
| 9 | Truncated / corrupted JPG | Error: *appears to be corrupted* |
| 10 | `.gif` or `.bmp` file | Rejected by the uploader / *Unsupported file type* |
| 11 | PNG saved with a `.jpg` name | Works, with a note about the real format |
| 12 | Image > 10 MB | Error showing the size and the 10 MB limit |
| 13 | Image smaller than 32×32 px | Error: *too small* |
| 14 | 64×64 px image | Works, with a low-resolution warning |
| 15 | Photo with transparent background (PNG) | Works; transparency becomes white |
| 16 | Grayscale photo | Works normally |
| 17 | Very dark / very bright / blurry photo | Works, with a warning about image quality |
| 18 | Phone photo taken sideways (EXIF) | Preview and prediction use the corrected orientation |
| 19 | Animated WEBP | Info message: only the first frame is analysed |
| 20 | Analyze → Reset button | Image, results and uploader are cleared |
| 21 | Download TXT / CSV | Files download with the same prediction shown on screen |
| 22 | Turn Wi-Fi off before the first Analyze | Friendly error about the model download; press Analyze again once online |

### Sample expected output (values will differ for your own photo)

```
Status: Supported animal identified        Category: Cats
Predicted animal: Tabby
Confidence: 71.4% (threshold 35%)

Top 5 predictions
1. Tabby          71.4%  (animal)
2. Tiger cat      18.2%  (animal)
3. Egyptian cat    4.9%  (animal)
4. Lynx            1.1%  (animal)
5. Carton          0.6%  (non-animal class)
```

For a non-animal photo:

```
Status: Probably not a supported animal
Model's closest match (not accepted): Sports car   Confidence: 58.0%
The image does not appear to contain a supported animal.
```

For an unclear photo:

```
Status: Not confident enough
Unable to identify this image confidently. Please try another clear animal image.
```

---

## 🛠️ Common Errors and Solutions

| Problem | Solution |
|---|---|
| `streamlit` is not recognised | Activate the virtual environment (`venv\Scripts\activate`) and run `pip install -r requirements.txt` |
| `Could not find a version that satisfies the requirement tensorflow-cpu` | You are probably on an unsupported Python version. Install Python 3.11 or 3.12 and recreate the `venv` |
| *TensorFlow is not installed correctly* in the app | Re-run `pip install -r requirements.txt` inside the activated `venv`, then restart Streamlit |
| *The pretrained model could not be loaded* | Check your internet connection (weights download on first use) and press **Analyze Image** again |
| First prediction is slow | Normal: TensorFlow loads and the weights download once; later predictions are fast |
| Script execution disabled in PowerShell | `Set-ExecutionPolicy -Scope Process RemoteSigned` or use Command Prompt |
| Port already in use | `streamlit run app.py --server.port 8502` |
| Streamlit Cloud: build fails on TensorFlow | In **Advanced settings** pick Python 3.11 or 3.12 and redeploy |
| Streamlit Cloud: app restarts or runs out of memory | Reboot the app and use smaller images; free hosting has limited RAM |
| Page looks dark / hard to read | Streamlit menu (⋮) → **Settings → Theme → Light** |
| Labels look wrong for deer, goats, dolphins | These animals have no ImageNet class; see *Limitations* above |

## 🔎 Optional: verify the animal allowlist yourself

With the virtual environment active, this prints a few ImageNet labels so you can confirm the index ranges used
by `app.py`:

```python
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import decode_predictions
for i in (0, 51, 69, 291, 292, 397, 398):
    print(i, decode_predictions(np.eye(1000)[i:i+1], top=1)[0][0][1])
```

Expected: `0 tench`, `51 triceratops`, `69 trilobite`, `291 lion`, `292 tiger`, `397 puffer`, `398 abacus`.

## 📜 License / Disclaimer

Educational project. Predictions are estimates and are not guaranteed identifications. ImageNet and MobileNetV2
belong to their respective authors.
