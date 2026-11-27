# MudraSet — Indian Sign Language recognizer

A local webcam-based ISL learning and recognition prototype. It combines a pretrained isolated-sign classifier with a workflow for collecting examples and training a personal supplemental vocabulary.

## What is included

- Browser webcam and MediaPipe Hand Landmarker (21 landmarks per hand).
- Pretrained INCLUDE-50 subset classifier downloaded from `YojitArora/VSRS-V1-Models` at first launch. Its supported labels are limited to: `cellphone`, `good`, `hello`, `house`, `i`, `loud`, `quiet`, `red`, `shoes`, `teacher`, `time`.
- Expanded 50+ word/phrase learning reference covering greetings, everyday questions, responses, politeness, family, food, places and common actions. The guide is a dictionary-learning index, not extra pretrained model classes.
- Custom vocabulary sample collector and `train_custom.py` script. This lets you record actual examples from an ISL signer and train a supplemental classifier for additional signs.
- Prediction confidence, top matches, sentence builder and custom-sample counts.

## Important distinction about conversational phrases

The downloaded pretrained model does **not** recognize every conversational phrase. In particular, `How are you?`, `I am fine`, `What is your name?`, `My name is...`, `Thank you`, `Please`, `Sorry`, `Yes` and `No` are included in the learning guide but are not part of the 11 pretrained labels. Do not treat the phrase guide as proof of detection support.

ISL is a full language with its own grammar, regional variation, facial expressions and movement. A phrase such as “How are you?” may involve a sequence or movement, not one static hand pose. This starter project records normalized hand landmarks for isolated sign samples; it is not continuous sentence-level translation.

## Requirements

- Windows 10/11, macOS or Linux
- Python 3.11 recommended
- Webcam
- Internet on first run (Python packages, pretrained artifact and MediaPipe browser assets)
- Modern Chrome or Edge; camera access requires `localhost` or HTTPS

## Run on Windows

1. Extract the ZIP.
2. Install Python 3.11 if needed.
3. Double-click `run_windows.bat`.
4. Wait for dependencies and the base model to download.
5. Open `http://127.0.0.1:8000` if it does not open automatically.
6. Allow camera access and select **Start camera**.

## Run manually (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

## Add more words / phrases to the detector

1. Open MudraSet and start the webcam.
2. In **Teach MudraSet a new sign**, type a label such as `thank you`.
3. Hold the sign clearly and click **Save current hand sample**. Repeat at least 12 times for each label. Vary distance, position and lighting; collect examples from more than one signer if possible.
4. Collect samples for at least two labels. The classifier needs multiple classes to distinguish.
5. Stop the server with `Ctrl+C`.
6. In the project folder, run:

   ```powershell
   python train_custom.py
   ```

7. Restart the server. The supplemental model is loaded automatically and gets first chance to classify; if it is uncertain, the base pretrained model is used.

Samples are saved locally in `data/custom_samples.jsonl`; the trained add-on is `custom_model.joblib`. These files are created only after you collect/train. Back them up if you want to keep your custom vocabulary. Only collect signs with permission from the signer, and use examples checked by a fluent ISL signer.

**Quality note:** 12 examples is a minimum for a basic demo, not a guarantee of accuracy. For a useful model, collect substantially more varied examples, keep a separate test set, and validate with fluent signers. The training script reports the collected labels and saves a simple MLP; it is not a production-grade sequence model.

## How it works

1. MediaPipe runs in the browser and extracts 21 3D landmarks per hand.
2. The frontend normalizes landmarks into a 126-number vector (right-hand slot followed by left-hand slot).
3. FastAPI first checks the user-trained supplemental model, then falls back to the pretrained 11-class model.
4. The UI displays top predictions and allows a confirmed label to be added to a simple sentence builder.

## Limitations

- Bounded vocabulary only; not unrestricted ISL translation or a certified interpreter.
- The guide is for learning. Follow each dictionary entry's video and consult fluent ISL signers; do not infer a sign from the English gloss alone.
- Static landmark samples cannot reliably represent moving signs, two-handed sequences, facial grammar or sentence structure.
- Accuracy varies by signer, camera angle, lighting and hand visibility. A high confidence score is not proof that a prediction is correct.
- Do not rely on this prototype for medical, legal, emergency or other high-stakes communication.
- The camera feed is processed in the browser; normalized landmark numbers are sent only to the local FastAPI server.

## Attribution

- Pretrained model repository: https://huggingface.co/YojitArora/VSRS-V1-Models
- Project: https://github.com/YojitArora/VSRS
- Dataset: INCLUDE / INCLUDE-50, DOI https://doi.org/10.1145/3394171.3413528
- Dictionary learning reference: https://indiansignlanguage.org/

Check upstream model/dataset terms before redistribution, publication or commercial use. The ZIP includes integration code, not upstream pretrained weights; the model artifact downloads at first launch.
