"""Train a small supplemental classifier from samples recorded in MudraSet."""
from pathlib import Path
import json
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "custom_samples.jsonl"
OUT = BASE / "custom_model.joblib"

if not DATA.exists():
    raise SystemExit("No samples yet. Use the Collect a new sign panel in the app first.")
rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
labels = [r["label"] for r in rows]
counts = {label: labels.count(label) for label in sorted(set(labels))}
small = {label: n for label, n in counts.items() if n < 12}
if small:
    print("Need at least 12 samples per sign. Current counts:")
    for label, n in counts.items(): print(f"  {label}: {n}/12")
    raise SystemExit(1)
X = np.asarray([r["features"] for r in rows], dtype=np.float32)
y = np.asarray(labels)
model = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=700, early_stopping=True, random_state=42))
model.fit(X, y)
joblib.dump({"model": model, "classes": model[-1].classes_.tolist()}, OUT)
print(f"Saved {OUT.name} with {len(counts)} custom signs and {len(rows)} samples.")
print("Restart the server to load the updated custom vocabulary.")
