"""Build a demo input dataset from *held-out test speakers only* (actors 21-24).

examples/demo_dataset/
    recordings/*.wav           short clips + one ~40 s "monologue" + one corrupt file
    patients.csv               table in the shape a clinical study might use
                               (patient_id, visit, audio_path, true_emotion)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ser import audio, data  # noqa: E402
from ser.config import SAMPLE_RATE  # noqa: E402

OUT = ROOT / "examples" / "demo_dataset"
REC = OUT / "recordings"
REC.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

df = data.build_index()
test = df[df.split == "test"]

rows = []
picked = test.groupby("emotion").sample(3, random_state=1)
for k, (_, r) in enumerate(picked.iterrows()):
    name = f"clip_{k:02d}.wav"
    sf.write(REC / name, audio.load_audio(r.path), SAMPLE_RATE)
    rows.append({"patient_id": f"P{r.actor:03d}", "visit": 1 + k % 3,
                 "audio_path": f"recordings/{name}", "true_emotion": r.emotion})

# A long recording: one speaker, emotion drifting neutral -> sad -> fearful -> happy, with pauses.
spk = test[test.actor == 22]
parts = []
for emo in ["neutral", "neutral", "sad", "sad", "sad", "fearful", "fearful", "happy", "happy", "happy"]:
    clip = audio.trim_silence(audio.load_audio(spk[spk.emotion == emo].sample(1, random_state=len(parts)).path.iloc[0]))
    parts += [clip, np.zeros(int(rng.uniform(0.8, 2.0) * SAMPLE_RATE), dtype=np.float32)]
mono = np.concatenate(parts)
mono += rng.normal(0, 0.002, len(mono)).astype(np.float32)       # light background noise
sf.write(REC / "monologue_P022.wav", mono, SAMPLE_RATE)
rows.append({"patient_id": "P022", "visit": 4, "audio_path": "recordings/monologue_P022.wav",
             "true_emotion": ""})

(REC / "corrupt_P099.wav").write_bytes(b"not really audio")
rows.append({"patient_id": "P099", "visit": 1, "audio_path": "recordings/corrupt_P099.wav", "true_emotion": ""})

pd.DataFrame(rows).to_csv(OUT / "patients.csv", index=False)
print(f"Demo dataset: {len(rows)} rows -> {OUT} (monologue {len(mono)/SAMPLE_RATE:.1f}s)")
