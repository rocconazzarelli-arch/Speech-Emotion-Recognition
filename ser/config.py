"""Central configuration: paths, audio parameters, label set and data splits."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "ravdess"
CACHE_DIR = DATA_DIR / "cache"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

RAVDESS_URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"

# --- Audio front-end -------------------------------------------------------
SAMPLE_RATE = 16_000
TRIM_TOP_DB = 30          # silence trimming threshold (dB below peak)
CLIP_SECONDS = 3.0        # model input window
TRAIN_PAD_SECONDS = 3.5   # CNN training clips are padded to this, then randomly cropped to CLIP_SECONDS
SEGMENT_HOP_SECONDS = 1.5 # hop between windows when analysing long, free-speech recordings

N_FFT = 512               # 32 ms
HOP_LENGTH = 160          # 10 ms
N_MELS = 64
FMIN, FMAX = 50, 8000

# --- Labels ----------------------------------------------------------------
# RAVDESS filename field 3 -> emotion
RAVDESS_EMOTION_CODES = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised",
}
EMOTIONS = list(RAVDESS_EMOTION_CODES.values())
# Emotions grouped as "negative affect" - a proxy related to the anxiety / depression
# comorbidities relevant to patient monitoring. A screening signal, NOT a clinical measure.
NEGATIVE_EMOTIONS = ("sad", "fearful", "angry", "disgust")

# --- Speaker-independent split (actors never shared between splits) --------
# Odd actor IDs are male, even are female, so each split is gender balanced.
VAL_ACTORS = (19, 20)
TEST_ACTORS = (21, 22, 23, 24)

SEED = 42
AUDIO_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3", ".aiff", ".aif")
