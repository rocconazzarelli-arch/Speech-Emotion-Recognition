#!/usr/bin/env python
# coding: utf-8

# # SPEECH EMOTION RECOGNITION

# **Introduction to RAVDESS dataset**

# The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS) is a widely used dataset for research on emotion recognition in audio and audiovisual recordings. It contains 7,356 audio and video (audios and songs are the ones we are going to use) files produced by 24 professional actors (12 male, 12 female) who are native North American English speakers. Each actor vocalized two lexically matched statements in a neutral North American accent, expressing eight different emotions:
# neutral, calm, happy, sad, angry, fearful, disgust, and surprised — each at two intensity levels (normal and strong), with both speech and song modalities.
# 
# All recordings were captured in a professional environment with consistent high-quality audio and visual conditions. The dataset was designed to provide balanced, high-fidelity samples for emotion classification, speech analysis, multimodal learning, and affective computing research.
# 
# The RAVDESS dataset is publicly available and distributed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0) license.
# It can be freely accessed and downloaded from Zenodo at the following link:
# https://zenodo.org/records/1188976

# Import Modules

# In[1]:


# In this script I imported various libraries for data analysis, visualization, audio processing, and numerical computation:
# - pandas and NumPy for data manipulation and numerical operations.
# - seaborn and matplotlib.pyplot for data visualization and plotting.
# - librosa and librosa.display for loading, analyzing, and visualizing audio signals.
# - IPython.display.Audio for playing audio within a notebook.
# - warnings for managing and disabling warning messages.
# - jax and jax.numpy for optimized numerical computation with GPU/TPU acceleration.
# - os for interacting with the file system.
# Finally, the command warnings.filterwarnings('ignore') disables warning messages to prevent unnecessary output.


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import librosa
import librosa.display
from IPython.display import Audio
import warnings
import jax.numpy as jnp
import jax
import os


warnings.filterwarnings('ignore')


# ## Dataset Definition

# RAVDESS Dataset

# In[2]:


import os
import pandas as pd

RAVDESS_DIR_SPEECH = 'Audio_Speech_Actors_01-24'
file_paths = []

for actor_folder in os.listdir(RAVDESS_DIR_SPEECH):
    actor_path = os.path.join(RAVDESS_DIR_SPEECH, actor_folder)
    if os.path.isdir(actor_path):
        for filename in os.listdir(actor_path):
            if filename.endswith('.wav'):
                file_paths.append(os.path.join(actor_path, filename))

df_rav_speech = pd.DataFrame(file_paths, columns=['speech'])

# Correct emotion mapping (3rd element in filename)
emotion_map = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

# Extract emotion_id from filename correctly
df_rav_speech['emotion'] = df_rav_speech['speech'].apply(
    lambda x: emotion_map[os.path.basename(x).split('-')[2]]
)

# Extract actor_id (last field before .wav)
df_rav_speech['actor'] = df_rav_speech['speech'].apply(
    lambda x: int(os.path.basename(x).split('-')[-1].split('.')[0])
)

# Optional: add gender (odd = male, even = female)
df_rav_speech['gender'] = df_rav_speech['actor'].apply(lambda x: 'male' if x % 2 != 0 else 'female')

print(df_rav_speech.head())
print("\n=== EMOTION DISTRIBUTION ===")
print(df_rav_speech['emotion'].value_counts())


# In[3]:


import os
import pandas as pd

RAVDESS_DIR_SONG = 'Audio_Song_Actors_01-24'
file_paths = []

for actor_folder in os.listdir(RAVDESS_DIR_SONG):
    actor_path = os.path.join(RAVDESS_DIR_SONG, actor_folder)
    if os.path.isdir(actor_path):
        for filename in os.listdir(actor_path):
            if filename.endswith('.wav'):
                file_paths.append(os.path.join(actor_path, filename))

df_rav_songs = pd.DataFrame(file_paths, columns=['speech'])

# Correct emotion mapping (3rd element in filename)
emotion_map = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

# Extract emotion_id from filename correctly
df_rav_songs['emotion'] = df_rav_songs['speech'].apply(
    lambda x: emotion_map[os.path.basename(x).split('-')[2]]
)

# Extract actor_id (last field before .wav)
df_rav_songs['actor'] = df_rav_songs['speech'].apply(
    lambda x: int(os.path.basename(x).split('-')[-1].split('.')[0])
)

# Optional: add gender (odd = male, even = female)
df_rav_songs['gender'] = df_rav_songs['actor'].apply(lambda x: 'male' if x % 2 != 0 else 'female')

print(df_rav_songs.head())
print("\n=== EMOTION DISTRIBUTION ===")
print(df_rav_songs['emotion'].value_counts())


# Combine the two RAVDESS's datasets

# In[4]:


# %% Combine RAVDESS speech and song datasets

import pandas as pd

# Ensure both have identical columns
common_cols = ['speech', 'emotion', 'actor', 'gender']

# Combine
df_rav = pd.concat(
    [df_rav_speech[common_cols], df_rav_songs[common_cols]],
    ignore_index=True
)

# Sanity checks
print(f"Combined RAVDESS dataset: {len(df_rav)} samples")
print("\n=== FIRST ROWS ===")
print(df_rav.head())

print("\n=== EMOTION DISTRIBUTION ===")
print(df_rav['emotion'].value_counts())

print("\n=== GENDER DISTRIBUTION ===")
print(df_rav['gender'].value_counts())


# ## Data Information

# Dataset information for RAVDESS

# In[5]:


import pandas as pd

# Assuming your DataFrame is named df_rav
print("\n=== FIRST ROWS OF THE RAVDESS DATASET ===")
print(df_rav.head())

print("\n=== DATASET INFO ===")
df_rav.info()   # shows columns, data types, and non-null counts

print("\n=== DATASET SHAPE ===")
print(f"Number of rows: {df_rav.shape[0]}")
print(f"Number of columns: {df_rav.shape[1]}")

print("\n=== AVAILABLE COLUMNS ===")
print(df_rav.columns.tolist())

print("\n=== UNIQUE EMOTIONS ===")
print(df_rav['emotion'].unique())

print("\n=== UNIQUE ACTORS ===")
print(df_rav['actor'].nunique(), "actors found")
print(sorted(df_rav['actor'].unique()))

print("\n=== DESCRIPTIVE STATISTICS (NUMERIC COLUMNS) ===")
print(df_rav.describe())

print("\n=== MISSING VALUES PER COLUMN ===")
print(df_rav.isnull().sum())

print("\n=== EMOTION DISTRIBUTION ===")
print(df_rav['emotion'].value_counts())


# ## Features' Extraction

# MFCC, or Mel-Frequency Cepstral Coefficients, is a widely used feature extraction technique in speech and audio processing. Its primary purpose is to convert an audio signal into a compact numerical representation that captures its most important characteristics. This makes it particularly useful for applications such as speech recognition, speaker identification, and music genre classification.
# 
# One of the main reasons for using MFCC is that it mimics how the human ear perceives sound. The human auditory system is more sensitive to lower frequencies than higher ones, and MFCC applies a transformation based on the Mel scale, which aligns with this perception. This makes the extracted features more meaningful for tasks involving speech and audio classification.
# 
# MFCC focuses on capturing the timbre, or tone quality, of the sound, which is crucial in speech and music analysis. By reducing the complexity of the data while retaining its essential characteristics, MFCC makes it easier to classify and recognize audio patterns.
# 
# Additionally, MFCC helps normalize variations in speech. Different speakers have unique tones, accents, and speeds, but the phonetic content of their speech remains similar. By converting audio signals into MFCC feature vectors, we create a more consistent representation, which improves the accuracy of speech recognition systems.

# Extraction of MFCC for RAVDESS

# In[6]:


import os
import numpy as np
import librosa
from sklearn.preprocessing import LabelEncoder
from typing import Tuple, List


# =======================
SR         = 22050
N_MFCC     = 20
N_FFT      = 2048
HOP_LENGTH = 512
FIXED_SECONDS = 4.0  # not strictly needed for "stats", but keeps things consistent

# =======================
# COMMON HELPERS
# =======================
def load_mono(path: str, sr: int = SR) -> Tuple[np.ndarray, int]:
    y, sr = librosa.load(path, sr=sr, mono=True)
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))
    return y, sr

def mfcc_stats(y: np.ndarray, sr: int,
               n_mfcc: int = N_MFCC,
               n_fft: int = N_FFT,
               hop_length: int = HOP_LENGTH) -> np.ndarray:
    """
    120-dim feature vector: [MFCC_mean, MFCC_std, Δ_mean, Δ_std, ΔΔ_mean, ΔΔ_std]
    with n_mfcc=20 -> 6*20=120.
    """
    M  = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    D  = librosa.feature.delta(M)
    DD = librosa.feature.delta(M, order=2)
    feats = np.concatenate([M.mean(1), M.std(1), D.mean(1), D.std(1), DD.mean(1), DD.std(1)]).astype(np.float32)
    return feats

# Optional, only if you want to standardize clip length before features
def pad_or_trim_seconds(y: np.ndarray, sr: int, seconds: float = FIXED_SECONDS) -> np.ndarray:
    target = int(sr * seconds)
    if len(y) < target:
        return np.pad(y, (0, target - len(y)), mode="constant")
    return y[:target]

# =======================
# RAVDESS BUILDERS
# =======================
RAV_EMOTION_MAP = {
    1: "neutral", 2: "calm", 3: "happy", 4: "sad",
    5: "angry", 6: "fearful", 7: "disgust", 8: "surprised"
}

def ravdess_paths(root: str) -> List[str]:
    for actor in sorted(os.listdir(root)):
        adir = os.path.join(root, actor)
        if not os.path.isdir(adir): 
            continue
        for f in sorted(os.listdir(adir)):
            if f.lower().endswith(".wav"):
                yield os.path.join(adir, f)

def ravdess_parse(path: str) -> Tuple[str, int]:
    """Return (emotion_label, actor_id) from a RAVDESS filename."""
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split("-")  # e.g., 03-01-05-01-02-02-01
    emotion_id = int(parts[2])          # 3rd field
    actor_id   = int(parts[6])          # 7th field
    return RAV_EMOTION_MAP[emotion_id], actor_id

def build_ravdess(root: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, LabelEncoder]:
    X_list, y_list, groups = [], [], []
    for path in ravdess_paths(root):
        label, actor = ravdess_parse(path)
        y, sr = load_mono(path, SR)
        # (optional) normalize duration for consistency
        y = pad_or_trim_seconds(y, sr, FIXED_SECONDS)
        feats = mfcc_stats(y, sr)   # -> 120 dims
        X_list.append(feats)
        y_list.append(label)
        groups.append(actor)

    X = np.stack(X_list, axis=0)
    le = LabelEncoder()
    y = le.fit_transform(y_list)
    groups = np.asarray(groups)
    print(f"[RAVDESS] X shape: {X.shape} (should be N x 120) | classes: {list(le.classes_)}")
    return X, y, groups, le


# Applying the functions for both datasets

# In[7]:


# %% 
# =======================
# MAIN (build both if present)
# =======================
if __name__ == "__main__":
    if os.path.isdir(RAVDESS_DIR_SONG):
        X_rav_song, y_rav_song, g_rav_song, le_rav_song = build_ravdess(RAVDESS_DIR_SONG)
    else:
        print(f"RAVDESS SONG dir not found: {RAVDESS_DIR_SONG}")

    if os.path.isdir(RAVDESS_DIR_SPEECH):
        X_rav_speech, y_rav_speech, g_rav_speech, le_rav_speech = build_ravdess(RAVDESS_DIR_SONG)
    else:
        print(f"RAVDESS SPEECH dir not found: {RAVDESS_DIR_SPEECH}")

    if os.path.isdir(TESS_DIR):
        X_tess, y_tess, g_tess, le_tess = build_tess(TESS_DIR)
    else:
        print(f"TESS dir not found: {TESS_DIR}")


# Combine the two RAVDESS datasets

# In[8]:


# %% Combine RAVDESS speech and song datasets

if 'X_rav_song' in locals() and 'X_rav_speech' in locals():
    # 1) Concatenate along samples axis
    X_rav = np.concatenate([X_rav_song, X_rav_speech], axis=0)
    y_rav = np.concatenate([y_rav_song, y_rav_speech], axis=0)
    g_rav = np.concatenate([g_rav_song, g_rav_speech], axis=0)

    # 2) Use one of the encoders (identical label sets)
    le_rav = le_rav_speech

    print(f"[COMBINED RAVDESS] X shape: {X_rav.shape} | y: {y_rav.shape} | groups: {g_rav.shape}")
    print(f"[COMBINED RAVDESS] Classes: {list(le_rav.classes_)}")

else:
    print("Error: one or both RAVDESS subsets not found. Run build_ravdess() first for both song and speech.")


# Split training and testing datasets

# In[10]:


from sklearn.model_selection import train_test_split, GroupShuffleSplit

def split_dataset(X, y, test_size=0.2, random_state=42, groups=None):
    """
    Split the dataset into train and test sets according to a given percentage.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_samples, n_features)
    y : np.ndarray
        Label vector (n_samples,)
    test_size : float, optional
        Fraction of the dataset to include in the test split (default 0.2 → 80/20 split)
    random_state : int, optional
        Random seed for reproducibility
    groups : np.ndarray or None, optional
        Optional group labels (e.g., actor IDs) for group-aware splitting

    Returns
    -------
    X_train, X_test, y_train, y_test : np.ndarray
        Train/test splits of features and labels
    """
    if groups is not None:
        # Group-aware split (e.g. RAVDESS actor-based)
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(gss.split(X, y, groups=groups))
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        print(f"Group-aware split → train: {len(train_idx)}, test: {len(test_idx)}")
    else:
        # Regular stratified split (maintains label balance)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        print(f"Stratified split → train: {len(y_train)}, test: {len(y_test)}")
    
    return X_train, X_test, y_train, y_test


# Applying ths split

# In[11]:


# %%
# Apply the split to RAVDESS and TESS (group-aware by default)

# RAVDESS (groups = actor IDs)
if 'X_rav' in locals():
    Xr_tr, Xr_te, yr_tr, yr_te = split_dataset(
        X_rav, y_rav, test_size=0.2, random_state=42, groups=g_rav
    )
    print(f"RAVDESS → X_train: {Xr_tr.shape}, X_test: {Xr_te.shape}")
else:
    print("RAVDESS features not found (X_rav, y_rav, g_rav). Run the extraction cell first.")

# TESS (groups = speaker code, e.g., OAF/YAF or per-speaker if you set it so)
if 'X_tess' in locals():
    Xt_tr, Xt_te, yt_tr, yt_te = split_dataset(
        X_tess, y_tess, test_size=0.2, random_state=42, groups=g_tess
    )
    print(f"TESS → X_train: {Xt_tr.shape}, X_test: {Xt_te.shape}")
else:
    print("TESS features not found (X_tess, y_tess, g_tess). Run the extraction cell first.")


# ## CLASSIFICATION TASK

# We next tackle emotion classification with sequence-aware deep models—specifically LSTM, GRU, and CNN architectures—training them on the rich RAVDESS corpus and reserving the TESS dataset exclusively for evaluation. This setup lets the recurrent models capture temporal prosody directly from spectro-temporal features while the CNN baseline highlights local spectral patterns, giving a balanced comparison across modeling paradigms. By training on RAVDESS and testing on TESS we also probe each architecture’s ability to generalize across speakers and recording conditions, which is essential for deploying speech emotion recognition in real-world scenarios.
# 

# ## LSTM with Keras

# This chapter extends the speech emotion recognition pipeline with an LSTM that processes fixed-length MFCC sequences, capturing how emotional cues shift over time instead of relying on aggregated descriptors. We pad or truncate each waveform into MFCC tensors, feed them through one or two LSTM layers with dropout, then project to eight classes using class-balanced cross-entropy. Validation accuracy and confusion matrices reveal which emotions gain most from temporal modeling, and we contrast the results with earlier CNN/MLP baselines to highlight the advantages of sequence-aware architectures.

# Pre-processing the dataset

# In[12]:


# %%  RAVDESS → train/valid/test (flat 120-d features for MLP/CNN)

import numpy as np
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


# 1) Convert numeric labels back to string form
y_rav_str  = le_rav.inverse_transform(y_rav)

# 🔁 Merge labels: map 'calm' → 'neutral' (TESS has no 'calm')
y_rav_str = np.where(y_rav_str == 'calm', 'neutral', y_rav_str)

# 2) Build a COMMON label encoder across both datasets
common_le = LabelEncoder()
common_le.fit(np.unique(np.concatenate([y_rav_str])))

y_rav_enc  = common_le.transform(y_rav_str)
num_emotions = len(common_le.classes_)

# 3) One-hot encode in the common label space
y_rav_oh  = to_categorical(y_rav_enc,  num_classes=num_emotions)

# 4) KEEP FEATURES FLAT (best for MFCC stats): (N, 120)
X_rav_flat  = X_rav  # (N_rav, 120)

# 5) Split RAVDESS into train / validation (label-balanced) / test
X_train, X_test, y_train, y_test = train_test_split(
    X_rav_flat, y_rav_oh, test_size=0.2, random_state=42, stratify=y_rav_enc
)

X_train, X_valid, y_train, y_valid = train_test_split(
    X_train, y_train, test_size=0.1, random_state=42, stratify=np.argmax(y_train, axis=1)
)


print("Train:", X_train.shape, y_train.shape)
print("Valid:", X_valid.shape, y_valid.shape)
print("Test :", X_test.shape, y_test.shape)
print("Classes (common):", list(common_le.classes_))


# Standardize the features

# In[13]:


# %%
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler().fit(X_train)  # fit ONLY on training set
X_train = scaler.transform(X_train)
X_valid = scaler.transform(X_valid)
X_test  = scaler.transform(X_test)      


# Create the LSTM Model

# In[14]:


# %%
from keras.models import Sequential
from keras.layers import Dense, Dropout, BatchNormalization
from keras.optimizers import Adam
from keras.regularizers import l2
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

input_dim   = X_train.shape[1]
num_classes = y_train.shape[1]

model = Sequential([
    Dense(256, kernel_regularizer=l2(1e-4), input_shape=(input_dim,)),
    BatchNormalization(), 
    # ReLU is a better fit than tanh on standardized features
    # (BN makes training stabler across corpora)
    # You can also try GELU if available.
    # keras.activations.relu is default
    Dense(256, activation='relu'),
    Dropout(0.35),

    Dense(128, kernel_regularizer=l2(1e-4), activation='relu'),
    BatchNormalization(),
    Dropout(0.35),

    Dense(128, activation='relu'),
    Dropout(0.35),

    Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)


# Definition of the policy of trainings

# In[15]:


callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', patience=5, factor=0.5, min_lr=1e-5, verbose=1)
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_valid, y_valid),
    epochs=120,
    batch_size=64,
    callbacks=callbacks,
    verbose=1
)

# === Model training ===
history = model.fit(
    X_train, y_train,
    validation_data=(X_valid, y_valid),
    epochs=120,
    batch_size=64,
    callbacks=callbacks,
    verbose=1
)


# ## Plot, Compare and Comment the results of LSTM

# Evaluation of the LSTM on the testing set and then plot the history of the loss function and accuracy

# In[16]:


# %%
# === Evaluate model on test set ===
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)

print(f"Test set: ")
print(f"----------------------------------")
print(f"Test Loss:     {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")


# In[17]:


# %%
import matplotlib.pyplot as plt

# === Plot training vs validation accuracy ===
acc = history.history.get('accuracy', [])
val_acc = history.history.get('val_accuracy', [])
epochs = range(1, len(acc) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs, acc, label='Training Accuracy', marker='o')
plt.plot(epochs, val_acc, label='Validation Accuracy', marker='s')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('RAVDESS Training and Validation Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# In[18]:


# === Plot training vs validation loss ===
loss = history.history.get('loss', [])
val_loss = history.history.get('val_loss', [])
epochs = range(1, len(loss) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs, loss, label='Training Loss', marker='o')
plt.plot(epochs, val_loss, label='Validation Loss', marker='s')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('RAVDESS Training and Validation Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# ## GRU with Keras

# This chapter extends the speech emotion recognition pipeline with a GRU that ingests fixed-length MFCC sequences, letting us track how emotional cues evolve over time rather than relying on aggregated descriptors. Each waveform is padded or truncated into MFCC tensors, passed through one or two GRU layers with dropout, then mapped to eight classes via class-balanced cross-entropy. We monitor validation accuracy and inspect confusion matrices to see which emotions benefit most from the gated recurrent modeling, and we compare outcomes against the earlier CNN/MLP baselines to underscore the value of sequence-aware architectures.

# Pre-processing the dataset

# In[19]:


# %% [1] Data prep for GRU  (RAVDESS → train/valid/test)
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical


# Shapes: X_* = (N, 120) from mfcc_stats

# 1) Convert numeric labels to strings
y_rav_str  = le_rav.inverse_transform(y_rav)

# 2) Merge label space: map 'calm' -> 'neutral' (TESS has no 'calm')
y_rav_str = np.where(y_rav_str == 'calm', 'neutral', y_rav_str)

# 3) Build common encoder across both datasets
common_le = LabelEncoder()
common_le.fit(np.unique(np.concatenate([y_rav_str])))

y_rav_enc  = common_le.transform(y_rav_str)
num_emotions = len(common_le.classes_)

# 4) One-hot encode
y_rav_oh  = to_categorical(y_rav_enc,  num_classes=num_emotions)

# 5) Split RAVDESS into train/valid (keep label balance)
X_train_flat, X_test_flat, y_train, y_test = train_test_split(
    X_rav, y_rav_oh, test_size=0.2, random_state=42, stratify=y_rav_enc
)

X_train_flat, X_valid_flat, y_train, y_valid = train_test_split(
    X_train_flat, y_train, test_size=0.1, random_state=42, stratify=np.argmax(y_train, axis=1)
)

# 6) Standardize features (fit on train only), then reshape to sequences (T=120, F=1)
scaler = StandardScaler().fit(X_train_flat)
X_train = scaler.transform(X_train_flat).reshape((-1, 120, 1))
X_valid = scaler.transform(X_valid_flat).reshape((-1, 120, 1))
X_test  = scaler.transform(X_test_flat ).reshape((-1, 120, 1))

print("Train:", X_train.shape, y_train.shape)
print("Valid:", X_valid.shape, y_valid.shape)
print("Test :", X_test.shape,  y_test.shape)
print("Classes:", list(common_le.classes_))


# Create the GRU model

# In[20]:


# %% [2] GRU model
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam

timesteps  = X_train.shape[1]   # 120
feat_dim   = X_train.shape[2]   # 1
num_classes = y_train.shape[1]

model = Sequential([
    GRU(128, return_sequences=True, input_shape=(timesteps, feat_dim)),
    Dropout(0.3),
    GRU(64, return_sequences=False),
    BatchNormalization(),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer=Adam(1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()


# GRU policies of trainings definition

# In[ ]:


# %% [3] Train with callbacks
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', patience=5, factor=0.5, min_lr=1e-5, verbose=1)
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_valid, y_valid),
    epochs=100,
    batch_size=64,
    shuffle=True,
    callbacks=callbacks,
    verbose=1
) 


# ## Plot, Compare and Comment the results of GRU

# Evaluation of the GRU on the testing set and then plot the history of the loss function and accuracy

# In[ ]:


# %% [4] Evaluate 
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)

print(f"Test set: test dataset")
print(f"----------------------------------")
print(f"Test Loss:     {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")


# In[ ]:


# %% [5] Plot training vs validation accuracy
import matplotlib.pyplot as plt

acc = history.history.get('accuracy', [])
val_acc = history.history.get('val_accuracy', [])
epochs = range(1, len(acc) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs, acc, label='Training Accuracy', marker='o')
plt.plot(epochs, val_acc, label='Validation Accuracy', marker='s')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('RAVDESS Training and Validation Accuracy (GRU)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# In[ ]:


# %% [5] Plot training vs validation accuracy
import matplotlib.pyplot as plt

acc = history.history.get('accuracy', [])
val_acc = history.history.get('val_accuracy', [])
epochs = range(1, len(acc) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs, acc, label='Training Accuracy', marker='o')
plt.plot(epochs, val_acc, label='Validation Accuracy', marker='s')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('RAVDESS Training and Validation Accuracy (GRU)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# ## CNN with Keras

# Swap the GRU focus for CNN framing: describe how MFCC tensors feed a stack of temporal/spatial convolutions plus pooling, then dense layers for eight-way classification with class-balanced cross-entropy. Highlight how convolutional filters capture local spectral-temporal motifs, note the validation-accuracy tracking and confusion-matrix inspection to see which emotions gain from pattern sharing, and close by comparing results against the earlier GRU/MLP baselines to emphasize the advantages (or limits) of convolutional feature extraction.

# Pre-processing the dataset

# In[ ]:


# %% [1] Data prep for GRU  (RAVDESS → train/valid/test)
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical


# Shapes: X_* = (N, 120) from mfcc_stats

# 1) Convert numeric labels to strings
y_rav_str  = le_rav.inverse_transform(y_rav)

# 2) Merge label space: map 'calm' -> 'neutral' (TESS has no 'calm')
y_rav_str = np.where(y_rav_str == 'calm', 'neutral', y_rav_str)

# 3) Build common encoder across both datasets
common_le = LabelEncoder()
common_le.fit(np.unique(np.concatenate([y_rav_str])))

y_rav_enc  = common_le.transform(y_rav_str)
num_emotions = len(common_le.classes_)

# 4) One-hot encode
y_rav_oh  = to_categorical(y_rav_enc,  num_classes=num_emotions)

# 5) Split RAVDESS into train/valid (keep label balance)
X_train_flat, X_test_flat, y_train, y_test = train_test_split(
    X_rav, y_rav_oh, test_size=0.2, random_state=42, stratify=y_rav_enc
)

X_train_flat, X_valid_flat, y_train, y_valid = train_test_split(
    X_train_flat, y_train, test_size=0.1, random_state=42, stratify=np.argmax(y_train, axis=1)
)

# 6) Standardize features (fit on train only), then reshape to sequences (T=120, F=1)
scaler = StandardScaler().fit(X_train_flat)
X_train = scaler.transform(X_train_flat).reshape((-1, 120, 1))
X_valid = scaler.transform(X_valid_flat).reshape((-1, 120, 1))
X_test  = scaler.transform(X_test_flat ).reshape((-1, 120, 1))

print("Train:", X_train.shape, y_train.shape)
print("Valid:", X_valid.shape, y_valid.shape)
print("Test :", X_test.shape,  y_test.shape)
print("Classes:", list(common_le.classes_))


# Create the CNN Model

# In[ ]:


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, BatchNormalization, ReLU,
                                     MaxPooling2D, GlobalAveragePooling2D,
                                     Dropout, Dense)
from tensorflow.keras.optimizers import Adam

input_shape = (120, 1, 1)           # matches the prep cell
num_classes = y_train.shape[1]

cnn = Sequential([
    Conv2D(32, (3, 1), padding='same', input_shape=input_shape),
    BatchNormalization(), ReLU(),
    MaxPooling2D(pool_size=(2, 1)),

    Conv2D(64, (3, 1), padding='same'),
    BatchNormalization(), ReLU(),
    MaxPooling2D(pool_size=(2, 1)),

    Conv2D(128, (3, 1), padding='same'),
    BatchNormalization(), ReLU(),
    MaxPooling2D(pool_size=(2, 1)),

    GlobalAveragePooling2D(),
    Dropout(0.3),
    Dense(num_classes, activation='softmax')
])

cnn.compile(optimizer=Adam(1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
cnn.summary()


# CNN policies of trainings definition

# In[ ]:


# %% [3] Train CNN model with callbacks
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Define callbacks for better convergence and early stopping
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        patience=5,
        factor=0.5,
        min_lr=1e-5,
        verbose=1
    )
]

# Train CNN model
history = cnn.fit(
    X_train, y_train,
    validation_data=(X_valid, y_valid),
    epochs=100,
    batch_size=64,
    shuffle=True,
    callbacks=callbacks,
    verbose=1
)


# ## Plot, Compare and Comment the results of CNN

# Evaluation of the CNN on the testing set and then plot the history of the loss function and accuracy

# In[ ]:


# %% [4] Evaluate on test set
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)

print(f"Test set: test dataset")
print(f"----------------------------------")
print(f"Test Loss:     {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")


# In[ ]:


# %% [5] Plot training vs validation accuracy
import matplotlib.pyplot as plt

acc = history.history.get('accuracy', [])
val_acc = history.history.get('val_accuracy', [])
epochs = range(1, len(acc) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs, acc, label='Training Accuracy', marker='o')
plt.plot(epochs, val_acc, label='Validation Accuracy', marker='s')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('RAVDESS Training and Validation Accuracy (CNN)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# In[ ]:


# %% [5] Plot training vs validation accuracy
import matplotlib.pyplot as plt

acc = history.history.get('accuracy', [])
val_acc = history.history.get('val_accuracy', [])
epochs = range(1, len(acc) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs, acc, label='Training Accuracy', marker='o')
plt.plot(epochs, val_acc, label='Validation Accuracy', marker='s')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('RAVDESS Training and Validation Accuracy (CNN)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

