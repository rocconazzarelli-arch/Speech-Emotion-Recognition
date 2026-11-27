"""Loaders for every supported emotional-speech corpus, all returning the same table:

    path | corpus | speaker | emotion | label | gender | language | split | original_label | elicitation

`emotion` uses the RAVDESS vocabulary (ser.config.EMOTIONS) or None when the original class has no
counterpart (EmoDB boredom, IEMOCAP frustration, MSP contempt...). The 7-class unified taxonomy used
for the combined dataset is defined in ser/combined.py (which also maps calm -> neutral).

| corpus         | lang | speakers        | clips   | elicitation          | licence / access              |
|----------------|------|-----------------|---------|----------------------|-------------------------------|
| RAVDESS        | en   | 24 actors       | 1 440   | acted                | CC BY-NC-SA 4.0, public       |
| CREMA-D        | en   | 91 actors       | 7 442   | acted                | ODbL 1.0, public              |
| TESS           | en   | 2 actresses     | 2 800   | acted (single words) | CC BY-NC 4.0, public          |
| EmoDB          | de   | 10 actors       | 535     | acted                | free for research, public     |
| MELD           | en   | TV cast         | ~13 700 | TV dialogue (Friends)| GPL-3.0, public               |
| Emozionalmente | it   | 431 amateurs    | 6 902   | crowdsourced, acted  | CC BY 4.0, public             |
| IEMOCAP        | en   | 10 actors       | ~10 000 | dyadic, improvised   | licence from USC SAIL         |
| MSP-Podcast    | en   | 1 000s          | 100 000+| natural podcasts     | licence from UT Dallas        |
| SAVEE          | en   | 4 male actors   | 480     | acted                | registration, Univ. of Surrey |

Licensed corpora are loaded only if their files exist in data/raw/<corpus>/ (layouts below).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import data as ravdess
from .config import DATA_DIR, EMOTIONS

RAW = DATA_DIR / "raw"

CREMAD_CODES = {"ANG": "angry", "DIS": "disgust", "FEA": "fearful", "HAP": "happy",
                "NEU": "neutral", "SAD": "sad"}
EMOZ_CODES = {"anger": "angry", "disgust": "disgust", "fear": "fearful", "joy": "happy",
              "neutrality": "neutral", "sadness": "sad", "surprise": "surprised"}


def ravdess_index() -> pd.DataFrame:
    df = ravdess.build_index()
    return pd.DataFrame({
        "path": df.path, "corpus": "ravdess", "speaker": "ravdess_" + df.actor.astype(str),
        "actor": df.actor, "emotion": df.emotion, "label": df.label, "gender": df.gender,
        "language": "en", "split": df.split, "intensity": df.intensity,
        "original_label": df.emotion, "elicitation": "acted",
    })


def cremad_index(root: Path = RAW / "cremad") -> pd.DataFrame:
    demo = pd.read_csv(root / "VideoDemographics.csv").set_index("ActorID")
    rows = []
    for p in sorted((root / "AudioWAV").glob("*.wav")):
        actor, sentence, emo, level = p.stem.split("_")
        if emo not in CREMAD_CODES:
            continue
        rows.append({"path": str(p), "corpus": "cremad", "speaker": f"cremad_{actor}", "actor": int(actor),
                     "emotion": CREMAD_CODES[emo], "gender": demo.loc[int(actor), "Sex"].lower(),
                     "language": "en", "split": "train", "intensity": level,
                     "original_label": emo, "elicitation": "acted"})
    df = pd.DataFrame(rows)
    df["label"] = df.emotion.map(EMOTIONS.index)
    return df


def emozionalmente_index(root: Path = RAW / "emozionalmente" / "emozionalmente") -> pd.DataFrame:
    """Italian, crowdsourced (amateur actors, consumer microphones). Uses the authors' official
    speaker-independent train/dev/test split. Actor IDs are anonymised hashes."""
    meta = root / "metadata"
    samples = pd.read_csv(meta / "samples.csv")
    users = pd.read_csv(meta / "users.csv").set_index("username")
    split = pd.concat([pd.read_csv(meta / "split" / f"{s}.csv").assign(split=s)[["file_name", "split"]]
                       for s in ("train", "dev", "test")]).set_index("file_name")["split"]
    df = pd.DataFrame({
        "path": [str(root / "audio" / f) for f in samples.file_name],
        "corpus": "emozionalmente",
        "speaker": "emoz_" + samples.actor.str[:12],
        "actor": -1,
        "emotion": samples.emotion_expressed.map(EMOZ_CODES),
        "gender": samples.actor.map(users["gender"]).fillna("unknown"),
        "language": "it",
        "split": samples.file_name.map(split),
        "intensity": "n/a",
        "original_label": samples.emotion_expressed,
        "elicitation": "crowdsourced-acted",
    })
    df["label"] = df.emotion.map(EMOTIONS.index)
    return df



def _finish(rows, empty_msg=None):
    df = pd.DataFrame(rows)
    if df.empty:
        if empty_msg:
            print(empty_msg)
        return df
    df["label"] = [EMOTIONS.index(e) if isinstance(e, str) else -1 for e in df.emotion]
    return df


TESS_CODES = {"angry": "angry", "disgust": "disgust", "fear": "fearful", "happy": "happy",
              "neutral": "neutral", "ps": "surprised", "sad": "sad"}


def tess_index(root: Path = RAW / "tess" / "audio") -> pd.DataFrame:
    """OAF_back_angry.wav -> speaker OAF (older) / YAF (younger), word, emotion. Two female speakers."""
    rows = []
    for p in sorted(root.glob("*.wav")):
        parts = p.stem.split("_")
        emo = parts[-1].lower()
        spk = {"OA": "OAF", "YA": "YAF"}.get(parts[0].upper(), parts[0].upper())   # one file is named "OA_..."
        rows.append({"path": str(p), "corpus": "tess", "speaker": f"tess_{spk}", "actor": -1,
                     "emotion": TESS_CODES.get(emo), "gender": "female", "language": "en",
                     "split": "train", "intensity": "n/a", "original_label": emo, "elicitation": "acted"})
    return _finish(rows, f"TESS not found in {root}")


EMODB_CODES = {"W": "angry", "L": None, "E": "disgust", "A": "fearful", "F": "happy", "T": "sad", "N": "neutral"}
EMODB_GENDER = {"03": "male", "08": "female", "09": "female", "10": "male", "11": "male",
                "12": "male", "13": "female", "14": "female", "15": "male", "16": "female"}


def emodb_index(root: Path = RAW / "emodb" / "wav") -> pd.DataFrame:
    """03a01Fa.wav -> speaker 03, text a01, emotion letter F (German initials), version a."""
    rows = []
    for p in sorted(root.glob("*.wav")):
        spk, code = p.stem[:2], p.stem[5]
        rows.append({"path": str(p), "corpus": "emodb", "speaker": f"emodb_{spk}", "actor": int(spk),
                     "emotion": EMODB_CODES.get(code), "gender": EMODB_GENDER.get(spk, "unknown"),
                     "language": "de", "split": "train", "intensity": "n/a", "original_label": code,
                     "elicitation": "acted"})
    return _finish(rows, f"EmoDB not found in {root}")


MELD_CODES = {"anger": "angry", "disgust": "disgust", "fear": "fearful", "joy": "happy",
              "neutral": "neutral", "sadness": "sad", "surprise": "surprised"}
MELD_GENDER = {"Rachel": "female", "Monica": "female", "Phoebe": "female",
               "Ross": "male", "Chandler": "male", "Joey": "male"}


def meld_index(root: Path = RAW / "meld") -> pd.DataFrame:
    """Utterances from Friends; audio extracted to audio/<split>/dia{D}_utt{U}.wav. Official splits
    (split by dialogue, so the main cast appears in every split: NOT speaker-independent)."""
    rows = []
    for split in ("train", "dev", "test"):
        csv = root / f"{split}_sent_emo.csv"
        if not csv.exists():
            continue
        meta = pd.read_csv(csv)
        for r in meta.itertuples():
            p = root / "audio" / split / f"dia{r.Dialogue_ID}_utt{r.Utterance_ID}.wav"
            if not p.exists():
                continue
            emo = str(r.Emotion).lower()
            rows.append({"path": str(p), "corpus": "meld", "speaker": f"meld_{str(r.Speaker).strip()}",
                         "actor": -1, "emotion": MELD_CODES.get(emo),
                         "gender": MELD_GENDER.get(str(r.Speaker).strip(), "unknown"), "language": "en",
                         "split": split, "intensity": "n/a", "original_label": emo,
                         "elicitation": "TV dialogue"})
    return _finish(rows, f"MELD not found in {root}")


IEMOCAP_CODES = {"neu": "neutral", "hap": "happy", "exc": "happy", "sad": "sad", "ang": "angry",
                 "fea": "fearful", "sur": "surprised", "dis": "disgust"}


def iemocap_index(root: Path = RAW / "iemocap") -> pd.DataFrame:
    """Layout: data/raw/iemocap/Session{1-5}/dialog/EmoEvaluation/*.txt and
    Session{n}/sentences/wav/<dialog>/<utterance>.wav (the official IEMOCAP_full_release)."""
    import re
    rows = []
    for ev in sorted(root.glob("Session*/dialog/EmoEvaluation/*.txt")):
        sess = ev.parts[-4]
        for line in ev.read_text(errors="ignore").splitlines():
            m = re.match(r"\[.+\]\t(\S+)\t(\w+)\t", line)
            if not m:
                continue
            utt, code = m.groups()
            wav = root / sess / "sentences" / "wav" / utt.rsplit("_", 1)[0] / f"{utt}.wav"
            if not wav.exists():
                continue
            g = utt.split("_")[-1][0]
            rows.append({"path": str(wav), "corpus": "iemocap", "speaker": f"iemocap_{sess}_{g}", "actor": -1,
                         "emotion": IEMOCAP_CODES.get(code), "gender": {"F": "female", "M": "male"}.get(g, "unknown"),
                         "language": "en", "split": {"Session5": "test", "Session4": "dev"}.get(sess, "train"),
                         "intensity": "n/a", "original_label": code, "elicitation": "dyadic improvised/scripted"})
    return _finish(rows, f"IEMOCAP not found in {root} (licence required: https://sail.usc.edu/iemocap/)")


SAVEE_CODES = {"a": "angry", "d": "disgust", "f": "fearful", "h": "happy", "n": "neutral", "sa": "sad", "su": "surprised"}


def savee_index(root: Path = RAW / "savee") -> pd.DataFrame:
    """Layout: data/raw/savee/AudioData/{DC,JE,JK,KL}/{a,d,f,h,n,sa,su}NN.wav (4 male speakers)."""
    import re
    rows = []
    for p in sorted(root.glob("AudioData/*/*.wav")):
        code = re.match(r"([a-z]+)\d+", p.stem).group(1)
        spk = p.parent.name
        rows.append({"path": str(p), "corpus": "savee", "speaker": f"savee_{spk}", "actor": -1,
                     "emotion": SAVEE_CODES.get(code), "gender": "male", "language": "en",
                     "split": {"KL": "test", "JK": "dev"}.get(spk, "train"), "intensity": "n/a",
                     "original_label": code, "elicitation": "acted"})
    return _finish(rows, f"SAVEE not found in {root} (registration: http://kahlan.eps.surrey.ac.uk/savee/)")


MSP_CODES = {"A": "angry", "S": "sad", "H": "happy", "U": "surprised", "F": "fearful", "D": "disgust", "N": "neutral"}


def msppodcast_index(root: Path = RAW / "msppodcast") -> pd.DataFrame:
    """Layout: data/raw/msppodcast/Audios/*.wav + Labels/labels_consensus.csv
    (columns FileName, EmoClass, SpkrID, Gender, Split_Set)."""
    lab = root / "Labels" / "labels_consensus.csv"
    if not lab.exists():
        return _finish([], f"MSP-Podcast not found in {root} (licence required: UT Dallas MSP lab)")
    meta = pd.read_csv(lab)
    split_map = {"Train": "train", "Development": "dev", "Test1": "test"}
    rows = []
    for r in meta.itertuples():
        p = root / "Audios" / r.FileName
        if not p.exists() or r.Split_Set not in split_map:
            continue
        rows.append({"path": str(p), "corpus": "msppodcast", "speaker": f"msp_{r.SpkrID}", "actor": -1,
                     "emotion": MSP_CODES.get(r.EmoClass), "gender": str(r.Gender).lower(), "language": "en",
                     "split": split_map[r.Split_Set], "intensity": "n/a", "original_label": r.EmoClass,
                     "elicitation": "natural (podcasts)"})
    return _finish(rows)


LOADERS = {"ravdess": ravdess_index, "cremad": cremad_index, "tess": tess_index, "emodb": emodb_index,
           "meld": meld_index, "emozionalmente": emozionalmente_index, "iemocap": iemocap_index,
           "savee": savee_index, "msppodcast": msppodcast_index}

def build_all(corpora=tuple(LOADERS)) -> pd.DataFrame:
    """All available corpora (missing / unlicensed ones are skipped with a message)."""
    frames = []
    for c in corpora:
        try:
            df = LOADERS[c]()
        except FileNotFoundError as e:
            print(f"{c}: not available ({e})")
            continue
        if len(df):
            frames.append(df)
    return pd.concat(frames, ignore_index=True)
