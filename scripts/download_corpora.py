"""Download the publicly available emotional-speech corpora into data/raw/<corpus>/.

    python scripts/download_corpora.py tess emodb meld

Freely downloadable (done here):
  tess   Toronto Emotional Speech Set   Borealis/UofT Dataverse, CC BY-NC 4.0        ~280 MB
  emodb  Berlin Database of Emotional Speech (German)                              ~40 MB
  meld   MELD (Friends TV dialogues)    GPL-3.0; 10.9 GB of *video*. Streamed: each mp4
         is converted to 16 kHz mono WAV with ffmpeg and deleted, so the archive is never
         stored (peak extra disk ~ a few MB).
  (RAVDESS: `python -m ser download`; CREMA-D and Emozionalmente: see README.)

Need a licence / registration with the data owners (cannot be downloaded automatically):
  IEMOCAP (USC SAIL), MSP-Podcast (UT Dallas), SAVEE (Univ. of Surrey).
  Put the files in data/raw/<corpus>/ as described in ser/corpora.py and rebuild.
"""
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"


def _get(url, dest, retries=5):
    """Download with retries; write to a .part file and rename, so a failure never leaves a half file."""
    import time
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f)
            part.rename(dest)
            return
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def tess():
    out = RAW / "tess" / "audio"
    out.mkdir(parents=True, exist_ok=True)
    meta = json.load(urllib.request.urlopen(
        "https://borealisdata.ca/api/datasets/:persistentId/?persistentId=doi:10.5683/SP2/E8H2MF"))
    files = [(f["dataFile"]["id"], f["dataFile"]["filename"]) for f in meta["data"]["latestVersion"]["files"]
             if f["dataFile"]["filename"].lower().endswith(".wav")]
    todo = [(i, n) for i, n in files if not (out / n).exists()]
    print(f"TESS: {len(files)} files, {len(todo)} to download", flush=True)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda t: _get(f"https://borealisdata.ca/api/access/datafile/{t[0]}", out / t[1]), todo))
    print(f"TESS: {len(list(out.glob('*.wav')))} wav files", flush=True)


def emodb():
    out = RAW / "emodb"
    if (out / "wav").exists() and any((out / "wav").glob("*.wav")):
        return print("EmoDB already present")
    zp = out / "download.zip"
    _get("http://emodb.bilderbar.info/download/download.zip", zp)
    with zipfile.ZipFile(zp) as z:
        z.extractall(out)
    zp.unlink()
    print(f"EmoDB: {len(list((out / 'wav').glob('*.wav')))} wav files", flush=True)


def meld():
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out = RAW / "meld"
    for split in ("train", "dev", "test"):
        _get(f"https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/{split}_sent_emo.csv",
             out / f"{split}_sent_emo.csv")
    tmp = Path(tempfile.mkdtemp(prefix="meld_"))
    url = "http://web.eecs.umich.edu/~mihalcea/downloads/MELD.Raw.tar.gz"
    n_done = 0

    def convert(mp4: Path, wav: Path):
        wav.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-i", str(mp4), "-vn", "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", str(wav)], check=False)
        mp4.unlink(missing_ok=True)

    with urllib.request.urlopen(url, timeout=300) as resp, ThreadPoolExecutor(6) as ex:
        outer = tarfile.open(fileobj=resp, mode="r|gz")
        for m in outer:
            name = Path(m.name).name
            if name.endswith(".csv"):
                continue
            if name.endswith((".tar.gz", ".tgz")):                     # nested split archives
                split = {"train.tar.gz": "train", "dev.tar.gz": "dev", "test.tar.gz": "test"}.get(name, name)
                inner = tarfile.open(fileobj=outer.extractfile(m), mode="r|gz")
                futs = []
                for im in inner:
                    if not im.isfile() or not im.name.endswith(".mp4") or Path(im.name).name.startswith("._"):
                        continue
                    wav = out / "audio" / split / (Path(im.name).stem + ".wav")
                    if wav.exists():
                        continue
                    mp4 = tmp / f"{split}_{Path(im.name).name}"
                    with open(mp4, "wb") as f:
                        shutil.copyfileobj(inner.extractfile(im), f)
                    futs.append(ex.submit(convert, mp4, wav))
                    n_done += 1
                    if n_done % 1000 == 0:
                        print(f"  MELD: {n_done} clips extracted", flush=True)
                    if len(futs) > 64:                                  # keep the temp folder small
                        futs.pop(0).result()
                for f in futs:
                    f.result()
                print(f"  MELD {split}: done", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"MELD: {len(list((out / 'audio').rglob('*.wav')))} wav files", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["tess", "emodb", "meld"]:
        {"tess": tess, "emodb": emodb, "meld": meld}[name]()
