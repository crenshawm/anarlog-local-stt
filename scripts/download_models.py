"""Downloads every model the server uses into models\\ (about 2.5 GB). Run once after install.

After this the server never needs the network: config.json has "offline": true.
"""
import io
import os
import sys
import tarfile
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["HF_HUB_OFFLINE"] = "0"

from stt_server.settings import CFG, MODELS_DIR  # noqa: E402  (also points HF_HOME at models\hf)

from huggingface_hub import snapshot_download  # noqa: E402

SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
SPEAKER_DIR = os.path.join(MODELS_DIR, "speaker")


def whisper_repos():
    cpu = CFG["model"]
    repos = [cpu if "/" in cpu else "Systran/faster-whisper-" + cpu, CFG["openvino_model"]]
    if CFG["openvino_final_model"]:
        repos.append(CFG["openvino_final_model"])
    return repos


def fetch(url):
    print("  " + url)
    with urllib.request.urlopen(url) as response:
        return response.read()


def main():
    for repo in whisper_repos():
        print("Hugging Face:", repo)
        snapshot_download(repo)

    os.makedirs(SPEAKER_DIR, exist_ok=True)
    fingerprint = os.path.join(SPEAKER_DIR, CFG["speaker_model"])
    if not os.path.exists(fingerprint):
        print("Speaker fingerprint model")
        # "recongition" is how the release tag is spelled upstream.
        data = fetch(SHERPA + "speaker-recongition-models/" + CFG["speaker_model"])
        with open(fingerprint, "wb") as f:
            f.write(data)

    segmentation = os.path.join(SPEAKER_DIR, CFG["speaker_segmentation_model"])
    if not os.path.exists(segmentation):
        print("Speaker segmentation model")
        folder = CFG["speaker_segmentation_model"].split("/")[0]
        archive = tarfile.open(fileobj=io.BytesIO(fetch(SHERPA + "speaker-segmentation-models/" + folder + ".tar.bz2")))
        wanted = [m for m in archive.getmembers() if m.name.endswith(("model.onnx", "LICENSE", "README.md"))]
        archive.extractall(SPEAKER_DIR, members=wanted, filter="data")

    print("Done. Models are in", MODELS_DIR)


if __name__ == "__main__":
    main()
