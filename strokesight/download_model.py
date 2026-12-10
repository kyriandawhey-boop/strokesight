"""Download the MediaPipe pose model: python -m strokesight.download_model"""
import urllib.request

from .pose import DEFAULT_MODEL, MODEL_URL


def main() -> None:
    DEFAULT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    if DEFAULT_MODEL.exists():
        print(f"Model already present: {DEFAULT_MODEL}")
        return
    print(f"Downloading {MODEL_URL}")
    urllib.request.urlretrieve(MODEL_URL, DEFAULT_MODEL)
    print(f"Saved to {DEFAULT_MODEL}")


if __name__ == "__main__":
    main()
