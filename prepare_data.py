import hashlib
import io
import json
import tarfile
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path("data")
DRAGON = "https://huggingface.co/datasets/lesc-unifi/dragon/resolve/b97e033b697162e9ace07653b42c982ab087c9b6/train/"
CORE = "https://huggingface.co/datasets/lioooox/T2I-CoReBench-Images/resolve/2350e0f664d849626df392cb93954b66019c18ee/"


def save(image, key):
    if min(image.size) < 256:
        raise ValueError("Image too small")
    square = ImageOps.fit(image.convert("RGB"), (256, 256), Image.Resampling.LANCZOS)
    square.save(ROOT / (key + ".jpg"), quality=90, subsampling=0)


def verified(key, row):
    path = ROOT / (key + ".jpg")
    return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == row["sha"]


def main():
    ROOT.mkdir(exist_ok=True)
    images = json.loads(Path("metadata/split.json").read_text(encoding="utf8"))[
        "images"
    ]
    for key, row in images.items():
        if row["model"] != "COCO" or verified(key, row):
            continue
        url = "https://images.cocodataset.org/train2017/" + row["file"]
        with urllib.request.urlopen(url, timeout=30) as response:
            content = response.read()
        with Image.open(io.BytesIO(content)) as image:
            save(image, key)
        if not verified(key, row):
            raise ValueError(f"Image hash differs: {key}")
    shards = sorted({row["shard"] for row in images.values() if "shard" in row})
    for shard in shards:
        missing = {
            key
            for key, row in images.items()
            if row.get("shard") == shard and not verified(key, row)
        }
        if not missing:
            continue
        with (
            urllib.request.urlopen(DRAGON + shard, timeout=200) as response,
            tarfile.open(fileobj=response, mode="r|*") as archive,
        ):
            for member in archive:
                key = Path(member.name).stem
                if key in missing and member.name.endswith(".png"):
                    with Image.open(
                        io.BytesIO(archive.extractfile(member).read())
                    ) as image:
                        save(image, key)
                    if not verified(key, images[key]):
                        raise ValueError(f"Image hash differs: {key}")
                    missing.remove(key)
                if not missing:
                    break
        if missing:
            raise ValueError(f"Missing images in {shard}: {len(missing)}")
    models = sorted(
        {row["model"] for row in images.values() if "original_group" in row}
    )
    for model in models:
        missing = {
            row["file"]: key
            for key, row in images.items()
            if row["model"] == model and not verified(key, row)
        }
        if not missing:
            continue
        with (
            urllib.request.urlopen(CORE + model + ".tar.gz", timeout=200) as response,
            tarfile.open(fileobj=response, mode="r|gz") as archive,
        ):
            for member in archive:
                if member.name not in missing:
                    continue
                key = missing.pop(member.name)
                image_bytes = io.BytesIO()
                with Image.open(
                    io.BytesIO(archive.extractfile(member).read())
                ) as image:
                    ImageOps.fit(
                        image.convert("RGB"), (1024, 1024), Image.Resampling.LANCZOS
                    ).save(image_bytes, "JPEG", quality=95, subsampling=0)
                if hashlib.sha256(image_bytes.getvalue()).hexdigest() != key:
                    raise ValueError(f"Intermediate JPEG hash differs: {key}")
                image_bytes.seek(0)
                with Image.open(image_bytes) as image:
                    save(image, key)
                if not verified(key, images[key]):
                    raise ValueError(f"Image hash differs: {key}")
                if not missing:
                    break
        if missing:
            raise ValueError(f"Missing images for {model}: {len(missing)}")
    print(f"Verified {len(images)} images")


if __name__ == "__main__":
    main()
