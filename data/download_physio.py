"""Download and extract PhysioNet Challenge 2012 (set-a) dataset.

Follows the standard BRITS / CSDI / HyFAD PhysioNet preparation protocol.
"""

import argparse
import os
import tarfile
import requests
from tqdm import tqdm


PHYSIONET_URL = "https://physionet.org/files/challenge-2012/1.0.0/set-a.tar.gz?download"


def download_physionet(data_dir: str = "./data") -> str:
    os.makedirs(data_dir, exist_ok=True)
    tar_path = os.path.join(data_dir, "set-a.tar.gz")
    extract_dir = os.path.join(data_dir, "physio")
    set_a_dir = os.path.join(extract_dir, "set-a")

    if os.path.isdir(set_a_dir) and len(os.listdir(set_a_dir)) >= 4000:
        print(f"PhysioNet set-a already present at {set_a_dir}")
        return set_a_dir

    if not os.path.isfile(tar_path):
        print(f"Downloading PhysioNet 2012 set-a from {PHYSIONET_URL} ...")
        resp = requests.get(PHYSIONET_URL, stream=True, timeout=60)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(tar_path, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc="set-a.tar.gz"
        ) as bar:
            for chunk in resp.iter_content(chunk_size=1024 * 64):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))

    os.makedirs(extract_dir, exist_ok=True)
    print(f"Extracting {tar_path} to {extract_dir} ...")
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=extract_dir)

    print(f"Done. Extracted files in {set_a_dir}")
    return set_a_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PhysioNet 2012 set-a dataset")
    parser.add_argument("--data-dir", type=str, default="./data", help="Target data directory")
    args = parser.parse_args()
    download_physionet(args.data_dir)


if __name__ == "__main__":
    main()
