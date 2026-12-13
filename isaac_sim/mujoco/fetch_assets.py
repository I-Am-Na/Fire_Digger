"""MuJoCo PostFire 환경의 외부 원본(NVIDIA Spot 정책·설정, Menagerie Spot Arm)을 .assets/에 내려받는다.
SPEC.md 8절의 고정 버전과 SHA-256을 확인하며, 이미 받은 파일은 해시가 맞으면 건너뛴다.
robot.py(build_robot)와 policy_io.py가 이 폴더를 asset_dir 기본값으로 쓴다. 받은 파일은 Git에 올리지 않는다.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ASSET_DIR = HERE / ".assets"
NVIDIA = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Samples/Policies/Spot_Policies"
MENAGERIE_REF = "526cc497b73413ecd990200b926be9357c6e6b26"
MENAGERIE_DIR = "boston_dynamics_spot"
MENAGERIE_RAW = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{MENAGERIE_REF}/{MENAGERIE_DIR}"
MENAGERIE_API = (f"https://api.github.com/repos/google-deepmind/mujoco_menagerie/contents/{MENAGERIE_DIR}/assets"
                 f"?ref={MENAGERIE_REF}")
SHA256 = {
    "spot_env.yaml": "397440818604ca7cf0cb79c6012325f2bba292029ad0c2d5df5fd64b531d2dbc",
    "spot_policy.pt": "d95d675e8b080d5c84a2a2779d165ff7ecd3e34d24b233c083242e615a3d589a",
    f"{MENAGERIE_DIR}/spot_arm.xml": "21dc1937f9c926162020616429d4b330ace498d8d09a70a19a4082baf07378cb",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get(url):
    with urlopen(Request(url, headers={"User-Agent": "fire-digger-fetch"}), timeout=60) as response:
        return response.read()


def fetch(url, path, expected=None):
    """받은 내용이 기대 해시와 다르면 저장하지 않고 실패한다."""
    if path.is_file() and (expected is None or sha256(path) == expected):
        return False
    data = get(url)
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError(f"SHA-256 불일치: {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return True


def main():
    parser = argparse.ArgumentParser(description="MuJoCo PostFire 외부 원본 내려받기")
    parser.add_argument("--asset-dir", type=Path, default=ASSET_DIR)
    args = parser.parse_args()
    root = args.asset_dir.resolve()

    jobs = [(f"{NVIDIA}/{name}", root / name, SHA256[name]) for name in ("spot_policy.pt", "spot_env.yaml")]
    xml = f"{MENAGERIE_DIR}/spot_arm.xml"
    jobs.append((f"{MENAGERIE_RAW}/spot_arm.xml", root / xml, SHA256[xml]))
    # 메시 목록은 고정 커밋의 GitHub 목록에서 읽는다. 개별 해시는 GitHub blob 해시(sha1)와 크기로 확인한다.
    listing = json.loads(get(MENAGERIE_API))
    meshes = [item for item in listing if item["type"] == "file"]
    for item in meshes:
        jobs.append((f"{MENAGERIE_RAW}/assets/{item['name']}", root / MENAGERIE_DIR / "assets" / item["name"], None))

    fetched = 0
    for url, path, expected in jobs:
        fetched += fetch(url, path, expected)
    for item in meshes:
        path = root / MENAGERIE_DIR / "assets" / item["name"]
        data = path.read_bytes()
        blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        if blob != item["sha"]:
            path.unlink()
            raise RuntimeError(f"메시 해시 불일치(다시 실행): {path.name}")
    print(f"{root}: 새로 받음 {fetched}개, 전체 {len(jobs)}개 확인 (메시 {len(meshes)}개)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
