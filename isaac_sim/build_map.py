"""PC A의 정밀 지형에서 V2-low 탄 나무 맵을 만들고 PC B에 설치한다.
기존 지형·연기·낙엽·나무 생성기와 OpenUSD를 사용하며 Isaac Sim 앱은 띄우지 않는다.
PC A에서 --pack으로 만든 ZIP을 이 파일 옆에 두면 PC B에서는 표준 Python만 필요하다.
더미당 250장을 별도 USD 레이어에 저장하고 PC B용 높이맵·열화상 경로를 설정한다.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parent
WORLD = Path("postfire_world_refined_smooth_v2_low")
LITTER = WORLD / "effects_litter"
SCENE = LITTER / "Smooth_Trees.usda"
LEAVES = LITTER / "Leaves_250.usdc"
BASE = WORLD / "Spot_STEP2_refined_smooth_v2_low.usdc"
SEED = Path("assets/Spot_STEP2_refined.usdc")
ARCHIVE = "Fire_Digger_v2_low_trees.zip"
MANIFEST = WORLD / "map_sha256.json"
# 최초 배포본에서 변경되지 않은 장면과 설치 기록만 자동 백업 후 갱신한다.
PREVIOUS = {
    MANIFEST: "6d049d2f6c37c5c9d68b0556456876bcabb54ef841a3e24b3d6c35b5234cad80",
    SCENE: "3753d3298ab9e076f5f3bc7e50b5c0bee8da3e6391e457255e090db565eaec46",
}
PARAMS = WORLD / "pc_b.yaml"
GENERATORS = (
    "create_postfire_world.py", "create_refined_smooth.py", "create_refined_smooth_v2.py",
    "create_smooth_effects.py", "create_litter_effects.py", "create_smooth_trees.py",
    "runtime/litter_rake.py",
)
# ZIP에는 지도와 원본 에셋만 허용한다. 코드, 모델 가중치, 로그는 포함하지 않는다.
ASSETS = {Path("assets/CREDITS.md"), Path("assets/dead_tree/dead_tree.usd")}
ASSETS.update(Path("assets/debris") / (name + suffix)
              for name in ("log_dry", "rock_76", "stump_a", "stump_b")
              for suffix in (".usd", "_raw.usd"))
ASSETS.update(Path("assets/debris/textures") / name for name in """
log_dry_diffuse.png log_dry_normal.png log_dry_occlusion.png
rock_76_diffuse.png rock_76_normal.jpg rock_76_occlusion.jpg
stump_a_raw_0.png stump_b_raw_0.png stump_b_raw_1.png
leafset030_color.png leafset030_opacity.png leafset030_roughness.png
""".split())
TERRAIN = ("collision_mesh.usd", "litter_collision.usd", "terrain_meta.json", "terrain_height.npy",
           "world_gt.json", "embers_gt.json", "spawn_points.json")
REFINED = SEED.parent / "postfire_world_refined"
FILES = ASSETS | {SEED, BASE, SCENE, LEAVES, WORLD / "v2_check.json", LITTER / "trees_gt.json",
                   LITTER / "embers_gt.json", WORLD / "effects_capture/Smooth_Heat.png"}
FILES.update(d / name for d in (REFINED, WORLD, WORLD / "walk") for name in TERRAIN)
FILES.update(d / name for d in (LITTER, WORLD / "effects_capture")
             for name in ("Smooth_Embers.usda", "vision_smooth.yaml"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def check_files(paths):
    missing = [str(p) for p in paths if not p.is_file() or not p.stat().st_size]
    require(not missing, "필수 파일 누락 또는 빈 파일\n" + "\n".join(sorted(missing)))


def validate(root):
    check_files([root / p for p in FILES])
    require(f"@./{LEAVES.name}@" in (root / SCENE).read_text(encoding="utf-8"),
            "탄 나무 맵의 250장 낙엽 레이어 누락")
    meta = read(root / WORLD / "terrain_meta.json")
    require(meta["shape"] == [801, 801] and meta["resolution"] == .025 and
            meta["frame"] == "map" and meta["slope_max_deg"] < 15, "V2-low 지형 불일치")
    trees = read(root / LITTER / "trees_gt.json")["trees"]
    embers = read(root / LITTER / "embers_gt.json")["embers"]
    require(len(trees) == len(embers) == 8 and len({e["id"] for e in embers}) == 8 and
            sum(e["label"] == "buried_ember_zone" for e in embers) == 2 and
            sum(e["label"] == "exposed_ember" for e in embers) == 6, "나무·잔불 구성 불일치")
    require(len(read(root / WORLD / "spawn_points.json")["points"]) == 78, "스폰 수 불일치")
    return {p.as_posix(): digest(root / p) for p in sorted(FILES)}


def local_config(root):
    # PC B의 절대 경로는 설치 시에만 만든다. USD와 공용 vision_smooth.yaml은 그대로 둔다.
    height = json.dumps(str(root / WORLD / "terrain_height.npy"), ensure_ascii=False)
    gt = json.dumps(str(root / LITTER / "embers_gt.json"), ensure_ascii=False)
    return f"""# V2-low 탄 나무 맵을 위한 PC B의 로컬 경로 설정이다.
# depth_avoid_nav.launch.py의 extra_params_file로 지정한다.
# 열화상 노드는 vision_smooth.yaml 다음에 이 파일을 적용한다.
depth_avoid_nav_node:
  ros__parameters:
    use_sim_time: true
    ground_reference: heightmap
    terrain_height_file: {height}
thermal_sim_node:
  ros__parameters:
    use_sim_time: true
    ground_truth_file: {gt}
    heat_spread.length_m: 0.8
"""


def prepare_smooth(root):
    """STEP2와 Smooth를 같은 깊이에 두어 임시 경로가 USDC와 입력 해시에 남지 않게 한다."""
    from pxr import Sdf, UsdUtils
    import create_refined_smooth

    def convert(path):
        if "assets/debris/" not in path:
            return path
        rel = Path("assets/debris") / path.split("assets/debris/")[-1]
        require(rel in ASSETS, f"알 수 없는 에셋 {path}")
        return "../" + rel.as_posix()

    layer = Sdf.Layer.FindOrOpen(str(root / SEED))
    require(layer, f"USD 열기 실패 {SEED}")
    UsdUtils.ModifyAssetPaths(layer, convert)
    # USDC 증분 저장 시 원본 PC 경로가 남으므로 새 레이어로 내보낸다.
    fresh = (root / SEED).with_suffix(".new.usdc")
    require(layer.Export(str(fresh)), f"USD 저장 실패 {SEED}")
    del layer
    fresh.replace(root / SEED)
    smooth = root / "postfire_world_refined_smooth"
    smooth.mkdir()
    create_refined_smooth.build(smooth, root / SEED)


def prepare_leaves(root):
    """설치 PC에서 이전 런타임을 사용해도 250장이 보이도록 장면에 낙엽을 연결한다."""
    from pxr import Usd
    from runtime.litter_rake import thin_leaves

    stage = Usd.Stage.Open(str(root / SCENE))
    if not (root / LEAVES).exists():
        thin_leaves(stage)
        require(stage.GetSessionLayer().Export(str(root / LEAVES)), "낙엽 레이어 저장 실패")
    layer = stage.GetRootLayer()
    layer.subLayerPaths.insert(0, "./" + LEAVES.name)
    require(layer.Save(), "낙엽 레이어 연결 실패")


def verify_usd(root):
    from pxr import Usd, UsdGeom, UsdUtils

    stage = Usd.Stage.Open(str(root / SCENE))
    piles = stage.GetPrimAtPath("/World/PostFireWorld/Litter").GetChildren()
    require(len(piles) == 2, "낙엽 더미 수 불일치")
    for pile in piles:
        mesh = UsdGeom.Mesh(pile.GetChild("Leaves"))
        require(list(mesh.GetFaceVertexCountsAttr().Get()) == [4] * 250
                and len(mesh.GetPointsAttr().Get()) == 1000
                and len(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get()) == 1000
                and list(mesh.GetFaceVertexIndicesAttr().Get()) == list(range(1000)),
                f"{pile.GetName()} 낙엽 250장 확인 실패. runtime/litter_rake.py 버전을 확인하세요.")

    for p in FILES:
        if not p.suffix.startswith(".usd"):
            continue
        for paths in UsdUtils.ExtractExternalReferences(str(root / p)):
            for ref in paths:
                if ref in ("OmniPBR.mdl", "gltf/pbr.mdl"):
                    continue
                target = (root / p.parent / ref).resolve()
                require(not Path(ref).is_absolute() and target.is_relative_to(root)
                        and target.relative_to(root) in FILES and target.is_file(),
                        f"외부 또는 누락된 USD 참조 {p} / {ref}")


def isaac_python():
    sim = Path(os.getenv("ISAAC_ROOT", "~/isaacsim")).expanduser().resolve()
    python = sim / "kit/python/bin/python3"
    cache = sim / "extscache"
    check_files([python])

    def extension(name):
        matches = sorted(cache.glob(name + "-[0-9]*"))
        require(matches, f"Isaac Sim 확장 누락 {cache}/{name}")
        return matches[-1]

    usd = extension("omni.usd.libs")
    paths = [usd, extension("omni.kit.pip_archive") / "pip_prebundle",
             sim / "exts/omni.pip.compute/pip_prebundle", extension("omni.timeline"),
             ROOT.parent / "ros2_ws/src/ember_vision", ROOT]
    libs = [usd / "bin", sim / "kit", sim / "kit/python/lib"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)),
               LD_LIBRARY_PATH=os.pathsep.join(map(str, libs)), PYTHONNOUSERSITE="1",
               CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", ROS_DOMAIN_ID="116")
    env.pop("PYTHONHOME", None)
    return python, env, sim


def generate(work, inputs, seed):
    python, env, sim = isaac_python()
    vision = ROOT.parent / "ros2_ws/src/ember_vision"
    # Git의 굴착 시험본에는 매립 라벨 4개가 있다. STEP2와 같은 시점의 노출 원본만 쓴다.
    refined = seed.parent / "postfire_world_refined"
    check_files([seed, vision / "config/vision.yaml", vision / "tools/capture_smoke_dataset.py",
                 *(inputs / p for p in ASSETS), *(refined / p for p in TERRAIN),
                 *(ROOT / p for p in GENERATORS)])
    # 기존 생성기는 __file__을 기준으로 출력을 결정한다. 검증 전에는 임시 트리만 쓴다.
    for p in [*ASSETS, *map(Path, GENERATORS)]:
        (work / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile((inputs if p in ASSETS else ROOT) / p, work / p)
    shutil.copyfile(seed, work / SEED)
    points = read(refined / "world_gt.json")["embers"]
    require(len(points) == 8 and all(x["label"] == "exposed_ember" for x in points),
            "STEP2 원본의 노출 잔불 8개가 필요합니다. 굴착 시험본과 혼용할 수 없습니다.")
    (work / REFINED).mkdir()
    for name in TERRAIN:
        shutil.copyfile(refined / name, work / REFINED / name)
    (work / refined.name).symlink_to(work / REFINED, target_is_directory=True)
    (work.parent / "ros2_ws").symlink_to(ROOT.parent / "ros2_ws", target_is_directory=True)
    # 비전 모듈의 Flow 프리셋 탐색은 ~/isaacsim을 사용한다.
    (work.parent / "isaacsim").symlink_to(sim, target_is_directory=True)
    env["HOME"] = str(work.parent)
    env["PYTHONPATH"] = str(work) + os.pathsep + env["PYTHONPATH"]

    def run(*args, version="v2-low"):
        print(f"[생성] {args[0] if args[0] != '-c' else 'USD 참조 점검'} · {version}", flush=True)
        subprocess.run([python, "-B", *args], cwd=work, check=True,
                       env=dict(env, FIRE_DIGGER_SMOOTH_VERSION=version))

    run("-c", "import build_map as m; m.prepare_smooth(m.Path.cwd())", version="v1")
    run("create_refined_smooth_v2.py", version="v2")
    run("create_refined_smooth_v2.py")
    run("create_smooth_effects.py")
    run("create_litter_effects.py")
    run("create_smooth_trees.py")
    # ZIP 기반 재생성은 PC B에 설치된 샘플링 코드 버전과 무관하게 같은 잎 배치를 쓴다.
    if inputs != ROOT:
        shutil.copyfile(inputs / LEAVES, work / LEAVES)
    run("-c", "import build_map as m; m.prepare_leaves(m.Path.cwd())")
    run("-c", "import build_map as m; m.verify_usd(m.Path.cwd())")
    run("create_smooth_trees.py", "--check")
    return validate(work)


def pack(work, path, hashes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        archive = Path(tmp) / ARCHIVE
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for name in hashes:
                z.write(work / name, name)
            z.writestr("sha256.json", json.dumps(hashes, indent=2))
        # 다른 작업이 같은 이름으로 만든 파일도 덮어쓰지 않는다.
        os.link(archive, path)
    print(f"PC B 전달용 ZIP {path}\nSHA256 {digest(path)}")


def unpack(path, work):
    with zipfile.ZipFile(path) as z:
        allowed = {p.as_posix() for p in FILES} | {"sha256.json"}
        require(len(z.namelist()) == len(allowed) and set(z.namelist()) == allowed,
                "전용 ZIP의 파일 목록이 다릅니다. build_map.py --pack으로 다시 생성하세요.")
        require(sum(i.file_size for i in z.infolist()) <= 512 * 1024**2, "ZIP 용량 초과")
        hashes = json.loads(z.read("sha256.json"))
        for rel in sorted(FILES):
            dst = work / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            with z.open(rel.as_posix()) as src, dst.open("xb") as out:
                shutil.copyfileobj(src, out)
    require(validate(work) == hashes, "ZIP 내부 SHA256 불일치")
    return hashes


def verify(root):
    require((root / MANIFEST).is_file(),
            "설치 기록이 없습니다. ZIP을 준비하고 먼저 설치하세요. 기존 맵은 --output으로 분리할 수 있습니다.")
    check_files([root / MANIFEST, root / PARAMS])
    hashes = validate(root)
    expected = read(root / MANIFEST)
    require(isinstance(expected, dict), "설치 기록 형식 오류")
    bad = [k for k, v in hashes.items() if expected.get(k) != v]
    require(not bad, "설치본과 해시가 다른 파일\n" + "\n".join(bad))
    require((root / PARAMS).read_text(encoding="utf-8") == local_config(root),
            "PC B 설정의 경로가 다릅니다. 현재 위치에서 --repair로 다시 설치하세요.")
    print(f"검사 통과 · {len(hashes)}개 파일 · 탄 나무 8 · 매립 2 · 노출 6 · 낙엽 250장 × 2더미")
    print(f"장면  {root / SCENE}\nPC B 설정  {root / PARAMS}")


def install(work, root, hashes, repair):
    (work / PARAMS).write_text(local_config(root), encoding="utf-8")
    (work / MANIFEST).write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    changes, conflicts = [], []
    for rel in [*sorted(FILES), PARAMS, MANIFEST]:
        dst = root / rel
        require(not dst.is_symlink() and dst.resolve() == dst, f"설치 경로에 링크가 있습니다. {dst}")
        if dst.exists():
            require(dst.is_file(), f"파일 위치가 폴더입니다. {dst}")
            if digest(dst) == digest(work / rel):
                continue
            conflicts.append(rel)
        changes.append(rel)
    upgrade = set(conflicts) == set(PREVIOUS) and all(
        digest(root / rel) == expected for rel, expected in PREVIOUS.items())
    require(not conflicts or repair or upgrade,
            f"기존 파일 {len(conflicts)}개가 다릅니다. 변경하지 않았습니다.\n"
            + "\n".join(map(str, conflicts)) +
            "\n별도 --output 경로를 지정하거나 --repair로 백업 후 교체하세요.")
    backup = None
    if conflicts:
        backup = Path(tempfile.mkdtemp(prefix="map-backup-", dir=root.parent))
        print(f"기존 파일 백업 {backup}")
        for rel in conflicts:
            (backup / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / rel, backup / rel)
    written = []
    try:
        for rel in changes:
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if rel in conflicts:
                (work / rel).replace(dst)
            else:
                os.link(work / rel, dst)
            written.append(rel)
        verify(root)
    except (Exception, KeyboardInterrupt):
        for rel in reversed(written):
            if rel in conflicts:
                shutil.copy2(backup / rel, root / rel)
            else:
                (root / rel).unlink(missing_ok=True)
        raise
    print(f"설치·복구 {len(changes)}개")


def main():
    parser = argparse.ArgumentParser(
        description="V2-low 탄 나무 통합 맵(더미당 250장) 생성 및 설치. 기본값은 스크립트 옆의 " + ARCHIVE,
        epilog="PC A에서 --pack ZIP으로 만든 파일을 PC B의 build_map.py 옆에 복사하세요. "
               "ZIP에는 Spot 로봇, 정책 가중치, YOLO, Isaac Sim이 포함되지 않습니다.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pack", type=Path, metavar="ZIP", help="원본부터 생성한 뒤 PC B용 ZIP만 저장")
    mode.add_argument("--rebuild", action="store_true", help="기존 생성기와 Isaac Sim 5.1 라이브러리로 재생성")
    mode.add_argument("--check", action="store_true", help="이 스크립트로 설치한 맵만 읽기 전용 검사")
    parser.add_argument("--bundle", type=Path, help="PC A가 만든 ZIP 위치")
    parser.add_argument("--output", type=Path, help="설치 기준 디렉터리 (기본은 스크립트 폴더)")
    parser.add_argument("--repair", action="store_true", help="내용이 다른 파일만 백업한 뒤 교체")
    parser.add_argument("--seed", type=Path, help="Spot_STEP2_refined.usdc 위치 (옆에 postfire_world_refined/ 필요)")
    args = parser.parse_args()
    if args.pack and (args.repair or args.output or args.bundle):
        parser.error("--pack은 설치 옵션과 함께 쓸 수 없습니다.")
    if args.check and (args.repair or args.bundle or args.seed):
        parser.error("--check는 --output만 지원합니다.")
    if args.seed and not (args.rebuild or args.pack):
        parser.error("--seed는 --pack 또는 --rebuild와 사용하세요.")
    root = (args.output or ROOT).expanduser().resolve()
    if args.check:
        verify(root)
        return
    bundle = (args.bundle or ROOT / ARCHIVE).expanduser().resolve()
    use_bundle = not args.pack and bundle.is_file()
    if args.bundle and not use_bundle:
        parser.error(f"ZIP 없음 {bundle}")
    if args.pack:
        archive = args.pack.expanduser().absolute()
        require(not archive.exists(), f"이미 존재하는 ZIP입니다. {archive}")
    elif not use_bundle and not args.rebuild and not args.repair and (root / MANIFEST).is_file():
        verify(root)
        return
    if not args.pack and not use_bundle and not args.rebuild:
        require((ROOT / "assets/dead_tree/dead_tree.usd").is_file(),
                f"맵 ZIP 없음. {ARCHIVE}을 스크립트 옆에 두거나 --bundle로 지정하세요.")
    if not args.pack:
        root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".map-build-", dir=None if args.pack else root) as tmp:
        work = Path(tmp) / "isaac_sim"
        work.mkdir()
        inputs = ROOT
        if use_bundle:
            print(f"ZIP 검증 {bundle}", flush=True)
            inputs = Path(tmp) / "inputs" if args.rebuild else work
            hashes = unpack(bundle, inputs)
        if not use_bundle or args.rebuild:
            seed = args.seed or inputs / SEED
            if not args.seed and not seed.is_file():
                seed = Path.home() / "Documents/Fire_Digger_공유/Spot_STEP2" / SEED.name
            hashes = generate(work, inputs, seed.expanduser().resolve())
        if args.pack:
            pack(work, archive, hashes)
        else:
            install(work, root, hashes, args.repair)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
        sys.exit(f"[맵 준비 실패] {exc}")
