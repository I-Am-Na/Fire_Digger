"""내보낸 5개 훈련·검증 맵의 실제 표면을 오프라인 미리보기에 넣는다.
표시용 높이는 mm 정수로 압축하고 장애물 표식을 분리해 표현한다.
기존 설계도와 원본 USD에는 쓰지 않는다.
"""
import base64
import csv
import json
import zlib
from pathlib import Path

import numpy as np

from layout import HERE
from build import PALETTE


def atlas(out):
    plan = json.loads((HERE/"plan.json").read_text())
    maps = {}
    for group in ("train", "validation"):
        for seed in plan["seeds"][group]:
            folder = out / f"{group}_{seed}"
            h = np.load(folder/"terrain_height.npy")
            bumps = h > np.load(folder/"ground_height.npy")
            encoded = np.rint(1000*h).astype("<i2")
            assert abs(encoded).max() < 3000
            encoded[bumps] += 6000
            cells = []
            with (folder/"tiles.csv").open(encoding="utf-8-sig") as stream:
                for c in csv.DictReader(stream):
                    x,y = int(float(c["x_m"])),int(float(c["y_m"]))
                    area = h[(y+45)*20:(y+55)*20+1,(x+45)*20:(x+55)*20+1]
                    cells.append(dict(tile=c["tile"],name=c["name"],kind=c["kind"],x=x,y=y,
                                      max=round(float(c["ground_max_deg"]),2),
                                      mean=round(float(c["ground_mean_10cm_deg"]),2),
                                      objects=int(c["objects"]),middle=float(area.max()+area.min())/2))
            maps[folder.name] = dict(colors={k:list(bytes.fromhex(v)) for k,v in PALETTE.items()},
                                     objects=sum(c["objects"] for c in cells),cells=cells,
                                     z=base64.b64encode(zlib.compress(encoded.tobytes(),6)).decode())
    return dict(maps=maps,names=plan["terrain"])


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1])
    html = (HERE/"viewer.html").read_text().replace("/*RENDER*/",(HERE/"viewer.js").read_text())
    html = html.replace("/*DATA*/null",json.dumps(atlas(out),ensure_ascii=False))
    (out/"index.html").write_text(html)
