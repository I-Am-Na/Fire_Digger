"""Isaac Sim 5.1 Script Editor(Window > Script Editor)에서 실행.

장면에서 시맨틱 라벨이 KEEP 으로 시작하는 프림의 world 위치를 YAML 로 저장한다.
저장된 파일을 vision.launch.py 의 ground_truth_file 로 쓴다 (평가, 열 확산의 열원 위치).

라벨은 새 방식(UsdSemantics LabelsAPI: semantics:labels:class)과
옛 방식(Semantics API: semantic:*:params:semanticData) 둘 다 읽는다.
"""
import os

import omni.usd
from pxr import Usd, UsdGeom

OUT = os.path.expanduser('~/wildfire_ground_truth.yaml')
KEEP = ('hotspot', 'exposed_ember', 'buried_ember', 'rock')   # 이 문자열로 시작하는 라벨만 저장


def labels_of(prim):
    out = []
    for attr in prim.GetAttributes():
        name = attr.GetName()
        if name.startswith('semantics:labels:'):
            v = attr.Get()
            if v:
                out += [str(x) for x in v]
        elif name.startswith('semantic:') and name.endswith(':params:semanticData'):
            v = attr.Get()
            if v:
                out += [x.strip() for x in str(v).split(',')]
    return [x.lower() for x in out]


stage = omni.usd.get_context().get_stage()
rows = []
for prim in stage.Traverse():
    labs = [x for x in labels_of(prim) if x.startswith(KEEP)]
    if not labs or not prim.IsA(UsdGeom.Xformable):
        continue
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    t = m.ExtractTranslation()
    rows.append((labs[0], str(prim.GetPath()), [round(float(t[0]), 4), round(float(t[1]), 4),
                                                round(float(t[2]), 4)]))

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('# Isaac world 좌표. map 과 다르면 eval_node 의 map_origin_in_world 로 보정\n')
    f.write('ground_truth:\n')
    for label, path, pos in rows:
        f.write(f'  - {{label: {label}, prim: "{path}", position: [{pos[0]}, {pos[1]}, {pos[2]}]}}\n')
print(f'{len(rows)}개 저장 -> {OUT}')
for r in rows:
    print('  ', r)
