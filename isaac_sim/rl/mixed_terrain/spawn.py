"""장착형 Spot USD의 다리 피벗과 기본 관절각에서 발 구의 중심을 계산한다.
각 구역에서 출발점 5개와 8방향을 비교해 발과 지면 간격이 작은 자세를 제안한다.
출력은 기하학적 초기값이며 물리 엔진의 착지 결과는 별도로 검증한다.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from surface import CANDIDATES, STEP, slopes, tile_slice


def foot_geometry(path):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    feet = []
    for leg in ("fl", "fr", "hl", "hr"):
        xyz, mat = np.zeros(3), np.eye(3)
        parent = "/spot/body"
        angles = (.1 if leg[1] == "l" else -.1, .9 if leg[0] == "f" else 1.1, -1.5, 0.)
        for suffix, angle in zip(("hx","hy","kn","ank"), angles):
            joint = UsdPhysics.Joint.Get(stage, f"{parent}/{leg}_{suffix}")
            if (joint.GetLocalPos1Attr().Get() != Gf.Vec3f(0) or
                    any(q.Get() != Gf.Quatf(1) for q in (joint.GetLocalRot0Attr(),joint.GetLocalRot1Attr()))):
                raise ValueError("관절 피벗 회전 확인 필요")
            xyz += mat @ np.array(joint.GetLocalPos0Attr().Get())
            if angle:
                axis = joint.GetPrim().GetAttribute("physics:axis").Get()
                mat = mat @ Rotation.from_euler(str(axis).lower(), angle).as_matrix()
            parent = str(joint.GetBody1Rel().GetTargets()[0])
        sphere = UsdGeom.Sphere.Get(stage, parent + "/collisions/mesh_0")
        if not np.isclose(sphere.GetRadiusAttr().Get(), .035) or not np.allclose(sphere.GetLocalTransformation(),np.eye(4)):
            raise ValueError("발 구 형상 확인 필요")
        feet.append(xyz)
    return np.array(feet)


def sample(h, xy):
    """USD의 삼각형 대각선 방향에 맞춰 보간한다."""
    p = (xy + 50) / STEP
    x,y = np.moveaxis(np.floor(p).astype(int),-1,0)
    u,v = np.moveaxis(p-np.floor(p),-1,0)
    return ((1-np.maximum(u,v))*h[y,x] + np.minimum(u,v)*h[y+1,x+1]
            + np.maximum(u-v,0)*h[y,x+1] + np.maximum(v-u,0)*h[y+1,x])


def placements(cells, h, feet, directions):
    points = []
    for cell in cells:
        tile = h[tile_slice(cell)]
        deg = slopes(tile)
        for dx,dy in CANDIDATES:
            i,j = round((dy+5)/STEP), round((dx+5)/STEP)
            # 앞뒤·좌우 30cm 표본으로 경사 방향의 단거리 잡음을 줄인다.
            gx,gy = tile[i,j+6]-tile[i,j-6],tile[i+6,j]-tile[i-6,j]
            points.append(dict(tile=cell["tile"],level=cell["level"],kind=cell["kind"],
                               x=cell["x_m"]+dx, y=cell["y_m"]+dy, z=float(tile[i,j]),
                               max_slope_deg=float(deg[i-10:i+10,j-10:j+10].max()),
                               uphill_rad=float(np.arctan2(gy,gx)) if np.hypot(gx,gy)>.001 else 0.))
    count = len(directions)
    xy = np.repeat([[p["x"],p["y"]] for p in points],count,axis=0)
    yaw = np.repeat([p["uphill_rad"] for p in points],count) + np.tile(np.radians(directions),len(points))
    angles = np.column_stack((np.zeros((len(xy),2)),yaw))
    # 작은 각도 잔차를 네 발에 최소제곱으로 맞춘 뒤 구의 반경과 경사 여유를 더한다.
    jac = np.column_stack((feet[:,1],-feet[:,0],np.ones(4)))
    pinv = np.linalg.pinv(jac).T
    for k in range(5):
        rot = Rotation.from_euler("xyz", angles)
        positions = feet @ rot.as_matrix().transpose(0,2,1)
        diff = sample(h, xy[:,None,:]+positions[:,:,:2])-positions[:,:,2]
        if k < 4:
            angles[:,:2] += .8 * (diff @ pinv)[:,:2]
            np.clip(angles[:,:2],-.48,.48,out=angles[:,:2])
    # 25° 이하 지면에서 발 구의 가장 낮은 접점에 최소 4mm의 수직 여유를 둔다.
    z = diff.max(axis=1) + .035/np.cos(np.radians(25)) + .004
    gap = z[:,None] - diff - .035
    q = rot.as_quat()[:,[3,0,1,2]]
    poses = []
    for idx,c in enumerate(cells):
        for j,heading in enumerate(directions):
            ids = (idx*len(CANDIDATES)+np.arange(len(CANDIDATES)))*count+j
            best = ids[np.argmin(gap[ids].max(axis=1))]
            poses.append(dict(tile=c["tile"],level=c["level"],kind=c["kind"],
                              point_id=int(best//count),relative_yaw_deg=heading,
                              xyz_m=[*xy[best].tolist(),float(z[best])],quat_wxyz=q[best].tolist(),
                              foot_vertical_gap_m=gap[best].tolist()))
    return points,poses
