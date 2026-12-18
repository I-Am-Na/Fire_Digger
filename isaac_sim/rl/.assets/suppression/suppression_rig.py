"""소화 킷(탱크·펌프·노즐)을 Spot에 붙이고 유연 호스를 매 프레임 휘게 하는 모듈.

연동: suppression_kit.usda, Spot 팔 링크(arm0_link_*). 링크가 평평하든(배포 USD) 계층형이든(굴착 브리지) 이름으로 찾는다.
핵심: attach()로 부착하고 HoseRig.update(dt)를 팔 자세를 바꾼 뒤 프레임마다 한 번 부른다. numpy와 pxr만 쓴다.
"""
from pathlib import Path

import numpy as np

KIT_USD = Path(__file__).resolve().parent / "suppression_kit.usda"
HOSE_RADIUS = 0.006
DECK_Z = 0.095                          # Spot 등판 높이 (body 기준 m)
# 호스를 잡는 지점: (링크, 위치, 진행 방향). "body" 외에는 링크 로컬 좌표.
CLAMPS = (
    ("body", (-0.148, 0.098, 0.125), (1, 0, 0)),              # 펌프 출구
    ("body", (0.080, 0.122, 0.117), (1, 0, 0)),               # 등판 가이드
    ("arm0_link_sh1", (0.170, 0.066, 0.018), (1, 0, 0)),      # 윗팔
    ("arm0_link_el0", (0.200, 0.060, 0.070), (1, 0, 0.1)),    # 아랫팔
    ("arm0_link_el0", (0.330, 0.058, 0.078), (1, 0, 0)),
    ("arm0_link_wr1", (0.080, 0.056, 0.060), (1, 0, 0)),      # 노즐 옆 입구 (손목 축을 옆으로 비켜 간다)
)
SPAN_M = (0.230, 0.415, 0.385, 0.131, 0.205)                  # 클램프 사이 호스 길이 (고정)
NODE_M = 0.018
GRAVITY_SCALE = 0.05                    # 호스가 뻣뻣해 처짐이 작다
BEND_M = {2: 0.045, 6: 0.075}           # 마디 간격별 최소 굽힘 반지름 (이보다 급하면 편다)
ARM_SIDE_Y = np.array([0.112, 0.110, 0.066, 0.062, 0.058, 0.055])  # 클램프별 팔 옆면 바깥 최소 y (sh0 기준)
SHOULDER = np.array([0.292, 0.0, 0.188])


class Hose:
    """길이가 일정하고 휘기만 하는 호스 (위치 기반 동역학). 좌표는 모두 body 기준."""

    def __init__(self):
        counts = [max(4, round(s / NODE_M)) for s in SPAN_M]
        self.start = np.concatenate([[0], np.cumsum(counts)])
        self.n = int(self.start[-1]) + 1
        self.rest = np.concatenate([np.full(c, s / c) for c, s in zip(counts, SPAN_M)])
        self.side = np.interp(np.arange(self.n), self.start, ARM_SIDE_Y)
        self.pins = np.unique(np.concatenate([self.start, self.start[:-1] + 1, self.start[1:] - 1]))
        self.w = np.ones(self.n)
        self.w[self.pins] = 0.0
        arc = np.concatenate([[0], np.cumsum(self.rest)])
        self.bend = {g: 2 * r * np.sin((arc[g:] - arc[:-g]) / (2 * r)) for g, r in BEND_M.items()}
        self.p = self.v = self.last = None

    def _pin(self, frames):
        idx, pos = [], []
        for k, (link, point, direction) in enumerate(CLAMPS):
            m, i = frames[link], int(self.start[k])
            c = m[:3, :3] @ np.array(point, float) + m[:3, 3]
            d = m[:3, :3] @ (np.array(direction, float) / np.linalg.norm(direction))
            for j in (-1, 0, 1):
                if 0 <= i + j < self.n:
                    length = self.rest[min(i, self.n - 2)] if j > 0 else self.rest[max(i - 1, 0)]
                    idx.append(i + j)
                    pos.append(c + j * length * d)
        return np.array(idx), np.array(pos)

    def _carry(self, frames):
        """양 끝 클램프가 움직인 만큼 중간 마디를 섞어서 미리 옮긴다 (빠른 팔 동작에서 늘어남 방지)."""
        p = self.p.copy()
        move = [frames[c[0]] @ np.linalg.inv(self.last[c[0]]) for c in CLAMPS]
        for k in range(len(SPAN_M)):
            i, j = int(self.start[k]), int(self.start[k + 1])
            u, q = np.linspace(0, 1, j - i + 1)[:, None], self.p[i:j + 1]
            a, b = (q @ m[:3, :3].T + m[:3, 3] for m in move[k:k + 2])
            p[i:j + 1] = (1 - u) * a + u * b
        return p

    def _guess(self, frames):
        """첫 프레임 모양: 관절 축을 지나는 경로를 구간별로 균등하게 나눈다."""
        joint = lambda link, y: frames[link][:3, :3] @ np.array([0, y, 0]) + frames[link][:3, 3]
        c = [frames[l][:3, :3] @ np.array(q, float) + frames[l][:3, 3] for l, q, _ in CLAMPS]
        via = [[], [joint("arm0_link_sh1", 0.122)], [joint("arm0_link_el0", 0.07)], [], []]
        out = []
        for k, span in enumerate(via):
            line = np.array([c[k], *span, c[k + 1]])
            s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
            u = np.linspace(0, s[-1], self.start[k + 1] - self.start[k] + 1)[:-1]
            out.append(np.stack([np.interp(u, s, line[:, a]) for a in range(3)], axis=1))
        return np.vstack([*out, c[-1]])

    def step(self, frames, dt, iterations=16, gravity=(0, 0, -9.81)):
        """frames: {링크 이름: body 기준 4x4}, "body"와 arm0_link_sh0 포함. 반환: 중심선 (n, 3)."""
        idx, pos = self._pin(frames)
        if self.p is None:
            self.p, self.v = self._guess(frames), np.zeros((self.n, 3))
            for _ in range(200):
                self.step(frames, 1 / 60)
            self.v[:] = 0
        dt = float(np.clip(dt, 1e-3, 1 / 20))
        old = self._carry(frames) if self.last else self.p.copy()
        self.last = {k: m.copy() for k, m in frames.items()}
        p = old + self.w[:, None] * (self.v * dt + np.array(gravity) * GRAVITY_SCALE * dt * dt)
        p[idx] = pos
        w, rest = self.w, self.rest
        yaw = frames["arm0_link_sh0"][:3, :3]
        for _ in range(iterations):
            for gap, bend in self.bend.items():               # 굽힘: 떨어진 마디 사이를 벌려 완만하게 편다
                for s in range(2 * gap):
                    a = np.arange(s, self.n - gap, 2 * gap)
                    self._solve(p, a, a + gap, bend[a], w, 0.5, push_only=True)
            q = (p - SHOULDER) @ yaw                          # 팔 옆면 안으로 파고들지 않게
            side = np.where(np.hypot(q[:, 0], q[:, 2]) < 0.10, np.maximum(self.side, 0.114), self.side)
            near = (q[:, 1] < side) & (w > 0) & (np.arange(self.n) < self.start[5])
            near &= np.arange(self.n) > self.start[1]
            p[near] += ((side - q[:, 1])[:, None] * yaw[:, 1])[near]
            low = (p[:, 2] < DECK_Z + 0.012) & (w > 0) & (np.abs(p[:, 0]) < 0.43)
            p[low, 2] = DECK_Z + 0.012
            for s in range(2):                                # 길이 유지
                a = np.arange(s, self.n - 1, 2)
                self._solve(p, a, a + 1, rest[a], w, 1.0)
        for _ in range(8):
            for s in range(2):
                a = np.arange(s, self.n - 1, 2)
                self._solve(p, a, a + 1, rest[a], w, 1.0)
        p[idx] = pos
        self.v = np.clip((p - old) / dt * np.exp(-6.0 * dt), -3, 3)
        self.v[self.pins] = 0
        self.p = p
        return p

    def shape(self):
        """그리기용 중심선: 클램프는 그대로 두고 마디의 잔물결만 편다."""
        p = self.p.copy()
        for _ in range(8):
            p[1:-1] += self.w[1:-1, None] * 0.5 * ((p[:-2] + p[2:]) / 2 - p[1:-1])
        return p

    @staticmethod
    def _solve(p, a, b, rest, w, k, push_only=False):
        d = p[b] - p[a]
        length = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        ws = w[a] + w[b]
        err = np.minimum(length - rest, 0) if push_only else length - rest
        s = np.where(ws > 0, k * err / length / np.maximum(ws, 1e-9), 0)[:, None] * d
        p[a] += w[a, None] * s
        p[b] -= w[b, None] * s


def tube(center, sides=12, radius=HOSE_RADIUS):
    """중심선을 꼬임 없는 원형 튜브 꼭짓점으로 바꾼다. 반환: (점, 법선)."""
    t = np.gradient(center, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    u = np.empty_like(t)
    u[0] = np.cross(t[0], [0, 0, 1.0])
    for i in range(len(t)):
        if i:
            u[i] = u[i - 1]
        u[i] -= (u[i] @ t[i]) * t[i]
        u[i] /= np.linalg.norm(u[i])
    a = np.arange(sides) * 2 * np.pi / sides
    n = np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * np.cross(t, u)[:, None]
    return (center[:, None] + radius * n).reshape(-1, 3), n.reshape(-1, 3)


def tube_faces(rings, sides=12):
    i, j = np.meshgrid(np.arange(rings - 1), np.arange(sides), indexing="ij")
    k = (j + 1) % sides
    return np.stack([i * sides + j, i * sides + k, (i + 1) * sides + k, (i + 1) * sides + j], -1).reshape(-1, 4)


def find_links(stage, body_path):
    from pxr import Usd
    links = {"body": stage.GetPrimAtPath(body_path)}
    for p in Usd.PrimRange(links["body"]):
        if p.GetName().startswith("arm0_link_"):
            links.setdefault(p.GetName(), p)
    missing = {c[0] for c in CLAMPS} | {"arm0_link_sh0"}
    missing -= set(links)
    if missing:
        raise RuntimeError(f"팔 링크 없음: {sorted(missing)}")
    return links


def attach(stage, body_path="/spot/body", kit_asset=None):
    """킷을 몸통·팔 링크에 참조로 붙이고 HoseRig를 돌려준다. 기존 프림은 바꾸지 않는다."""
    from pxr import UsdGeom
    links, asset = find_links(stage, body_path), str(kit_asset or KIT_USD)
    for link, part in (("body", "deck"), ("arm0_link_sh1", "clamp_sh1"),
                       ("arm0_link_el0", "clamp_el0"), ("arm0_link_wr1", "nozzle")):
        prim = UsdGeom.Xform.Define(stage, links[link].GetPath().AppendChild("suppression_" + part)).GetPrim()
        prim.GetReferences().AddReference(asset, "/suppression_kit/" + part)
    hose = stage.DefinePrim(f"{body_path}/suppression_hose")
    hose.GetReferences().AddReference(asset, "/suppression_kit/hose")
    return HoseRig(stage, body_path)


class HoseRig:
    """스테이지의 현재 팔 자세를 읽어 호스 메시 꼭짓점을 갱신한다."""

    def __init__(self, stage, body_path="/spot/body"):
        from pxr import UsdGeom
        self.links, self.hose = find_links(stage, body_path), Hose()
        self.mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"{body_path}/suppression_hose/tube"))

    def frames(self, time=None):
        from pxr import Usd, UsdGeom
        cache = UsdGeom.XformCache(Usd.TimeCode.Default() if time is None else time)
        body = np.linalg.inv(np.array(cache.GetLocalToWorldTransform(self.links["body"])).T)
        return {n: body @ np.array(cache.GetLocalToWorldTransform(p)).T for n, p in self.links.items()}

    def update(self, dt, time=None):
        from pxr import Usd, Vt
        tc = Usd.TimeCode.Default() if time is None else time
        self.hose.step(self.frames(time), dt)
        pts, nrm = tube(self.hose.shape())
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)), tc)
        self.mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(nrm.astype(np.float32)), tc)
