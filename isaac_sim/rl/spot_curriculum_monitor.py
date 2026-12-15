"""PC A 1215의 6탭 모니터로 단계별 학습 로그와 평가 결과를 표시한다.
공유 배포본은 수정하지 않고 학습 설정의 실제 가중치와 하중 지지 설명을 연결한다.
실행 폴더의 plan.json, params/train_env.yaml, selected.json을 읽기 전용으로 사용한다.
"""
import argparse
from spot_vision_monitor import VisionRoutes
from functools import lru_cache
from pathlib import Path
import sys

import yaml

PACKAGE = Path.home() / "Documents/Fire_Digger_공유/Spot_PC_A_1215/isaac_sim/rl"
sys.path.insert(0, str(PACKAGE))
import spot_monitor as ui

if Path(ui.__file__).resolve() != (PACKAGE / "spot_monitor.py").resolve():
    raise RuntimeError(f"1215 모니터 경로 확인 필요: {PACKAGE}")


@lru_cache(maxsize=12)
def weights(path, modified):
    # Isaac Lab의 Python 타입 태그를 실행하지 않고 숫자 필드만 읽는다.
    cfg = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    return {name: float(term["weight"]) for name, term in cfg["rewards"].items()
            if isinstance(term, dict) and "weight" in term}


class CurriculumMonitor(ui.Monitor):
    def run(self, directory, status, active):
        status = dict(status)
        path = directory / "params/train_env.yaml"
        if path.is_file():
            status["reward_weights"] = weights(path, path.stat().st_mtime_ns)
        # 재개된 단계의 이벤트 번호는 단계 시작부터의 누적값이다.
        status["start"] = 0
        result = super().run(directory, status, active)
        plan = ui.read_mapping(self.root / "plan.json").get("stages", [])
        stage = next((s for s in plan if directory.name == f"stage_{s['stage']}"), None)
        if stage:
            previous = sum(s["iterations"] for s in plan if s["stage"] < stage["stage"])
            total = sum(s["iterations"] for s in plan)
            lines = [f"{stage['stage']}단계 {stage['name']}", f"누적 {previous+result['completed']:,}/{total:,}회"]
            selected = ui.read_mapping(directory / "selected.json")
            if selected:
                lines.extend([f"선택 모델 +{selected['added_iterations']}회",
                              f"훈련 지형 {selected['rough']['completed']}/100",
                              f"평지 {selected['flat']['completed']}/100"])
            elif (directory / "train.json").exists():
                lines.append("단계 평가 결과 대기 중")
            result["curriculum_info"] = " · ".join(lines)
        return result


def javascript(path):
    source = path.read_text()
    if path.name == "monitor.js":
        source = source.replace("const details = [];\n  if (run.start",
                                "const details = run.curriculum_info ? [run.curriculum_info] : [];\n  if (run.start")
        source = source.replace("const rewardLabels = {", """const rewardLabels = {
  load_support: ["하중 지지", "지면 기준 몸체 높이 42cm 미만 또는 기울기 10° 초과부터 감점합니다."],""")
    if path.name == "plots.js":
        source = source.replace("const rewardGuides = {", """const rewardGuides = {
  load_support: ["up", "몸체 처짐과 기울기를 함께 평가합니다. 같은 경사에서 비교하세요.", "몸체 기울기 · 접촉 종료"],""")
        source = source.replace('"foot_slip", "base_orientation"].includes(term)',
                                '"foot_slip", "base_orientation", "load_support"].includes(term)')
    return source.encode()


class Handler(VisionRoutes, ui.Handler):
    def send_file(self, path):
        if path in (ui.WEB_DIR / "dashboard.js", ui.WEB_DIR / "trends.js"):
            # 공유 배포본과 즐겨찾기는 보존하고 새로 열 때 전체 기간으로 시작한다.
            source = path.read_text().replace('this.range = "100"', 'this.range = "all"')
            source = source.replace("layout(saved?.layouts?.[b.dataset.tab])",
                                    'layout({...saved?.layouts?.[b.dataset.tab], period: "all"})')
            self.send_bytes(source.encode(), "text/javascript; charset=utf-8")
        elif path in (ui.WEB_DIR / "monitor.js", ui.WEB_DIR / "plots.js"):
            self.send_bytes(javascript(path), "text/javascript; charset=utf-8")
        else:
            super().send_file(path)


def dashboard(root):
    board = ui.Dashboard(root, ui.WEB_DIR.parents[1] / "mujoco/results", "isaac")
    board.sources["isaac"] = CurriculumMonitor(root)
    return board


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    with ui.ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.dashboard = dashboard(args.root)
        print(f"Spot 6탭 모니터 http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
