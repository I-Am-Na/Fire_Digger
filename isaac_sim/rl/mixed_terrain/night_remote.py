"""PC A의 Codex 원격 제어 연결 상태를 로컬 소켓에서 읽는다.
설치 ID·인증 정보·개별 기기 정보는 표시하지 않는다.
학습과 독립적으로 연결 상태와 등록 기기 수만 확인한다.
"""
import json
from pathlib import Path
from websockets.sync.client import unix_connect


def request(ws, number, method, params):
    ws.send(json.dumps(dict(id=number, method=method, params=params)))
    while True:
        response = json.loads(ws.recv(timeout=6))
        if response.get("id") == number:
            if "error" in response:
                raise RuntimeError(f"{method} 조회 실패")
            return response["result"]


def remote():
    sock = Path.home()/".codex/app-server-control/app-server-control.sock"
    with unix_connect(str(sock), open_timeout=3, close_timeout=1) as ws:
        request(ws, 1, "initialize", dict(clientInfo=dict(name="spot_status", version="1"),
                                           capabilities=dict(experimentalApi=True)))
        ws.send('{"method":"initialized"}')
        host = request(ws, 2, "remoteControl/status/read", None)
        print(host["serverName"], host["status"])
        if host["status"] == "connected" and host.get("environmentId"):
            result = request(ws, 3, "remoteControl/client/list", dict(environmentId=host["environmentId"]))
            print("등록된 기기 수", len(result["data"]))
        else:
            print("원격 연결 미완료. 계정 다중 인증과 Codex 로그인 상태를 확인하세요.")


if __name__ == "__main__":
    remote()
