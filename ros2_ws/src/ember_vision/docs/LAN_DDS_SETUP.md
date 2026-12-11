# 3-PC 유선 LAN · DDS 점검 (금요일 공통 작업)

PC A = Isaac Sim (GPU), PC B = ROS 2·Nav2 통합, 내 노트북 = 비전(토요일에 PC B 로 이식), 웹 = 개인 PC.

## 1. 모든 PC 에 같은 값

```bash
# ~/.bashrc 끝에 (모든 PC 동일하게)
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=116                        # 팀 공용 Domain ID (INTERFACE_SPEC 0.1)
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET     # Jazzy 기본값이지만 명시
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp      # Isaac 브리지 기본과 맞춤
unset ROS_LOCALHOST_ONLY                         # Jazzy 에서 폐기된 옛 변수, 남아 있으면 지움
```

Isaac Sim 을 띄우는 터미널에도 같은 `ROS_DOMAIN_ID`, `RMW_IMPLEMENTATION` 을 export 한 뒤 실행해야 합니다.

## 2. 네트워크

- 스위치 하나에 유선으로 연결하고 **고정 IP** 를 줍니다 (예: A 192.168.10.11, B 192.168.10.12, 노트북 .13, 웹 .14).
- 방화벽: `sudo ufw disable` (시연 기간만) 또는 `sudo ufw allow from 192.168.10.0/24`.
- 와이파이를 같이 켜 두면 DDS 가 엉뚱한 인터페이스로 나가는 일이 있습니다. 점검 중에는 와이파이를 끄세요.
- 멀티캐스트 확인: 한 PC 에서 `ros2 multicast receive`, 다른 PC 에서 `ros2 multicast send` → 받으면 OK.

## 3. 큰 이미지용 커널 버퍼 (PC A, PC B, 노트북)

이미지처럼 큰 메시지는 UDP 조각으로 나뉘어 가서 버퍼가 작으면 프레임이 빠집니다.

```bash
sudo sysctl -w net.core.rmem_max=2147483647
sudo sysctl -w net.ipv4.ipfrag_time=3
sudo sysctl -w net.ipv4.ipfrag_high_thresh=134217728
```

## 4. 대역폭 계산 (중요)

640×480 기준 프레임당: RGB 0.9 MB, depth 1.2 MB, 세그멘테이션 1.2 MB → 약 3.3 MB.
15 Hz 면 약 50 MB/s(400 Mbps) 가 PC A → PC B 로 흐릅니다. 기가비트 스위치·랜선(Cat5e 이상)이어야 하고, 여유가 없으면:

- 해상도를 낮춤 (예: 424×240, 프레임당 0.8 MB)
- Camera Helper 의 `frameSkipCount` 를 1 로 (절반 주기)
- 열화상(`/thermal/*`)은 비전 노드와 같은 PC 에서만 쓰므로 LAN 을 타지 않음
- 웹으로는 MJPEG(web_video_server)만 보내므로 작음

## 5. 점검 순서

```bash
ros2 run demo_nodes_cpp talker        # PC A
ros2 run demo_nodes_py listener       # PC B, 노트북 각각 → 메시지 받으면 DDS OK
bash tools/check_lan.sh               # Isaac 재생 중, 비전 노드를 돌릴 PC 에서
```

`check_lan.sh` 가 카메라 토픽 주기(10–15 Hz 목표)와 대역폭, `/clock`, TF 를 확인합니다.
