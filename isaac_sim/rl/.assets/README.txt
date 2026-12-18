Fire Digger | Spot + Spot Arm + 갈퀴

1. ZIP 전체를 풀고 폴더 구조를 유지하세요.
2. Isaac Sim 5.1에서 spot_stowed_rake_lower.usda를 열거나 기존 장면에 참조로 추가하세요.
3. 루트는 /spot입니다. 단위는 m, 위쪽은 Z축입니다.

접힌 팔과 손목 아래 갈퀴(이빨 4개)가 몸통에 고정된 보행용 모델입니다.
다리 12축을 포함합니다. 굴착 동작과 팔 제어, 보행 정책, 센서, 맵은 포함하지 않습니다.
spot.usd와 spot_with_arm.usd는 본체와 팔의 참조 원본입니다.
configuration과 materials 폴더도 함께 유지하세요. OmniPBR.mdl은 Isaac Sim 내장 재질입니다.

기본 에셋 출처는 NVIDIA Isaac Sim 5.1 Boston Dynamics Spot입니다.
https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Robots/BostonDynamics/spot/
갈퀴 및 고정 팔 구성은 Fire_Digger의 isaac_sim/rl/prepare_spot.py를 참고하세요.
