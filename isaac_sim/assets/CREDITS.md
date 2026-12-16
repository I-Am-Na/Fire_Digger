# 외부 에셋 출처 · 라이선스

`isaac_sim/assets/` 아래 외부 3D 모델·텍스처의 출처를 적는다. 원본과 변환 결과(`.usd`, 텍스처)는 **git에 커밋하지 않는다** (팀 규칙: 대용량 바이너리 금지, 재배포 조건 확인 전).
이 파일(출처 표기)만 커밋한다. 화면·영상·보고서에 이 에셋이 나오면 아래 표기를 함께 적는다.

| 에셋 | 사용처 | 원본 파일 | 작성자 | 라이선스 | 출처 URL | 수정 |
|---|---|---|---|---|---|---|
| 돌 (76-rock) | `create_postfire_world.py` 돌 겉모습 | `76-rock/rock.fbx` + 텍스처 3장 | **미확인** | **미확인** | **미확인** | 크기 정규화, 이끼 색을 빼고 어둡게(탄 질감) |
| 통나무 (dry_log) | `create_postfire_world.py` 통나무 겉모습 | `dry_log/dry_log.dae` + 텍스처 3장 | **미확인** (Blender 2.90.1 작성) | **미확인** | **미확인** | 크기 정규화(축 X), 이끼 색을 빼고 어둡게(탄 질감) |
| 그루터기 A (stump) | `stump_a.usd` 그루터기 겉모습 | `stump.blend` 물체 `stump` (+ 내장 텍스처 `big-wood-texture.jpg`) | **미확인** (내장 텍스처 경로에 게임 "Mollie: Lost in the Maze" 폴더명) | **미확인** | **미확인** | Blender → USD, 줄기 크기 정규화, 채도·밝기 낮춤, roughness 0.92 |
| 그루터기 B (tree model) | `stump_b.usd` 그루터기 겉모습 | `treemodel/Overworld-tree-model.blend` 물체 `stump1` (게임 프로젝트 파일 안의 그루터기) | Hero (Downdate) | Creative Commons 3.0 (원본 `license` 파일 기준, 세부 조건 BY/BY-SA 미확인) | **미확인** | 원본 재질 없음(옛 texface) → 윗면 `tree_cut`·옆면 `wooden` 재지정, 정규화, 채도·밝기 낮춤 |
| 그루터기 B 텍스처 `tree_cut` | 위 모델 단면 | `treemodel/tree_cut.jpg` | Marianne Gagnon (Auria), BurningWell 퍼블릭 도메인 사진 기반 | 원본 `license` 파일에 명시 없음 (사진은 퍼블릭 도메인) | **미확인** | 채도·밝기 낮춤 |
| 그루터기 B 텍스처 `wooden` | 위 모델 껍질 | `treemodel/wooden.png` | Jean-Manuel Clemencon (Samuncle), BurningWell 기반 | 퍼블릭 도메인 | **미확인** | 채도·밝기 낮춤 |
| 낙엽 (LeafSet030) | 활엽 낙엽 잎 사각형 (4×4 아틀라스) | `LeafSet030_1K-PNG/*_Color·Opacity·Roughness.png` | ambientCG (Lennart Demes) | CC0 1.0 (ambientCG 전체 에셋 기준, 사이트에서 재확인 권장) | https://ambientcg.com/view?id=LeafSet030 (추정 URL) | 밝기 0.8 배 |
| 탄 나무 (Dead Tree) | `assets/dead_tree/` | `dead-tree-6795fa.glb` | freemater "Dead Tree" | 재배포 조건 불명확 (`convert_tree_asset.py` 주석) | **미확인** | glb → USD |

**미확인** 칸은 내려받은 사이트에서 확인해 채운다. CC BY 계열은 작성자·라이선스·출처 URL·수정 여부를 모두 적어야 한다.
