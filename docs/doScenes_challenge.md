# doScenes Instructed-Driving Challenge — 工作筆記

整合 [doScenes 官方頁](https://mi3-lab.github.io/doScenes_challenge#leaderboard)、`third_party/doScenes/{dataloader,metrics}.py` 與本 repo 現況。**5/20 CVPR DriveX freeze**。

## 1. 比賽規格速查

| 項目 | 規格 |
|---|---|
| 基礎資料集 | nuScenes v1.0 (trainval + test) |
| 標註 | doScenes ~3.9k 自然語言指令(annotator 1–12 CSV) |
| 歷史 | 過去 **2 秒** = 4 step @ 2 Hz |
| 預測 | 未來 **6 秒** = **12 step @ 2 Hz**,單條軌跡 |
| 座標 | ego 中心,**X 前 / Y 左**,公尺 |
| Anchor | 每個 scene 第 5 個 sample(idx=4),即 history 4 + anchor 1 + future 12 |
| 評估 | ADE / FDE / **ΔADE = ADE_baseline − ADE_instruction** |
| 提交 | `submission.csv` 標頭 `sample_token,x1,y1,x2,y2,...,x12,y12` |
| 賽道 | Full Multimodal / Language+History / Ablation |
| 截止 | CVPR DriveX **2026-05-20**;IEEE IV **2026-06-15** |

> 提交需附 baseline ADE、instruction ADE、ΔADE、code repo URL、paper PDF。Single-shot open-loop;**禁止**用 v1.0-test future GT(除了官方評估)。

## 2. doScenes 與 VAD 規格落差

| 項目 | doScenes 規格 | VAD 現況 | 差距 |
|---|---|---|---|
| `his_ts` | 4 (=2s) | 原 2 (=1s) → ✅ **已改為 4** | 重產 pkl |
| `fut_ts` | 12 (=6s) | 原 6 (=3s) → ✅ **converter 已參數化** | 重產 pkl + plan_head 輸出維度變 (36→72) |
| 指令 | 自由文字 | `ego_fut_cmd` 三類 one-hot | LLaVA 分支吃文字 ⇒ prompt 注入 doScenes instruction |
| HD Map 輸入 | Full Multimodal track 規格內 | VAD 線上**預測**向量地圖,不吃 HD map | 不影響輸入 spec(規格只是「允許」HD map) |
| 提交座標 | X 前 / Y 左 | LiDAR/ego frame(Y 前 / X 右,需驗證) | 提交前要確認軸向並轉換 |
| 提交 metric | ADE / FDE / ΔADE | 沒有 12-step ADE | 用 `third_party/doScenes/metrics.py::compute_ego_metrics` |

## 3. 整體規劃 (Phase 0–5)

### Phase 0 · 資料準備 ✅ **完成**
- nuScenes v1.0-test 下載並解壓 (meta + camera 31G + lidar 23G)
- doScenes repo 移到 `third_party/doScenes/`,`paths.txt` 設好
- v1.0-test 載入確認:**150 scenes / 6,008 samples**
- doScenes ↔ trainval:**1,955** (instruction, scene) 訓練樣本
- doScenes ↔ test:**493** 提交行(127/150 test scenes 有指令,23 個沒有)
- 隨機 20 樣本 × 119 path 路徑審計,0 missing

### Phase 1 · 資料層改動 ✅ **完成**
**Converter & 資料**
- `tools/data_converter/vad_nuscenes_converter.py`:
  - 把 ego trajectory 計算從 `if not test:` block 抽出 → 兩個 split 都會算 ego_his_trajs / ego_fut_trajs / ego_fut_cmd / ego_lcf_feat
  - 加 `--his-ts`, `--fut-ts`, `--only {trainval,test}` CLI 參數
- `data/nuscenes/scene_token_to_name.json` (1000 scenes 對應)
- 三個新 pkl(都驗證 `gt_ego_his_trajs.shape == (4,2)` / `gt_ego_fut_trajs.shape == (12,2)` / `gt_agent_fut_trajs.shape[1] == 24`):
  - `vad_nuscenes_h4f12_infos_temporal_train.pkl` — **28,130 samples / 779 MB**
  - `vad_nuscenes_h4f12_infos_temporal_val.pkl` — **6,019 samples / 159 MB**
  - `vad_nuscenes_h4f12_infos_temporal_test.pkl` — **6,008 samples / 66 MB**(無 agent annotation)

**Pipeline transform**
- `projects/mmdet3d_plugin/datasets/pipelines/transform_3d.py::LoadDoScenesInstruction`:
  - 讀 12 個 annotator CSV,建 `scene_name → list[(instruction, type)]` map(2,307 條 instruction)
  - 用 `results['scene_token']` → `scene_name` → instruction 注入 `results['ego_instruction']`
  - mode='random' 訓練、mode='first' 驗證/測試
  - 缺值處理:scene 無指令時 `ego_instruction=''`, `present=False`

**Smoke tests**
- ✅ pkl shape 正確(history `[4,2]`, future `[12,2]`, agent `[n,24]`/`[n,12]`)
- ✅ pipeline transform 在前 500 train samples 全部 hit instruction(因前 500 集中在已標註 scene)
- ✅ 整體 train scenes 中 **486 / 700** 有 doScenes 指令(覆蓋率 69%);未標註的 214 scene 在訓練時 `ego_instruction=''`,可選擇 dataset filter 或保留
- ✅ mmcv.load 779 MB pkl 通過

### Phase 2 · 模型改動 ✅ **大致完成**(剩 submission/eval script)
| 檔案 | 改動 | 狀態 |
|---|---|---|
| **新增** `projects/configs/VAD/VAD_tiny_e2e_h4f12.py` | inherit VAD_tiny_e2e.py,override `pts_bbox_head.fut_ts/valid_fut_ts=12`;dataset ann_file 切到 `vad_nuscenes_h4f12_*.pkl`;dataset `fut_ts=12`;pipeline 加入 `LoadDoScenesInstruction`(meta_keys 擴充 ego_instruction* 五個欄位) | ✅ smoke 過,`ego_fut_preds=(3,12,2)` |
| **新增** `projects/configs/VAD/VAD_tiny_e2e_llava_h4f12.py` | 同上 + LLaVA 包裝 + driveLM mosaic 透傳(預設 drive_qa=False) | ✅ smoke 過 |
| `projects/mmdet3d_plugin/VAD/VAD_head.py:423` | `Linear(ego_fut_dec_in_dim, ego_fut_mode * fut_ts * 2)` 原本就參數化,`fut_ts=12 → 72 dim`(plan_head ckpt 不可重用,Phase 3 重訓) | ✅ 不用改 code |
| `projects/mmdet3d_plugin/VAD/VAD_llava.py` | (1) `_build_joint_drive_qa_text` 新增 `ego_instruction` kwarg → prompt 最前插 `Driver intent: "<inst>"`;(2) `_forward_llava_joint_train` 新增 `ego_instructions` kwarg(per-batch list);(3) `_run_llava` 新增 `ego_instruction` kwarg;(4) `forward_pts_train` 從 `img_metas[i]['ego_instruction']` 收集成 list 傳給 LLaVA;(5) `simple_test_pts` 從 `img_metas[0]['ego_instruction']` 取單一字串 | ✅ unit test 過(prompt 注入 + 空字串 graceful) |
| 新增 `tools/test_doscenes.py` | 載 v1.0-test + doScenes 標註,逐 (instruction, scene) 跑 model,寫 `submission.csv` 並做座標變換 | ⏸️ |
| 新增 `tools/eval_doscenes_local.py` | 在 trainval val split 上呼叫 `third_party/doScenes/metrics.py::compute_ego_metrics`,輸出 ADE / FDE / ΔADE | ⏸️ |

**Smoke test 結果(GPU 1 / 隨機 init / val pipeline)**:
- `ego_fut_preds = (3, 12, 2)` ✓ 完全符合 doScenes spec
- `trajs_3d = (n_box, 6, 24)` 6 個 fut_mode × 24 = fut_ts*2 ✓
- LLaVA 配置 build OK(145.9M params,LLaVA 預設關閉,enable 後會載 7B)
- Prompt builder unit test:`Driver intent: "..."` 出現在 prompt 最前,空字串時跳過,可與 driveLM QA 並存

### Phase 3 · 訓練計畫 ⏸️
**先決:賽道選擇** ← 等決定
- 推薦 **Full Multimodal**(VAD 影像/地圖通道都已具備)

**訓練順序:**
1. **Stage A** — 從 `output_llava_v2_b12_ckpt_on_18ep/epoch_18.pth` 載入,丟掉舊 plan_head,凍結 backbone/BEV/agent/map/LoRA,只訓 ego plan_head + LLaVA plan_head 5–10 epoch
   - **保留所有現有 aux loss**:`loss_cls`/`loss_bbox`/`loss_traj`/`loss_traj_cls`/`loss_map_*`(依 ECCV 2024 §5「complementary representations boosts driving」結論,輔助任務同時學能拉高 plan 表現;即使 aux head 被凍結,仍照常 forward 並算 loss 反向給 plan_head 經由共用 BEV 特徵)
   - **`loss_traj` 權重 +50%**(ECCV 2024 MAIN benchmark 顯示 motion forecasting 對 interaction 場景關鍵,doScenes 多為互動式指令)
   - **凍結範圍**:image backbone (ResNet50)、BEV encoder、agent decoder、map decoder、agent traj head、LoRA
   - **解凍範圍**:ego plan head(新 72-dim)、LLaVA plan_head、LLaVA planning_adapter
2. **Stage B(強烈建議,不再「可選」)** — 解凍 **encoder + LoRA** 一起 fine-tune 5 epoch
   - 🚨 **TF++ §3.4 反證單純凍結 encoder 會 −10 DS**(見 §7 paper 摘要)
   - 解凍範圍:LoRA + ResNet50 + BEV encoder + agent decoder + map decoder + plan_head
   - LR 用 Stage A 的 0.1×(避免 encoder 被大幅破壞)
   - 繼續保留所有 aux loss
3. **指令注入**:doScenes instruction 加在 LLaVA prompt 前綴(對應 ECCV 2024 paper 的 Route 概念,Tab.2 顯示 Route 與 BB/BS 組合可加 5–10pt):
   ```
   Driver intent: "<doScenes instruction>"
   Predict the next 12 waypoints (6 s @ 2 Hz). [PLAN]
   ```
   訓練時隨機選一個 annotator 的 instruction;val/test 用 first(deterministic)。

### Phase 4 · 推論與提交檔生成 ⏸️
- 對每個 v1.0-test scene 的 anchor(第 5 筆 keyframe):
  - 對該 scene 每個 doScenes instruction 跑一次 `forward_test`
  - `bbox_result['llava_waypoints']` shape `[12, 2]` → cumsum → 旋轉到 X 前 / Y 左 ego frame
  - 寫 csv:`<anchor_sample_token>,x1,y1,...,x12,y12`
- with-language 與 without-language 各跑一份 → 兩個 csv → 計算 ΔADE

### Phase 4.5 · Ablation 實驗(提交需要 + 驗證 ECCV 2024 結論)

**Tier 1 — 必跑(提交需要)**
1. **with-language**:LoRA fine-tune 完整模型,instruction 用真實字串
2. **baseline (no language)**:同模型 weights,inference 時 `instruction = ""`

**Tier 2 — 高 CP 值的 representation-learning 實驗**(對應 ECCV 2024 §5)
3. **Aux task on/off 矩陣**(對應論文 Tab.2):每組重訓 3–5 epoch,記 ADE/FDE
   - Full (default,所有 aux 全開) — baseline
   - **− T**(`loss_traj_weight=0`):驗證 motion forecasting 在 doScenes 的價值
   - **− BT**(`loss_map_*=0`):map vec 對 doScenes 是否關鍵
   - **− BB**(`loss_cls/bbox=0`):agent box 是否關鍵
   - **− 全 aux**:只剩 plan_head,看 baseline floor
4. **Instruction dropout 訓練**(A6):訓練時 p=0.5 把 instruction 替換成 ""。**單一 model 同時當 with-language 與 baseline**,省一半訓練時間,且論文式 ΔADE 計算更乾淨(完全相同 weights)
5. **No-LoRA frozen-encoder linear probe**(A7,最貼近論文 stage-2):全部凍結 (含 LLaVA 不開 LoRA),從頭訓只練 ego plan_head + LLaVA plan_head。看是否與 LoRA 版差距小。

**Tier 3 — 研究探針型實驗(寫 paper 用,可選)**
6. **Linear probe on BEV features**(A3):微調完成後凍結整個模型,從 BEV 特徵 (`bev_embed`) 接小 linear / MLP 到:
   - 2D 深度:用 [Depth-Anything-V2](https://depth-anything-v2.github.io) 在 nuScenes 影像跑 pseudo-GT
   - 2D semantic:用 SAM 或 CLIPSeg pseudo-GT
   - probe MSE/IoU 與 ADE 相關度 → 量化「BEV 表徵內含的 occluded-ped/depth 訊息」
   - **不需重訓主模型**,純 readout,~半天可跑完
7. **Instruction encoding 變體**(A4):
   - V_A:LLaVA prefix(預設)
   - V_B:LLaVA prefix + 額外把 sentence-level CLIP/T5 embedding concat 到 `ego_lcf_feat` 末端
   - V_C:把 instruction 分類成 N 類 intent (left/right/straight/yield/follow/stop) 當作擴展版 `ego_fut_cmd`(structured route),最接近論文 Route 設計

每組跑一次 val 評估,用 [`third_party/doScenes/metrics.py::compute_ego_metrics`](../third_party/doScenes/metrics.py) 算 `ade_2s/ade_4s/ade_6s/fde/miss_rate/offroad/offyaw`。

**時間預算估算 (RTX PRO 6000 單卡)**:
- 1 次 5-epoch fine-tune ~6 hr(28k samples)
- val 評估 ~12 min
- Tier 1 + Tier 2 4 個 aux 變體 + dropout/probe = 7 fine-tune × 6hr ≈ 42 hr。**5/20 前可塞下 1–2 輪**
- Tier 3 純 probe 不重訓,可平行做

**Tier 4 — LLM harness engineering 實驗**(LLaVA 在此架構是當特徵抽取器:產 128 token 後從 prompt-end hidden state 餵小 `plan_head`)

> 抽一支 `tools/eval_doscenes_local.py` 固定 weights,可切 `--prompt-template / --no-generate / --ensemble N` 等 flag,在 trainval-val(1955 樣本)上跑 ADE/FDE 出表。**Prompt 從 `configs/prompts/*.yaml` 讀,不用改 code**。

**A. 純 inference-time(零訓練成本,先試)**
- **A1 跳過 generation**:把 [`VAD_llava.py:_run_llava`](../projects/mmdet3d_plugin/VAD/VAD_llava.py) 的 `lm_model.generate(...)` 改成 forward-only 取 prompt 末端 hidden state,省掉 128 token autoregressive → **推論 −80% 時間**;A/B 看 ADE 變化決定是否採用
- **A2 Prompt template sweep**:跑 3–5 個 prompt 變體,例如
  - 預設:`Driver intent: "<inst>". Predict the next 12 waypoints (6 s @ 2 Hz). [PLAN]`
  - +scene 描述:`Scene: 3 cars, 1 pedestrian visible. Driver intent: "<inst>". ...`
  - +CoT:`Step 1: identify hazards. Step 2: plan trajectory. ... Driver intent: "<inst>".`
  - +結構化 action 標籤:`Action: <intent_class>. Reasoning: <inst>. Trajectory: [PLAN]`
  - 期望 5–15% ADE 改善,**CP 值最高**
- **A4 多 prompt 集成**:同 instruction 用 N=3 paraphrase 跑,waypoints 平均 → ADE −5%,推論時間 ×3
- **A5 Test-time augmentation**:同 prompt + temperature=0.3 sample N=5 → 平均
- **A6 Per-scene prefix cache**:同 scene 平均 3.3 條 instruction(共 493 行對應 127 scenes),BEV+box prefix 不變 → 算一次重用 → **推論時間 −50%**,純工程

**B. 需要重訓 plan_head 或 LoRA(中等成本)**
- **A3 Hidden-state 取樣策略**:從固定 prompt-end 最後層,改成中間層 (layer −8)、所有 generated token mean-pool、或 attention-pool with learnable query → plan_head 輸入向量改變,**只重訓 plan_head**(<1 hr)
- **B1 數值化 ego 歷史塞 prompt**:text 加一行 `Past 2s offsets: [0.3, 0.7, 1.2, 1.8] m` → 直接給 LLM 動力學線索,instruction 結合更好。Phase 3 微調時順便加,幾乎免費
- **B2 Intent classifier 中間層**:LLaVA 先產 6 類 intent (left/right/yield/follow/stop/straight) 機率,intent 分布 + instruction embed 當 plan_head 輸入 → 任務拆兩段,LLM 只做語言→intent 翻譯,plan_head 做幾何;更穩、更易解釋,但要新增 intent label
- **B3 Few-shot in-context examples**:從訓練集挑 K=2 個語意相近的 (instruction, future Δx Δy 序列化字串) 當 prompt 範例 → 風險中,要驗 LLM 是否能把軌跡數字當「字」處理

**C. 大改動分析(5/20 多半不做,留 mini-version 與後續路線)**

> 現況提醒:LLaVA 在這架構是當特徵抽取器,LM 的 generation 內容**沒被使用**,只讀 prompt-end hidden state 餵 plan_head。所以 C 區所有「對 LM 動刀」的方案,都要先回答「這對 hidden state 有幫助嗎」。

#### C1 — Instruction-tuning dataset re-build → LLaVA full finetune
- **做什麼**:`(影像, 歷史, instruction) → 期望軌跡的文字序列化`,讓 LLM 直接被 supervise。軌跡序列化選項:直數字字串(精度差)、量化分桶 bin index(平衡)、特殊新 token(要動 tokenizer)
- **成本**:資料生成半天 + 微調 ~1.5–2 天(多一個 LM CE head)
- **真正的價值**:現行 LM 的 generation 完全沒 supervisory signal,**微調時容易往奇怪方向飄**;C1 給 LM 直接的 token-level loss,等於正則化整個 LLaVA
- **風險**:文字 supervision 與 plan_head L1 可能拉扯,loss 權重要 tune;量化精度天花板
- **5/20 verdict**:❌ 完整版不做
- **✅ Mini-version 值得試**:在 Phase 3 微調時加一個 token-level CE loss(用 ego_fut_trajs 量化分桶 label 當 target),~10 行 code,微調時 free 跑。**降為 B 區(Tier 4-B 的 B4)**

#### C2 — Scratchpad CoT finetune(先 reasoning 再出 waypoints)
- **做什麼**:訓練 LM 輸出 `Hazards: ... \n Goal: ... \n Plan: ... \n Waypoints: [...]`。CoT label 來源:teacher LM(GPT-4o/Claude)蒸餾 / 既有 driveLM QA / 模板
- **成本**:資料生成 1–3 天 + 訓練 step 慢 3–5x(prompt 從 ~50 → ~300+ tokens),每 epoch 從 2hr → 6–10hr
- **真正的價值**:CoT 對 long-horizon planning 有時有幫助 + 寫 paper 故事好賣
- **風險**:**doScenes instruction 本身就是 reasoning 的精華**(如 "stop at stop sign and change lane" ≈ 已含 hazard + plan),CoT 邊際效益對這個任務最小;driveLM 跟 doScenes 風格不同,蒸餾後可能讓 LM 學會「先講一堆無關 perception QA 再亂出 waypoint」
- **5/20 verdict**:❌ 不做。寫 paper 時當 future work

#### C3 — 換更小 / 更新世代 VLM 整套 retrain(IEEE IV 強候選)

##### 做什麼
LLaVA-1.5-7B → 2-4B 級 VLM,完整 LoRA + plan_head + VAD-LLaVA 接合介面重訓。

##### 為何特別合適我們的架構
LLaVA 在 [`VAD_llava.py`](../projects/mmdet3d_plugin/VAD/VAD_llava.py) 的角色是**多模態特徵抽取器**(`lm_model.generate` 內容沒被使用,只取 prompt-end hidden state 餵 plan_head)。所以我們**不需要** LLM 的:
- 語言流暢度(chat 能力、長文生成)
- 細緻指令跟隨(只塞 12-word instruction + 一個 `[PLAN]` token)
要的只是「把 image+text 塞進去產出有區別性的 hidden state」 — 2-4B 完全夠。

##### 候選排名(2025 末更新)

| 排名 | 模型 | params | hidden_dim | image tokens (1 cam) | 為什麼 | 風險 |
|---|---|---|---|---|---|---|
| 🥇 | **Qwen3-VL-4B-Instruct** | 4 B | 2560 | ~1280 dynamic | 2025-10 release;Interleaved-MRoPE + DeepStack 對 6-cam spatial fusion 直接有幫助;同 Qwen2.5 lineage(AutoVLA 已驗證可訓 AD)| 需 transformers ≥ 4.57(現在 4.46.3) |
| 🥈 | **Qwen3-VL-2B-Instruct** | 2 B | 1536 | ~1280 dynamic | 同 Qwen3-VL 升級但更小;最快訓練速度 | 表達能力略弱 |
| 🥉 | Qwen2.5-VL-3B-Instruct | 3 B | 2048 | ~1280 dynamic | NeurIPS 2025 [AutoVLA](https://github.com/ucla-mobility/AutoVLA) 用這顆,AD 領域驗證最充分;不用升 transformers | 比 Qwen3 落後一代 |
| 4 | SmolVLM-2.2B | 2.2 B | 2048 | **~256(6× 效率)** | image token 編碼極省記憶體,理論最快;適合 multi-cam | AD 領域沒 paper 驗證,當開拓者 |
| 5 | InternVL3-2B | 2 B | — | dynamic tile | 中文多模態取向,AD 文獻少 | 介面差異大 |

##### 預估訓練成本(對比現況 LLaVA-7B)

| 模型 | weights (fp16) | activation @ b=12 ckpt 關 | 總 memory | iter time(估)| 一個 epoch | 30 epoch wall time |
|---|---|---|---|---|---|---|
| LLaVA-1.5-7B(現況)| 14 GB | ~50 GB | ~70 GB(必須開 ckpt) | 5.84 s | 33 min | 16.5 h |
| **Qwen3-VL-4B** | 8 GB | ~20 GB | ~28 GB ✓ | **~3.5 s** | **20 min** | **~10 h** |
| **Qwen3-VL-2B** | 4 GB | ~14 GB | ~18 GB ✓✓ | **~2.0 s** | **11 min** | **~5.5 h** |
| SmolVLM-2.2B | 4.4 GB | ~8 GB(token 少)| ~13 GB ✓✓✓ | **~1.5 s** | **8 min** | **~4 h** |

##### 從訓練優化角度的 5 個 deltas

1. **memory 腰斬,grad_ckpt 可關掉** → forward 不必 recompute,iter time 直接 −30%
2. **iter time 下降 1.7-3.9×** → 每天可跑的 ablation 倍增
3. **DataLoader / IO 壓力減半** → 你之前 data_time 8s 的 contention 緩解
4. **Full fine-tune 變可行**(不限 LoRA) → 表達能力天花板抬高,LoRA 是 7B 太大時的妥協
5. **較不易 overfit nuScenes**:[Max-V1 (arxiv 2510.00060)](https://arxiv.org/html/2510.00060) 觀察到 3B 在 zero-shot domain 反而贏 7B(0.54m vs 0.60m L2)

##### 真實成本與風險

- **介面適配 ~1-2 天**:[`VAD_llava.py`](../projects/mmdet3d_plugin/VAD/VAD_llava.py) 的 `_llava_model` 載入路徑、`_hidden_to_plan_prediction` 的 hidden_size、prompt template 格式(Qwen 用 `<|im_start|>` 等特殊 token)、圖像預處理(SigLIP vs CLIP, patch size 不同)
- **重訓 30 epoch ~ 5–10h**(視模型)
- **拋棄現有 epoch_18.pth 累積成果** — 從 epoch 0 重來
- **transformers 升級風險**(若選 Qwen3-VL):跟 mmcv 1.7 + LLaVA 既有 API 可能衝突
- **5/20 verdict**:❌ 不做(時間 + 沉沒成本)
- **後續(5/20 → 6/15 IEEE IV freeze 26 天)**:**首選 Qwen3-VL-4B**(訓練優化最猛、有前瞻性);求穩 → Qwen2.5-VL-3B(不用升 transformers);追極限速度 → Qwen3-VL-2B 或 SmolVLM-2.2B

#### C4 — 結構化 JSON decoding(outlines / lm-format-enforcer)跳 plan_head
- **做什麼**:強制 LLaVA 吐 `{"waypoints":[[x,y],...]}`,parser 解析成 `[12,2]` ndarray,**完全不用 plan_head**
- **成本**:接 outlines 半天 + 必須改訓練(token-level CE),量化版才現實,連續版基本不可行
- **真正的價值**:可解釋性大躍進(LM 輸出 == 預測);提交 csv 容易 sanity check
- **風險(關鍵)**:精度上限。現行 plan_head 從 4096-dim hidden state 投到 24 floats(全頻寬 supervisory);C4 經過 token autoregress,精度被 tokenizer 限制(2–3 sig figs)。對 doScenes 6 秒 ~30m 範圍,**每 0.5m 解析就丟 ADE 約 20–30%**
- **5/20 verdict**:❌ 不做(精度)
- **變體可考慮**:plan_head + structured decoding **co-output ensembling**(平均/gating)→ 收進 Tier 3 instruction encoding V_C 概念

**C 區小結表**

| 項目 | 5/20 verdict | 後續價值 | Mini-version 可救 |
|---|---|---|---|
| **C1** Instruction-tuning | ❌ 完整版不做 | 中 | ✅ **token-level CE loss on quantized bins**,Phase 3 順便試,~10 行 |
| **C2** Scratchpad CoT | ❌ | 低(指令已含 reasoning) | — |
| **C3** 換更新世代 VLM | ❌ 5/20 來不及 | **極高**,IEEE IV (6/15) 第二輪首選 = **Qwen3-VL-4B**;退而求穩 = Qwen2.5-VL-3B | — |
| **C4** Structured JSON | ❌(精度) | 低 | plan_head + decode co-output ensembling 收進 Tier 3 V_C |

最值得從 C 救出來的是 **C1 mini-version**:**token-level CE loss on quantized waypoint bins**。下一節 Tier 4-B 已增列為 B4。

#### B4 — Token-level CE loss on quantized waypoints(C1 的 mini-version)
- 量化:把 `gt_ego_fut_trajs` 每個 (x,y) 切 41 個 bin(±10m / 0.5m)
- 微調時加 cross-entropy:LM autoregress 預測 `<wp_x_3><wp_y_29><wp_x_5><wp_y_31>...` 24 個 token,目標是 GT bin index
- 與 plan_head L1 共訓,loss 權重比例 0.3 : 1.0(LM CE 不主導,只當正則化)
- 推論時**忽略**新 token 輸出,仍用 plan_head 的連續預測 → **最終 ADE 不被量化精度限制**

**LLM harness 優先序(對應 5/20 freeze)**
1. **A2 + A6**(prompt 掃描 + per-scene cache)→ 0 訓練成本,A6 還解推論速度
2. **A1 vs 維持 generate**:同 weights 兩種 inference 跑 val,取較好的提交
3. 若 A2 找到顯著好 prompt,在它上面跑 Tier 1 with-language vs baseline → 把 prompt engineering 增益吃滿
4. **B1(數值歷史塞 prompt)+ B4(token-CE 正則化)** 跟 Phase 3 微調合併,~免費附加
5. **C3(換 Qwen3-VL-4B)放 5/20 後** 當 IEEE IV 衝刺方案

### Phase 5 · 提交 ⏸️
- 透過官方 Google Form 提交 csv + ADE_instr + ADE_baseline + ΔADE + repo URL + paper PDF

## 4. 待解問題 / 決策點

1. **賽道選擇**(影響輸入限制)
   - [ ] Full Multimodal / Language+History / Ablation
2. **plan_head 權重策略**
   - [ ] 從 epoch_18 backbone init,丟掉舊 plan_head 重訓(推薦)
3. **指令注入策略**
   - [ ] doScenes instruction 取代 driveLM QA?還是並列?(影響 prompt 長度與資料量)
4. **train/test 同時提交?**
   - [ ] 是否在 trainval val split 自評就好,還是衝 leaderboard
5. **座標軸驗證**
   - [ ] 確認 VAD LiDAR/ego frame 的 X/Y 軸與 doScenes spec(X 前 / Y 左)的關係,寫 submission 前要 print sanity check

## 5. 已知技術小細節 / 注意事項

- **LiDAR frame Y 軸是前向**:從 anchor smoke test 看,6s endpoint `[X≈0.06, Y≈29.8]` → Y 是前進方向。但 doScenes 規格要 X 前。**送出前必須交換 X↔Y(或做 90° 旋轉)**。
- **VAD ego_fut_preds 是 per-step offset**(不是累積座標),要 `cumsum(dim=-2)` 才能變成相對 anchor 的位置。
- **scene 無指令(23/150 test scenes)** 不需提交,doScenes 只評估有指令的(127/150 = 493 行)。
- **LLaVA forward 速度**:eval 約 0.7 task/s on RTX PRO 6000,493 樣本 ≈ 12 分鐘 / pass(with-language + baseline = 2 pass)。
- **doScenes annotation CSVs 共 4729 行**,我的 transform 解析後保留 2307 條(其餘為空白/異常)。
- **Plan head 輸出維度**: ego_fut_dec_in_dim → `ego_fut_mode * fut_ts * 2` = `3 × 12 × 2 = 72`。原 ckpt 是 `3 × 6 × 2 = 36`,**dim 變了無法直接 load 該層**。

## 6. ECCV 2024 paper 重點摘要(內部參考)

來源:[`docs/ref/ECCV_24___Scenario_Representation_Learning.pdf`](ref/ECCV_24___Scenario_Representation_Learning.pdf)
> "A Study on the Impact of Learning Scene Representation as Auxiliary Tasks on End-to-end Driving Models"

### 與我們直接相關的結論
| 觀察 | 數據 | 對 doScenes 的對應 |
|---|---|---|
| Complementary aux tasks 互補 | Longest6 best: BT+BB+DS+R | **不要關掉** VAD 既有 aux loss |
| Dynamic rep 在互動場景關鍵 | MAIN best: BT+BB+R+T,SR+10pt | **`loss_traj` 加重 50%** |
| 2D depth+sem 對被遮蔽行人較好 | DOS Parked Cars: DS=0.95 vs BEV=0.21 | 受限時間,**不加新解碼器**;改用 linear probe 探索(Tier 3 實驗 6) |
| Route 是 additive 訊號 | DS+R+BB 比沒 R 多 5–10pt | **Instruction 注入 = 我們的 Route**;可加 V_B/V_C 變體實驗 |
| 2-stage:freeze encoder, train 只訓 waypoint decoder | §4.5 §5 | **直接對應 Phase 3 Stage A 微調策略** |
| 限制:無 vectorized rep / 單幀影像 | §6 | VAD 用 vec map + queue=3,**已超越** |

### VAD 既有與論文 best combo 對應
- **BB** ← `pts_bbox_head`(agent 3D box 預測)
- **BT** ← VAD vector map 解碼器(divider/ped_crossing/boundary)
- **T** ← `gt_agent_fut_trajs` + `loss_traj`
- **multi-frame fusion** ← `queue_length=3` BEV temporal attention
- 缺:**DS / O / R(顯式版本)** — Phase 4.5 Tier 3 用 probe 補上量測

## 7. TF++ paper 重點摘要(CARLA leaderboard 2 上 SoTA,內部參考)

來源:
- ICCV 2023:["Hidden Biases of End-to-End Driving Models" (Jaeger et al.)](https://arxiv.org/abs/2306.07957)
- [`autonomousvision/carla_garage` `leaderboard_2/team_code/model.py`](https://github.com/autonomousvision/carla_garage/blob/leaderboard_2/team_code/model.py)
- LB2 Tech Report:[arxiv 2412.09602 (Zimmerlin et al., 2024)](https://arxiv.org/abs/2412.09602)

> 是當前 CARLA leaderboard 2 開源最強 planning 模型(CVPR 2024 challenge 第二)。**closed-loop CARLA**,但 4 個 design 原則對 nuScenes open-loop 也有借鏡價值。

### 4 個 design 改善(各自 +3~6 DS,可疊加)

| § | 改善 | 機制 | 數據(Driving Score) |
|---|---|---|---|
| 3.2 | **Cross-attn pooling 取代 GAP** | BEV 8×8 feature 當 token 餵 transformer decoder,保留空間資訊 | 39 → 43(+4),Stat 撞物 1.04 → 0.55(−47%) |
| 3.3 | **Path / Speed 解耦** | path = 固定距離 sample + GRU(deterministic);speed = 4-bin classifier + **confidence-weighted average**(不是 argmax) | 49 → 50(微改但 Veh 撞車 0.70 → 0.83 較差?其實 path+weighted 與 waypoint 同 DS,但更可解釋) |
| 3.4 | **Two-stage 訓練(必須 stage 2 解凍)** | stage 1 只訓 encoder + 4 個 perception aux head(2D depth + 2D semseg + BEV semseg + 3D bboxes);**stage 2 全模型解凍 fine-tune** | 50 → 54(+4)。**Stage 2 凍結 encoder 反而 −10 DS** |
| 3.4 | **資料量擴 3×** | 185k → 555k frames | 54 → 60(+6) |
| 3.1 | shift+rotation 幾何增廣 | 配合 cross-attn pooling 才有效,沒 cross-attn 時光增廣只 +3 DS | DS 32 → 35(NC),配 transformer decoder + aug DS=49 |

### 與我們直接相關 / 可借鏡的對照

| TF++ 設計 | VAD 現狀 | 對 doScenes 的 action |
|---|---|---|
| Cross-attention pooling | ✅ VAD BEV transformer + decoder 已有 | 免動 |
| **Path / Speed 解耦(target speed classifier + weighted avg)** | ❌ `ego_fut_preds` 是混合 waypoint | doScenes metric 是 trajectory ADE 不評估 speed,**直接幫助有限**;但下游真實控制器有用,**留 IEEE IV (6/15) 第二輪試** |
| **Two-stage:stage 2 必須解凍 encoder** | ⚠️ 我們 Phase 3 Stage A 是「凍結 backbone/BEV/agent/map/LoRA,只訓 plan_head」 | 🚨 **TF++ 結果說純凍結 −10 DS**,我們 Stage A 完務必接 **Stage B 解凍 encoder 全 fine-tune**(現 Phase 3 Stage B 只解凍 LoRA 還不夠);ECCV 2024 §4.5/§5 同樣強調 |
| 4 個 perception aux(depth + 2D semseg + BEV semseg + 3D bboxes)| 部分有(BB+BT+T)。缺 depth + 2D semseg | **Phase 4.5 Tier 3 #6 已標 Depth-Anything-V2 + SAM pseudo-GT linear probe**,方向一致 |
| Random shift+rotation augmentation | ❌ VAD 沒做 ego pose augmentation | nuScenes 是 logged data,shift 後 6cam 內參要重投影,工程量大;5/20 不做,留 IEEE IV |
| Dataset scaling 3× | ❌ 綁在 nuScenes 28k samples | 不能擴;但**保留 doScenes 沒指令的 214 scene**(Phase 1 已決定) = 免費吃滿 700 scene = 等價於不丟資料 |

### 對 Phase 3 訓練策略的**最重要修正**

> ECCV 2024 §4.5 主張「freeze encoder, 只訓 waypoint decoder」(我們 Phase 3 Stage A 採用)
>
> TF++ §3.4 反證「stage 2 凍 encoder **DS 從 54 跌到 44**(−10),必須 end-to-end fine-tune 才能拿到 +4 DS 的 two-stage 收益」

**結論**:Phase 3 Stage A(凍結 + 訓 plan_head 5–10 epoch)是合理的暖身,但**不能就停在這裡**;**Stage B 必須解凍 encoder/BEV/agent/map 一起 fine-tune**(目前 Phase 3 Stage B 只寫「解凍 LoRA」,**範圍不夠**)。修正版 Stage B:
- 解凍範圍應擴大:LoRA + image backbone(ResNet50)+ BEV encoder + agent decoder + map decoder + plan_head
- 訓練 5 epoch,**繼續保留所有 aux loss**
- LR 用 stage A 的 0.1×(避免 encoder 大幅破壞)

### 一句話 takeaway

> **TF++ planning 強不是單一 trick,是「保留空間資訊的 pooling + path/speed 解耦 + two-stage 全 fine-tune + aux + aug + scale」六層疊加。**對我們最低成本能借的就是「Stage 2 必須解凍 encoder」這一條,直接修正 Phase 3 計畫。

## 8. 檔案索引

- 比賽規格: 本檔
- ECCV 2024 paper PDF: [`docs/ref/ECCV_24___Scenario_Representation_Learning.pdf`](ref/ECCV_24___Scenario_Representation_Learning.pdf)
- TF++ Hidden Biases paper(ICCV 2023): https://arxiv.org/abs/2306.07957
- TF++ LB2 Tech Report(2024): https://arxiv.org/abs/2412.09602
- TF++ source: [`autonomousvision/carla_garage` `leaderboard_2/team_code/model.py`](https://github.com/autonomousvision/carla_garage/blob/leaderboard_2/team_code/model.py)
- doScenes 官方 repo: [`third_party/doScenes/`](../third_party/doScenes/)
- doScenes metrics: [`third_party/doScenes/metrics.py`](../third_party/doScenes/metrics.py) (`compute_ego_metrics`)
- doScenes dataloader: [`third_party/doScenes/dataloader.py`](../third_party/doScenes/dataloader.py) (`DoScenesNuScenesDataset`)
- pkl converter: [`tools/data_converter/vad_nuscenes_converter.py`](../tools/data_converter/vad_nuscenes_converter.py)
- pipeline transform: [`projects/mmdet3d_plugin/datasets/pipelines/transform_3d.py`](../projects/mmdet3d_plugin/datasets/pipelines/transform_3d.py) `LoadDoScenesInstruction`
- VAD model: [`projects/mmdet3d_plugin/VAD/VAD.py`](../projects/mmdet3d_plugin/VAD/VAD.py)、[`VAD_llava.py`](../projects/mmdet3d_plugin/VAD/VAD_llava.py)、[`VAD_head.py`](../projects/mmdet3d_plugin/VAD/VAD_head.py)
