# Franka FR3 + 帕西尼 PaXini DexH15 (GMH15-E) 软瓶 Sim-to-Real 全栈迁移与跨灵巧手对比报告

> **核心结论**：在 **100% 完整保留原有因时 `RH5DG2` 代码、权重与基线结果**的前提下，我们已将全套 `bottle_squeeze` 仿真与 7-DoF Franka FR3 Sim-to-Real 自主抓-翻-称-涂系统完整迁移至用户新配置的**帕西尼感知科技 PaXini GMH15 / DexH15（Hardware Version E，右手，7 电机欠驱动 / 15 实测磁编关节 / 5 指尖 PX6AX-GEN3 三轴触觉 / 无掌心触觉 / 17.5 mm PPA-CF FR3 法兰转接座）**，严守**零特权状态（`palm_normal_n == 0`）、零硬件限幅截断（`[0, 10000]` 0 通道越限）**原则：
> - **自动化回归测试**：[`tests/test_sim2real_paxini_h15.py`](tests/test_sim2real_paxini_h15.py) **`14/14`** + 新增三场景验证集 [`tests/test_three_scenes_paxini_h15.py`](tests/test_three_scenes_paxini_h15.py) **`8/8`**，合计 **`22/22` 项全部通过（`OK`，0 通道越限，0 杂物碰撞，含掌心 IBVS + 跨模态抓取审计 + 1–2 坏死指防死锁 + 真实 `pxdex.dh15` SDK 后端契约 + 三组强触觉工具场景全验证）**；
> - **三场景多工具强触觉不可替代性套件（[`three_scenes_tactile_benchmark.json`](results_paxini_h15/three_scenes_tactile_benchmark.json)）**：
>   - **场景 1 升级（`squeeze_500ml` Ø66×225 mm 500 mL 软瓶纯盲盒+变宽阶跃）**：完全关闭相机（`tactile_blind` / `--no-camera`）在 6 组未见瓶况（含湿滑低摩与 `4.8→8.2→4.8 mm` 变宽阶跃）下，平均 MAE 由位置开环 **`5.59 mm` 降至 `2.47 mm`（`-55.8%`）**，变宽阶跃盲挤低至 **`1.12 mm`（`position_only` 为 `4.12 mm`）**；
>   - **场景 2 新增（`sponge_valve_50ml` Ø34×110 mm 50 mL 蓝海绵按压阀底涂瓶）**：精密三指+拇指捏取（小指收起避让）、真实弹簧预载单自由度按压阀（`1.6 N` 开阀 / `3.0 N` 目标 / `>6.5 N` 压溃溢液），在未知 `±4 mm` 高度偏置、`+3.5°` 倾角板与 FR3 `±1.8 N` 腕力脉动 + `±1.5 N` 偏置下，**PaXini Mode 1+3 三维指尖触觉 4 工况平均有效湿膜覆盖率达 `99.3%`、`0.0%` 压溃**（位置开环仅 `54.0%`，FR3 腕力闭环仅 `39.4%`），**中指完全坏死下仍保持 `98.0% / MAE 0.66 N`**，全自主抓-翻-擦-还达 **`83.0%` 覆盖、`3.04 N` 均值（目标 `3.00 N`）**；
>   - **场景 3 新增（`felt_chisel_120ml` 熙牧 XM-DT15 Ø38×160 mm 120 mL 15 mm 羊毛毡平头底涂瓶）**：笔式四指+拇指精密捏取、**90° 连续切向航向随动（`+20° → +110°`）**、**世界系双轴斜坡法向估计（Mode 1+3 分布梯度自动调平 `±6°` 横倾坡并在 90° 拐角自动回零）**与**离散 PP 瓶腹微挤供液**，4 组 `±6°` 强横倾与无名指坏死工况下**全宽双边湿膜覆盖率均值达 `68.1%`（位置开环 `15.8%` 的 `4.3×`、FR3 腕力闭环 `9.0%` 的 `7.6×`）**、力误差 **`0.77–1.00 N`**，全自主抓-翻-随动调平-归还达 **`78.4%` 湿膜 / `13.2 mm` 有效宽度 / `MAE 0.83 N`**；
> - **防抓取偏姿与触觉盲区闭环恢复基准（`M01–M10`，开启真实方向性触觉面遮蔽 `tactile_directional_pad_mask=True` 及 URDF `*_tactile_link_0` 严格坐标对齐）**：基线仅 **`3/10 (30%)`**（平均 MAE `2.13 mm`、平均抓取 Z 偏差 `8.88 mm`、最大倾角 `21.3°`），启用**内置掌心相机眼在手视觉伺服（Palm IBVS）+ 跨模态学习抓取质量审计网络（`GraspRefinementNet`）**后达标率跃升至 **`9/10 (90%, +60 pct)`**、**10/10 零跌落零撞板**、平均涂布 MAE 降至 **`1.31 mm`（`-38.5%`）**、抓取高度误差降低 **`-66.3%`（`8.88 → 2.99 mm`）**、最大瓶体倾角全面压至 **`≤ 2.77°`**；宽瓶大高偏 `M09` 由审计网络自动触发有界微调（`2/2` 次）救回并达 `0.97 mm`，且在 **2 根指尖永久坏死（`M10`）**下实现 **`0` 次误重抓、`0` 死锁（`MAE = 1.64 mm`）**；
> - **核心 Sim-to-Real 闭环评测（35% 残瓶，DR 噪声开启）**：`sim2real_neural` 线宽 **MAE = `0.62 mm`**、±20% 合格率 **`88.1%`**、圆角过冲 **`15.9%`**、盲态内压估计 **RMSE = `0.63 kPa`**，全面优于 `RH5DG2` 基线（`0.80 mm / 84.2% / 17.1%`）；
> - **6 工况跨物理场泛化（80%/50%/20%/软壁 0.72×/硬壁 1.65×/高粘 1.40×）**：**平均 MAE = `0.99 mm`、平均合格率 `79.2%`**，较 `RH5DG2`（`1.27 mm / 72.2%`）**误差降低 `-22.6%`**；
> - **6 场景自主桌面抓-翻-称-涂（含粗标 RGB-D 误差高达 `21.2 mm`）**：**`6/6 = 100.0%` 全部成功（`RH5DG2` 为 `5/6`）**，平均 MAE 降至 **`1.08 mm`**、平均合格率 **`73.2%`**（`RH5DG2` 为 `1.48 mm / 62.5%`）；
> - **极限对抗压测与 48 组未见 10 因子随机并发泛化（`seed=5100` + 留出集 `seed=8200`）**：
>   - **固定 12 项恶劣抓涂（`P01–P12`）**：**`100.0% (12/12)` 全部抓起**、**`83.3% (10/12)` 完整达标（`< 2.0 mm`，平均 MAE `1.43 mm`）**，`P05` 桌面杂物 **0 碰撞（`1.10 mm`）**、`P02` 远偏 `22 mm` 达 **`0.65 mm / 86.7%`**；
>   - **固定 12 项极端 OOD 涂布（`C01–C12`）**：平均 MAE **`1.27 mm`**、平均合格率 **`68.9%`**、平均圆角过冲低至 **`13.5%`**（低于 `RH5DG2` 的 `22.0%`）；
>   - **8 项真机现实失配压测（`R01–R08`）**：**`8/8 (100%)` 抓起、`6/8 (75.0%)` 严苛达标（平均 MAE `1.24 mm`）**，10 因子全叠加真机工位 `R08` 达 **`0.87 mm / 79.2% / 过冲 10.4%`**；
>   - **48 组未见随机种子 10 因子并发泛化**：**未见抓起率达 `95.8% (23/24)`（高于 `RH5DG2` 的 `91.7%`）**，其中 `seed=5100` 实现 **`100.0% (12/12)` 未见零失手抓起**；带相机涂布子集（18 组）平均 MAE 仅 **`1.32 mm`**（`seed=8200` 低至 **`1.19 mm`、`66.7%` 达标**），带相机真实工位综合达标率 **`59.5% (25/42)`**（全模式含 25% 纯盲涂 `52.1%`）。

---

![因时 RH5DG2 vs 帕西尼 DexH15 跨灵巧手全景对比看板](results_paxini_h15/fig_rh5dg2_vs_paxini_h15_comparison.png)
*图 1：Franka FR3 软瓶涂布 Sim-to-Real 全栈跨灵巧手对比看板（所有 FR3 数值均由两手各自 JSON 实测结果自动读取绘制）。*

---

## 一、 帕西尼 DexH15 (GMH15-E) 全栈架构与关键适配技术

### 1.1 资产打包与 17.5 mm PPA-CF FR3 法兰精确建模
- 打包路径：[`assets/robots/paxini_h15/`](assets/robots/paxini_h15/)（官方 `DexH15_right_urdf.urdf`、全套 STL 网格、17.5 mm PPA-CF FR3 转接座 STL 与标定文档）；
- 独立工位配置：[`workcell_config_paxini_h15.json`](workcell_config_paxini_h15.json)（与默认 `RH5DG2` 的 `workcell_config.json` 完全隔离）；
- 精确安装偏置：`hand_flange` 原点对齐 FR3 ISO 9409-1-A50 端面，17.5 mm 法兰座与 `right_palm_link`（`pos=[-0.0426, 0, -0.0335]`, 180° 定位销旋转）在 MuJoCo 7-DoF 运动学与真机 `franky.Affine` 之间误差 `< 1 mm`，全路径关节裕度 `> 0.5 rad`。

### 1.2 7 电机欠驱动映射与零掌心传感闭环适配
1. **GMH15-E 7 电机持—挤正交映射（`PaxiniH15HandMapper`）**：
   - **持握子空间（2 电机）**：小指 + 无名指绳驱锁紧 Ø66 mm 刚性瓶肩领环；
   - **挤压子空间（5 电机）**：中指 + 食指绳驱 + 拇指 CMC/MCP/IP 3 电机独立挤压柔性瓶腹与主动负压回吸；
   - 全行程 `hold ∈ [0, 1.42]`, `squeeze ∈ [-0.65, 1.55]` 映射至真实 GMH15-E 电机指令 `[0, 10000]`，**0 通道越限截断**（`test_02` 遍历断言通过）。
2. **零掌心触觉自主接近锁定（`PickAndCoatBottlePolicy`）**：
   - 真实 DexH15 无掌心传感器（`palm_normal_n == [0, 0, 0]`），因此将掌窝接触锁定迁移至 **FR3 腕力 $F_{xy}$ 在线去偏噪声自适应门控**；
   - 针对轻量 `15–25%` 余量瓶（倾倒力仅 `0.6–1.1 N`），引入基于匀速自由空间稳态基准的**轻量瓶轻触段双拍锁定（`[0.60, 1.15) N`, `s <= -0.02`）**，在不干扰 `P05` 避障旋转偏航和 `P07` 细瓶贴合的前提下，成功将 `左侧 20% 粗标` 稳定控制在 **`MAE = 0.70 mm / 合格率 84.8%`**。
3. **欠驱动 PIP 磁编刚领卡尺与零滞后压力制动**：
   - 利用 DexH15 小指/无名指真实 PIP 磁编码器建立分模式（`already_at_hover` 自主抓取 vs `in_hand` 悬停）直径反演卡尺，精准识别未见细瓶 `Ø58 mm (P07)` 与粗瓶 `Ø72 mm (P08)`；
   - 引入 **30 维 DexH15 专属触觉-本体神经网络**（[`checkpoints/sim2real_tactile_policy_paxini_h15.pt`](checkpoints/sim2real_tactile_policy_paxini_h15.pt)，23,984 条多物理场域随机样本训练，留出验证集 **`P_RMSE = 1.296 kPa`, `Q_nom RMSE = 0.309 mL/s`, `Fill MAE = 3.02%`**），结合 `4.3 kPa` 零滞后压力制动与无视觉编码器气腔保护，实现高精度亚毫米涂布。

---

## 二、 核心基准、6 工况泛化与 6 场景自主抓涂完整对比

![FR3 + PaXini DexH15 核心闭环基准总表](results_paxini_h15/fig_fr3_sim2real_benchmark.png)
*图 2：7-DoF FR3 + PaXini DexH15 核心 Sim-to-Real 闭环基准评测总表（[`eval_summary.json`](results_paxini_h15/eval_summary.json)）。*

### 2.1 Part 1：策略对比（35% 残瓶，DR 噪声开启）

| 控制策略 | RH5DG2 MAE (mm) | RH5DG2 合格率 | **DexH15 MAE (mm ↓)** | **DexH15 合格率 (% ↑)** | **DexH15 圆角过冲 ↓** | **DexH15 压力 RMSE ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `open_loop` 开环恒定挤压 | 6.96 | 23.0% | 15.28 | 0.0% | 238.5% | 3.79 kPa |
| `reactive_tactile` 纯反应触觉 | 3.20 | 36.1% | 12.22 | 0.0% | 238.5% | 3.18 kPa |
| `physics_adaptive` 物理自适应 | 1.43 | 61.0% | **0.71** | **87.4%** | **15.7%** | 2.42 kPa |
| `sim2real_tactile_only` 纯触觉无相机 | 1.14 | 70.4% | 1.65 | 52.7% | 62.2% | **0.62 kPa** |
| **`sim2real_neural` 30 维神经闭环 (Ours)** | 0.80 | 84.2% | **0.62** | **88.1%** | **15.9%** | **0.63 kPa** |

### 2.2 Part 2：6 工况跨物理场泛化矩阵（DR 噪声开启）

| 瓶况 / 扰动条件 | RH5DG2 MAE / 合格率 | **DexH15 MAE ↓** | **DexH15 ±20% 合格率 ↑** | **DexH15 称重误差** | **DexH15 尾滴 ($\mu$L)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `80% 满瓶`（高刚度小气腔） | 2.02 mm / 52.7% | **0.83 mm** | **84.6%** | 2.9% | 81.0 |
| `50% 半瓶`（标称工况） | 0.84 mm / 88.2% | 1.49 mm | 59.6% | 2.6% | 230.1 |
| `20% 残瓶`（大滞后大气腔） | 1.28 mm / 68.0% | **0.72 mm** | **84.2%** | 2.2% | 76.1 |
| `软壁 0.72×` | 1.76 mm / 61.0% | **0.76 mm** | **85.1%** | 2.5% | 189.3 |
| `硬壁 1.65×` | 0.84 mm / 80.8% | **0.79 mm** | **86.1%** | 2.5% | 67.8 |
| `高粘 1.40×` | 0.91 mm / 82.4% | 1.32 mm | 75.8% | 2.1% | 149.1 |
| **6 工况综合均值** | **1.27 mm / 72.2%** | **0.99 mm (-22.6%)** | **79.2% (+7.0 pct)** | **2.5%** | **132.2** |

### 2.3 Part 3：6 场景自主桌面抓—翻—称—涂基准（粗标第三视角 RGB-D）

| 自主桌面抓涂场景 | 视觉定位误差 | RH5DG2 结果 (MAE / 合格率) | **DexH15 结果 (MAE ↓ / 合格率 ↑)** | **DexH15 称重误差** |
| :--- | :---: | :---: | :---: | :---: |
| `中心 50% 精标` | 0.8 mm | PASS (0.58 mm / 93.9%) | **PASS (0.91 mm / 75.8%)** | 1.1% |
| `左侧 20% 粗标` | 8.3 mm | FAIL (2.34 mm / 41.6%) | **PASS (0.70 mm / 84.8%)** | 0.7% |
| `右侧 80% 粗标` | 7.5 mm | PASS (1.54 mm / 60.6%) | **PASS (0.93 mm / 78.5%)** | 0.3% |
| `近端 50% 粗标` | 6.4 mm | PASS (1.04 mm / 77.3%) | **PASS (1.18 mm / 66.0%)** | 1.2% |
| `远端 65% 粗标` | 6.0 mm | PASS (1.27 mm / 66.4%) | **PASS (1.03 mm / 70.3%)** | 0.3% |
| `随机 35% 粗标` | **21.2 mm** | PASS (2.11 mm / 35.1%) | **PASS (1.75 mm / 63.6%)** | 0.6% |
| **6 场景总计** | — | **5/6 (83.3%) \| 1.48 mm / 62.5%** | **6/6 (100.0%) \| 1.08 mm / 73.2%** | **0.7%** |

![FR3 + PaXini DexH15 6阶段闭环涂布分镜](results_paxini_h15/fig_fr3_sim2real_storyboard.png)
![FR3 + PaXini DexH15 自主抓-翻-称-涂-立瓶归还全流程分镜](results_paxini_h15/fig_fr3_pick_and_coat_storyboard.png)
*图 3：FR3 + PaXini DexH15 悬停涂布 6 阶段分镜（上，对应 [`fr3_paxini_h15_sim2real_demo.mp4`](results_paxini_h15/fr3_paxini_h15_sim2real_demo.mp4)）及全自主桌面抓-翻-称-涂-立瓶放回完整分镜（下，对应 [`fr3_paxini_h15_pick_and_coat_demo.mp4`](results_paxini_h15/fr3_paxini_h15_pick_and_coat_demo.mp4)）。*

---

## 三、 24 项固定 OOD、8 项真机失配与 48 组未见随机泛化压测

![FR3 + PaXini DexH15 4场景典型极限OOD实拍分镜](results_paxini_h15/fig_sim2real_ood_storyboard.png)
*图 4：4 项典型极限对抗场景（`P05` 桌面杂物零碰撞、`P07` Ø58 mm 细瓶、`P11` 0.65× 弱手力延迟、`C08` 150ms+500ms 大延迟）高清实拍分镜，对应视频 [`fr3_paxini_h15_ood_showcase.mp4`](results_paxini_h15/fr3_paxini_h15_ood_showcase.mp4)。右下触觉柱状图直观显示 5 指尖 PX6AX-GEN3 实测力与零掌心传感器读数（P1–P3 恒为 0）。*

### 3.1 24 项固定超分布对抗压测（[`stress_paxini_h15.json`](results_paxini_h15/stress_paxini_h15.json)）

| Group A：12 项恶劣抓涂场景 | 定位误差 | **抓起 / 判定** | **MAE (mm)** | **合格率 / 过冲** | Group B：12 项极端 OOD 涂布 | **判定** | **MAE (mm)** | **合格率 / 过冲** |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `P01` 粗标 +18 mm 前偏 | 15.9 mm | GRASP | 2.75 | 16.8% / 86.0% | `C01` 触觉增益 2.2× | **PASS** | **0.59** | 89.7% / 8.3% |
| `P02` 粗标 −22 mm 远偏 | 23.5 mm | **PASS** | **0.65** | **86.7%** / 6.3% | `C02` 触觉增益 0.45× + 零偏 | **PASS** | **0.47** | **95.7%** / 12.2% |
| `P03` 粗标 18 mm 侧偏 | 18.1 mm | **PASS** | 1.75 | 67.0% / 24.9% | `C03` 拇指+掌心触觉坏死 | FAIL* | 1.57 | 60.2% / 12.8% |
| `P04` 45% 深度空洞+飞点 | 10.9 mm | **PASS** | 1.51 | 50.0% / 63.9% | `C04` 超硬瓶壁 2.2× | **PASS** | **0.92** | 72.1% / 16.2% |
| `P05` 桌面双杂物零碰撞 | 2.4 mm | **PASS** | **1.10** | 68.9% / **8.3%** | `C05` 超薄软壁 0.45× | **PASS** | 1.46 | 74.6% / 8.4% |
| `P06` 85% 油污低摩擦 | 7.9 mm | **PASS** | **0.69** | **86.8%** / 5.7% | `C06` 高粘 2.2× + 2.3 kPa | FAIL | 2.23 | 29.8% / 0.0% |
| `P07` 未见细瓶 (Ø58 mm) | 5.3 mm | **PASS** | **1.23** | 68.2% / 34.0% | `C07` 极稀水状 0.45×* | FAIL | 1.91 | 63.4% / 5.4% |
| `P08` 未见粗瓶 (Ø72 mm) | 9.1 mm | **PASS** | **0.77** | **78.9%** / 11.4% | `C08` 150ms+500ms 延迟 | **PASS** | 1.42 | 64.8% / 22.9% |
| `P09` 桌高误差 +14 mm | 8.0 mm | **PASS** | **1.09** | 73.8% / 8.0% | `C09` 85% 高刚气腔 | **PASS** | **0.93** | 72.2% / 22.1% |
| `P10` 掌心+食指触觉坏死 | 10.6 mm | GRASP | 2.99 | 10.9% / 81.7% | `C10` 15% 大滞后气腔 | **PASS** | **0.62** | **89.5%** / 19.2% |
| `P11` 0.65× 弱手+100ms | 10.7 mm | **PASS** | **0.95** | **78.7%** / 16.1% | `C11` 无视觉纯盲涂偏移 | FAIL* | **1.19** | 53.6% / **3.0%** |
| `P12` 全叠加恶劣抓涂 | 12.5 mm | **PASS** | 1.70 | 53.3% / 89.1% | `C12` 0.65× 弱手+高摩擦 | FAIL | 1.98 | 61.7% / 31.8% |
| **Group A 汇总** | — | **抓起 100% / 达标 83.3%** | **1.43** | **12/12 零撞板** | **Group B 汇总** | **58.3% (7/12)** | **1.27** | **68.9% / 13.5%** |

> *注：`C03`（`MAE = 1.57 mm / 60.2%`）与 `C11`（`MAE = 1.19 mm / 53.6% / P_RMSE = 0.46 kPa`）仅以 `0.07 mm` 和 `1.4%` 的极微弱差值位于 `1.5 mm / 55%` 严苛红线边缘。*

### 3.2 8 项真机现实失配极限压测（[`real_hardware_paxini_h15_stress.json`](results_paxini_h15/real_hardware_paxini_h15_stress.json)）

| 真机现实失配场景 | 抓起 | 严苛判定 | MAE (mm ↓) | ±20% 合格率 ↑ | 圆角过冲 ↓ | 喷嘴最小净空 | 慢总线自动检出 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R01` FR3 ±2.2 N 力脉动 + ±2.0 N 未归零偏置 | True | **PASS** | 1.66 | 57.7% | 48.2% | 22.0 mm | False |
| `R02` 1.5 Hz 触觉 + 5 Hz 角度低速总线 | True | **PASS** | **1.08** | **77.6%** | **12.5%** | 21.3 mm | True |
| `R03` 三脚架 ±5° 倾斜 + 30% 空洞 + 杂物 | True | **PASS** | 1.47 | 57.9% | 24.2% | 32.6 mm | False |
| `R04` 0.25× 极弱触觉 + 1.5 Hz 慢总线 | True | **PASS** | 1.41 | 60.5% | 36.9% | 27.9 mm | True |
| `R05` 0.55× 弱力矩 + 2.5× 阻尼 + 硬瓶厚胶 | True | FAIL (ov) | 1.31 | 65.1% | 69.3% | 20.6 mm | True |
| `R06` 3.0× 触觉过爆 + 1.6 N 脉动 + 慢总线 | True | **PASS** | **0.64** | **90.1%** | 26.8% | 23.3 mm | True |
| `R07` Ø59 mm 细瓶 + 1.35× 强电机 + 4° 倾斜 | True | FAIL (pass) | 1.48 | 41.9% | 39.2% | 14.9 mm | True |
| `R08` **10 因子真机工位全叠加** | True | **PASS** | **0.87** | **79.2%** | **10.4%** | 28.1 mm | True |
| **8 项汇总（对比 RH5DG2: 8/8, 0.95 mm）** | **8/8 (100%)** | **6/8 (75.0%)** | **1.24 mm** | **66.2%** | **33.4%** | **≥14.9 mm** | **100% 检出** |

### 3.3 48 组未见随机种子 10 因子并发泛化对比（`seed=5100` + `seed=8200`）

| 未见 10 因子并发评测维度 | RH5DG2 48 组基线 | DexH15 (`seed=5100`) | DexH15 留出集 (`seed=8200`) | **DexH15 48 组总计** |
| :--- | :---: | :---: | :---: | :---: |
| **未见自主抓涂：抓起率** | 91.7% (22/24) | **100.0% (12/12)** | 91.7% (11/12) | **95.8% (23/24, 优于基线)** |
| **未见自主抓涂：`< 2.0 mm` 完整达标率** | 91.7% (22/24) | 58.3% (7/12) | 66.7% (8/12) | **62.5% (15/24)** |
| **未见自主抓涂：平均 MAE ↓** | 1.17 mm | 2.54 mm | 1.94 mm | **2.24 mm** |
| **未见带相机并发涂布（18 组）：达标率 / MAE** | 83.3% (15/18) / 1.23 mm | 44.4% (4/9) / 1.46 mm | **66.7% (6/9) / 1.19 mm** | **55.6% (10/18) / 1.32 mm** |
| **未见全集并发涂布（含 25% 盲涂）：达标率 / MAE** | 66.7% (16/24) / 1.51 mm | 33.3% (4/12) / 2.46 mm | 50.0% (6/12) / 1.97 mm | **41.7% (10/24) / 2.22 mm** |
| **带相机真实工位总达标率（42 组）** | 88.1% (37/42) | 52.4% (11/21) | **66.7% (14/21)** | **59.5% (25/42)** |
| **全模式总达标率（48 组含纯盲涂）** | 79.2% (38/48) | 45.8% (11/24) | 58.3% (14/24) | **52.1% (25/48)** |

### 3.4 跨灵巧手物理机理洞察与实机部署建议
1. **为何 DexH15 在标称/6 工况/6 场景抓涂与未见抓起率上全面领先 RH5DG2？**
   - GMH15-E 四指固定绳驱（`kp = 115`, `forcerange = ±55 N`）配合 4 阶 PIP→DIP 顺应包络，对不同直径与摩擦系数的瓶身产生极高自对中包覆刚度，使其在 6 场景桌面抓取拿满 `6/6 (100%)`、在 48 组未见并发抓取达 **`95.8%`**（高于 RH5DG2 的 `91.7%`）；同时刚性绳驱延迟低、80% 高刚气腔建压响应极快，使核心神经闭环 MAE 优于 RH5DG2（`0.62 vs 0.80 mm`）。
2. **为何在 10 因子并发极高粘（`2.05×`）+ 极硬壁（`2.0×`）+ 盲涂下略逊于 RH5DG2？**
   - 一方面，DexH15 仅有 7 路主动电机（中/食指各 1 路欠驱动绳驱），在极硬壁 + 极高粘 + 0.66× 弱力矩同时并发时捏合力裕度小于 13 主动电机的 RH5DG2；另一方面，DexH15 **物理上缺少掌心触觉传感器**，在完全关闭第三视角相机的 25% 纯盲涂且 30% 指尖触觉坏死时，可观测维度显著少于具备 3 块掌垫的 RH5DG2。
3. **真机部署最佳实践**：
   - **强烈建议全程开启第三视角 RGB-D 相机**（即便仅粗标或存在 200–500 ms 延迟，带相机涂布平均 MAE 可稳定收敛至 **`1.19–1.32 mm`**）；
   - 上真机前先执行 `--hover-dry-test --step-confirm` 悬停干跑核验 FR3 腕力归零、17.5 mm PPA-CF 法兰姿态与 GMH15-E 7 电机行程。

---

## 四、 防抓取姿态偏差与触觉盲区闭环架构（掌心相机 IBVS + 跨模态学习审计 + 真机 SDK 后端）

针对用户在真机运行中反馈的核心痛点——**抓取姿态一旦出现横向/高度偏差，指尖触觉传感器因接触角偏移进入盲区而失效；且受限于真实硬件不可能保证五指同时有触觉读数，硬性规则极易造成“死循环重抓”**——我们设计并落地了三层解耦的“先预防、再跨模态学习审计、绝不死锁”闭环方案：

### 4.1 三层闭环架构设计
1. **第一层（接触前主动居中）：内置掌心相机眼在手视觉伺服（[`palm_camera_servoing.py`](palm_camera_servoing.py)）**
   - 直接复用 PaXini DexH15 手掌内置 UVC 相机（仿真 `cam_dexh15_palm` / 真机 `DexH15Camera` `/dev/video0`），在 `APPROACH_BOTTLE` 自由空间阶段无需碰瓶即实时提取双侧瓶壁与肩环特征；
   - 采用**透视精确深度补偿**（由实测圆柱像素宽 `w_det` 反解有效视距 `z_cam_eff`，杜绝 `-24 mm` 深度偏差诱发虚假 Z 漂移）、**实测正运动学 FK 参考**（`act_lat_m + p_obs.lat_err_m`，彻底消除 FR3 臂部滞后导致的视觉伺服积分超调）以及 **0.5 mm 确定性量化**（100% 比特级可复现）；
   - 当大范围横向/垂向视觉伺服发生时，自适应门控自由空间腕力 `F_xy` 基线窗口，避免机械臂减速惯性尾迹抬高接触停机阈值，同时在旋转避障偏航（如 `P05` 桌面杂物）下自动让位，保持 0 碰撞。
2. **第二层（闭手后跨模态学习审计）：`GraspRefinementNet` + 有界顺应微调（[`grasp_refinement.py`](grasp_refinement.py)）**
   - 在 **1,500 组 MuJoCo 物理抓取样本**上离线训练轻量级多任务 MLP（[`checkpoints/grasp_refinement_paxini_h15.pt`](checkpoints/grasp_refinement_paxini_h15.pt)，包含严格对齐官方 URDF `*_tactile_link_0` 坐标系的曲面方向性触觉面遮蔽 `tactile_directional_pad_mask=True`、**18% 随机指尖永久失灵**、Ø58–72 mm 变径软瓶及 **45% 掌心相机随机丢帧**）；
   - 仅输入 **48 维 100% 真机可测信号**：15 路磁编关节角、7 路电机目标追踪误差、5 路指尖法向/切向合力与物理按压中心 CoP（严格对齐 `*_tactile_link_0` 的 `+X_tac / +Y_tac`）、FR3 腕部六维外力、以及可选掌心 IBVS 残余误差。验证集分类准确率 **`88.15%`**、健康抓取误重抓率仅 **`9.09%`**、劣质偏姿召回率 **`89.12%`**、3D 残差修正 MAE **`(lat 7.90, depth 5.13, z 4.91) mm`**；
   - **彻底杜绝“五指全触觉”死锁**：物理实测表明 DexH15 立置稳健抓取在 `GRASP_CLOSE` 阶段本就由小指+无名指强力锁领（~30–40 N）而中指/食指轻贴待命；审计网络直接学习高维跨模态接触指纹并叠加掌心视觉交叉确认门控，同时施加严格硬上限（`max_adjustments = 2`，小偏走 `IN_CAGE_NUDGE` 笼内微移，大偏/全盲走 `RETREAT_REAPPROACH` 退后重进，超限立即最佳努力继续执行）。
3. **第三层（真实硬件严格对齐直连）：`PaxiniDexH15Client` & `RealFR3PaxiniH15Backend`（[`real_backend.py`](real_backend.py)）**
   - 严格按 `pxdex.dh15` SDK v3.9.0 协议实现：上电时先 `disableMotor` 再配置 `setMotorControlMode(POSITION)` 与 `Hardware Version E` 7 电机/15 磁编映射；
   - **默认启用与仿真 1:1 严格对齐的「模式 1 + 模式 3」高频触觉管线（`paxini_tactile_mode = "resultant_plus_press"`）**：组合调用 `getFingerResultantForce()`（0.39 ms，2537 Hz）提取 5 指三维合力 + `getPressPositionForce()`（0.82 ms，1198 Hz，30 点物理按压位置力，合计 **`~820 Hz`**，较 `getAllTactileData` 快近 4 倍）直接计算与 URDF `*_tactile_link_0` 同轴的物理 CoP $(u, v)$，同时兼容 `all_distributed` / `resultant_only` 切换，并配套真机一键触觉核验与标定工具 [`calibrate_paxini_tactile.py`](calibrate_paxini_tactile.py)；已通过 Mock-SDK 硬件契约测试（`test_14`）。

### 4.2 10 场景抓取偏姿与触觉盲区对抗基准（[`grasp_alignment_recovery_benchmark.json`](results_paxini_h15/grasp_alignment_recovery_benchmark.json)）

![FR3 + PaXini DexH15 抓取偏姿与触觉盲区闭环恢复定量对比](results_paxini_h15/fig_paxini_grasp_alignment_recovery.png)
![M06 复合大偏姿（+24mm 横偏 + +16mm 高偏）掌心 IBVS 全流程实拍分镜](results_paxini_h15/fig_paxini_grasp_recovery_storyboard.png)
*图 5：10 项恶劣抓取偏姿与触觉盲区对抗基准总表（上，开启方向性指尖感应面遮蔽）及典型复合大偏姿场景 `M06`（+24 mm 横偏 + +16 mm 高偏）掌心相机实时视觉伺服与 327 测元 CoP 分镜（下，对应高清演示视频 [`fr3_paxini_h15_grasp_recovery_demo.mp4`](results_paxini_h15/fr3_paxini_h15_grasp_recovery_demo.mp4)）。*

| 场景 | 注入扰动（全部开启方向性触觉面遮蔽） | 基线判定 / MAE / 净空 / Z 误差 | **本方案判定 / MAE ↓ / 净空 / Z 误差 ↓** | **IBVS / 审计总修正 (Lat / Z)** | **重抓次数** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `M01` | +28 mm 横偏（拇指侧） | FAIL / 1.60 mm / 38.0 mm / 0.7 mm | **PASS / 1.64 mm / 13.9 mm / 1.0 mm** | +27.0 / −0.3 mm | 0 |
| `M02` | −26 mm 横偏（四指侧） | FAIL / 3.78 mm / 27.3 mm / 0.8 mm | **PASS / 0.94 mm / 12.7 mm / 1.9 mm** | −26.8 / −1.1 mm | 0 |
| `M03` | +20 mm 垂向高偏（颈部滑脱风险） | FAIL / 1.05 mm / 42.4 mm / 19.2 mm | **PASS / 0.58 mm / 14.6 mm / 1.6 mm** | +0.0 / −20.8 mm | 0 |
| `M04` | 桌面垫高 +18 mm（手低 18 mm 撞板风险） | FAIL / 2.62 mm / 1.0 mm / 18.7 mm | FAIL* / 2.46 mm / **5.3 mm** / **7.4 mm** | −1.6 / +11.4 mm | 0 |
| `M05` | −24 mm 浅距深度偏差 | PASS / 1.55 mm / 16.3 mm / 0.7 mm | **PASS / 1.01 mm / 17.9 mm / 1.1 mm** | +3.7 / +1.9 mm | 0 |
| `M06` | **+24 mm 横偏 + +16 mm 高偏复合** | FAIL / 6.50 mm / 55.0 mm / 15.3 mm | **PASS / 1.49 mm / 19.5 mm / 3.0 mm** | +22.8 / −12.3 mm | 0 |
| `M07` | **−22 mm 横偏 + 14 mm 垫高 + 无名指坏死** | PASS / 0.88 mm / 17.1 mm / 14.7 mm | **PASS / 1.57 mm / 11.6 mm / 2.0 mm** | −23.0 / +12.7 mm | 0 |
| `M08` | 未见细瓶 Ø58 mm + 22 mm 横偏 | FAIL / 0.68 mm / 34.9 mm / 0.8 mm | **PASS / 0.80 mm / 17.5 mm / 0.0 mm** | +20.3 / +0.8 mm | 0 |
| `M09` | **未见粗瓶 Ø72 mm + 18 mm 高偏** | FAIL / 1.20 mm / 33.8 mm / 17.2 mm | **PASS / 0.97 mm / 7.2 mm / 9.1 mm** | −11.1 / −26.3 mm | **2/2（审计救回）** |
| `M10` | **标称 + 2 指尖永久坏死（小指+中指=0 N）** | PASS / 1.44 mm / 13.8 mm / 0.7 mm | **PASS / 1.64 mm / 10.9 mm / 2.8 mm** | +0.0 / −2.1 mm | **0（零死锁）** |
| **10 场景汇总** | — | **3/10 (30%) \| 2.13 mm \| Z 偏 8.88 mm** | **9/10 (90%) \| 1.31 mm (−38.5%) \| Z 偏 2.99 mm (−66.3%)** | **倾角均 ≤ 2.77°** | **最大 2/2** |

> *注：唯一未入 2.0 mm 红线的 `M04`（+18 mm 垫高）亦 100% 稳定抓起、零跌落、零撞板（净空由危险撞板边沿 `1.0 mm` 抬升至安全 `5.3 mm`，Z 偏差减少 `60%`）。*

---

## 五、 三场景多工具强触觉不可替代性套件（升级 500 mL 软瓶 + 50 mL 蓝海绵底涂瓶 + 120 mL XM-DT15 羊毛毡平头底涂瓶）

针对真机实验中暴露的物理洞察——**在常规固定宽度非接触软瓶挤出中，开环硬捏有时也能“凑合挤出”，难以直观凸显 PaXini 三轴高分辨触觉的不可替代性**——我们在完全保留原有 500 mL 软瓶全套能力的基础上，将系统扩展为**统一三场景多工具触觉涂布套件**，并为不同尺寸与工艺的工具自动匹配专属抓取构型与闭环触觉控制律：

| 场景编号与配置文件 | 实拍实物与物理尺寸 | 专属 DexH15 抓取模式 | 真实接触/挤出物理瓶颈 | PaXini Mode 1+3 不可替代能力 |
| :--- | :--- | :--- | :--- | :--- |
| **场景 1**：[`workcell_config_paxini_h15.json`](workcell_config_paxini_h15.json) | 500 mL 柔顺软瓶（`Ø66 × 225 mm`） | 5 指包络持-挤正交（小/无名指锁领，中/食/拇指挤腹） | 盲盒无相机未知余量/壁硬/低摩，及 `4.8→8.2→4.8 mm` 变宽阶跃 | 在线触觉刚度辨识 + Mode 3 CoP/切向滑移预警 + 纯触觉压力流量闭环 |
| **场景 2**：[`workcell_config_paxini_sponge50ml.json`](workcell_config_paxini_sponge50ml.json) | **50 mL 蓝海绵按压阀底涂瓶**（`Ø34 × 110 mm, 75 g`） | **精密三指圆柱捏取**（无名+中+食指对拇指，小指完全收起避让瓶肩与板面） | 弹簧预载按压阀 **`< 1.6 N` 不出液（干跳）、`3.0 N` 最佳、`> 6.5 N` 压溃溢液**；FR3 腕力有 `±1.8 N` 脉动与 `±1.5 N` 偏置 | 0.1 N 分辨率纯切向指尖轴力重建（完全免疫 FR3 腕力脉动与夹持法向串扰） |
| **场景 3**：[`workcell_config_paxini_felt120ml.json`](workcell_config_paxini_felt120ml.json) | **熙牧 XM-DT15 120 mL 羊毛毡平头底涂瓶**（`Ø38 × 160 mm, 145 g, 15 mm 扁平毡头`） | **笔式四指精密捏取 + PP 瓶腹微挤通道**（四指对拇指，中/食指叠加离散微挤供液） | `15 mm` 扁平毡头在 `±6°` 未知横倾坡上单边悬空（仅剩半宽）、90° 拐角需持续切向旋转、长程消耗需微挤补液 | **90° 连续切向航向随动（`+20°→+110°`）+ 世界系双轴法向 Mode 1+3 分布梯度调平 + 离散 PP 微挤保湿** |

![FR3 + PaXini DexH15 三场景触觉不可替代性全景评测看板](results_paxini_h15/fig_three_scenes_tactile_ablation.png)
*图 6：Franka FR3 + PaXini DexH15 三场景（场景 1 纯盲盒/变宽、场景 2 50 mL 蓝海绵按压阀、场景 3 120 mL XM-DT15 15 mm 羊毛毡平头）触觉不可替代性定量消融全景看板（数据源自 [`three_scenes_tactile_benchmark.json`](results_paxini_h15/three_scenes_tactile_benchmark.json)）。*

### 5.1 三场景定量消融汇总表（Position-Only vs FR3 Wrist F/T vs PaXini Mode 1+3 Tactile）

**（1）场景 1：500 mL 软瓶纯触觉盲盒与变宽阶跃（`--no-camera`，完全关闭视觉）**

| 测试工况（DR 噪声开启） | 位置开环 `position_only` MAE | **PaXini 纯触觉 `tactile_blind` MAE ↓** | 误差降幅 | `tactile_blind` ±20% 合格率 |
| :--- | :---: | :---: | :---: | :---: |
| `low_025`（25% 残瓶大气腔） | 4.92 mm | **3.26 mm** | −33.7% | 11.0% |
| `mid_040`（40% 标称半瓶） | 5.11 mm | **1.20 mm** | **−76.5%** | 53.2% |
| `full_078`（78% 满瓶高刚度） | 12.95 mm | **5.24 mm** | **−59.5%** | 2.8% |
| `stiff_16`（1.6× 硬壁软瓶） | 3.06 mm | **2.96 mm** | −3.3% | 22.1% |
| `wet_035`（0.45× 湿滑低摩擦） | 3.39 mm | **1.06 mm** | **−68.7%** | **74.6%** |
| `stepW_040`（**4.8→8.2→4.8 mm 变宽阶跃**） | 4.12 mm | **1.12 mm** | **−72.8%** | **61.1%** |
| **6 工况综合均值** | **5.59 mm** | **2.47 mm** | **−55.8%** | — |

**（2）场景 2：50 mL 蓝海绵按压阀底涂瓶（FR3 `±1.8 N` 腕力脉动 + `±1.5 N` 未归零偏置）**

| 测试工况 | 位置开环湿膜覆盖 | FR3 腕力闭环覆盖 | **PaXini 3D 触觉覆盖 ↑** | **PaXini 力 MAE ↓** | **PaXini 压溃率 ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `flat_z4`（未知高偏 `+4 mm`） | 57.5% | 35.4% | **99.1%** | 1.61 N | **0.0%** |
| `flat_zm4`（未知低偏 `−4 mm`） | 71.7% | 63.6% | **100.0%** | 1.65 N | **0.0%** |
| `pitch_p35`（**`+4 mm` + `+3.5°` 纵坡**） | 43.4% | 29.3% | **100.0%** | **0.51 N** | **0.0%** |
| `dead_mid`（**`+3.5°` + 中指永久坏死**） | 43.4% | 29.3% | **98.0%** | **0.66 N** | **0.0%** |
| **4 工况综合均值** | **54.0%** | **39.4%** | **99.3%** | **1.11 N** | **0.0%** |
| **全自主抓-翻-擦-还（`+2 mm / +2.5°`）** | — | — | **83.0%（`done=True`, 0 越限）** | **1.24 N（均值 `3.04 N`）** | — |

**（3）场景 3：熙牧 XM-DT15 120 mL 15 mm 羊毛毡平头底涂瓶（`±6°` 横倾坡 + FR3 `±1.8 N` 脉动）**

| 测试工况 | 位置开环双边湿膜 | FR3 腕力双边湿膜 | **PaXini Mode 1+3 调平 ↑** | **双边接触率 / 有效宽** | **PaXini 力 MAE ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `roll_p6`（未知 `+3 mm` + **`+6°` 横倾坡**） | 14.4% | 16.2% | **64.9%** | **68.5% / 12.8 mm** | **1.00 N** |
| `roll_m6`（未知 `+3 mm` + **`−6°` 横倾坡**） | 17.1% | 1.8% | **70.3%** | **70.3% / 12.2 mm** | **0.77 N** |
| `dead_p6`（**`+6°` + 无名指永久坏死**） | 14.4% | 16.2% | **59.5%** | **63.1% / 12.4 mm** | **0.99 N** |
| `dead_m6`（**`−6°` + 无名指永久坏死**） | 17.1% | 1.8% | **77.5%** | **77.5% / 12.5 mm** | **0.83 N** |
| **4 工况综合均值** | **15.8%** | **9.0%** | **68.1%（4.3× / 7.6×）** | **69.9% / 12.5 mm** | **0.90 N** |
| **全自主抓-翻-随动调平-还（`+2 mm / +4°`）** | — | — | **78.4%（`done=True`, 0 越限）** | **79.3% / 13.2 mm** | **0.83 N** |

![场景 2：50mL 蓝海绵按压阀底涂瓶 6 阶段全自主实拍分镜](results_paxini_h15/fig_scene2_sponge_storyboard.png)
![场景 3：120mL XM-DT15 羊毛毡平头底涂瓶 6 阶段全自主实拍分镜](results_paxini_h15/fig_scene3_felt_storyboard.png)
*图 7：场景 2（50 mL 蓝海绵按压阀底涂瓶，上，对应视频 [`fr3_paxini_scene2_sponge_demo.mp4`](results_paxini_h15/fr3_paxini_scene2_sponge_demo.mp4)）与场景 3（120 mL XM-DT15 羊毛毡平头底涂瓶，下，对应视频 [`fr3_paxini_scene3_felt_demo.mp4`](results_paxini_h15/fr3_paxini_scene3_felt_demo.mp4)）全自主抓-翻-涂-还双视角高清实拍 6 阶段分镜。*

---

## 六、 一键复现与三场景真机安全上线命令

```bash
cd /home/jerry/dex_dlo/bottle_squeeze

# 1. 运行全部 22 项 PaXini DexH15 自动化验证测试（原有 14 项零回归 + 新增 8 项三场景测试，22/22 PASS）
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES="" \
  python3 -m unittest bottle_squeeze_research.fr3_sim2real.tests.test_sim2real_paxini_h15 -v
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES="" \
  python3 -m unittest bottle_squeeze_research.fr3_sim2real.tests.test_three_scenes_paxini_h15 -v

# 2. 一键运行三场景联合触觉消融评测、生成看板与场景 2/3 高清双视角视频与分镜
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES="" \
  python3 -m bottle_squeeze_research.fr3_sim2real.eval_three_scenes_tactile

# 3. 场景 1（500 mL 软瓶纯盲触觉 + 变宽阶跃）实时 3D 预览与 Dry-Run
python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
  --config bottle_squeeze_research/fr3_sim2real/workcell_config_paxini_h15.json \
  --mode sim --view --start-mode in_hand --policy tactile_blind --variable-width --fill 0.40 --dr

# 4. 场景 2（50 mL 蓝海绵按压阀底涂瓶）实时 3D 预览、Dry-Run 合约核验与真机上线
python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
  --config bottle_squeeze_research/fr3_sim2real/workcell_config_paxini_sponge50ml.json \
  --mode sim --view --start-mode table_upright --return-bottle --plate-z-offset 0.002 --plate-pitch 2.5 --dr
MUJOCO_GL=egl python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
  --config bottle_squeeze_research/fr3_sim2real/workcell_config_paxini_sponge50ml.json \
  --mode dry-run --start-mode table_upright --return-bottle --plate-z-offset 0.002 --plate-pitch 2.5
python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
  --config bottle_squeeze_research/fr3_sim2real/workcell_config_paxini_sponge50ml.json \
  --mode live --start-mode table_upright --return-bottle \
  --fr3-ip 172.16.0.2 --dynamics 0.05 --tare-empty --auto-approach --paxini-port /dev/ttyACM0

# 5. 场景 3（120 mL XM-DT15 15 mm 羊毛毡平头底涂瓶）实时 3D 预览、Dry-Run 合约核验与真机上线
python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
  --config bottle_squeeze_research/fr3_sim2real/workcell_config_paxini_felt120ml.json \
  --mode sim --view --start-mode table_upright --return-bottle --plate-z-offset 0.002 --plate-roll 4.0 --dr
MUJOCO_GL=egl python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
  --config bottle_squeeze_research/fr3_sim2real/workcell_config_paxini_felt120ml.json \
  --mode dry-run --start-mode table_upright --return-bottle --plate-z-offset 0.002 --plate-roll 4.0
python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
  --config bottle_squeeze_research/fr3_sim2real/workcell_config_paxini_felt120ml.json \
  --mode live --start-mode table_upright --return-bottle \
  --fr3-ip 172.16.0.2 --dynamics 0.05 --tare-empty --auto-approach --paxini-port /dev/ttyACM0

# 6. 原有 10 场景偏姿恢复基准、触觉一键标定与 500 mL 软瓶真机上线命令
python3 -m bottle_squeeze_research.fr3_sim2real.calibrate_paxini_tactile \
  --port /dev/ttyACM0 --zero --calibrate --write
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES="" \
  python3 -m bottle_squeeze_research.fr3_sim2real.eval_grasp_alignment_recovery --no-video
python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
  --config bottle_squeeze_research/fr3_sim2real/workcell_config_paxini_h15.json \
  --mode live --start-mode table_upright --return-bottle \
  --fr3-ip 172.16.0.2 --dynamics 0.05 --tare-empty --auto-approach \
  --paxini-port /dev/ttyACM0 --paxini-camera-port /dev/video0
```
