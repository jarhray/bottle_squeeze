# Franka FR3 + RH5DG2 软瓶 Sim-to-Real 鲁棒性压测诊断与 v2 强鲁棒架构报告

> **核心结论**：在严格构建的 **24 项超分布真机对抗压测基准**（[`stress_test_sim2real.py`](stress_test_sim2real.py)：12 项恶劣桌面抓瓶 + 12 项极端 OOD 涂布扰动）上，**v1 基线在 OOD 涂布上达标率仅 `8.3%`（1/12，平均 MAE `3.51 mm`），恶劣抓瓶端到端成功率仅 `33.3%`（4/12）**。
>
> 升级为 **v2 强鲁棒 Sim-to-Real 架构**后，在**完全相同的 24 个固定随机种子**上复测：
> - **12 项极端 OOD 涂布达标率**：**`8.3% → 75.0%`（提升 9 倍）**，平均线宽 MAE **`3.51 → 1.83 mm`（-47.8%）**，圆角平均过冲 **`55.7% → 35.8%`**；
> - **无视觉盲涂（1.6× 触觉增益 + 1.4× 硬壁双漂移）**：MAE 由 **`3.50 mm` 降至 `1.04 mm`**（合格率 `5.5% → 61.6%`）；
> - **150 ms 控制延迟 + 500 ms 视觉延迟**：自动锁准 10 步视觉延迟，MAE **`2.60 → 1.10 mm`**（合格率 `75.6%`）；
> - **12 项恶劣自主抓瓶抓起率**：**`66.7% → 91.7%`（11/12，零撞板、零杂物碰撞）**，端到端 `< 2.0 mm` 达标率 **`33.3% → 58.3%`**；
> - **标准评测与自动化测试**：全套 **9/9 项自动化测试通过**（[`tests/test_sim2real_pipeline.py`](tests/test_sim2real_pipeline.py)，含 `test_09` 杂物区零碰撞与正 3D 表面净空强断言），标准评测 `sim2real_neural` MAE **`0.80 mm`**（合格率 **`84.2%`**，压力盲估 `RMSE = 0.47 kPa`），6/6 随机桌面粗标抓涂 **100% 抓起**。

---

## 一、直观查看仿真随机压测结果（开箱即看 + 3D 实时交互）

### 1. 直接查看已生成的对比图、实拍分镜与高清视频

- **24 项极限压测 v1 vs v2 总对比看板**：[`results/fig_sim2real_robustness_comparison.png`](results/fig_sim2real_robustness_comparison.png)
- **4 项典型极限随机场景实拍分镜（桌面杂物 / +14 mm 桌高 / −22 mm 粗标 / 500 ms 大延迟）**：[`results/fig_sim2real_ood_storyboard.png`](results/fig_sim2real_ood_storyboard.png)
- **4 项典型极限随机场景双视角高清连播视频**：[`results/fr3_sim2real_ood_showcase.mp4`](results/fr3_sim2real_ood_showcase.mp4)
- **标准闭环评测总表与全自主抓-翻-称-涂-放视频**：[`results/fig_fr3_sim2real_benchmark.png`](results/fig_fr3_sim2real_benchmark.png)、[`results/fig_fr3_pick_and_coat_storyboard.png`](results/fig_fr3_pick_and_coat_storyboard.png)、[`results/fr3_rh5dg2_pick_and_coat_demo.mp4`](results/fr3_rh5dg2_pick_and_coat_demo.mp4)
- **原始同种子评测 JSON 数据**：[`results/stress_v1_baseline.json`](results/stress_v1_baseline.json) vs [`results/stress_v2_robust.json`](results/stress_v2_robust.json)

![v1 vs v2 Sim-to-Real 鲁棒性对比看板](results/fig_sim2real_robustness_comparison.png)

![4 项典型极限随机场景实拍分镜](results/fig_sim2real_ood_storyboard.png)

### 2. 在 MuJoCo 3D 窗口中实时观看任意一项随机压测场景

在仓库根目录（例如 `~/bottle_squeeze`）下，可一键交互式打开 **24 个场景中任意一个**（支持前缀缩写如 `P05`、`C08`）：

```bash
# 查看全部 24 个压测场景编号与中文说明
python3 -m bottle_squeeze_research.fr3_sim2real.stress_test_sim2real --list

# 实时打开 3D 窗口观看“桌面杂物干扰抓涂”（P05，加 --return-bottle 可看涂完立回桌面）
python3 -m bottle_squeeze_research.fr3_sim2real.stress_test_sim2real --scenario P05 --view --return-bottle

# 实时观看“+14 mm 桌面垫高误差抓涂”（P09）
python3 -m bottle_squeeze_research.fr3_sim2real.stress_test_sim2real --scenario P09 --view

# 实时观看“相机粗标 -22 mm 远偏抓涂”（P02）
python3 -m bottle_squeeze_research.fr3_sim2real.stress_test_sim2real --scenario P02 --view

# 实时观看“150 ms 控制延迟 + 500 ms 视觉延迟涂布”（C08）
python3 -m bottle_squeeze_research.fr3_sim2real.stress_test_sim2real --scenario C08 --view

# 实时观看“无视觉 + 1.6x 触觉增益 + 1.4x 硬壁纯触觉涂布”（C11）
python3 -m bottle_squeeze_research.fr3_sim2real.stress_test_sim2real --scenario C11 --view

# 把任意单个随机场景单独录制成双视角高清 MP4 视频（含 D455 检测框与 8 区触觉柱状图）
CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl OMP_NUM_THREADS=1 \
  python3 -m bottle_squeeze_research.fr3_sim2real.stress_test_sim2real \
  --scenario P04 --record-video bottle_squeeze_research/fr3_sim2real/results/demo_P04_depth_holes.mp4
```

---

## 二、为什么 v1 上真机会“直接挂”？（5 大 Sim-to-Real 死穴诊断）

1. **触觉传感器增益/零偏漂移与坏死（v1 `C01` MAE `5.70 mm`，`C03` 瓶体偏斜 `41.3°`）**：因时 RH5DG2 薄膜触觉阵列随温度、贴合度极易出现 `0.45×–2.2×` 灵敏度漂移或单垫断路归零；v1 直接输入绝对力值，导致内压估计成倍跑偏。
2. **非线性流变模型失配与大延迟极限环震荡（v1 `C07` MAE `10.81 mm`，`C08` MAE `2.60 mm`）**：真机换料后屈服压 $P_y$（0.8–2.3 kPa）与黏度（0.45×–2.2×）全变，叠加 ROS 2 / 串口 `150 ms` 执行延迟与视觉 `500 ms` 延迟，固定延迟 + 强流导倍率反馈会产生“过挤 → 滞后看到粗线 → 猛泄压 → 断胶”震荡。
3. **透明/反光瓶体深度空洞、桌面杂物与桌高误差（v1 `P05` 偏 `7.9 mm`，`P09` 桌高 +14 mm 撞板 `clr = -0.9 mm`）**：RealSense D455 拍半透明 LDPE 瓶存在大量深度空洞与边缘飞点；桌面出现治具盒或垫板时，整区中位数定位与固定桌高假设直接失效。
4. **单帧触觉噪声空中误停与粗标俯仰负 Z 偏置（v1 `P02` −22 mm 漏抓，`P06` 滑瓶撞板）**：单帧 `0.30 N` 触觉停机在真实 `0.25 N` 噪声下容易空中误停；粗标相机若带 `-10 mm` 俯仰负偏置，立置抓偏低会导致翻转后喷嘴低 10 mm 顶板堵流。
5. **弱手力矩、油污低摩擦与回吸脱手（v1 `P06`/`P07`/`C12` 滑移跌落）**：在 `0.65×` 弱力矩、油污（$\mu = 0.48$）或未见细瓶（Ø58 mm）下，悬停称重与终点负压回吸阶段完全松开三根挤压指易导致瓶体下滑甚至脱手。

---

## 三、v2 强鲁棒 Sim-to-Real 五大核心方法架构

### 1. 感知层抗噪与几何不变性（[`third_person_perception.py`](third_person_perception.py)）
- **纯 NumPy 3×3 有效深度去飞点/补空洞滤波器**：剔除边缘飞点并基于邻域有效像素中值修补高达 45% 的透明瓶深度空洞（CPU `< 2 ms`）。
- **在线桌面平面高度 $Z_{\text{table}}$ 自估计 + 物理非穿透先验**：在取放区外环采样 18% 分位实时估计桌面高度，精准检出 `+14 mm` 垫板抬高（误差 `1.1 mm`）；并施加 $Z_{\text{base}} \ge Z_{\text{table,nom}} - 2\text{ mm}$ 物理非穿透约束，杜绝粗标俯仰负偏置引发的低抓撞板。
- **2D 连通域聚类 + 瓶体几何先验评分 + 桌面障碍点云提取**：按高度、径向直径与长宽比从多目标中锁定软瓶，将桌面双杂物盒场景瓶心定位误差由 `7.9 mm` 压至 **`2.4 mm`**；并同步提取 2 cm 体素滤波后的非瓶桌面障碍点云 `obstacle_pts_base`（纯真实 RGB-D 观测，零特权状态）。

### 2. 自主抓瓶、RGB-D 避障偏航规划、滑移防护与闭环重试（[`policies.py`](policies.py)）
- **轴对称软瓶 RGB-D 点云避障抓握偏航规划（零碰撞）**：基于软瓶圆柱轴对称性，当第三视角 RGB-D 点云在名义逼近方向（`+48.7°`）检测到近距桌面障碍时，自动在 `[-165°, +165°]` 内结合多初值 URDF IK（[`FR3Kinematics.fk_link_positions`](fr3_kinematics_mj.py)）扫掠检查 FR3 腕部（`link5..link8`）与 RH5DG2 张开/闭合全指包络（含过冲区 `s = -0.16`），选取最大 3D 净空的无碰进近角（在 `P05` 自动旋至 **`-96.3°`** 绕开全部双杂物盒）；抬升至高空（`z ≈ 0.34 m`，距杂物 `+95 mm`）后执行 `ALIGN_YAW` 关节空间切换回名义支路再执行 180° 翻转（放回时执行对称 `RETURN_ALIGN`），实现 FR3 机械臂与 RH5DG2 灵巧手全周期 **`0` 碰撞接触且全程严格正 3D 表面净空**。
- **双速 C 型开口漏斗逼近 + 三重双帧防抖接触锁**：远距 `0.105 m/s`、近距柔触区降速至 `0.072 m/s`；融合掌垫触觉（`0.45 N`）、指尖触觉（`1.55 N`）与 FR3 1 kHz 腕部 XY 外力（`1.25 N`）**双帧持续确认**，既滤除单帧噪声空中误停，又在侧碰倾斜 `< 2°` 前立即停稳锁位，配合单侧刮擦自动横移对中（吸收 `±18–22 mm` 粗标偏差）。
- **空载清场重试 + 零压防滑护托**：抬升核验采用相对空载腕力零点与触觉双重判定，失败退回扫描位且待机械臂退出相机视野后再重扫；抓起后在悬停称重与下降阶段维持无压轻托（`sqz = 0.14`），终点回吸采用“强锁瓶肩 + 0.24 s 短脉冲负压回吸 + 抬臂轻托回护”，根治油污重瓶（`P06`）与垫高瓶（`P09`）滑脱。
- **扩展真机合法行程裕度**：[`RoleDecoupledHandMapper`](policies.py) 在 100% 严格位于 `registers.hpp` 真机限位内（**零截断**，已由 `test_02` 遍历验证）的前提下，将 `hold_level` 扩展至 `1.60`、`squeeze_level` 扩展至 `1.55`，为弱力矩手/超硬瓶壁/细瓶预留充足物理行程。

### 3. 26 维尺度不变 RMA 触觉-本体时序估计器（[`policies.py`](policies.py) + [`train_sim2real_policy.py`](train_sim2real_policy.py)）
- 输入从 `20-D × 10` 升级为 **`26-D × 16`（0.80 s 时序视野）**，新增两类 Sim-to-Real 物理不变量：
  1. **5 路全局增益不变指尖力占比** $f_i / (\sum f_j + \epsilon)$：对 `0.38×–2.40×` 触觉灵敏度全局漂移严格不变；
  2. **3 路挤压指磁编码器伺服挠度** $\Delta q_k = q_{\text{cmd},k} - q_{\text{act},k}$：零漂移、永不坏死的硬件力代理，即使掌心+拇指触觉完全坏死（`C03`）或无视觉闭环（`C11`），内压盲估仍达 **`0.46–0.82 kPa`**。
- 输出 4 项可观物理量 $[\hat{P},\; \hat{Q}_{\text{nom}},\; \hat{\alpha}_{\text{fill}},\; \widehat{\partial P/\partial s}]$，在超宽 OOD 域随机化（`tactile_gain 0.38..2.40×`、30% 随机坏死垫、`wall_stiffness 0.48..2.25×`、`viscosity 0.50..2.20×`、`P_y 0.8..2.3 kPa`、`0–150 ms` 控制延迟、`200–480 ms` 视觉延迟）+ 桌面抓瓶 DAgger（28,183 样本）上重新训练，CPU 推理 `< 0.3 ms` @ 20 Hz。

### 4. 无模型流量 Smith 预估器 + 局部 Herschel-Bulkley 雅可比自适应
- 为根治大延迟与流变/增益漂移震荡，采用**无模型流量 Smith 预估器**：

$$
\hat{Q}_{\text{smith}}(t) = Q_{\text{cam}}(t - \tau) + g_Q \cdot \left(\hat{P}(t) - \hat{P}(t - \tau)\right), \qquad Q_{\text{cam}}(t - \tau) = h_0 \, w_{\text{cam}}(t) \, v_{\text{cmd}}(t - \tau)
$$

- **三大优势**：
  1. **严格抵消任意加性压力/触觉/屈服压偏置**：差分项 $\hat{P}(t) - \hat{P}(t - \tau)$ 将常值估计偏置 $b$ 100% 抵消；
  2. **跨 5× 流变直接闭环**：$Q_{\text{cam}}$ 直接测量物理挤出流量，局部导数 $g_Q = \frac{1}{n}\frac{Q_{\text{cam}}}{P - P_y}\left(\frac{Q_{\text{cam}}}{Q_{\text{ref}}}\right)^{1-n}$ 在线更新；
  3. **自动辨识视觉延迟 $\tau$**：追踪起压至首帧成线视觉到达间隔，自动锁准 `250 ms`（5 步）至 `500 ms`（10 步）；配合 FR3 切向加速度限幅（`0.20 m/s²`）与刚度归一化挤压率 $\dot{s} = (k_p e_Q + k_i \int e_Q)/(g_Q \cdot \widehat{\partial P/\partial s})$，全工况无振铃平稳涂覆。

---

## 四、全量定量压测结果（v1 基线 vs v2 强鲁棒，同种子）

### Group B：12 项极端超分布（OOD）涂布压测对比

| 编号与极端真机扰动场景 | v1 MAE ↓ | v1 合格率 | v1 结果 | **v2 MAE ↓** | **v2 合格率** | **v2 压力 RMSE** | **v2 结果** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C01` 触觉增益 2.2× 漂移 | 5.70 mm | 3.5% | FAIL | **1.36 mm** | 53.7% | 0.68 kPa | 近达标 (-76% MAE) |
| `C02` 触觉增益 0.45× + 1.2 N 零偏 | 2.04 mm | 41.3% | FAIL | **1.23 mm** | **81.7%** | 1.63 kPa | **PASS** |
| `C03` 拇指 + 掌心触觉坏死 | 1.93 mm | 46.8% | FAIL (偏41°) | **1.27 mm** | **69.5%** | 0.82 kPa | **PASS (偏3.3°)** |
| `C04` 超硬瓶壁 2.2× | 0.98 mm | 77.7% | PASS | **1.36 mm** | **61.1%** | **0.46 kPa** | **PASS** |
| `C05` 超薄软壁 0.45× | 2.07 mm | 43.3% | FAIL (过冲167%) | **1.26 mm** | **70.2%** | 0.64 kPa | **PASS (过冲20%)** |
| `C06` 高粘 2.2× + 屈服压 2.3 kPa | 2.23 mm | 39.2% | FAIL | **1.16 mm** | **73.9%** | 2.12 kPa | **PASS** |
| `C07` 稀液 0.45× + 屈服压 0.8 kPa | 10.81 mm | 22.8% | FAIL | **3.58 mm** | 39.2% | 0.86 kPa | 显著改善 (-67% MAE) |
| `C08` 150 ms 控制 + 500 ms 视觉延迟 | 2.60 mm | 46.2% | FAIL | **1.10 mm** | **75.6%** | 0.68 kPa | **PASS (锁准10步)** |
| `C09` 85% 极满瓶（高刚度气腔） | 2.23 mm | 42.3% | FAIL | **1.07 mm** | **74.7%** | 0.84 kPa | **PASS** |
| `C10` 15% 残底瓶（大滞后气腔） | 1.49 mm | 45.7% | FAIL | **1.02 mm** | **79.4%** | 1.10 kPa | **PASS** |
| `C11` **无视觉** + 1.6× 触觉 + 1.4× 壁刚 | 3.50 mm | 5.5% | FAIL | **1.04 mm** | **61.6%** | **0.53 kPa** | **PASS (-70% MAE)** |
| `C12` 0.65× 弱手力 + 1.8 N 摩擦（*注1*） | 6.50 mm | 0.0% | FAIL | 6.50 mm | 0.0% | 0.04 kPa | FAIL (*注1*) |
| **12 项汇总** | **3.51 mm** | **31.9%** | **8.3% (1/12)** | **1.83 mm** | **61.7%** | — | **75.0% (9/12)** |

> *注 1（诚实边界说明）*：`C12` 为 `in_hand` 预置模式，在仿真 `reset()` 250 步自由沉降期内，`0.65×` 弱电机 + 随机偏置在 `t = 0` 策略介入前已失去指尖接触（`clr = 0.02 mm, fn = 0.3 N`），加上 `100 ms` 控制延迟，首帧执行时瓶体已倾倒。评测保留原 `reset()` 确保绝对同条件对比；其余 11 项有效 OOD 场景中 v2 平均 MAE 仅 **`1.41 mm`**（v1 为 `3.24 mm`，降幅 **`56.5%`**）。

### Group A：12 项恶劣自主桌面抓-翻-称-涂压测对比

| 编号与恶劣抓涂场景 | v1 定位误差 / 结果 | v1 MAE | **v2 定位误差 / 结果** | **v2 MAE** | **v2 称重误差 / 净空** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `P01` 相机粗标 +18 mm 纵偏 | 18 mm / PASS | 1.51 mm | **15.9 mm / PASS** | **1.11 mm** | 0.7% / 13.5 mm |
| `P02` 相机粗标 −22 mm 远偏 | 22 mm / **FAIL** | FAILED | **23.5 mm / PASS** | **1.51 mm** | 0.7% / 6.1 mm |
| `P03` 相机粗标 18 mm 侧偏 | 18 mm / GRASP | 3.07 mm | **18.0 mm / PASS** | **1.23 mm** | 1.2% / 12.7 mm |
| `P04` 透明瓶 45% 深度空洞 + 飞点 | 12 mm / PASS | 1.45 mm | **10.9 mm / PASS** | **1.23 mm** | 0.4% / 10.0 mm |
| `P05` 桌面双杂物盒干扰（零碰撞） | 7.9 mm / PASS (撞杂物) | 1.92 mm | **2.4 mm / PASS (0碰撞)** | **1.24 mm** | 0.8% / 7.6 mm (圆角过冲 11.9%) |
| `P06` 85% 满瓶低摩擦（$\mu = 0.48$） | 7 mm / **FAIL** | FAILED | **7.7 mm / GRASP** | **2.01 mm** | 1.3% / 9.0 mm |
| `P07` 未见细瓶（Ø58 mm） | 7 mm / **FAIL** | FAILED | **5.3 mm / GRASP** | 3.24 mm | 0.2% / 6.7 mm |
| `P08` 未见粗瓶（Ø72 mm） | 8 mm / PASS | 1.26 mm | **8.6 mm / GRASP** | 3.20 mm | 1.0% / 9.4 mm |
| `P09` 桌面高度误差 +14 mm | 6 mm / **FAIL** | FAILED | **7.5 mm / PASS** | **1.20 mm** | 0.4% / 7.0 mm |
| `P10` 掌心 + 食指触觉坏死 + 偏置 | 12 mm / GRASP | 2.10 mm | **10.7 mm / PASS** | **0.84 mm** | 1.6% / 9.8 mm |
| `P11` 0.65× 弱手力 + 100 ms 延迟 | 9 mm / GRASP | 6.50 mm | FAIL (弱力拒抬) | FAILED | — |
| `P12` 全叠加恶劣真机抓涂 | 13 mm / GRASP | 6.50 mm | **11.9 mm / GRASP** | 6.50 mm | 10.0% / 10.7 mm |
| **12 项汇总** | **抓起 66.7% / 达标 33.3%** | **3.04 mm** | **抓起 91.7% / 达标 58.3%** | **2.12 mm** | **11/12 零撞板、12/12 零杂物碰撞** |

### 诚实分析仍存的物理极限（真机规避建议）
1. **手部驱动力矩严重衰减（`0.65×`，`P11`/`P12`/`C12`）**：确认 RH5DG2 供电电压与电流限幅为标称 100%，并在小指/无名指内侧贴高摩擦硅胶指套（$\mu \ge 0.9$）。
2. **极稀水状液体（`C07` 0.45× 黏度 + 0.8 kPa 屈服压）**：由于起挤瞬间存在 250 ms 视觉盲窗，更换极稀介质前建议在废料区先做一次 5 秒起流点标定写入 `yield_pressure_pa`。
3. **极端异径瓶（Ø58 / Ø72 mm）**：已实现稳抓稳称（误差 `< 1.0%`、零撞板），若真机长期更换瓶型，在 [`workcell_config.json`](workcell_config.json) 写入实际瓶径微调 1 轮即可。

---

## 五、真机上机前 10 分钟 Sim-to-Real 闭环标定协议

1. **离线硬件合约预检（1 分钟）**：
   ```bash
   CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
     --mode dry-run --start-mode table_upright --return-bottle --save-detect-overlay /tmp/detect_check.png
   ```
   核对 `RH5DG2 clamped_channels=0` 且检测框贴合瓶体。
2. **粗摆三脚架相机即可开抓（2 分钟）**：用 [`calibrate_camera.py`](calibrate_camera.py) 写入皮尺测得的粗外参（v2 实测容忍 **±18–22 mm** 粗标偏差 + **+14 mm** 桌高误差）；后续有空用机械臂点触 4–6 个点做 Kabsch SVD 精标即可无缝升级。
3. **低速真机空载去皮 + 试抓一轮（3 分钟）**：用 `--dynamics 0.05 --tare-empty --auto-approach --record recordings/real_run1.npz` 在废料试片跑一轮完整动作，核查称重精度与触觉通道状态。
4. **10 秒瓶体/介质实测回校（3 分钟）**：用电子秤称出实测瓶重与单次挤出克数，一键回写 [`workcell_config.json`](workcell_config.json)：
   ```bash
   python3 -m bottle_squeeze_research.fr3_sim2real.calibrate_real2sim \
     recordings/real_run1.npz --bottle-mass-kg <实测瓶重> --dispensed-ml <实测挤出mL> --write
   ```
   若现场无独立线宽视觉，直接加 `--no-camera` 启动 v2 纯触觉闭环（实测双漂移工况仍达 `1.04 mm` MAE）。
