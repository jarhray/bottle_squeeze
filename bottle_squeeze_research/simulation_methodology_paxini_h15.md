# 真实帕西尼 PaXini DexH15 (GMH15-E) 灵巧手 × 实测软瓶混合仿真：原理、配置与三实验验证文档

> **文档目的**：本文档系统说明将原有因时 `RH5DG2` 灵巧手完整替换为**真实帕西尼感知科技 PaXini GMH15 / DexH15（Hardware Version E，右手）7 电机欠驱动灵巧手（15 实测磁编关节 + 4 阶连杆联动 + 5 指尖 PX6AX-GEN3 三轴触觉传感器 + 17.5 mm PPA-CF FR3 法兰转接座，无掌心触觉传感器）**后，在实测 **Ø66 mm × 225 mm（500 mL）LDPE 软瓶**上的混合仿真建模原理、运动学与动力学标定参数、全部三组核心机理实验（Exp 1–3）定量结果，以及与 `RH5DG2` 基线的逐项对比。

---

## 一、 硬件替换核心物理差异：因时 RH5DG2 → 帕西尼 DexH15 (GMH15-E)

相较于 13 主动自由度且带有掌心触觉阵列的 `RH5DG2`，用户的**帕西尼 DexH15 (GMH15-E)** 具有本质不同的欠驱动机构与传感拓扑，所有建模与控制均严格忠于真实硬件（**零特权状态、零虚拟掌心传感器**）：

| 关键工程维度 | 因时 RH5DG2（原基线） | 帕西尼 DexH15 / GMH15-E（新灵巧手） | 对软瓶持握与挤压控制的物理影响 |
| :--- | :--- | :--- | :--- |
| **主动电机与指令域** | 13 主动关节（角位/力控） | **7 路主动电机**，真机指令 `[0, 10000]`（四指各 1 绳驱电机 + 拇指 CMC/MCP/IP 3 电机） | 四指均为**刚性绳驱欠驱动**，单电机同步驱动 MCP 与 PIP 自由度 |
| **真实观测关节数** | 13 主动 + 5 联动 | **15 路真实磁编码器关节**（小/无名/中/食各 MCP+PIP+DIP 共 12 + 拇指 3） | 瓶体刚领直径反演直接读取小指/无名指真实 PIP 磁编码器角度 |
| **四指欠驱动方程** | 线性连杆 $q_{\text{dip}} = 1.1232\,q_{\text{pip}}$ | 标定固定绳驱 $L = 0.466848\,q_{\text{mcp}} + 0.247175\,q_{\text{pip}}$；4 阶联动 $q_{\text{dip}} = 0.558195\,q + 0.056916\,q^2 + 0.356104\,q^3 - 0.147159\,q^4$ | 接触瓶壁后 MCP 受阻时 PIP 自动包络贴合，形成自适应高刚度包覆 |
| **触觉传感拓扑** | 5 指尖 + 掌心法向阵列 | **仅 5 指尖 PX6AX-GEN3 三轴触觉**（无掌心传感器，强制 `palm_normal_n == [0, 0, 0]`） | 自主抓取接近与掌窝接触锁定不再依赖掌心触觉，改由 FR3 腕力 $F_{xy}$ 稳态噪声自适应门控实现 |
| **FR3 机械法兰安装** | 10 mm 铝合金转接盘 | **17.5 mm PPA-CF 3D 打印法兰转接座**（`CRADLE_OFFSET_Y = 10.5 mm`，180° 定位销旋转对齐） | 精确建模法兰偏置确保 FR3 7-DoF IK 与实机 `franky.Affine` 零误差对齐 |

---

## 二、 真实 PaXini DexH15 × Ø66 mm × 225 mm 软瓶 MuJoCo 建模配置

### 2.1 URDF 编译、17.5 mm 法兰转接座与标定运动学参数
- **官方资产来源**（已打包固化至 [`fr3_sim2real/assets/robots/paxini_h15/`](fr3_sim2real/assets/robots/paxini_h15/)）：
  - 官方 URDF：`urdf/DexH15_right_urdf.urdf` 及全部高精度 STL 网格；
  - 实测 17.5 mm FR3 法兰转接座：`meshes/paxini_h15_fr3_flange_3dprint_ppacf.stl`。
- **规范手部法兰坐标系（`hand_flange`）对齐**：
  - 原点位于 FR3 ISO 9409-1-A50 法兰贴合面（$Z_{\text{hf}} = 0$，转接座顶面在 $Z_{\text{hf}} = +17.5\text{ mm}$）；
  - $+X_{\text{hf}}$ 为掌面外法向（指向瓶心），$+Y_{\text{hf}}$ 为小指 $\rightarrow$ 食指方向，$+Z_{\text{hf}}$ 为手腕 $\rightarrow$ 指尖方向；
  - `right_palm_link` 在 `hand_flange` 中的安装位姿：`pos = [-0.0426, 0.0, -0.0335] m`，四元数 `quat_wxyz = [0, 0.707107, 0.707107, 0]`；转接座 `quat_wxyz = [0.707107, 0, 0, 0.707107]`。
- **标定欠驱动与关节阻尼/弹簧参数（对标 GMH15-E 参数说明）**：
  - 四指固定绳驱执行器（`act_pinky_tendon`, `act_ring_tendon`, `act_middle_tendon`, `act_index_tendon`）：`kp = 115`, `forcerange = [-55, 55]`，驱动合成绳长 $L = 0.466848\,q_{\text{mcp}} + 0.247175\,q_{\text{pip}}$；
  - PIP 弹性回位弹簧偏置 `springref = -0.737 rad` 与干摩擦 `frictionloss`，严格复现无接触时先屈 MCP、触物后顺应包绕 PIP 的真实欠驱动特性；
  - 四指 DIP 通过 MuJoCo `<equality><joint polycoef="0.0 0.558195 0.056916 0.356104 -0.147159"/>` 实现 4 阶连杆耦合；
  - 拇指三主动电机（`act_thumb_cmc`, `act_thumb_mcp`, `act_thumb_ip`）实现高对掌刚度与精确瓶腹对压。
- **5 指尖 PX6AX-GEN3 碰撞体与无掌心约束**：
  - 五指尖触觉碰撞网格分别命名为 `col_pinky_tip`、`col_ring_tip`、`col_middle_tip`、`col_index_tip`、`col_thumb_tip`，每个控制步通过 `mj_contactForce()` 提取三维法向/切向触觉力；
  - 掌壳碰撞体 `col_palm` 仅提供物理支撑反力，**不产生任何触觉传感器读数**（观测向量掌心通道严格置零）。

### 2.2 分段刚柔 500 mL 软瓶与双向流固耦合内核（`sim/fluid_bottle_physics.py`）
- **实测瓶体尺寸与 8 瓣周向柔性瓶腹**：保持与 `RH5DG2` 完全一致的 Ø66 mm × 225 mm（500 mL，空瓶 52 g，黄原胶水溶液密度 $1.05\text{ kg/L}$）真实软瓶，瓶腹升级为 **8 瓣周向独立滑移柔性瓣片（`j_belly_s0..s7`）**，单瓣有效受压面积 $A_{\text{eff}} = 1.98 \times 10^{-3}\text{ m}^2$，从而在任意抓持偏航角下均可精准耦合指尖局域压痕与瓶腔内压。
- **集总气液内核参数**：大气压 $P_{\text{atm}} = 101325\text{ Pa}$、多变指数 $\gamma = 1.15$、屈服起流压 $P_{\text{yield}} = 1400\text{ Pa}$、负压回吸门槛 $P_{\text{suck}} = 250\text{ Pa}$、导流系数 $k_f = 0.045$、剪切变稀指数 $n = 0.55$、喷嘴惯性滞后 $\tau_{\text{nozzle}} = 0.055\text{ s}$。
- **独立 3-DoF 全流程演示验证**（[`paxini_h15_66mm_demo.mp4`](results_paxini_h15/paxini_h15_66mm_demo.mp4)）：

![帕西尼 DexH15 6阶段独立 3-DoF 软瓶挤出与负压回吸分镜](results_paxini_h15/fig_paxini_h15_66mm_storyboard.png)
*图 P1：真实 PaXini DexH15（GMH15-E）× Ø66 mm × 225 mm 500 mL 软瓶 6 阶段完整演示分镜（含 17.5 mm PPA-CF 转接座与青色 PX6AX-GEN3 五指尖触觉传感器）。*

---

## 三、 真实 PaXini DexH15 三大核心机理验证实验（Exp 1–3）

所有实验脚本位于 [`sim/paxini_h15_experiments.py`](sim/paxini_h15_experiments.py) 与 [`sim/plot_paxini_h15_experiments.py`](sim/plot_paxini_h15_experiments.py)，完整原始轨迹保存于 [`results_paxini_h15/paxini_h15_exp_data.npz`](results_paxini_h15/paxini_h15_exp_data.npz)。

### 3.1 实验一（Q1）：空间刚度异质性与 7 电机“持—挤”正交解耦

- **实验设置**：50% 余量 500 mL 软瓶，全程施加 $1.45\text{ N}$ 切向擦拭阻力（11 cm 力臂产生真实倾覆力矩）；在 $t \in [1.25, 1.85]\text{ s}$ 过弯卸力，在 $t \in [2.45, 3.20]\text{ s}$ 终点快速回退执行负压回吸。对比三种 DexH15 抓持方式：
  1. **仅瓶腹捏持（`belly_only`）**：小指/无名指张开，仅拇/食/中指捏持柔性瓶腹；
  2. **全手单协同（`synergy`）**：7 路电机按统一协同量同步收放；
  3. **7 电机持—挤正交解耦（`decoupled`, Ours）**：小指与无名指 2 路绳驱电机锁紧刚性瓶肩领环形成手内虚拟瓶托，食指/中指绳驱与拇指 3 电机独立挤压和主动回吸。

| 帕西尼 DexH15 抓持架构 | 过弯卸力均值漂移 (mm ↓) | 活动段最大漂移 (mm ↓) | 含回吸全程最大漂移 (mm ↓) | 最大相对倾角 (deg ↓) | 最低负压 $\Delta P_{\min}$ (kPa) | 物理稳定性结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **仅瓶腹捏持（夹爪等效）** | 23.82 | 73.47 | 272.17 | 92.95° | -0.30 | **过弯卸力后倾覆滑落** |
| **全手单协同同步捏合** | 82.49 | 386.57 | 532.40 | 117.79° | -0.09 | **过弯即脱手，回吸完全掉落** |
| **DexH15 持—挤解耦 (Ours)** | **7.60** | **9.15** | **14.64** | **6.25°** | **-0.15** | **全程稳持不脱手，顺利负压回吸** |
| *参考：因时 RH5DG2 解耦基线* | *3.01* | *4.75* | *6.82* | *4.14°* | *-0.26* | *13 主动指独立控制略更刚性* |

![DexH15 实验一 3D 实拍对比](results_paxini_h15/fig_paxini_h15_exp1_3d_compare.png)
![DexH15 实验一定量力学与位姿曲线](results_paxini_h15/fig_paxini_h15_exp1_decoupling.png)
*图 E1：PaXini DexH15 实验一（Q1）终点回吸瞬间 3D 实拍对比（上）及喷嘴漂移、相对倾角与分指触觉曲线（下）。即便仅靠小指+无名指 2 路欠驱动绳驱锁紧瓶肩、且无掌心触觉，解耦方案仍将倾角压制在 `6.25°` 内，相对单协同漂移降低 `97.3%`。*

---

### 3.2 实验二（Q2）：气—液—固迟滞与 5 指尖 PX6AX-GEN3 起流前刚度指纹

- **实验设置**：Part A 对 80%/50%/20% 余量、50% 高粘（1.6×）与 50% 软壁（0.72×）施加完全相同的 DexH15 挤压三角波；Part B 将 80%/50%/20% 调至同一稳态初始流量后冻结全部 7 路电机，量化顶部空气弹簧 RC 放电引起的残余溢料。

| 500 mL 软瓶工况 | 起流死区 $t_{\text{start}}$ (s) | 起流前触觉刚度 $\mathrm{d}F/\mathrm{d}\delta$ (N/mm) | 峰值内压 $\Delta P_{\max}$ (kPa) | 峰值流量 $Q_{\max}$ (mL/s) | 冻结 7 电机后 RC 拖尾溢料 ($\mu\text{L}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **80% 满瓶（100 mL 气腔）** | 0.31 | **2.02** | 6.67 | 0.87 | **1037.9** |
| **50% 半瓶（250 mL 气腔）** | 0.32 | **0.90** | 5.58 | 0.57 | **1421.1** |
| **20% 残瓶（400 mL 气腔）** | 0.31 | **0.43** | 4.94 | 0.44 | **1073.4** |
| **50% 半瓶（高粘 1.6×）** | 0.37 | 0.90 | 5.56 | 0.24 | — |
| **50% 软壁瓶（0.72× 刚度）** | 0.34 | 1.10 | 5.01 | 0.44 | — |

![DexH15 实验二迟滞环与刚度指纹曲线](results_paxini_h15/fig_paxini_h15_exp2_hysteresis.png)
*图 E2：PaXini DexH15 在 5 种工况下的五指尖 PX6AX-GEN3 触觉迟滞环、等动作出料分化与冻结 7 电机后的空气弹簧 RC 溢料。80% 与 20% 余量的起流前触觉刚度 $\mathrm{d}F/\mathrm{d}\delta$ 实现 **`4.7×`（2.02 vs 0.43 N/mm）** 强分离，优于 RH5DG2 的 `3.2×` 分离度；同时冻结 7 电机后残余溢料均超 `1000 μL`，验证了主动张指负压回吸的必要性。*

---

### 3.3 实验三（Q3）：真实 PaXini DexH15 L 型圆角涂布基准对比

- **实验设置**：35% 残余量 500 mL 软瓶，标准 L 型圆角试片（$70\text{ mm} + R20\text{ mm} + 70\text{ mm}$，目标线宽 $6.5\text{ mm}$，全程伴随 $1.15\text{ N}$ 擦拭阻力），对比 4 种控制/遥操作策略：

| 帕西尼 DexH15 控制/示范策略 | 全段线宽 MAE (mm ↓) | 变异系数 CV (% ↓) | 90° 圆角最大过冲 (% ↓) | ±20% 合格覆盖率 (% ↑) | 终点残余尾滴 ($\mu\text{L}$ ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **开环恒定挤压（Open-Loop）** | 8.80 | 40.9% | 238.5% | 9.5% | 171.4 |
| **无力反馈视觉滞后遥操作 (260 ms)** | 5.24 | 89.9% | 232.4% | 18.3% | 67.2 |
| **纯反应式触觉闭环（5 指尖无前瞻）** | 2.32 | 40.0% | 68.0% | 30.1% | 151.7 |
| **前瞻双通道协同 + 负压回吸 (Ours)** | **0.66** | **24.4%** | **6.2%** | **85.9%** | **57.9** |
| *参考：因时 RH5DG2 Ours 基线* | *0.40* | *19.6%* | *3.0%* | *95.6%* | *59.3* |

![DexH15 实验三 3D 涂布成品对比](results_paxini_h15/fig_paxini_h15_exp3_3d_compare.png)
![DexH15 实验三沿程线宽与指标对比](results_paxini_h15/fig_paxini_h15_exp3_l_corner.png)
*图 E3：PaXini DexH15 L 型圆角涂布 3D 成品实拍（上）与定量曲线（下）。前瞻双通道协同 + 负压回吸将线宽 MAE 降至亚毫米级 **`0.66 mm`**、圆角过冲由 `238.5%` 压至 **`6.2%`**、终点尾滴低至 **`57.9 μL`**（略优于 RH5DG2 基线的 `59.3 μL`）。*

---

## 四、 一键复现命令

```bash
# 1. 生成 PaXini DexH15 6 阶段演示 MP4 与高清分镜图
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES="" \
  python3 bottle_squeeze_research/sim/paxini_h15_bottle_sim.py

# 2. 运行真实 PaXini DexH15 全部三组机理验证实验 (Exp 1–3) 并生成 3D 对比图
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES="" \
  python3 bottle_squeeze_research/sim/paxini_h15_experiments.py

# 3. 绘制 PaXini DexH15 三组实验高清中文定量机理图
python3 bottle_squeeze_research/sim/plot_paxini_h15_experiments.py
```

> **全套 7-DoF Franka FR3 + PaXini DexH15 Sim-to-Real 自主桌面抓取、30 维触觉-本体策略训练、24 项 OOD + 8 项真机失配 + 48 组未见 10 因子随机泛化验证及跨灵巧手对比报告**，详见 [`fr3_sim2real/PAXINI_H15_SIM2REAL_REPORT.md`](fr3_sim2real/PAXINI_H15_SIM2REAL_REPORT.md)。
