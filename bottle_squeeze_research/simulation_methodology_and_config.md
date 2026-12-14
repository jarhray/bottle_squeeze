# 真实 RH5DG2 灵巧手 × 实测软瓶混合仿真：原理、配置与三实验验证文档

> **文档目的**：本文档系统说明 `bottle_squeeze_research` 中**真实因时 RH5DG2 灵巧手（13 主动自由度 URDF + STL 网格 + 5 组机械联动）**与**实测 Ø66 mm × 225 mm（圆柱瓶身 160 mm，500 mL）LDPE 软瓶**的混合仿真建模原理、物理方程、全部 MuJoCo 与流体超参数配置，并汇报在该真实手-瓶模型上完成的**全部三组核心机理验证实验**及可视化结果。

---

## 一、 仿真总体方法：为什么采用“MuJoCo 刚柔接触 + 集总气液内核”混合范式？

软瓶单手持握挤出涉及四类多物理场的强耦合：**① 13-DoF 多指刚体摩擦接触**、**② 薄壁 LDPE 瓶腹局部大变形**、**③ 瓶腔顶部密封空气的非线性压缩弹簧效应**、**④ 非牛顿剪切变稀流体（黄原胶水溶液）的喷嘴出料与负压回吸**。

若采用全 3D 有限元壳单元（FEM）+ 粒子流体（SPH/MPM）耦合仿真，高刚度多指接触极易数值发散，且单秒仿真耗时数分钟，无法满足高频控制闭环与大规模模仿学习数据采集需求。因此，本仿真系统采用**降维物理保真的双向流固耦合（Two-Way FSI）混合架构**（如图 M1 所示）：

![混合仿真系统架构与双向流固耦合闭环原理（Nano Banana 3 概念插画版）](results/fig_method_architecture_nb3.jpg)
*图 M1（视觉概念版）：真实 RH5DG2 × 实测软瓶混合仿真系统双向流固耦合（FSI）架构原理。另提供基于真实 MuJoCo 渲染的工程核验版 [`fig_method_architecture_visual.png`](results/fig_method_architecture_visual.png)。*

### 双速率闭环数据流
1. **外环控制与感知（$\Delta t_{\text{ctrl}} = 10\text{ ms}$，100 Hz）**：
   - 上层策略根据目标路径与触觉/视觉反馈，输出解耦后的低维意图 `hold_level`（持握子空间）、`squeeze_level`（挤压子空间）与 `arm_xyz`（3-DoF 机械臂笛卡尔位移），映射为 16 路执行器目标写入 `data.ctrl`。
   - 每个控制步结束后，遍历 MuJoCo 全部活动接触对，调用 `mj_contactForce()` 提取各指与瓶体的三维法向/切向触觉力，并更新瓶内动态液柱、实时液流与试片胶珠几何。
2. **内环双向流固耦合步进（$\Delta t = 1\text{ ms}$，1000 Hz，`n_substeps = 10`）**：
   - **固 $\rightarrow$ 液**：读取 4 块可径向滑动瓶腹瓣片的关节位置 `qpos`，扣除建抓静止平衡基线后得到净径向压入量 $\delta_i \ge 0$，传入 `LumpedFluidBottle.step()`。
   - **液 $\rightarrow$ 固**：流体内核计算瓶内瞬时表压 $\Delta P$ 与剩余液体质量 $m(t)$，通过 `data.qfrc_applied[dof_adr] = -F_p` 将**内部气压反推力实时作用回 4 块瓶腹瓣片**（使 RH5DG2 指尖触觉传感器真实感受到瓶内气压变化），同时实时刷新 `model.body_mass[bottle_bid]` 以反映排液导致的重力变化。

---

## 二、 真实 RH5DG2 灵巧手与 Ø66 mm × 225 mm 分段软瓶建模配置

### 2.1 几何解剖、轴向刚度分工与碰撞掩码设计

![真实 RH5DG2 × 实测 Ø66mm×225mm 分段软瓶几何解剖与碰撞掩码](results/fig_method_anatomy.png)
*图 M2：(a) MuJoCo 真实 RH5DG2 URDF + STL 网格与半透明 500 mL 软瓶装配渲染；(b) 轴向 6 段刚柔几何尺寸（mm）、五指分工落点、安装坐标变换与碰撞位掩码矩阵。*

#### 1. 真实 RH5DG2 灵巧手 URDF 编译与坐标对齐
- **模型来源**：`/home/jerry/dex_dlo/rh5dg2/RH5DG2_URDF/src/urdf/RH5DG2_R_2026_01_12.urdf` 及配套 STL 网格。
- **安装位姿变换**：手部基座挂载在 `arm_wrist`（初始位置 `[-0.057, 0.128, 0.116] m`）下，施加绕 X 轴 $+90^\circ$ 旋转（四元数 `quat="0.707107 0.707107 0 0"`），实现如下坐标对齐：
  - 手掌法向 $+X_h \rightarrow +X_w$（水平指向瓶身中心）；
  - 手指排列方向 $+Y_h$（小指 $\rightarrow$ 食指）$\rightarrow +Z_w$（沿倒置瓶体轴线向上，天然让小指/无名指落于下部刚性瓶肩，食指/中指/拇指落于中部柔性瓶腹）；
  - 手腕至指尖方向 $+Z_h \rightarrow -Y_w$（沿瓶身外径包绕）。
- **机械联动约束（5 组 `<equality>`）**：严格复现官方 URDF 的连杆传动比（`solref="0.004 1"`）：
  - 拇指：`right_thumb_pip_joint = 1.0853 × right_thumb_mcp_joint`
  - 食指 / 中指 / 无名指 / 小指：`*_dip_joint = 1.1232 × *_pip_joint`
- **关节物理属性**：全部手部连杆设置 `gravcomp="1"`（由机械臂承担手部自重，瓶体保留完整 `-9.81 m/s²` 重力），各关节 `damping="0.08"`、`armature="0.002"`、`actuatorfrcrange="-8 8"`。

#### 2. 13 路主动关节与 3 轴机械臂执行器配置（对标 RH5DG2 硬件手册规格）

| 执行器分组 | 关节名称 | $k_p$ | $k_v$ | 力/力矩限幅 (`forcerange`) | 功能角色 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **3-DoF 机械臂腕部** | `arm_x`, `arm_y`, `arm_z` | `4000 / 4000 / 5000` | `180 / 180 / 200` | `±300 / ±300 / ±350 N` | L 型轨迹走位与快通道调速 |
| **拇指 (3 主动)** | `thumb_yaw`, `thumb_mcp`, `thumb_dip` | `9.0 / 9.0 / 7.5` | `0.7 / 0.7 / 0.6` | `±2.2 / ±2.2 / ±1.8 Nm` | 挤压子空间（对掌 >15 N 级） |
| **食指 (3 主动)** | `index_pitch`, `index_mcp`, `index_pip` | `7.0 / 5.0 / 6.5` | `0.6 / 0.4 / 0.55` | `±1.6 / ±0.9 / ±1.4 Nm` | 挤压子空间（>10 N 级） |
| **中指 (3 主动)** | `middle_pitch`, `middle_mcp`, `middle_pip` | `7.0 / 5.0 / 6.5` | `0.6 / 0.4 / 0.55` | `±1.6 / ±0.9 / ±1.4 Nm` | 挤压子空间（>10 N 级） |
| **无名指 (2 主动)** | `ring_mcp`, `ring_pip` | `7.5 / 7.0` | `0.65 / 0.60` | `±1.8 / ±1.5 Nm` | **持握子空间**（锁紧刚性领环） |
| **小指 (2 主动)** | `pinky_mcp`, `pinky_pip` | `7.5 / 7.0` | `0.65 / 0.60` | `±1.8 / ±1.5 Nm` | **持握子空间**（锁定锥形瓶肩） |

#### 3. 实测 Ø66 mm × 225 mm（500 mL）分段刚柔软瓶几何与刚度配置
瓶体根部 `bottle_root` 为真实 **6-DoF `freejoint`**，初始喷嘴尖端 `nozzle_tip` 位于世界系 $z_w = 8.0\text{ mm}$（离 $z=0$ 试片表面保持 8 mm 安全净空）：

| 瓶体局部轴向段 $z_b$ (mm) | 几何组成 | 外径 / 半径 | 接触与刚度配置 | 对应手指与物理意义 |
| :--- | :--- | :---: | :--- | :--- |
| `0 ~ 32` | 尖锥喷嘴 + 碰撞胶囊 `nozzle_tip_col` | 尖端 $r=1.8\text{ mm}$ | `contype=1, conaffinity=4`, $\mu=0.25$ | 与试片实体碰撞，杜绝穿模 |
| `32 ~ 52` | 白色螺纹瓶盖 `screw_cap` | Ø54 mm ($r=27$) | `contype=1, conaffinity=6`, $\mu=1.25$ | 刚体过渡段 |
| `52 ~ 65` | 刚性锥形过渡肩 `shoulder_flare_1/2` | Ø54 $\rightarrow$ Ø66 mm | `contype=1, conaffinity=2`, $\mu=1.30$ | **小指（$z_b \approx 64\text{ mm}$）物理防滑止挡** |
| `65 ~ 104` | 刚性下领环 `shoulder_rigid_ring` | Ø66 mm ($r=33$) | `contype=1, conaffinity=2`, $\mu=1.35$ | **无名指（$z_b \approx 88\text{ mm}$）+ 下掌面锁紧区**，$\Delta V \approx 0$ |
| `106 ~ 196` | 4 向弹簧阻尼柔性瓶腹 `belly_px/mx/my/py` + 内部硬限位 `belly_inner_stop` ($r=21.5$) | Ø66 mm，径向行程 `-1~+11 mm` | `px/my/py`: $k=480\text{ N/m}, c=10$; `mx`(掌侧): $k=1600\text{ N/m}, c=20$; $\mu=1.15\sim1.30$ | **中指（112）、食指（134）、拇指（146 mm）主动挤压区**，形变高效耦合内压 |
| `198 ~ 225` | 倒置刚性瓶底 `bottle_top_base` | Ø66 mm ($r=33$) | `contype=1, conaffinity=2`, $\mu=1.00$ | 封闭容器顶部结构 |

#### 4. 碰撞位掩码（`contype / conaffinity`）与数值求解器配置
- **碰撞隔离策略**：视觉网格（`group="1"`）设 `0 / 0` 仅参与渲染；RH5DG2 碰撞体（`group="3"`，隐藏渲染，含 `col_palm_sensor` 及五指尖传感器网格）设 `2 / 1`（只与瓶体碰撞，避免高自由度自碰撞数值发散）；瓶体主壳与瓶腹设 `1 / 2`；喷嘴尖端设 `1 / 4`；试片与桌面设 `4 / 1`。
- **求解器与接触柔顺参数**：`timestep = 0.001 s`、`integrator = implicitfast`、`solver = Newton`、`iterations = 60`、`noslip_iterations = 4`；手-瓶接触 `condim = 4`（含扭转摩擦）、`friction = "1.10 0.008 0.002"`、`solref = "0.005 1.0"`、`solimp = "0.90 0.96 0.001"`。

---

## 三、 集总气—液—固耦合内核数学原理与参数配置

![集总气-液-固耦合内核物理建模与等效气液RC回路](results/fig_method_physics_kernel.png)
*图 M3：(a) 软瓶多物理场等效气液 RC 充放电与负压回吸回路原理图；(b) 500 mL 软瓶在 80%/50%/20% 余量下的多变空气弹簧特性曲线；(c) Herschel-Bulkley 剪切变稀非牛顿流变特性曲线。*

### 3.1 核心控制方程（`sim/fluid_bottle_physics.py`）

1. **瓶腹压入与腔体容积压缩**：
   $$\Delta V_{\text{wall}}(t) = A_{\text{eff}} \sum_{i=1}^{4} \max\!\bigl(0,\; \delta_i(t) - \delta_{i,0}\bigr) \times 10^6 \quad (\text{mL})$$
   其中 $\delta_{i,0}$ 为初始建抓静止平衡基线（消除掌侧被动预紧偏置，使未挤压时 $\Delta P = 0$），单瓣片等效受压面积 $A_{\text{eff}} = 2.2 \times 10^{-3}\text{ m}^2$。

2. **多变气体弹簧状态方程（气容效应）**：
   $$V_{\text{headspace}}(t) = \max\!\bigl(2.5,\; V_{\text{total}} - V_{\text{liq}}(t) - \Delta V_{\text{wall}}(t)\bigr)$$
   $$P_{\text{in}}(t) = P_{\text{atm}} \left(\frac{V_{\text{air,ref}}(t)}{V_{\text{headspace}}(t)}\right)^{\gamma}, \qquad \Delta P(t) = P_{\text{in}}(t) - P_{\text{atm}}$$
   其瞬时气动体积刚度 $\frac{\mathrm{d}P}{\mathrm{d}V} = \gamma P_{\text{in}} / V_{\text{headspace}}$ 反比于顶部空气腔容积，因此 80% 满瓶（$V_{\text{air}}=100\text{ mL}$）的建压刚度约为 20% 残瓶（$V_{\text{air}}=400\text{ mL}$）的 **4~4.5 倍**。

3. **Herschel-Bulkley 剪切变稀非牛顿喷嘴出料与流体惯性滞后**：
   $$Q_{\text{ss}}(t) = \begin{cases} k_f \left(\dfrac{\Delta P(t) - P_{\text{yield}}}{1000 \cdot \mu_{\text{rel}}}\right)^{1/n}, & \Delta P(t) > P_{\text{yield}} \text{ 且 } V_{\text{liq}} > 0.5\text{ mL} \\ 0, & \text{其他} \end{cases}$$
   $$Q(t+\Delta t) = Q(t) + \frac{\Delta t}{\tau_{\text{nozzle}}}\bigl(Q_{\text{ss}}(t) - Q(t)\bigr)$$
   剪切变稀指数 $n = 0.55 < 1$（对标 1%~2% 黄原胶水溶液），使 $1/n \approx 1.82$ 呈现强烈的超线性放大：压力轻微过冲就会引起流量陡增爆浆。

4. **负压弹性回吸防尾滴与双向力反馈**：
   - 当挤压指主动回退使瓶腹回弹至 $V_{\text{headspace}} > V_{\text{air,ref}}$ 且 $\Delta P < -P_{\text{suck}}$（$-250\text{ Pa}$）时，产生负压回吸：快速切断 $Q(t)$、将挂于喷嘴尖端的残余液滴 `pending_drool_ml` 吸回瓶内，并在喷嘴清空后以速率 `air_leak_rate` 缓慢吸入外界空气松弛负压。
   - **双向力反馈**：每 1 ms 将 $F_{\text{panel}} = \text{clip}(\Delta P, -3500, 40000) \cdot A_{\text{eff}}$ 以负方向写入 4 块瓣片关节广义力 `qfrc_applied`，使 RH5DG2 挤压指真实感知瓶内气压反推力。

5. **外部擦拭反力矩与胶线宽守恒映射**：
   - 擦拭扰动：沿当前运动切向施加阻力 $\mathbf{F}_{\text{wipe}} = [-F_{\text{tan}} t_x, -F_{\text{tan}} t_y, 0.45 F_{\text{tan}}]$，并通过瓶嘴相对质心的真实力臂 $\mathbf{r} = \mathbf{p}_{\text{tip}} - \mathbf{p}_{\text{com}}$（约 11 cm）换算倾覆力矩 $\boldsymbol{\tau} = \mathbf{r} \times \mathbf{F}_{\text{wipe}}$，注入 `xfrc_applied[bottle_bid]`。
   - 胶线宽度守恒：$w(t) = \dfrac{Q(t)}{1.40 \cdot \max(v_{\text{arm}}, 0.012)}$（单位：mm，其中截面系数 $1.40\text{ mm}$ 对应约 1.4 mm 等效胶层厚度）。

### 3.2 500 mL 实测软瓶内核参数总表

| 参数名 | 设定值 | 物理含义 |
| :--- | :---: | :--- |
| `total_volume_ml` | `500.0 mL` | Ø66 mm × 160 mm 圆柱软瓶总内腔容积 |
| `empty_mass_kg` / `fluid_density` | `0.052 kg` / `1.05 kg/L` | 空瓶质量与染色黄原胶水溶液密度 |
| `p_atm_pa` / `polytropic_gamma` | `101325 Pa` / `1.15` | 大气压与准等温多变压缩指数 |
| `yield_pressure_pa` / `suckback_pressure_pa` | `1400 Pa` / `250 Pa` | 屈服起流门槛与主动负压回吸门槛 |
| `flow_coeff` / `flow_index_n` | `0.045` / `0.55` | 喷嘴导流系数与剪切变稀流变指数 |
| `nozzle_inertia_tau_s` / `air_leak_rate` | `0.055 s` / `0.35 s⁻¹` | 液柱惯性粘弹滞后常数与负压回气速率 |
| `panel_effective_area_m2` | `2.2 × 10⁻³ m²` | 单块柔性瓶腹瓣片等效受压面积（22 cm²） |

---

## 四、 真实 RH5DG2 × 实测 Ø66 mm × 225 mm 软瓶三大核心实验结果

所有三组实验均已迁移至 `sim/rh5dg2_experiments.py` 中，在**真实 RH5DG2 13-DoF URDF 与实测 500 mL 软瓶**上直接运行并保存完整数据至 `results/rh5dg2_exp_data.npz`。

### 4.1 实验一（Q1 验证）：空间刚度异质性与多指“持—挤”正交解耦

- **实验配置**：50% 余量 500 mL 软瓶（总重约 315 g），全程外加 $1.45\text{ N}$ 切向擦拭阻力（11 cm 瓶嘴力臂产生真实倾覆力矩）；在 $t \in [1.15, 1.85]\text{ s}$ 执行过弯大幅卸力（`sqz = -0.18`），在 $t \in [2.45, 3.20]\text{ s}$ 执行快速回退负压回吸（`sqz = -0.60`）。对比三种真实 RH5DG2 抓持架构：
  1. **仅瓶腹捏持（无瓶托平行夹爪等效）**：小指与无名指完全张开（`hold = -0.80`），仅由拇指+食/中指捏持瓶腹；
  2. **RH5DG2 全指单协同同步捏合**：五指按同一协同比例同步加紧与松开；
  3. **RH5DG2 持—挤正交解耦（Ours）**：小指+无名指+下掌区始终锁紧刚性瓶肩（`hold = 0.96`），拇指+食/中指独立挤压与回吸。

| 真实 RH5DG2 抓持架构 | 过弯卸力均值漂移 (mm) | 活动段最大漂移 (mm) | 含终点回吸全程最大漂移 (mm) | 最大相对倾转角 (deg) | 最低负压 $\Delta P_{\min}$ (kPa) | 物理稳定性判定 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **仅瓶腹捏持（夹爪等效）** | 18.81 | 53.49 | 102.79 | 39.35° | -0.03 | **过弯卸力即严重滑落倾覆** |
| **全指单协同同步捏合** | 5.94 | 42.24 | 90.07 | 34.27° | -0.45 | **过弯失稳、回吸瞬间脱手掉落** |
| **RH5DG2 持—挤解耦 (Ours)** | **3.01** | **4.75** | **6.82** | **4.14°** | **-0.26** | **全程稳持不滑，顺利完成负压回吸** |

![定性机理图 Q1：空间刚度异质性与手内虚拟瓶托三栏概念图](results/fig_qual_q1_decoupling_nb3.jpg)
*图 Q1-概念：平行夹爪（1-DoF 共轴耦合卸力掉瓶）、全指单协同（回吸松手失锁）与 RH5DG2 持—挤正交解耦（手内虚拟瓶托）三栏原理对比。*

![定性机理图 Q1：真实 MuJoCo 3D 实拍与力学剖面核验](results/fig_qual_q1_decoupling.png)
*图 Q1-实拍核验：t = 2.95 s 终点负压回吸瞬间的真实 RH5DG2 3D 实拍（上排）与力学接触剖面原理解剖（下排）三栏对比。*

![真实 RH5DG2 实验一定量曲线](results/fig_rh5dg2_exp1_decoupling.png)
*图 E1-b：实验一定量力学与位姿稳定性曲线对比。*

---

### 4.2 实验二（Q2 验证）：500 mL 软瓶气—液—固迟滞机理与触觉主动阻抗指纹

- **实验配置**：
  - **Part A（等行程扫描）**：小指+无名指锁紧瓶肩，对 80% 满瓶、50% 半瓶、20% 残瓶、50% 高粘（1.6×）与 50% 软壁（0.72×）施加完全相同的 RH5DG2 挤压子空间三角波（$0.02 \rightarrow 0.90 \rightarrow -0.25$）；
  - **Part B（等初流冻结 13 关节）**：将 80%/50%/20% 三瓶平滑调至接近相同初始稳态流量（约 $0.35\text{ mL/s}$）后，在 $t = 1.60\text{ s}$ 彻底冻结全部 13 个 RH5DG2 关节目标，观测顶部空气弹簧 RC 放电引起的残余溢料。

| 500 mL 软瓶工况 | 起流死区 $t_{\text{start}}$ (s) | 起流前触觉斜率 $\mathrm{d}F/\mathrm{d}\delta$ (N/mm) | 起流前本体斜率 $\mathrm{d}F/\mathrm{d}s$ (N/u) | 峰值内压 $\Delta P_{\max}$ (kPa) | 峰值流量 $Q_{\max}$ (mL/s) | 停指冻结后残余溢料 ($\mu\text{L}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **80% 满瓶（100 mL 气腔）** | **0.38** | **17.51** | **70.5** | 9.98 | 2.15 | **1020** |
| **50% 半瓶（250 mL 气腔）** | **0.45** | **7.69** | **60.1** | 8.01 | 1.39 | **1363** |
| **20% 残瓶（400 mL 气腔）** | **0.54** | **5.48** | **50.2** | 6.24 | 0.78 | **1538** |
| **50% 半瓶（高粘 1.6×）** | 0.50 | 7.69 | 60.2 | 8.41 | 0.65 | — |
| **50% 软壁瓶（0.72× 刚度）** | 0.46 | 7.56 | 57.0 | 7.93 | 1.34 | — |

![真实 RH5DG2 实验二定量曲线](results/fig_rh5dg2_exp2_hysteresis.png)
*图 E2：真实 RH5DG2 在 500 mL 软瓶上的触觉迟滞环、等动作出料剧烈分化、起流前 0.42 s 主动刚度指纹以及冻结 13 关节后的气容 RC 拖尾溢料对比。*

- **关键实证结论**：在液体尚未流出的前 $0.42\text{ s}$ 内，仅靠 RH5DG2 拇/食/中指的触觉-指令斜率 $\mathrm{d}F/\mathrm{d}s$（$70.5 \rightarrow 60.1 \rightarrow 50.2\text{ N/u}$）即可单调、清晰地分辨 80%/50%/20% 余量；冻结 13 关节后，20% 残瓶因 400 mL 巨大空气弹簧 RC 放电溢料高达 **1538 μL**（比 80% 满瓶多 50.8%），直接证明**必须依靠解耦挤压指的主动回退负压回吸才能消除终点尾滴**。

---

### 4.3 实验三（Q3 验证）：真实 RH5DG2 L 型圆角涂布基准对比

- **实验配置**：35% 偏低余量 500 mL 软瓶，标准 L 型圆角试片（$70\text{ mm}$ 直段 + $R=20\text{ mm}$ 90° 圆角 + $70\text{ mm}$ 直段，总长 $171.4\text{ mm}$，目标线宽 $6.5\text{ mm}$，全程伴随 $1.15\text{ N}$ 涂布擦拭阻力）。对比 4 种控制/遥操作策略：

| 真实 RH5DG2 控制/示范策略 | 全段线宽 MAE (mm ↓) | 变异系数 CV (% ↓) | 90° 圆角最大过冲 (% ↓) | ±20% 合格覆盖率 (% ↑) | 终点残余尾滴 ($\mu\text{L}$ ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **开环恒定挤压（Open-Loop）** | 5.03 | 56.7% | 187.4% | 13.6% | 111.3 |
| **无力反馈视觉滞后遥操作 (260 ms)** | 3.37 | 63.6% | 112.7% | 18.8% | 107.0 |
| **纯反应式触觉闭环（无前瞻）** | 4.47 | 115.6% | 71.5% | 11.5% | 39.5 |
| **前瞻双通道协同 + 回吸 (Ours)** | **0.40** | **19.6%** | **3.0%** | **95.6%** | **59.3** |

![定性机理图 Q2 & Q3：空气弹簧迟滞与 L 型涂布实拍定性对比](results/fig_qual_q2_q3_physics.png)
*图 Q2/Q3-定性：上排用剖面弹簧直观展示 80% 满瓶硬弹簧爆浆、20% 残瓶冻结 13 关节仍溢料 1538 μL、以及解耦手张指负压回吸断流机理；下排为真实 MuJoCo 俯斜视 L 型试片特写，逐项标注无力反馈遥操作四大典型缺陷与 Ours 前瞻双通道协同的均匀涂布效果。*

![真实 RH5DG2 实验三定量曲线与 2D 成品图](results/fig_rh5dg2_exp3_l_corner.png)
*图 E3-b：实验三沿 L 型路径线宽分布、综合工艺指标柱状对比与三种策略的 2D 试片成品可视化。*

---

## 五、 一键复现命令

```bash
conda activate bottle_il

# 1. 运行真实 RH5DG2 × Ø66mm×225mm (500 mL) 全部三组实验并生成 3D 对比快照 (~45s)
MUJOCO_GL=egl python /home/jerry/dex_dlo/bottle_squeeze_research/sim/rh5dg2_experiments.py

# 2. 绘制真实 RH5DG2 三组实验的高清中文定量机理图
python /home/jerry/dex_dlo/bottle_squeeze_research/sim/plot_rh5dg2_experiments.py

# 3. 生成 3 张仿真方法详解图 + 3 张高保真视觉增强/定性机理图
MUJOCO_GL=egl python /home/jerry/dex_dlo/bottle_squeeze_research/sim/plot_simulation_methodology.py
MUJOCO_GL=egl python /home/jerry/dex_dlo/bottle_squeeze_research/sim/plot_qualitative_visuals.py
```
