# Franka FR3 (7-DoF) + 因时 RH5DG2 (13-DoF) 软瓶自主抓取与挤出涂布 Sim-to-Real 工程包

本目录实现**真实 7 轴 Franka Research 3 机械臂（项目内 `fr3.urdf`）连接 13 主动自由度因时 RH5DG2 右手（项目内 `RH5DG2_R_2026_01_12.urdf`）+ 第三视角 RGB-D 相机（如 RealSense D455）**的 Ø66×225 mm（500 mL）软瓶全流程**“视觉检测—张手逼近—触觉抓取—180° 翻转—悬停称重—L 型圆角闭环涂布—主动负压回吸—立回桌面”**完整 MuJoCo 仿真场景，以及**零特权观测、可直接上真机的统一 Sim-to-Real 策略与部署栈**。

---

## 核心设计特点（为什么仿真策略可以直接上真机？）

1. **无需提前把瓶子固定在手上：支持第三视角相机引导的零碰撞强鲁棒自主桌面抓瓶（v4 多因子抗飞点与解粘连升级）**
   - 默认模式 `--start-mode table_upright` 下，软瓶直接**立放在桌面取放区**（任意位置与偏航角），FR3 先停在无遮挡扫描位，第三视角 RGB-D 相机（如三脚架架设的 D455）通过 **3×3 有效深度去飞点/补空洞滤波 + 85 分位高度抗飞点门控 + 上冠核心剥离近瓶粘连杂物 + 在线桌面平面高度 $Z_{\text{table}}$ 自估计 + 非瓶体桌面障碍点云提取**，在 **45% 透明瓶深度空洞、双杂物盒干扰、+14 mm 桌高误差**下稳定检出瓶心并规划 `[-165°, +165°]` 腕臂+五指球掠体积**零碰撞接近偏航角**。
   - **粗标定即插即用（实测抗 ±18–22 mm 外参偏差）**：RH5DG2 张手开口达 **150.1 mm**（`> 2.2×` 瓶径 66 mm，100% 处于 `registers.hpp` 真机限位内零截断），配合空载 **Median+MAD 自适应抗噪去皮**、**Live-FK 实测正运动学零超调接触锁**与弱手驻留增压/退钩重扫；后续做完精准手眼标定后，用 [`calibrate_camera.py`](calibrate_camera.py) 一键写入精确 4×4 外参矩阵即可无缝升级。
   - 抓稳后垂直抬离桌面，由 FR3 腕部平滑滚动 **180°**（`fr3_joint7` 顺滑旋转，各轴余量 `> 0.62 rad`），使**小指+无名指精准锁在下方刚性锥形瓶肩**、**拇指+食指+中指位于柔顺瓶腹**，并在悬停称重/下降/回吸阶段引入零压防滑护托与平滑加速度腕力护底，无缝衔接涂覆；传入 `--return-bottle` 还可涂完后自动翻转立回桌面并松手撤离。
   - 仍完整保留 `--start-mode in_hand` 兼容模式（瓶体预置于手中直接涂覆）。
2. **完整真实机器人装配 + 360° 平滑圆柱柔顺瓶腹**
   - 机械臂直接解析项目内官方 [`fr3.urdf`](../../retarget/ws_imu_hand_retarget/src/imu_fr3_description/urdf/fr3.urdf)（含多材质可视化网格与官方碰撞 STL）。
   - 手腕安装位姿严格沿用项目实机配置 [`fr3_dual.json`](../../retarget/ws_imu_hand_retarget/config/fr3_dual.json)（右手 `fr3_link8 -> right_hand_flange` 绕局部 `+Z` 旋转 `-135°`，如有增高转接板仅需改 [`workcell_config.json`](workcell_config.json) 中的 `flange_from_hand_flange_xyz_m`）。
   - 瓶腹采用 **8 扇非重叠正八边形柔顺腹板**（外包络全周贴合 Ø66 mm、消除相邻接触跳变与棱角偏扭）配合偏航不变欧氏径向收缩双向 FSI 模型，保证桌面任意偏航角抓起后挤压受力均匀平顺（最大倾角 `< 3°`）。
   - 灵巧手 13 路主动关节 + 5 组机械连动严格受 [`registers.hpp`](../../ws_rh5dg2/src/rh5dg2_driver/include/rh5dg2_driver/registers.hpp) 真机寄存器范围（`kAngleMin..kAngleMax`，0.1° 精度）和 `-1` 跳过掩码约束，仿真内与真机**零限幅偏差**。
3. **原生接入 `franky` 运动学与控制器**：
   - 自动发现项目内 `.cache/franky-venv` 中的 `franky-control 2.0.0`。
   - 真机默认支持 `franky.CartesianImpedanceTracker`（1 kHz 笛卡尔阻抗 + `PostureTask` 零空间姿态保持）、`franky.CartesianMotion`（原生 `franky.Affine` 位姿控制）以及 `franky.Model` 求解 IK + `franky.JointMotion` 三种模式。
   - 每一控制步强制施加相对实测关节角 `obs.q_arm` 的 `< 0.115 rad` 硬安全门控（严守真机 `0.15 rad` 反馈偏差急停线）。
4. **100% 零特权观测 + v4 多因子去皮本体-触觉网络与运动学无偏 Smith 架构（Sim 与 Real 同一份代码）**：
   - 策略输入 [`RobotObservation`](robot_interface.py) **只包含真机可测信号**：第三视角 RGB-D 瓶体与障碍点云 `bottle_detection`、FR3 7 轴关节角/速度/法兰位姿与腕部外力 `O_F_ext_hat_K`、RH5DG2 13 路关节角与 **8 块真实触觉测区**（5 指尖 + 3 掌垫）、以及可选延迟视觉线宽反馈（传 `--no-camera` 亦可纯触觉闭环）。
   - **刚领双指 PIP 曲率包络在线本体机械卡尺 + 30 维零压去皮时序网络 (`TactileProprioFlowNet` v4)**：悬停期由刚领持握角与对称预紧力在线解算未知瓶径零点偏移 $\Delta s_{\text{cal}}$，融合 5 路增益不变指尖力占比、3 路相对零压悬停去皮的净编码器压入角位移与称重波义耳气腔先验，并解锁 `s ∈ (1.04, 1.55]` 零限幅高捏合力裕度，CPU 推理 `< 0.3 ms` @ 20 Hz。
   - **触觉增益不变运动学流导 `kin_cond` + 无偏流量 Smith 预估器**：面向真实实验使用的非水状屈服介质（倒置不自流出，$\text{visc} \ge 0.78\times, P_y \ge 1.18\text{ kPa}$），在 **48 组全新未见随机种子 10 因子并发泛化测试**（`seed=5100` + 留出集 `seed=8200`）中，**带相机真实工位综合成功率由 v3 `47.6%` 跃升至 `88.1% (37/42)`（全模式 `41.7% → 79.2%`），未见随机抓涂达 `91.7% (22/24, MAE 1.17 mm)`，未见并发涂布 MAE 降低 `52.8%`（`3.20 → 1.51 mm`）**；同时在 24 项固定极限压测（[`stress_test_sim2real.py`](stress_test_sim2real.py)）中保持 **`95.8% (23/24)`**（12 项恶劣抓涂 **`100%`**，11 项非水状 OOD 涂布 **`100%` / 平均 MAE `0.96 mm`**）。

---

## 目录结构

| 文件 | 作用 |
| :--- | :--- |
| [`workcell_config.json`](workcell_config.json) / [`config.py`](config.py) | 仿真与真机共用的唯一配置源（URDF 路径、法兰安装角、第三视角相机外参/内参/ROS 话题、取放区与 L 型试片位置、安全限幅） |
| [`third_person_perception.py`](third_person_perception.py) | 第三视角 RGB-D 相机投影/反投影、半圆柱前表面偏置补偿 3D 瓶心检测、立置/倒置分类、RGB 线宽估计与检测叠加图渲染 |
| [`calibrate_camera.py`](calibrate_camera.py) | 第三视角相机外参/内参标定写入工具（支持粗略 `--pos/--lookat`、精准 4×4 `--matrix-json` 或 3D 对应点 Kabsch SVD 拟合） |
| [`fr3_kinematics_mj.py`](fr3_kinematics_mj.py) | `franky.Affine` / `franky.Model` 集成与精确 7-DoF FR3 正逆运动学（含立置抓取、180° 翻转与倒置涂覆连续求解） |
| [`fr3_mesh_convert.py`](fr3_mesh_convert.py) | 纯 Python 提取 FR3 `.dae` 多材质可视化网格至 `.obj` |
| [`robot_interface.py`](robot_interface.py) | 统一 `RobotObservation` / `RobotAction` 合约及精确 RH5DG2 弧度 ↔ 0.1° `int16` 映射器 |
| [`fr3_rh5dg2_scene.py`](fr3_rh5dg2_scene.py) | 完整 7-DoF FR3 + 13-DoF RH5DG2 + 8 扇平滑柔顺壁 500 mL 软瓶 + 第三视角 RGB-D 相机 MuJoCo 环境（支持 `table_upright` 与 `in_hand`） |
| [`policies.py`](policies.py) | `PickAndCoatBottlePolicy`（全自主抓-翻-称-涂-放）与 `Sim2RealBottlePolicy`（涂覆核心控制器） |
| [`train_sim2real_policy.py`](train_sim2real_policy.py) | 多进程域随机化数据采集 + 2 轮 DAgger（含真实桌面抓取 DAgger 轨迹）GPU 训练，输出 `checkpoints/sim2real_tactile_policy.pt` |
| [`real_backend.py`](real_backend.py) | 真机后端 `RealFR3RH5DG2Backend`（`franky` + ROS 2 RH5DG2 + RealSense D455 纯 NumPy 图像/深度订阅）与离线合约校验后端 `DryRunHardwareBackend` |
| [`deploy_real.py`](deploy_real.py) | 统一启动入口：`--mode sim` / `--mode dry-run` / `--mode live`，默认 `--start-mode table_upright` 自主抓瓶（支持 `--return-bottle`、`--save-detect-overlay`） |
| [`calibrate_real2sim.py`](calibrate_real2sim.py) | 根据真机录制的 `.npz` 遥测与电子秤实测值自动标定并回写 `workcell_config.json` |
| [`eval_and_visualize.py`](eval_and_visualize.py) | 策略消融 + 跨 6 组未见瓶况 + 6 组随机桌面位置/粗糙相机误差自主抓涂评测，自动生成总表、分镜与高清双视角 MP4 视频 |
| [`stress_test_sim2real.py`](stress_test_sim2real.py) | 24 项极限对抗 Sim-to-Real 鲁棒性压测基准（12 项恶劣抓瓶 + 12 项超分布涂布）+ 48 组未见随机 10 因子并发泛化评测，支持 `v1 → v2 → v3 → v4` 四代对比看板出图 |
| [`tests/test_sim2real_pipeline.py`](tests/test_sim2real_pipeline.py) | 12 项全链路自动化验证测试（含 `test_11` 30 维 v4 未见 10 因子并发抓涂及 `test_12` v5 真机倾斜平面/阴影不变任意色线宽/空中干跑/FR3 脉动与慢串口弱力矩高阻尼端到端断言） |

---

## 快速运行指南

请在仓库根目录（例如 `~/bottle_squeeze`）下执行（已兼容系统 Python 3.10 + ROS 2 Humble `.venv`）：

### 1. 仿真实时 3D 预览（观看全自主抓瓶—翻转—称重—涂布—放回）

```bash
python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
  --mode sim --view --start-mode table_upright --return-bottle --fill 0.50
```

### 2. 无头离线硬件合约预检（Dry-Run，强烈建议上真机前先跑一次）

在无真机情况下完整校验 `franky.Affine` 序列化、RH5DG2 寄存器编码零限幅、FR3 `< 0.15 rad` 反馈偏差门控、第三视角检测叠加图与遥测录制：

```bash
MUJOCO_GL=egl python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
  --mode dry-run --start-mode table_upright --return-bottle --fill 0.50 \
  --save-detect-overlay /tmp/detect_check.png \
  --record /tmp/fr3_bottle_dryrun.npz
```

### 3. 第三视角相机外参配置（先粗摆立即可用，后续随时替换为精准标定）

- **阶段 A：粗略摆放三脚架（皮尺量一下相机相对 FR3 基座的位置与朝向即可开抓）**：
  ```bash
  python3 -m bottle_squeeze_research.fr3_sim2real.calibrate_camera \
    --pos 1.10 -0.54 0.56 --lookat 0.51 -0.12 0.12 --write
  ```
- **阶段 B：后续精准手眼标定（直接写入 4×4 `T_base_cam_opencv` 矩阵，或用 ≥3 组对应 3D 点做 Kabsch SVD 拟合）**：
  ```bash
  # 方式 1：直接写入标定好的 4x4 外参矩阵 JSON（及可选 D455 内参）
  python3 -m bottle_squeeze_research.fr3_sim2real.calibrate_camera \
    --matrix-json my_d455_handeye.json --fx 615.2 --fy 615.0 --cx 321.4 --cy 238.9 --write

  # 方式 2：用机械臂末端点触标定板得到的相机系/基座系 3D 点对自动拟合
  python3 -m bottle_squeeze_research.fr3_sim2real.calibrate_camera \
    --correspondences-json paired_3d_points.json --write
  ```
  > 注：真机上会自动订阅 RealSense D455 的 `/camera/camera/color/camera_info` 同步出厂内参；如外参尚未精标，触觉守护斜向逼近仍可容忍 **±10–13 mm** 定位偏差。

### 4. 直接上真机（Franka FR3 + RH5DG2 右手 + RealSense D455）

**真机启动前安全核对清单**：
1. 按实际安装测量更新 [`workcell_config.json`](workcell_config.json) 中的 `flange_from_hand_flange_xyz_m`（如转接板厚 3 cm 改为 `[0, 0, 0.03]`）、`pickup_zone_x/y_range_m`、`plate_top_z_m` 与 `path_origin_xy_m`。
2. 启动 RH5DG2 右手 ROS 2 驱动与 RealSense D455 对齐深度节点：
   ```bash
   source /opt/ros/humble/setup.bash
   source ~/ws_rh5dg2/install/setup.bash
   ros2 launch rh5dg2_bringup hand.launch.py side:=right port:=/dev/ttyUSB0 enable_write:=true
   # 另一终端启动 D455（开启 align_depth.enable:=true）
   ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true
   ```
3. 确认 Franka Desk 已解锁刹车、开启 FCI、配置好手部末端负载，将 500 mL 软瓶直立放置在桌面取放区内，先用较低动力学倍率（`--dynamics 0.05`）和 `--save-detect-overlay` 核验检测框后运行：
   ```bash
   source /opt/ros/humble/setup.bash
   source ~/ws_rh5dg2/install/setup.bash
   source .venv/bin/activate
   python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
     --mode live \
     --start-mode table_upright \
     --return-bottle \
     --fr3-ip 172.16.0.2 \
     --fr3-control-mode cartesian_impedance \
     --dynamics 0.05 \
     --tare-empty \
     --auto-approach \
     --save-detect-overlay recordings/real_detect_check.png \
     --record recordings/real_bottle_run1.npz
   ```
   - 如需跳过自动抓瓶（手动把瓶子放进手中测试涂覆），改为 `--start-mode in_hand`。
   - 任何时刻按 `Ctrl+C` 或触发 `0.15 rad` 反馈偏差门控时，FR3 会立即受控停机，同时灵巧手**保持锁紧不松手**以防瓶体跌落。

### 5. 真机回校、重训、评测与全套单元测试

```bash
# 真机录制数据回校仿真参数
python3 -m bottle_squeeze_research.fr3_sim2real.calibrate_real2sim \
  recordings/real_bottle_run1.npz --bottle-mass-kg 0.315 --dispensed-ml 2.1 --write

# 域随机化 + 真实桌面抓取 DAgger 重训（默认 --workers 2，适配 16 GB 内存主机安全运行）
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl \
  python3 -m bottle_squeeze_research.fr3_sim2real.train_sim2real_policy --workers 2

# 运行全套定量评测与双视角高清视频/分镜生成
CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl OMP_NUM_THREADS=1 python3 -m bottle_squeeze_research.fr3_sim2real.eval_and_visualize

# 运行 24 项极限对抗 Sim-to-Real 压测并生成 v1 -> v2 -> v3 -> v4 四代 + 48 组泛化对比看板
CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m bottle_squeeze_research.fr3_sim2real.stress_test_sim2real \
  --tag v4_multifactor --out bottle_squeeze_research/fr3_sim2real/results/stress_v4_multifactor.json
CUDA_VISIBLE_DEVICES="" python3 -m bottle_squeeze_research.fr3_sim2real.stress_test_sim2real \
  --compare-json bottle_squeeze_research/fr3_sim2real/results/stress_v1_baseline.json \
                 bottle_squeeze_research/fr3_sim2real/results/stress_v2_robust.json \
                 bottle_squeeze_research/fr3_sim2real/results/stress_v3_coadaptive.json \
                 bottle_squeeze_research/fr3_sim2real/results/stress_v4_multifactor.json \
  --compare-gen-json bottle_squeeze_research/fr3_sim2real/results/generalization_v3_24seeds.json \
                     bottle_squeeze_research/fr3_sim2real/results/generalization_v4_24seeds.json \
                     bottle_squeeze_research/fr3_sim2real/results/generalization_v4_heldout_8200.json \
  --plot-out bottle_squeeze_research/fr3_sim2real/results/fig_sim2real_robustness_comparison.png

# 运行两套独立种子的未见多因子并发泛化测试（5100 与留出集 8200）
CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m bottle_squeeze_research.fr3_sim2real.stress_test_sim2real --random-generalization 24 --gen-seed-base 5100
CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m bottle_squeeze_research.fr3_sim2real.stress_test_sim2real --random-generalization 24 --gen-seed-base 8200

# 实时 3D 窗口观看 24 项极限随机压测中的任意单个场景（支持前缀缩写如 P05 / P07 / P11 / C08）
python3 -m bottle_squeeze_research.fr3_sim2real.stress_test_sim2real --list
python3 -m bottle_squeeze_research.fr3_sim2real.stress_test_sim2real --scenario P05 --view --return-bottle
python3 -m bottle_squeeze_research.fr3_sim2real.stress_test_sim2real --scenario P07 --view --return-bottle
python3 -m bottle_squeeze_research.fr3_sim2real.stress_test_sim2real --scenario C08 --view

# 运行 v5 8 项真机现实失配压测（FR3 脉动/偏置 + 低速 RS-485 串口 + 5° 倾斜三脚架 + 弱力矩高阻尼）
CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m bottle_squeeze_research.fr3_sim2real.stress_test_sim2real --real-hardware-stress --tag v5_real_ready

# 运行全部 12 项自动化测试
CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m unittest discover -s bottle_squeeze_research/fr3_sim2real/tests -v
```

### 工程报告与可视化成果
- **帕西尼 PaXini DexH15 (GMH15-E) 全栈迁移、防抓取偏姿掌心视觉伺服与跨灵巧手对比报告**：[`PAXINI_H15_SIM2REAL_REPORT.md`](PAXINI_H15_SIM2REAL_REPORT.md)
- **Sim-to-Real 四代鲁棒性演进与 48 组未见多因子并发泛化完整报告**：[`SIM2REAL_ROBUSTNESS_REPORT.md`](SIM2REAL_ROBUSTNESS_REPORT.md)
- **24 项极限压测四代演进 + 48 组未见多因子泛化对比看板（v1 → v4）**：[`results/fig_sim2real_robustness_comparison.png`](results/fig_sim2real_robustness_comparison.png)
- **4 项典型极限随机场景实拍分镜与高清双视角连播视频**：[`results/fig_sim2real_ood_storyboard.png`](results/fig_sim2real_ood_storyboard.png)、[`results/fr3_sim2real_ood_showcase.mp4`](results/fr3_sim2real_ood_showcase.mp4)
- 全自主抓瓶—翻转—称重—涂覆—放回高清双视角演示视频：[`results/fr3_rh5dg2_pick_and_coat_demo.mp4`](results/fr3_rh5dg2_pick_and_coat_demo.mp4)
- 全自主 8 阶段实拍分镜图：[`results/fig_fr3_pick_and_coat_storyboard.png`](results/fig_fr3_pick_and_coat_storyboard.png)
- 涂覆闭环定量评测总表：[`results/fig_fr3_sim2real_benchmark.png`](results/fig_fr3_sim2real_benchmark.png)
- 手持涂覆 6 阶段分镜与视频：[`results/fig_fr3_sim2real_storyboard.png`](results/fig_fr3_sim2real_storyboard.png)、[`results/fr3_rh5dg2_sim2real_demo.mp4`](results/fr3_rh5dg2_sim2real_demo.mp4)

---

## 帕西尼 PaXini DexH15 (GMH15-E) 灵巧手与防抓取姿态偏差闭环栈

本目录同时原生支持 **Franka FR3 + PaXini GMH15 / DexH15 (Hardware Version E, 右手, 7 电机欠驱动 / 15 磁编关节 / 5×327 触觉测元 / 内置掌心 UVC 相机)**，与原有因时 `RH5DG2` 配置与权重完全隔离：

- **独立配置与权重**：[`workcell_config_paxini_h15.json`](workcell_config_paxini_h15.json)、[`checkpoints/sim2real_tactile_policy_paxini_h15.pt`](checkpoints/sim2real_tactile_policy_paxini_h15.pt)、[`checkpoints/grasp_refinement_paxini_h15.pt`](checkpoints/grasp_refinement_paxini_h15.pt)
- **防抓取偏姿与触觉盲区三层闭环**：
  1. **内置掌心相机眼在手视觉伺服**（[`palm_camera_servoing.py`](palm_camera_servoing.py)）：接触前在自由空间基于实测正运动学参考 + 透视深度解耦直接消除 `±28 mm` 横向与 `±20 mm` 垂向偏置；
  2. **跨模态学习抓取质量审计与 3D 残差修正**（[`grasp_refinement.py`](grasp_refinement.py)，`GraspRefinementNet`）：融合 15 路磁编关节、7 路电机滞后、5 指尖三轴力与 327 测元 CoP、FR3 腕部六维力及可选掌心 IBVS（共 48 维真实观测量），**显式容忍 1–2 根手指无触觉读数、绝不使用脆弱的“五指全有触觉”死锁规则**，且强制限制最多调整 2 次（`IN_CAGE_NUDGE` / `RETREAT_REAPPROACH`）；
  3. **真实 PaXini SDK v3.9.0 严格对齐硬件后端**（[`real_backend.py`](real_backend.py) 中的 `PaxiniDexH15Client` + `RealFR3PaxiniH15Backend`）：默认采用与仿真 URDF `*_tactile_link_0` 1:1 严格对齐的 **模式 1（`getFingerResultantForce`）+ 模式 3（`getPressPositionForce`）高频触觉管线（`~820 Hz` USB）**，支持 `--paxini-tactile-mode` 切换并配套真机一键标定工具 [`calibrate_paxini_tactile.py`](calibrate_paxini_tactile.py)。

```bash
# 0. 上真机前 10 秒核验/标定 PaXini 模式 1 + 模式 3 触觉坐标系（自动写入 workcell_config_paxini_h15.json）
python3 -m bottle_squeeze_research.fr3_sim2real.calibrate_paxini_tactile \
  --port /dev/ttyACM0 --zero --calibrate --write

# 1. PaXini DexH15 实时 3D 仿真预览（开启掌心 IBVS + 抓取审计）
python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
  --config bottle_squeeze_research/fr3_sim2real/workcell_config_paxini_h15.json \
  --mode sim --view --start-mode table_upright --return-bottle --fill 0.50

# 2. PaXini DexH15 真机上线前 Dry-Run 合约核验（零越限、零真机运动）
MUJOCO_GL=egl python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
  --config bottle_squeeze_research/fr3_sim2real/workcell_config_paxini_h15.json \
  --mode dry-run --start-mode table_upright --return-bottle --fill 0.50

# 3. PaXini DexH15 真机实时运行（FR3 + pxdex.dh15 USB + 掌心 UVC 相机）
python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
  --config bottle_squeeze_research/fr3_sim2real/workcell_config_paxini_h15.json \
  --mode live --start-mode table_upright --return-bottle \
  --fr3-ip 172.16.0.2 --dynamics 0.05 --tare-empty --auto-approach \
  --paxini-port /dev/ttyACM0 --paxini-camera-port /dev/video0

# 4. 运行 10 场景抓取偏姿与触觉盲区恢复基准 + 全部 22 项自动化测试
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES="" \
  python3 -m bottle_squeeze_research.fr3_sim2real.eval_grasp_alignment_recovery --no-video
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES="" \
  python3 -m unittest bottle_squeeze_research.fr3_sim2real.tests.test_sim2real_paxini_h15 -v
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES="" \
  python3 -m unittest bottle_squeeze_research.fr3_sim2real.tests.test_three_scenes_paxini_h15 -v
```

### 三场景多工具强触觉涂布套件（500 mL 软瓶盲挤 + 50 mL 蓝海绵按压阀瓶 + 120 mL XM-DT15 羊毛毡平头瓶）

同一套 `deploy_real.py` 与 `RealFR3PaxiniH15Backend` 根据配置文件中的 `task_type` 自动切换物理模型、抓取姿态与 PaXini Mode 1+3 闭环触觉控制律：

- **场景 1（`workcell_config_paxini_h15.json`）**：500 mL 软瓶升级支持 `--policy tactile_blind`（纯盲盒无相机）与 `--variable-width`（`4.8→8.2→4.8 mm` 阶跃变宽），6 工况盲挤平均 MAE 较位置开环下降 `55.8%`（`5.59 → 2.47 mm`，变宽阶跃 `1.12 mm`）。
- **场景 2（`workcell_config_paxini_sponge50ml.json`）**：50 mL 蓝海绵按压阀底涂瓶（`Ø34 × 110 mm`，精密三指+拇指捏取、小指收起避让），真实 `1.6 N` 弹簧开阀 / `3.0 N` 目标 / `6.5 N` 压溃保护；在 FR3 `±1.8 N` 腕力噪声与 `±4 mm / +3.5°` 未知斜板下湿膜覆盖率达 **`99.3%`、`0%` 压溃**（位置开环 `54.0%`，腕力闭环 `39.4%`）。
- **场景 3（`workcell_config_paxini_felt120ml.json`）**：熙牧 XM-DT15 120 mL 羊毛毡平头底涂瓶（`Ø38 × 160 mm, 15 mm` 扁平毡头，笔式四指+拇指精密捏取 + PP 瓶腹微挤供液），支持 **90° 连续切向航向随动（`+20° → +110°`）** 与 **世界系双轴 Mode 1+3 斜坡调平**；在 `±6°` 未知横倾坡与单指坏死下全宽双边湿膜覆盖率均值 **`68.1%`**（位置开环 `15.8%` 的 `4.3×`，腕力闭环 `9.0%` 的 `7.6×`）。

```bash
# 场景 1：500 mL 软瓶纯盲触觉 + 变宽阶跃 3D 实时预览
python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
  --config bottle_squeeze_research/fr3_sim2real/workcell_config_paxini_h15.json \
  --mode sim --view --start-mode in_hand --policy tactile_blind --variable-width --fill 0.40 --dr

# 场景 2：50 mL 蓝海绵按压阀底涂瓶 3D 实时预览 & Dry-Run
python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
  --config bottle_squeeze_research/fr3_sim2real/workcell_config_paxini_sponge50ml.json \
  --mode sim --view --start-mode table_upright --return-bottle --plate-z-offset 0.002 --plate-pitch 2.5 --dr
MUJOCO_GL=egl python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
  --config bottle_squeeze_research/fr3_sim2real/workcell_config_paxini_sponge50ml.json \
  --mode dry-run --start-mode table_upright --return-bottle --plate-z-offset 0.002 --plate-pitch 2.5

# 场景 3：120 mL XM-DT15 15 mm 羊毛毡平头底涂瓶 3D 实时预览 & Dry-Run
python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
  --config bottle_squeeze_research/fr3_sim2real/workcell_config_paxini_felt120ml.json \
  --mode sim --view --start-mode table_upright --return-bottle --plate-z-offset 0.002 --plate-roll 4.0 --dr
MUJOCO_GL=egl python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real \
  --config bottle_squeeze_research/fr3_sim2real/workcell_config_paxini_felt120ml.json \
  --mode dry-run --start-mode table_upright --return-bottle --plate-z-offset 0.002 --plate-roll 4.0

# 一键运行三场景联合触觉消融评测 + 看板 + 场景 2/3 双视角高清视频与分镜
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES="" \
  python3 -m bottle_squeeze_research.fr3_sim2real.eval_three_scenes_tactile
```
