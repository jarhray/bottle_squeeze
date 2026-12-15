# Franka FR3 + RH5DG2 软瓶自主抓取与闭环涂布 Sim-to-Real 仓库 (`bottle_squeeze`)

本仓库面向 **Ubuntu 22.04 + ROS 2 Humble** 真机部署，开箱内置完整的 **Franka Research 3 (`fr3.urdf` + 碰撞/视觉网格)**、**因时 RH5DG2 右手 (`RH5DG2_R_2026_01_12.urdf` + 27 个 STL 网格)**、**v5 真机现实环境加固策略栈**（`sim2real_tactile_policy.pt` 30 维零压去皮本体-触觉网络 + 阴影不变任意流体色背景差分线宽检测 + ±10° 倾斜桌面 3D 平面拟合 + FR3 腕力符号/脉动自适应 + RH5DG2 低速 RS-485 串口自动检测与弱力矩高阻尼补偿 + 零碰撞抓瓶规划器）、**MuJoCo 高保真验证环境** 与 **安全分步真机部署工具链**。

- **v5 真机现实环境失配 8 项极限压测（`--real-hardware-stress`：FR3 ±2.2 N 力脉动+未归零偏置、RH5DG2 1.5 Hz 触觉/5 Hz 角度低速串口、±5° 倾斜三脚架、0.25×–3.0× 触觉极端标度、0.55× 弱力矩 + 2.5× 手指阻尼及 10 因子真机工位全叠加）**：
  - **全部 `8/8 (100.0%)` 通过**，平均线宽 MAE 仅 **`0.87 mm`**（±20% 合格率 **`79.1%`**）；其中 10 因子真机全叠加 `R08` 达 **`MAE 0.52 mm` / 合格率 `94.9%`**；
  - 修复真机驱动与感知 **9 项关键实机隐患**（`franky` `O_F_ext_hat_K` 符号反转、`CartesianImpedanceTracker` 启动期生命周期、`CameraInfo` 动态内参冻结崩溃、RH5DG2 上电模式/速度/力限初始化、阴影不变任意颜色胶条 FWHM 测量等）。
- **48 组全新未见随机种子 10 因子并发泛化战绩（面向倒置不自流出的非水状屈服介质实验域，`seed=5100` + 独立留出集 `seed=8200`）**：
  - **带相机真实工位综合成功率（42 组）**：`v3 47.6% →` **`v4/v5 88.1% (37/42)`**（留出集 `8200` 高达 **`90.5% = 19/21`**）；
  - **全模式综合成功率（48 组，含 25% 无相机纯盲涂极端集）**：`v3 41.7% →` **`v4/v5 79.2% (38/48)`**（提升近 `2×`）；
  - **24 组未见并发自主抓涂（`< 2.0 mm`）**：`58.3% →` **`91.7% (22/24)`**（平均 MAE **`1.17 mm`**）；**24 组未见并发涂布平均 MAE**：`3.20 mm →` **`1.51 mm`（降幅 `-52.8%`）**。
- **24 项超分布极限 Sim-to-Real 压测零退化（`v1 → v2 → v3 → v4 → v5`）**：
  - **12 项恶劣自主桌面抓-翻-称-涂完整达标率（`< 2.0 mm`）**：`33.3% → 58.3% → 100.0% →` **`100.0% (12/12)`**（平均 MAE **`1.16 mm`**，桌面双杂物盒 **0 碰撞**）；
  - **11 项非水状极端 OOD 涂布达标率（`< 1.5 mm` & 合格率 `≥ 55%`）**：**`100.0% (11/11)`**（平均 MAE **`0.96 mm`**；含水状排除项 `C07` 全集为 **`91.7% = 11/12`**，总通过率 **`95.8% = 23/24`**）；
  - **全套 `12/12` 项自动化回归测试 100% 通过**。

- **配套灵巧手 ROS 2 驱动仓库**：[`ws_rh5dg2`](https://github.com/jarhray/ws_rh5dg2)
- **Sim-to-Real 24 项极限压测与方法报告**：[`SIM2REAL_ROBUSTNESS_REPORT.md`](bottle_squeeze_research/fr3_sim2real/SIM2REAL_ROBUSTNESS_REPORT.md)
- **模块架构与进阶参数说明**：[`bottle_squeeze_research/fr3_sim2real/README.md`](bottle_squeeze_research/fr3_sim2real/README.md)

---

## 一、新 Ubuntu 22.04 + ROS 2 Humble 电脑一键配置

建议在**未激活 Conda 的默认终端**中把两个仓库克隆到同级目录（如 `~/` 下）：

```bash
# 1. 克隆两个仓库
cd ~
git clone https://github.com/jarhray/ws_rh5dg2.git
git clone https://github.com/jarhray/bottle_squeeze.git

# 2. 一键编译并验证 RH5DG2 灵巧手 ROS 2 Humble 驱动（自动加 dialout 串口权限并跑离线集成测试）
cd ~/ws_rh5dg2
./scripts/setup_ubuntu22_humble.sh

# 3. 一键配置 bottle_squeeze 环境（创建与 ROS 2 Humble ABI 100% 兼容的 Python 3.10 虚拟环境，
#    安装 franky-control、CPU 版 PyTorch、MuJoCo、SciPy/NumPy<2，并自动运行离线自检）
cd ~/bottle_squeeze
./scripts/setup_ubuntu22_humble.sh
```

> **提示**：
> - 也可直接在 `~/bottle_squeeze` 中运行 `./scripts/setup_ubuntu22_humble.sh --with-rh5dg2` 一次性拉取并编译 `../ws_rh5dg2`；
> - 若首次把当前用户加入 `dialout` 串口组，请**重新登录终端（或执行 `newgrp dialout`）**后再插拔 `/dev/ttyUSB0`；
> - 默认安装轻量 **CPU 版 PyTorch**（约 180 MB，策略推理 `< 0.3 ms` @ 20 Hz，且与 Franka FCI 实时内核无 NVIDIA 驱动冲突）；如需 GPU 重训练可加 `--cuda`。

---

## 二、真机测试操作流程（3 个终端，安全零动作预检 → 实机运行）

### 准备核对（首次上真机务必核对一次）
打开 [`bottle_squeeze_research/fr3_sim2real/workcell_config.json`](bottle_squeeze_research/fr3_sim2real/workcell_config.json) 核对以下 4 项物理测量值：
1. `flange_from_hand_flange_xyz_m`：FR3 法兰到 RH5DG2 底座转接板厚度（无转接板为 `[0, 0, 0]`，3 cm 转接板改为 `[0, 0, 0.03]`）；
2. `pickup_table_z_m` 与 `plate_top_z_m`：桌面与 L 型测试板顶面在 FR3 基座系下的高度（m）；
3. `pickup_zone_x_range_m` / `pickup_zone_y_range_m` 与 `path_origin_xy_m`：取放区范围与 L 型涂布起点；
4. 第三视角 RealSense D455 相机外参（皮尺粗量即可开抓，后续随时换精标）：
   ```bash
   cd ~/bottle_squeeze
   ./scripts/launch_real_workcell.sh calibrate-cam \
     --pos 1.10 -0.54 0.56 --lookat 0.51 -0.12 0.12 --write
   ```

### 终端 1：启动 RH5DG2 右手 ROS 2 驱动
```bash
source /opt/ros/humble/setup.bash
source ~/ws_rh5dg2/install/setup.bash
ros2 launch rh5dg2_bringup hand.launch.py side:=right port:=/dev/ttyUSB0 enable_write:=true
# 可选：加 visualize:=true 同时打开五指+掌心触觉实时监控窗口
```

### 终端 2：启动第三视角 RealSense D455（必须开启深度对齐）
```bash
source /opt/ros/humble/setup.bash
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true
```

### 终端 3：安全真机调试 4 步清单（零动作验号 → 空中干跑 → 分步实涂）
```bash
cd ~/bottle_squeeze

# Step 1：零动作只读硬件联调预检 + FR3 腕力正负号验证 + RH5DG2 真实串口刷新率/桌面倾斜角/空板背景校验（不发任何运动指令！）
./scripts/launch_real_workcell.sh preflight \
  --fr3-ip 172.16.0.2 --verify-wrench-sign --check-ros --check-camera \
  --save-overlay /tmp/preflight_detect.png

# Step 2：安全空中干跑演练（离涂布板 +40 mm、零挤压、每阶段按回车确认！先放一个空瓶或拧紧瓶盖的瓶子走通抓-翻-称-轨迹全流程）
./scripts/launch_real_workcell.sh hover-dry-test \
  --fr3-ip 172.16.0.2 --return-bottle

# Step 3：换装倒置不自流出的非水状介质（如酱料/凝胶/护手霜），开启 --step-confirm 分步回车确认 + 低速 (--dynamics 0.05) 首次实涂！
./scripts/launch_real_workcell.sh live \
  --fr3-ip 172.16.0.2 \
  --step-confirm \
  --dynamics 0.05 \
  --return-bottle

# Step 4（验证稳定后）：去掉 --step-confirm 即可一键全自主连续执行；
# 可选提速：在 ~/ws_rh5dg2/src/rh5dg2_bringup/config/right.yaml 中将 force_rate/current_rate 改为 0.0、
# touch_rate 改为 3.0、angle_rate 改为 8.0 后重新 colcon build，可进一步降低 RS-485 触觉延迟（不改默认 1 Hz 策略也已自动补偿）。
```

> **急停与安全保障**：
> - `Ctrl+C` 或 `--step-confirm` 中输入 `q` 均会触发受控停止（`CartesianImpedanceTracker.stop()` / `JointStopMotion`），并**保持灵巧手握持不松手掉瓶**；
> - 如暂不接第三视角相机、只测手持软瓶闭环涂布，可在 `live` 后追加 `--start-mode in_hand --no-third-person-camera`；
> - 离线全合约校验（无真机也可运行）：`./scripts/launch_real_workcell.sh dry-run`。

---

## 三、仿真 3D 预览与全套自动化测试

```bash
cd ~/bottle_squeeze

# 1. 运行全套 12 项自动化单元测试（含 P05 杂物区零碰撞、P07 细瓶本体卡尺、P11 弱手力、test_11 未见 10 因子并发及 test_12 v5 真机倾斜/阴影任意色线宽/空中干跑/真机失配断言）
./scripts/test_all.sh

# 2. 实时 3D MuJoCo 预览：完整自主抓瓶 → 翻转 → 称重 → 闭环涂布 → 立回桌面
./scripts/launch_real_workcell.sh sim-view

# 3. 实时 3D 预览任意极限随机压测场景（如 P05 桌面杂物零碰撞避障 / P07 未见细瓶 / P11 弱手力）
./scripts/launch_real_workcell.sh stress-view P05 --return-bottle
./scripts/launch_real_workcell.sh stress-view P07 --return-bottle
```

---

## 四、仓库结构

```text
bottle_squeeze/
├── README.md                                  # 本指南（Ubuntu 22.04 + ROS 2 Humble 一键上手与真机清单）
├── pyproject.toml / requirements.txt          # Python 3.10 依赖声明（numpy<2 兼容 ROS 2 Humble）
├── scripts/
│   ├── setup_ubuntu22_humble.sh               # 一键配置环境脚本（venv + franky + torch + mujoco + 自检）
│   ├── preflight_real_check.py                # 零动作只读硬件联调预检（FR3 腕力验号 + RH5DG2 串口频率 + D455 倾斜/背景校验）
│   ├── launch_real_workcell.sh                # 一键启动封装（自动隔离 Conda、source ROS 2 & ws_rh5dg2，含 hover-dry-test）
│   └── test_all.sh                            # 全套 12 项 Sim-to-Real 单元测试入口
└── bottle_squeeze_research/
    ├── sim/                                   # 集总气-液-固软瓶物理内核与 L 型轨迹模块
    └── fr3_sim2real/                          # 核心 FR3 + RH5DG2 Sim-to-Real 部署与评测代码
        ├── config.py / workcell_config.json   # 100% 相对路径可移植工位配置（含 fr3_wrench_sign 与手部上电默认力/速）
        ├── deploy_real.py / real_backend.py   # 统一 sim / dry-run / live（含 --hover-dry-test / --step-confirm）与真机驱动桥
        ├── policies.py                        # v5 真机加固 30维零压去皮网络 + 慢总线/力脉动/弱力矩阻尼自适应 + 零碰撞规划器
        ├── third_person_perception.py         # D455 3D 倾斜桌面平面拟合 + 阴影不变任意流体色 FWHM 线宽 + 障碍点云提取
        ├── assets/robots/{fr3,rh5dg2}/        # 内置官方 FR3 / RH5DG2 URDF 与网格（零外部路径依赖）
        ├── assets/fr3_visual/                 # 预转换 FR3 多材质可视化 OBJ 网格
        ├── checkpoints/                       # 训练好的 30 维 Sim-to-Real 触觉-本体模型权重
        ├── results/                           # v1->v5 压测结果、48组并发泛化看板、分镜与高清演示视频
        └── tests/test_sim2real_pipeline.py    # 12 项自动化回归测试
```
