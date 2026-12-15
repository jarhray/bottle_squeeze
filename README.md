# Franka FR3 + RH5DG2 软瓶自主抓取与闭环涂布 Sim-to-Real 仓库 (`bottle_squeeze`)

本仓库面向 **Ubuntu 22.04 + ROS 2 Humble** 真机部署，开箱内置完整的 **Franka Research 3 (`fr3.urdf` + 碰撞/视觉网格)**、**因时 RH5DG2 右手 (`RH5DG2_R_2026_01_12.urdf` + 27 个 STL 网格)**、**v4 30 维零压去皮本体-触觉策略栈**（`sim2real_tactile_policy.pt` + 刚领本体卡尺 + 触觉不变运动学 Smith 预估器 + 高挤压捏合力裕度）、**抗飞点解粘连 RGB-D 点云零碰撞抓瓶规划器**、**MuJoCo 高保真验证环境** 与 **一键部署脚本**。

- **48 组全新未见随机种子 10 因子并发泛化战绩（面向倒置不自流出的非水状屈服介质实验域，`seed=5100` + 独立留出集 `seed=8200`）**：
  - **带相机真实工位综合成功率（42 组）**：`v3 47.6% →` **`v4 88.1% (37/42)`**（留出集 `8200` 高达 **`90.5% = 19/21`**）；
  - **全模式综合成功率（48 组，含 25% 无相机纯盲涂极端集）**：`v3 41.7% →` **`v4 79.2% (38/48)`**（提升近 `2×`）；
  - **24 组未见并发自主抓涂（`< 2.0 mm`）**：`58.3% →` **`91.7% (22/24)`**（平均 MAE **`1.17 mm`**）；**24 组未见并发涂布平均 MAE**：`3.20 mm →` **`1.51 mm`（降幅 `-52.8%`）**。
- **24 项超分布极限 Sim-to-Real 压测战绩（`v1 → v2 → v3 → v4`）**：
  - **12 项恶劣自主桌面抓-翻-称-涂完整达标率（`< 2.0 mm`）**：`33.3% → 58.3% → 100.0% →` **`100.0% (12/12)`**（平均 MAE **`1.16 mm`**，桌面双杂物盒 **0 碰撞**）；
  - **11 项非水状极端 OOD 涂布达标率（`< 1.5 mm` & 合格率 `≥ 55%`）**：**`100.0% (11/11)`**（平均 MAE **`0.96 mm`**；含水状排除项 `C07` 全集为 **`91.7% = 11/12`**，总通过率 **`95.8% = 23/24`**）；
  - **全套 `11/11` 项自动化回归测试 100% 通过**。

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

### 终端 3：零动作硬件预检 → 离线 Dry-Run → 真机运行
```bash
cd ~/bottle_squeeze

# Step A：零动作只读硬件联调预检（同时核查 FR3 FCI、RH5DG2 角度/触觉、D455 识别框并输出叠加图，不发任何运动指令！）
./scripts/launch_real_workcell.sh preflight \
  --fr3-ip 172.16.0.2 --check-ros --check-camera \
  --save-overlay /tmp/preflight_detect.png

# Step B（可选）：无真机运动离线合约验证（校验 franky.Affine + registers.hpp 零限幅 + <0.15 rad 反馈门控）
./scripts/launch_real_workcell.sh dry-run

# Step C：确认 Franka Desk 已解锁刹车、开启 FCI、急停按钮在手边，低速 (--dynamics 0.05) 上真机运行！
./scripts/launch_real_workcell.sh live \
  --fr3-ip 172.16.0.2 \
  --dynamics 0.05 \
  --return-bottle
```

> **急停与安全保障**：
> - `Ctrl+C` 会触发受控停止（`CartesianImpedanceTracker.stop()` / `JointStopMotion`），并保持灵巧手握持不松手掉瓶；
> - 如暂不接第三视角相机、只测手持软瓶闭环涂布，可在 `live` 后追加 `--start-mode in_hand --no-third-person-camera`。

---

## 三、仿真 3D 预览与全套自动化测试

```bash
cd ~/bottle_squeeze

# 1. 运行全套 11 项自动化单元测试（含 P05 杂物区零碰撞、P07 细瓶本体卡尺、P11 0.65x 弱手力及 test_11 未见 10 因子并发非水状抓涂强断言）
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
│   ├── preflight_real_check.py                # 零动作只读硬件联调预检（FR3 + RH5DG2 + D455 检测验证）
│   ├── launch_real_workcell.sh                # 一键启动封装（自动隔离 Conda、source ROS 2 & ws_rh5dg2）
│   └── test_all.sh                            # 全套 11 项 Sim-to-Real 单元测试入口
└── bottle_squeeze_research/
    ├── sim/                                   # 集总气-液-固软瓶物理内核与 L 型轨迹模块
    └── fr3_sim2real/                          # 核心 FR3 + RH5DG2 Sim-to-Real 部署与评测代码
        ├── config.py / workcell_config.json   # 100% 相对路径可移植工位配置
        ├── deploy_real.py / real_backend.py   # 统一 sim / dry-run / live 入口与 franky + ROS 2 真机驱动桥
        ├── policies.py                        # v4 30维零压去皮网络 + 运动学无偏 Smith + 零碰撞抓瓶规划器
        ├── third_person_perception.py         # D455 85分位抗飞点 + 粘连杂物上冠剥离 + 障碍点云提取
        ├── assets/robots/{fr3,rh5dg2}/        # 内置官方 FR3 / RH5DG2 URDF 与网格（零外部路径依赖）
        ├── assets/fr3_visual/                 # 预转换 FR3 多材质可视化 OBJ 网格
        ├── checkpoints/                       # 训练好的 30 维 Sim-to-Real 触觉-本体模型权重
        ├── results/                           # v1->v4 四代对比与48组并发泛化看板、分镜与高清演示视频
        └── tests/test_sim2real_pipeline.py    # 11 项自动化回归测试
```
