# 单手持瓶涂布与挤出：研究报告与最小仿真原型

本目录包含面向**流固耦合柔性容器单手灵巧“持—挤—涂”操作**的深度研究构想报告，以及基于 **MuJoCo 刚柔接触 + 集总气液动力学 + PyTorch 触觉隐状态编码器** 的可复现最小仿真原型与全部定量机理图。

## 目录结构

```text
bottle_squeeze_research/
├── README.md                          # 本说明文件
├── research_proposal_v2.md            # 当前研究方案：单瓶主线梳理、前期仿真验证、泛化预留与近期 2-3 周实现计划
├── research_proposal_report.md        # 早期初版研究构想报告（留档参考）
├── simulation_methodology_and_config.md # 真实 RH5DG2 × 实测软瓶混合仿真原理、配置总表与三实验验证文档
├── build_advisor_ppt.py               # 前期探路实验汇报 PPT 构建脚本（保留不动）
├── build_advisor_ppt_v2.py            # 当前导师交流汇报 PPT 构建脚本（13 页，平实单瓶主线 + 近期计划）
├── sim/
│   ├── fluid_bottle_physics.py        # 集总气-液-固耦合软瓶内核（波义耳空气弹簧 + Herschel-Bulkley 剪切变稀流体 + 负压回吸）
│   ├── mujoco_dex_bottle_env.py       # MuJoCo 6-DoF 分段刚柔软瓶 + 抽象多指持挤解耦环境
│   ├── controllers.py                 # L 型圆角轨迹、无力反馈视觉滞后遥操作模型、PyTorch 1D-CNN 触觉隐状态网络
│   ├── run_experiments.py             # 一键运行抽象手 4 组机理与泛化实验
│   ├── plot_figures.py                # 读取 sim_data.npz 生成抽象手机理与对照曲线图
│   ├── rh5dg2_bottle_sim.py           # 真实 RH5DG2 (13-DoF URDF) × 实测 Ø66mm×225mm (500 mL) 软瓶实时 3D 仿真与视频录制
│   ├── rh5dg2_experiments.py          # 在真实 RH5DG2 × Ø66mm×225mm 软瓶上运行全部三组核心机理实验并输出 3D 对比图
│   ├── plot_rh5dg2_experiments.py     # 读取 rh5dg2_exp_data.npz 绘制真实 RH5DG2 三组实验高清中文定量图
│   ├── plot_simulation_methodology.py # 生成 3 张混合仿真方法与物理原理详解图（架构 / 几何解剖 / RC 物理内核）
│   ├── plot_qualitative_visuals.py    # 融合真实 MuJoCo 3D 渲染与矢量剖面，生成视觉增强版图 M1 及 Q1/Q2/Q3 定性机理图
│   ├── audit_force_decomposition.py   # 数值自查脚本：分解瓶壁弹力 vs 气压项 P·A 并核查斜率坐标差异
│   ├── grasp_actuation_allocation.py  # 实验 G1：跨 4 类“抓取即驱动”工具族的 LP 内力分配与鲁棒裕度 s*
│   ├── identifiability_probe.py       # 实验 G2：主动探测下的 FIM 可辨识性与蒙特卡洛参数反演 RMSE
│   ├── drift_preview_control.py       # 实验 G3：同瓶连续 5 工件漂移（80%→20%）与未知黏度下的自适应前瞻控制
│   └── plot_generalized_framework.py  # 生成 v2 工具族抽象图与总体研究框架图
└── results/
    ├── sim_data.npz                   # 抽象手仿真实验数据归档
    ├── rh5dg2_exp_data.npz            # 真实 RH5DG2 × Ø66mm×225mm 软瓶三实验完整数据归档
    ├── generalized_exp_data.npz       # 受力分配、探测辨识与连续 5 工件漂移实验数据归档
    ├── audit_force_decomposition.json # 数值自查结果输出
    ├── fig_g0_tool_family.png         # 后续同类单手挤压工具共性结构对比图
    ├── fig_g0_framework.png           # 单只软瓶研究主线与近期三步走流程图
    ├── fig_g1_bottle_margin.png       # 500 mL 软瓶三种分指方式受力平衡与回吸抗扰曲线
    ├── fig_g1_allocation_family.png   # 软瓶与后续 3 类候选工具的受力分配验算图
    ├── fig_g2_identifiability.png     # 不同探测动作下的软瓶参数辨识效果对比图
    ├── fig_g3_drift_preview.png       # 同一只软瓶连续涂 5 个工件（80%→20%）控制对比图
    ├── fig_method_architecture_nb3.jpg  # 视觉版图 M1 (Nano Banana 3)：Science Robotics 风格双向 FSI 架构 3D 插画
    ├── fig_qual_q1_decoupling_nb3.jpg # 定性机理图 Q1 (Nano Banana 3)：三栏 3D 剖面对比（夹爪 vs 单协同 vs 手内虚拟瓶托）
    ├── fig_method_architecture_visual.png # 视觉增强版图 M1 (MuJoCo 实拍+矢量)：3D 渲染 + 剖面内核双向 FSI 架构直观图解
    ├── fig_qual_q1_decoupling.png     # 定性机理图 Q1：3D 实拍 + 剖面剖析（夹爪 vs 单协同 vs 手内虚拟瓶托）
    ├── fig_qual_q2_q3_physics.png     # 定性机理图 Q2 & Q3：空气弹簧迟滞剖面 + 俯斜视 L 型试片实拍标注
    ├── fig_method_architecture.png    # 方法图 M1（流程图版）：双向流固耦合（FSI）混合仿真闭环架构图
    ├── fig_method_anatomy.png         # 方法图 M2：真实 RH5DG2 × Ø66mm×225mm 分段软瓶解剖与碰撞掩码图
    ├── fig_method_physics_kernel.png  # 方法图 M3：集总气-液-固等效 RC 回路与非线性物理特性曲线
    ├── fig_rh5dg2_exp1_3d_compare.png # 真实 RH5DG2 实验一 3D 对比图（仅瓶腹 / 单协同 / 持-挤解耦）
    ├── fig_rh5dg2_exp1_decoupling.png # 真实 RH5DG2 实验一（Q1）定量力学与漂移曲线
    ├── fig_rh5dg2_exp2_hysteresis.png # 真实 RH5DG2 实验二（Q2）500 mL 迟滞环、刚度指纹与 RC 拖尾
    ├── fig_rh5dg2_exp3_3d_compare.png # 真实 RH5DG2 实验三 3D 成品对比（无力反馈遥操作 vs 前瞻协同）
    ├── fig_rh5dg2_exp3_l_corner.png   # 真实 RH5DG2 实验三（Q3）L 型涂布定量曲线与 2D 成品图
    ├── fig0_mujoco_scene.png          # MuJoCo 刚柔软瓶与多指持挤解耦仿真场景（等轴测+侧视）
    ├── fig1_stiffness_decoupling.png  # Q1：平行夹爪 / 同步手 / 持-挤解耦手在过弯卸力与回吸下的位姿漂移对比
    ├── fig2_hysteresis_fingerprint.png# Q2：80%/50%/20% 触觉力-位移迟滞环、起流前刚度指纹与空气弹簧 RC 拖尾
    ├── fig3_teleop_phase_lag.png      # Q3：L 型圆角涂布对比（无力反馈遥操作 vs 前瞻双通道协同 + 2D 成品图）
    ├── fig4_tactile_estimator_il.png  # 触觉-本体时序编码器盲态气压/余量反演精度与 6 组未见瓶况闭环泛化对比
    ├── fig5_rh5dg2_66mm_storyboard.png# 真实 RH5DG2 灵巧手 × Ø66mm×225mm 软瓶 6 阶段“持-挤-涂-回吸”序列图
    ├── fig5_nozzle_stream_closeup.png # 瓶嘴近景防穿模与液柱实流核验特写
    └── rh5dg2_66mm_bottle_demo.mp4    # 真实 RH5DG2 × Ø66mm×225mm 软瓶双视角高清操作仿真视频（含实时触觉/气压 HUD）
```

## 环境说明与一键复现

已创建并验证统一 Conda 环境 **`bottle_il`**（Python `3.10.22`，默认隔离 `~/.local` 用户目录 `PYTHONNOUSERSITE=1`），同时兼容 **MuJoCo 仿真、CUDA PyTorch、Matplotlib 绘图及本机 ROS 2 Humble（`rclpy`）**：

| 核心组件 | 已验证版本 | 说明 |
| :--- | :--- | :--- |
| Python | `3.10.22` | 与 Ubuntu 22.04 / ROS 2 Humble 原生兼容 |
| MuJoCo | `3.17.0` | 支持 `MUJOCO_GL=egl` 无头渲染与高帧率接触仿真 |
| PyTorch / TorchVision | `2.6.0+cu124` / `0.21.0+cu124` | 已验证 RTX 3050 GPU CUDA 加速可用 |
| NumPy / SciPy | `1.26.4` / `1.15.3` | 锁定 `numpy<2.0`，避免与 ROS 2 及机器人库 ABI 冲突 |
| Matplotlib / Pillow | `3.10.9` / `12.3.0` | 自动调用系统 Noto Sans CJK 字体绘制高清中文图表 |

### 一键复现运行

```bash
# 激活统一环境
conda activate bottle_il

# 1. 运行 MuJoCo 物理仿真 + PyTorch 触觉隐状态编码器训练与测试（约 15 秒）
MUJOCO_GL=egl python /home/jerry/dex_dlo/bottle_squeeze_research/sim/run_experiments.py

# 2. 生成全部高清中文机理与对照图
python /home/jerry/dex_dlo/bottle_squeeze_research/sim/plot_figures.py

# 3. 真实 RH5DG2 灵巧手 × Ø66mm×260mm 软瓶：交互式 3D 实时仿真查看（可鼠标旋转/缩放）
python /home/jerry/dex_dlo/bottle_squeeze_research/sim/rh5dg2_bottle_sim.py --view

# 4. 无头渲染真实 RH5DG2 双视角高清 MP4 视频与 6 阶段分解图
MUJOCO_GL=egl python /home/jerry/dex_dlo/bottle_squeeze_research/sim/rh5dg2_bottle_sim.py

# 5. 在真实 RH5DG2 × Ø66mm×225mm (500 mL) 软瓶上运行全部三组核心实验 + 绘制定量图 + 生成 3 张仿真原理详解图
MUJOCO_GL=egl python /home/jerry/dex_dlo/bottle_squeeze_research/sim/rh5dg2_experiments.py
python /home/jerry/dex_dlo/bottle_squeeze_research/sim/plot_rh5dg2_experiments.py
MUJOCO_GL=egl python /home/jerry/dex_dlo/bottle_squeeze_research/sim/plot_simulation_methodology.py
MUJOCO_GL=egl python /home/jerry/dex_dlo/bottle_squeeze_research/sim/plot_qualitative_visuals.py

# 6. 交互式 3D 实时查看三组实验全过程（可鼠标旋转/缩放、空格暂停、支持慢放 --speed 0.6 与单工况 --case）
python /home/jerry/dex_dlo/bottle_squeeze_research/sim/rh5dg2_experiments.py --view --exp 1
python /home/jerry/dex_dlo/bottle_squeeze_research/sim/rh5dg2_experiments.py --view --exp 2
python /home/jerry/dex_dlo/bottle_squeeze_research/sim/rh5dg2_experiments.py --view --exp 3
python /home/jerry/dex_dlo/bottle_squeeze_research/sim/rh5dg2_experiments.py --view --exp all --speed 0.75

# 7. 运行受力自查、软瓶受力分配/探测辨识/连续多工件控制仿真，并生成汇报 PPT
MUJOCO_GL=egl python /home/jerry/dex_dlo/bottle_squeeze_research/sim/audit_force_decomposition.py
python /home/jerry/dex_dlo/bottle_squeeze_research/sim/grasp_actuation_allocation.py
python /home/jerry/dex_dlo/bottle_squeeze_research/sim/identifiability_probe.py
python /home/jerry/dex_dlo/bottle_squeeze_research/sim/drift_preview_control.py
python /home/jerry/dex_dlo/bottle_squeeze_research/sim/plot_generalized_framework.py
python /home/jerry/dex_dlo/bottle_squeeze_research/build_advisor_ppt_v2.py
```

### 如需从零重建 `bottle_il` 环境

```bash
conda create -n bottle_il python=3.10 -y
conda env config vars set PYTHONNOUSERSITE=1 -n bottle_il
conda activate bottle_il
pip install "numpy<2.0" scipy matplotlib pillow mujoco
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```
