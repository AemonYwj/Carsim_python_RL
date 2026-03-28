# Carsim + Simulink TCP Reinforcement Learning (Active Suspension)

本项目当前主线任务为：通过 Python 与 Simulink 的 TCP 通信训练主动悬架 RL 控制器。

- 环境入口：`simulink_env_TCP.py`
- 训练脚本：`train_curriculum.py`
- 测试脚本：`test_curriculum.py`
- 主模型建议：`RLmodel2022b.slx`

---

## 1. 任务定义（已更新）

### 1.1 观测（Observation, 5 维）

Agent 每个控制周期接收：

1. `sus_FL_mm`：左前悬架压缩位移（mm）
2. `sus_FR_mm`：右前悬架压缩位移（mm）
3. `sus_RL_mm`：左后悬架压缩位移（mm）
4. `sus_RR_mm`：右后悬架压缩位移（mm）
5. `pitch_deg`：车身俯仰角（deg）

### 1.2 动作（Action, 4 维）

Agent 输出 4 维归一化动作 `a ∈ [-1, 1]^4`，分别对应 FL/FR/RL/RR 四轮主动附加力。

环境内部映射：

- `force_target = a * Fmax`
- 幅值限幅：`|force| <= Fmax`
- 变化率限幅：`|dF/dt| <= dFdt_max`

当前默认参数：

- `Fmax = 2000 N`
- `dFdt_max = 10000 N/s`

### 1.3 奖励（Reward）

奖励设计优先级：俯仰角抑制 > 悬架压缩抑制 > 控制能耗与平滑性惩罚。

---

## 2. TCP 通信协议（Python <-> Simulink）

### 2.1 Simulink -> Python（状态）

- 每步发送 5 个 `double`（小端序）
- 顺序：`[sus_FL_mm, sus_FR_mm, sus_RL_mm, sus_RR_mm, pitch_deg]`
- 总字节数：`5 * 8 = 40 bytes`

### 2.2 Python -> Simulink（动作）

- 每步发送 4 个 `double`（小端序）
- 顺序：`[force_FL_N, force_FR_N, force_RL_N, force_RR_N]`
- 总字节数：`4 * 8 = 32 bytes`

> 环境已实现“按长度完整收包”（防 TCP 分片短包）。

---

## 3. 运行前准备

1. 安装 Python 依赖：

```bash
pip install -r requirements.txt
```

2. 安装 MATLAB Engine for Python（按你的 MATLAB 版本路径执行）。

3. 确认 Simulink 模型中的 TCP 端口与 Python 一致（默认 `54321`）。

4. 确认 Simulink 采样周期与 Python 控制周期一致（默认 `ctrl_dt=0.01 s`）。

---

## 4. 如何运行

### 4.1 环境连通性自测

```bash
python simulink_env_TCP.py
```

该脚本会启动 MATLAB Engine、加载模型、等待 TCP 连接并执行单回合测试。

### 4.2 训练

```bash
python train_curriculum.py
```

输出目录示例：

- `logs_curriculum/log_YYYYMMDD_HHMMSS/latest_model.zip`
- `logs_curriculum/log_YYYYMMDD_HHMMSS/latest_vecnormalize.pkl`

### 4.3 测试与可视化

1. 打开 `test_curriculum.py`，把 `log_dir` 改成你的训练输出目录。
2. 执行：

```bash
python test_curriculum.py
```

测试图包含：

- 俯仰角响应
- 四轮悬架压缩位移
- 四轮主动附加力命令

---

## 5. 本次代码改动说明

### 5.1 `simulink_env_TCP.py`

- 动作空间由 1 维改为 4 维（四轮附加力）
- 观测空间由旧任务维度改为 5 维悬架任务输入
- TCP 收发协议改为 `5xdouble` 状态 + `4xdouble` 动作
- 增加动作到力的映射、幅值限幅、变化率限幅
- 奖励函数改为面向俯仰/悬架/能耗的新定义
- 增加 `set_difficulty()`（课程学习接口）
- 增加 episode 历史输出（time/obs/force）用于测试绘图

### 5.2 `train_curriculum.py`

- 移除旧横向控制任务相关专家注入逻辑
- 统一使用 TCP 悬架环境进行课程训练
- 评估逻辑改为新任务并同步 VecNormalize 统计参数
- 保存阶段模型与 `latest_model` / `latest_vecnormalize`

### 5.3 `test_curriculum.py`

- 切换到 TCP 悬架环境
- 加载新模型与归一化参数
- 绘图从旧 9 状态车辆横向指标改为悬架任务指标

---

## 6. Simulink 侧除 TCP 子系统外还需改什么？

除了更改 TCP 输入输出维度与顺序，还建议至少完成以下改造：

1. **四路力注入点**：将 RL 输出附加力并联叠加到四轮悬架力通道（与原弹簧/阻尼力一致的作用方向）。
2. **单位与符号统一**：确保 Python 发出的 N 与模型内部单位一致，正负号方向统一。
3. **执行器保护**：在 Simulink 侧增加附加力饱和与变化率限制（与 Python 约束一致，防止数值爆振）。
4. **采样时间对齐**：控制更新周期必须与 `ctrl_dt` 一致，避免“动作保持时间”错位。
5. **奖励信号可观测**：确保用于奖励计算的观测量（4轮压缩 + 俯仰角）是同一时刻采样值。
6. **初始条件与工况**：若做课程学习，需把难度参数（`difficulty_level`）接入模型（路况/车速/激励等级等）。
7. **安全联锁**：在极端状态下加入降级策略（如附加力归零或切回被动悬架）。

---

## 7. 已知注意事项

- 旧任务文件 `simulink_env.py` 仍在仓库中，但当前主流程不再使用它。
- 旧 checkpoint 与旧 VecNormalize 统计文件不能直接用于新 5/4 维任务。
- 若出现连接阻塞，请先检查：端口占用、Simulink 是否已启动、TCP 发送顺序是否“先发状态再收动作”。

---

## 8. 快速检查清单

- [ ] Simulink TCP Send: 5 doubles（mm, mm, mm, mm, deg）
- [ ] Simulink TCP Receive: 4 doubles（N, N, N, N）
- [ ] 端口号一致（默认 54321）
- [ ] `ctrl_dt` 与模型离散控制周期一致
- [ ] 附加力注入点、单位、符号都已核对
