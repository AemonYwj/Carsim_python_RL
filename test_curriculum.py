import gym
import os
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecFrameStack
from simulink_env_TCP import SimulinkGymEnv


def main():

    # --- 1. 路径设置 ---
    log_dir = "./logs_curriculum/log_YYYYMMDD_HHMMSS/"
    model_path = os.path.join(log_dir, "latest_model.zip")
    stats_path = os.path.join(log_dir, "latest_vecnormalize.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"未找到模型文件: {model_path}")
    if not os.path.exists(stats_path):
        raise FileNotFoundError(f"未找到归一化统计文件: {stats_path}")

    # --- 2. 创建一模一样的环境结构 ---
    # 必须和训练时保持一致的 Wrappers
    env = DummyVecEnv([
        lambda: SimulinkGymEnv(
            model_name='RLmodel2022b',
            ctrl_dt=0.01,
            stop_time=20.0,
            debug_mode=True,
            force_limit_n=2000.0,
            force_rate_limit_nps=10000.0,
        )
    ])
    env = VecFrameStack(env, n_stack=4)

    # --- 3. 加载归一化参数 (关键步骤！) ---
    # 这一步如果不做，模型表现会非常差，因为输入数据的分布对不上
    env = VecNormalize.load(stats_path, env)
    # 测试时不要更新均值方差，也不要归一化 Reward
    env.training = False
    env.norm_reward = False

    # --- 设置测试过程的难度 ---
    level = 0
    env.env_method('set_difficulty', level)

    # --- 4. 加载模型 ---
    model = SAC.load(model_path)

    # --- 5. 享受成果 ---
    print("开始测试模型...")
    for ep in range(1):
        obs = env.reset()
        print(f" Eval Obs (Norm): {obs}")
        done = np.array([False])
        total_reward = 0.0
        while not bool(done[0]):
            # deterministic=True 关闭随机探索，展示最优策略
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, infos = env.step(action)
            total_reward += float(reward[0])

            # 检查 info 是否包含我们需要的数据
            if 'episode_history' in infos[0]:
                print(" 检测到完整历史数据，准备绘图... ")
                history_data = infos[0]['episode_history']
                plot_simulink_data(history_data)
                break
        print(f"Episode {ep+1}: Reward = {total_reward:.4f}")
    env.close()


def plot_simulink_data(history):
    """
    绘制悬架任务数据
    history: {'time': array, 'obs': array (N, 5), 'force_cmd_n': array (N, 4)}
    """
    t = history['time']
    obs = history['obs']
    forces = history['force_cmd_n']

    # 观测顺序: [sus_FL_mm, sus_FR_mm, sus_RL_mm, sus_RR_mm, pitch_deg]
    sus_fl = obs[:, 0]
    sus_fr = obs[:, 1]
    sus_rl = obs[:, 2]
    sus_rr = obs[:, 3]
    pitch_deg = obs[:, 4]

    # 动作顺序: [force_FL, force_FR, force_RL, force_RR]
    force_fl = forces[:, 0]
    force_fr = forces[:, 1]
    force_rl = forces[:, 2]
    force_rr = forces[:, 3]

    # 开始画图
    plt.style.use('seaborn-whitegrid')
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)

    # 1. 俯仰角
    axes[0].plot(t, pitch_deg, label='Pitch Angle (deg)', color='darkorange')
    axes[0].axhline(0.0, color='red', linestyle='--', alpha=0.5, label='Target=0')
    axes[0].set_ylabel('Pitch (deg)')
    axes[0].set_title('Body Pitch Response')
    axes[0].legend()
    axes[0].grid(True)

    # 2. 四轮悬架压缩位移
    axes[1].plot(t, sus_fl, label='FL', color='tab:blue')
    axes[1].plot(t, sus_fr, label='FR', color='tab:green')
    axes[1].plot(t, sus_rl, label='RL', color='tab:purple')
    axes[1].plot(t, sus_rr, label='RR', color='tab:brown')
    axes[1].set_ylabel('Compression (mm)')
    axes[1].set_title('Suspension Compression (4 Wheels)')
    axes[1].legend(loc='upper right')
    axes[1].grid(True)

    # 3. 四轮主动附加力
    axes[2].plot(t, force_fl, label='FL Force', color='tab:blue')
    axes[2].plot(t, force_fr, label='FR Force', color='tab:green')
    axes[2].plot(t, force_rl, label='RL Force', color='tab:purple')
    axes[2].plot(t, force_rr, label='RR Force', color='tab:brown')
    axes[2].set_ylabel('Force (N)')
    axes[2].set_xlabel('Time (s)')
    axes[2].set_title('Active Suspension Force Commands')
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.show()
    print("✅ 绘图完成")


if __name__ == '__main__':
    main()
