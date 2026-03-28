import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import VecNormalize, VecFrameStack, VecMonitor, DummyVecEnv
import os

from simulink_env_TCP import SimulinkGymEnv

import sys
import time
import io

class Logger(io.TextIOBase):
    def __init__(self, filename='default.log', stream=sys.stdout):
        self.terminal = stream
        self.log = open(filename, 'a', encoding='utf-8')  # 'a' 表示追加模式

    def write(self, message):
        self.terminal.write(message) # 打印到屏幕
        self.log.write(message)      # 写入文件
        self.log.flush()             # 立即存盘，防止程序崩溃时丢失日志
        return len(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def evaluate_model(eval_env, model, n_episodes=3):
    """
    在评估环境上计算平均回报。
    """
    episode_rewards = []

    for _ in range(n_episodes):
        obs = eval_env.reset()
        done = np.array([False])
        ep_reward = 0.0

        while not bool(done[0]):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _ = eval_env.step(action)
            ep_reward += float(reward[0])

        episode_rewards.append(ep_reward)

    return float(np.mean(episode_rewards))


def main():
    # --- 配置（悬架任务）---
    model_name = 'RLmodel2022b'
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_dir = f"./logs_curriculum/log_{timestamp}/"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(log_dir + 'eval/', exist_ok=True)

    # --- 将运行输出保存到带时间戳的文件名 ---- Logger ---
    log_filename = os.path.join(log_dir, f"training_log_{timestamp}.txt")
    sys.stdout = Logger(log_filename, sys.stdout)
    sys.stderr = Logger(log_filename, sys.stderr)
    print(f"日志功能已启动，输出将保存至: {log_filename}")

    # 课程阶段
    STAGES = [
        {'level': 0, 'steps': 50000, 'threshold': 120.0},
        {'level': 1, 'steps': 100000, 'threshold': 140.0},
        {'level': 2, 'steps': 150000, 'threshold': 160.0},
    ]

    env_kwargs = {
        'model_name': model_name,
        'ctrl_dt': 0.01,
        'stop_time': 20.0,
        'debug_mode': True,
        'force_limit_n': 2000.0,
        'force_rate_limit_nps': 10000.0,
    }

    # 训练环境
    env = DummyVecEnv([lambda: SimulinkGymEnv(**env_kwargs)])
    env = VecMonitor(env, log_dir)
    env = VecFrameStack(env, n_stack=4)
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)

    # 评估环境
    def make_eval_env():
        return SimulinkGymEnv(**env_kwargs)

    eval_env = DummyVecEnv([make_eval_env])
    eval_env = VecMonitor(eval_env, log_dir + 'eval/')
    eval_env = VecFrameStack(eval_env, n_stack=4)
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)

    # 初始化模型
    print("✨ 创建新模型（SAC, 4轮主动悬架控制）...")
    model = SAC(
        "MlpPolicy",
        env,
        verbose=1,
        batch_size=512,
        buffer_size=150000,
        learning_rate=3e-4,
        tensorboard_log="./sac_curriculum_tb/",
    )

    for stage_idx, stage in enumerate(STAGES):
        level = stage['level']
        target_steps = stage['steps']
        threshold = stage['threshold']

        print(f"\n\n{'=' * 30}")
        print(f"🚀 进入课程阶段 {stage_idx} (难度 Level {level})")
        print(f"目标步数: {target_steps}, 晋级分数: {threshold}")
        print(f"{'=' * 30}\n")

        env.env_method('set_difficulty', level)
        eval_env.env_method('set_difficulty', level)

        chunk_size = 5000
        eval_interval = 10000
        steps_trained = 0

        while steps_trained < target_steps:
            model.learn(
                total_timesteps=chunk_size,
                reset_num_timesteps=False,
                log_interval=50,
                tb_log_name=f"SAC_{timestamp}",
            )
            steps_trained += chunk_size

            if steps_trained % eval_interval == 0:
                print("🧐 正在评估当前阶段性能...")
                eval_env.obs_rms = env.obs_rms
                eval_env.ret_rms = env.ret_rms

                mean_reward = evaluate_model(eval_env, model, n_episodes=3)
                print(f" 阶段 {stage_idx} 当前平均分: {mean_reward:.2f} (目标: {threshold})")

                if mean_reward > threshold + 50:
                    print("🎉 表现卓越，提前晋级下一阶段！")
                    break

        stage_save_name = os.path.join(log_dir, f"model_stage_{stage_idx}_level{level}")
        model.save(stage_save_name)
        env.save(stage_save_name + "_vecnormalize.pkl")

    model.save(os.path.join(log_dir, "latest_model"))
    env.save(os.path.join(log_dir, "latest_vecnormalize.pkl"))

    print("🏁 所有课程训练完成！")
    env.close()
    eval_env.close()


if __name__ == '__main__':
    main()
