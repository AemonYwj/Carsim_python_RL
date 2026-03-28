import gym
from gym import spaces
import numpy as np
import matlab.engine
import os
import time
import socket
import struct  # 用于打包/解包二进制数据

class SimulinkGymEnv(gym.Env):
    """
    Simulink 模型交互的标准 Gym 环境封装 (TCP/IP 高速版)

    悬架控制任务定义：
    - 观测 (5): [sus_FL_mm, sus_FR_mm, sus_RL_mm, sus_RR_mm, pitch_deg]
    - 动作 (4): 4轮主动附加力归一化指令 [-1, 1]，环境内映射为物理力(N)
    """

    def __init__(
        self,
        model_name='RLmodel2022b',
        ctrl_dt=0.01,
        ts=0.001,
        stop_time=20.0,
        debug_mode=False,
        force_limit_n=2000.0,
        force_rate_limit_nps=10000.0,
        tcp_host='127.0.0.1',
        tcp_port=54321,
    ):

        # 1. 配置参数
        self.model_name = model_name
        self.ts = ts
        self.ctrl_dt = ctrl_dt   # 控制周期
        self.stop_time = stop_time
        self.debug_mode = debug_mode
        self.force_limit_n = float(force_limit_n)
        self.force_rate_limit_nps = float(force_rate_limit_nps)
        self.force_rate_step_limit_n = self.force_rate_limit_nps * self.ctrl_dt
        
        # TCP 配置
        self.host = tcp_host
        self.port = int(tcp_port)  # 确保和 Simulink 里的 TCP Send/Receive 端口一致
        self.conn = None
        self.addr = None

        # 2. 定义动作空间 (Action Space)
        # 动作: 四轮主动附加力归一化指令 [-1, 1]
        self.action_dim = 4
        self.action_space = spaces.Box(low=-1, high=1, shape=(self.action_dim,), dtype=np.float32)
        self.last_action = np.zeros(self.action_dim, dtype=np.float32)
        self.last_force_cmd_n = np.zeros(self.action_dim, dtype=np.float32)

        # 3. 定义观测空间 (Observation Space)
        # 观测: 4轮压缩位移(mm) + 车身俯仰角(deg)
        self.obs_dim = 5
        self.total_recv_dim = self.obs_dim
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)

        # 兼容旧训练脚本中对 state 的读取
        self.state = np.zeros(self.obs_dim, dtype=np.float32)
        self.current_difficulty = 0

        # 运行缓存（用于episode_history）
        self.steps = 0
        self.episode_obs = []
        self.episode_force = []
        self.episode_time = []

        # 4. 启动 TCP Server (Python 作为服务端)
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(1)
        print(f"🚀 TCP Server 启动，监听端口 {self.port}...")

        # 5. 启动 MATLAB Engine (保留用于管理仿真启停)
        if debug_mode:
            print(f"[Process {os.getpid()}] 正在调试模式下连接 MATLAB...")
            names = matlab.engine.find_matlab()
            if names:
                print(f"连接到现有共享 MATLAB: {names[0]}")
                self.eng = matlab.engine.connect_matlab(names[0])
            else:
                print("未找到共享 MATLAB，启动新进程并共享...")
                self.eng = matlab.engine.start_matlab()
                self.eng.eval("matlab.engine.shareEngine", nargout=0)
            self.eng.desktop(nargout=0)
        else:
            print(f"[Process {os.getpid()}] 正在启动独立的 MATLAB Engine...")
            self.eng = matlab.engine.start_matlab()

        # 6. 加载模型
        model_path = os.path.abspath('.')
        self.eng.cd(model_path, nargout=0)
        try:
            self.eng.load_system(self.model_name, nargout=0)
            print(f"[Process {os.getpid()}] Simulink 模型 '{self.model_name}' 加载成功。")
        except Exception as e:
            print(f"[Process {os.getpid()}] 模型加载失败: {e}")

        self.current_pause_time = 0.0

    def set_difficulty(self, level):
        """
        设置难度参数并尽量同步到 MATLAB Workspace（若模型中使用）。
        """
        self.current_difficulty = int(level)
        try:
            self.eng.workspace['difficulty_level'] = float(self.current_difficulty)
        except Exception:
            pass

    def _recv_all(self, n_bytes):
        """
        循环接收直到拿到指定长度，避免 TCP 分片造成短包。
        """
        chunks = []
        remaining = n_bytes
        while remaining > 0:
            packet = self.conn.recv(remaining)
            if not packet:
                return None
            chunks.append(packet)
            remaining -= len(packet)
        return b''.join(chunks)

    def _action_to_force(self, action):
        """
        归一化动作 -> 物理力(N)，并施加幅值/变化率限制。
        """
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.size != self.action_dim:
            raise ValueError(f"期望动作维度 {self.action_dim}，实际收到 {action.size}")

        action = np.clip(action, -1.0, 1.0)
        target_force = action * self.force_limit_n

        delta = target_force - self.last_force_cmd_n
        delta = np.clip(delta, -self.force_rate_step_limit_n, self.force_rate_step_limit_n)
        force_cmd = self.last_force_cmd_n + delta
        force_cmd = np.clip(force_cmd, -self.force_limit_n, self.force_limit_n)

        self.last_action = action.astype(np.float32)
        self.last_force_cmd_n = force_cmd.astype(np.float32)
        return self.last_force_cmd_n.copy()

    def reset(self):
        """
        重置环境：停止仿真 -> 启动仿真 -> 等待 TCP 连接 -> 接收初始观测
        """
        # 1. 停止之前的仿真 (通过 Engine)
        try:
            status = self.eng.get_param(self.model_name, 'SimulationStatus')
            if status != 'stopped':
                self.eng.set_param(self.model_name, 'SimulationCommand', 'stop', nargout=0)
            
            # 关闭旧连接
            if self.conn:
                self.conn.close()
                self.conn = None
        except:
            pass

        # 2. 设置仿真参数 (通过 Engine)
        self.eng.set_param(self.model_name, 'StopTime', str(self.stop_time), nargout=0)

        # 设置通讯速率 -- ctrl_dt
        self.eng.workspace['ctrl_dt'] = float(self.ctrl_dt)
        self.eng.workspace['force_limit_n'] = float(self.force_limit_n)
        self.eng.workspace['force_rate_limit_nps'] = float(self.force_rate_limit_nps)
        self.eng.workspace['difficulty_level'] = float(self.current_difficulty)
        
        # 3. 启动仿真
        self.eng.set_param(self.model_name, 'SimulationCommand', 'start', nargout=0)

        # 4. 阻塞等待 Simulink 连接
        print("⏳ 等待 Simulink 建立 TCP 连接...")
        self.conn, self.addr = self.server_socket.accept()
        print(f"✅ Simulink 已连接: {self.addr}")

        # 5. 接收初始观测值 (S0)
        # Simulink 在第一步会先发状态，再收动作
        obs = self._recv_tcp_data()
        if obs is None:
            obs = np.zeros(self.obs_dim, dtype=np.float32)

        self.steps = 0
        self.state = obs.copy()
        self.last_action = np.zeros(self.action_dim, dtype=np.float32)
        self.last_force_cmd_n = np.zeros(self.action_dim, dtype=np.float32)

        self.episode_obs = [obs.copy()]
        self.episode_force = [self.last_force_cmd_n.copy()]
        self.episode_time = [0.0]

        return obs

    def step(self, action):
        """
        执行一步：发送动作(TCP) -> 接收状态(TCP) -> 计算奖励
        """
        # 1. 处理动作数据
        try:
            force_cmd = self._action_to_force(action)
        except Exception as e:
            print(f"❌ 动作处理失败: {e}")
            return np.zeros(self.obs_dim, dtype=np.float32), -10.0, True, {'error': str(e)}
        
        # 2. 发送动作到 Simulink (TCP Send)
        # 打包为 4 个 double (32字节)，对应 FL/FR/RL/RR
        try:
            msg = struct.pack('<4d', *force_cmd.tolist())
            self.conn.sendall(msg)
        except (BrokenPipeError, ConnectionResetError):
            print("❌ 连接断开 (发送失败)")
            return np.zeros(self.obs_dim, dtype=np.float32), 0.0, True, {}

        # 3. 接收下一帧状态 (TCP Recv - 阻塞等待)
        obs = self._recv_tcp_data()
        
        # 如果返回 None，说明 Simulink 停止了
        if obs is None:
            return np.zeros(self.obs_dim, dtype=np.float32), 0.0, True, {}

        self.state = obs.copy()

        # 4. 计算奖励
        reward = self._calculate_reward(obs, force_cmd)
        
        # 5. 判断结束
        done = False
        self.steps += 1
        
        # 简单的时间判定 (基于步数估算，或者在 obs 里包含 sim_time)
        current_time = self.steps * self.ctrl_dt
        if current_time >= self.stop_time:
            done = True

        self.episode_obs.append(obs.copy())
        self.episode_force.append(force_cmd.copy())
        self.episode_time.append(current_time)

        info = {
            'time': current_time,
            'force_cmd_n': force_cmd.copy(),
            'difficulty_level': self.current_difficulty,
        }

        if done:
            info['episode_history'] = {
                'time': np.asarray(self.episode_time, dtype=np.float32),
                'obs': np.asarray(self.episode_obs, dtype=np.float32),
                'force_cmd_n': np.asarray(self.episode_force, dtype=np.float32),
            }

        return obs, reward, done, info

    def _recv_tcp_data(self):
        """
        底层函数：从 TCP 接收并解包数据
        """
        try:
            # 计算需要接收的字节数: Obs维数 * 8字节
            recv_bytes = 8 * self.total_recv_dim

            data = self._recv_all(recv_bytes)

            if not data:
                # 仿真结束
                return None

            # 解包: 小端序, 5个 double
            all_data = np.array(struct.unpack(f'<{self.total_recv_dim}d', data))

            obs = all_data.astype(np.float32)
            return obs
            
        except Exception as e:
            print(f"接收数据异常: {e}")
            return None

    def _calculate_reward(self, obs, force_cmd_n):
        """
        悬架任务奖励：优先抑制俯仰角，其次抑制悬架压缩，再惩罚控制能耗和力变化率。
        """
        comp_mm = obs[:4]
        pitch_deg = obs[4]

        pitch_norm = pitch_deg / 5.0
        comp_norm = comp_mm / 50.0
        force_norm = force_cmd_n / self.force_limit_n

        # 用本步动作增量近似变化率代价
        if self.force_rate_step_limit_n > 1e-9:
            dforce_norm = np.diff(
                np.vstack([self.episode_force[-1], force_cmd_n]),
                axis=0
            )[0] / self.force_rate_step_limit_n
        else:
            dforce_norm = np.zeros_like(force_cmd_n)

        pitch_penalty = float(pitch_norm * pitch_norm)
        comp_penalty = float(np.mean(comp_norm * comp_norm))
        force_penalty = float(np.mean(force_norm * force_norm))
        smooth_penalty = float(np.mean(dforce_norm * dforce_norm))

        total_penalty = 2.0 * pitch_penalty + 0.8 * comp_penalty + 0.15 * force_penalty + 0.05 * smooth_penalty
        reward = 1.0 - total_penalty
        return float(reward)

    def _get_final_states(self):
        """
        保留原有的 Engine 读取方式，用于 Episode 结束后的数据收集
        """
        try:
            if self.eng.eval("exist('out', 'var')") == 0:
                return None
            full_data = np.array(self.eng.eval("out.obs(:,:)", nargout=1))
            return full_data
        except:
            return None

    def close(self):
        if self.conn:
            self.conn.close()
        if self.server_socket:
            self.server_socket.close()
        try:
            self.eng.set_param(self.model_name, 'SimulationCommand', 'stop', nargout=0)
            self.eng.quit()
        except:
            pass


def main():
    # --- 配置 ---
    model_name_slx = 'RLmodel2022b'

    print("启动 Simulink 环境进行测试...")
    # 注意：这里我们手动实例化环境，方便控制 Render 和窗口
    env = SimulinkGymEnv(model_name_slx, ctrl_dt=0.01, ts=0.0005, stop_time=30.0, debug_mode=True)

    num_test_episodes = 1

    for ep in range(num_test_episodes):
        print(f"=== 测试回合 {ep + 1} ===")
        obs = env.reset()
        
        # 打印初始观测值
        print(
            f"初始观测值: FL(mm):{obs[0]:.4f}, FR(mm):{obs[1]:.4f}, RL(mm):{obs[2]:.4f}, "
            f"RR(mm):{obs[3]:.4f}, Pitch(deg):{obs[4]:.4f}"
        )

        done = False
        total_reward = 0
        step = 0
        action_value = 0.0  

        while not done:
            # deterministic=True 表示使用确定性策略（不加随机噪声），这是测试时的标准做法
            action = np.array([action_value, action_value, action_value, action_value], dtype=np.float32)
            obs, reward, done, info = env.step(action)
            total_reward += reward
            step += 1
            action_value = min(action_value + 0.01, 1.0)  # 示例：每步增加一点动作值

            # 可以在这里打印每一步的信息
            if step % 10 == 0:
                print(f"Step {step}: Action={action.tolist()}, Reward={reward:.4f}, Pitch={obs[4]:.4f} deg")

        print(f"回合结束。总步数: {step}, 总奖励: {total_reward:.4f}")
        time.sleep(1)  # 休息一下方便观察 Simulink 窗口

    print("所有测试完成。")
    env.close()


if __name__ == '__main__':
    main()