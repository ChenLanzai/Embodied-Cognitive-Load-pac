import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert
from scipy.stats import zscore
import networkx as nx
import openpyxl
from openpyxl import load_workbook

class PACNetworkAnalysis:
    def __init__(self, sampling_rate, rest_file_path, exp_file_path, event_windows, experiment_id, use_gpu=True):
        self.sampling_rate = sampling_rate
        self.rest_file_path = rest_file_path
        self.exp_file_path = exp_file_path
        self.event_windows = event_windows
        self.experiment_id = experiment_id  # 如 b_2_1
        self.signal_labels = ['PPG', 'EMG', 'EEG', 'EDA', 'ECG']
        self.num_signals = len(self.signal_labels)
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")

    @staticmethod
    def compute_pac(phase, amplitude):
        amplitude = (amplitude - torch.min(amplitude)) / (torch.max(amplitude) - torch.min(amplitude))  # 归一化振幅
        return torch.abs(torch.mean(amplitude * torch.exp(1j * phase)))

    @staticmethod
    def initialize_pac_matrix(num_signals, device):
        return torch.zeros((num_signals, num_signals), device=device)

    @staticmethod
    def compute_p_values(signal_a, signal_b, num_bootstrap=500):
        null_distribution_pac = []
        # 确保 signal_a 和 signal_b 是 torch.Tensor 类型
        signal_a = torch.tensor(signal_a, device=signal_a.device) if not isinstance(signal_a, torch.Tensor) else signal_a
        signal_b = torch.tensor(signal_b, device=signal_b.device) if not isinstance(signal_b, torch.Tensor) else signal_b

        # 提取 signal_b 的幅度
        hilbert_result_b = PACNetworkAnalysis.hilbert_cuda(signal_b)  # Hilbert 变换
        amplitude_b = torch.abs(hilbert_result_b)  # 提取幅度

        for _ in range(num_bootstrap):
            bootstrap_indices = torch.randint(0, len(signal_a), (len(signal_a),), device=signal_a.device)
            bootstrap_signal_a = signal_a[bootstrap_indices]  # 随机洗牌相位信号

            # 提取 signal_a 的相位
            hilbert_result = PACNetworkAnalysis.hilbert_cuda(bootstrap_signal_a)  # 调用 GPU 版本的 Hilbert 变换
            bootstrap_phase = torch.angle(hilbert_result)  # 提取相位

            # 计算 PAC 值
            null_distribution_pac.append(PACNetworkAnalysis.compute_pac(bootstrap_phase, amplitude_b))

        return torch.tensor(null_distribution_pac, device=signal_a.device)

    @staticmethod
    def hilbert_cuda(signal: torch.Tensor) -> torch.Tensor:
        N = signal.size(-1)
        fft_signal = torch.fft.fft(signal)  # FFT 操作
        h = torch.zeros(N, device=signal.device, dtype=torch.complex64)

        # 创建希尔伯特滤波器
        if N % 2 == 0:  # 偶数长度
            h[0] = h[N // 2] = 1
            h[1:N // 2] = 2
        else:  # 奇数长度
            h[0] = 1
            h[1:(N + 1) // 2] = 2

        # 应用希尔伯特滤波器
        fft_signal = fft_signal * h

        # 逆 FFT
        analytic_signal = torch.fft.ifft(fft_signal)
        return analytic_signal  # 保证返回 torch.Tensor 类型

    @staticmethod
    def plot_pac_matrix(matrix, title, signal_labels):
        matrix = matrix.cpu().numpy()
        plt.figure(figsize=(8, 6))
        plt.imshow(matrix, cmap='Blues', interpolation='none', vmin=0, vmax=1)
        for i in range(len(signal_labels)):
            for j in range(len(signal_labels)):
                text = f"{matrix[i, j]:.2f}" if matrix[i, j] > 0 else "0"
                plt.text(j, i, text, ha='center', va='center', color='black', fontsize=8)
        plt.colorbar(label='PAC Strength')
        plt.title(title)
        plt.xticks(np.arange(len(signal_labels)), signal_labels, rotation=45)
        plt.yticks(np.arange(len(signal_labels)), signal_labels)
        plt.show()

    @staticmethod
    def standardize_signals(signals, device):
        """标准化信号"""
        return [zscore(torch.tensor(signal, device=device).cpu().numpy()) for signal in signals]

    def process_window(self, window_signals, hilbert_cache, pac_matrix, title):
        for j in range(self.num_signals):
            phase_j = torch.angle(hilbert_cache[j])
            for k in range(self.num_signals):
                if j != k:
                    amplitude_k = torch.abs(hilbert_cache[k])
                    pac = self.compute_pac(phase_j, amplitude_k)

                    # 确保窗口信号传入计算函数时为 torch.Tensor 类型
                    null_distribution_pac = self.compute_p_values(torch.tensor(window_signals[j], device=self.device),
                                                                  torch.tensor(window_signals[k], device=self.device))
                    p_value_pac = torch.mean((null_distribution_pac.cuda() >= pac).float())
                    alpha = 0.05
                    num_comparisons = self.num_signals * (self.num_signals - 1)
                    corrected_alpha = alpha / num_comparisons

                    pac_matrix[j, k] = pac if p_value_pac < corrected_alpha else 0
        # self.plot_pac_matrix(pac_matrix, title, self.signal_labels)

    def load_data(self):
        # 读取静息状态数据
        df_rest = pd.read_excel(self.rest_file_path)

        # 读取实验状态数据，处理Sheet1和Sheet2
        try:
            sheet_names = pd.ExcelFile(self.exp_file_path).sheet_names
            sheet1_data = pd.read_excel(self.exp_file_path, sheet_name="Sheet1") if "Sheet1" in sheet_names else None
            sheet2_data = pd.read_excel(self.exp_file_path, sheet_name="Sheet2") if "Sheet2" in sheet_names else None
            sheet3_data = pd.read_excel(self.exp_file_path, sheet_name="Sheet3") if "Sheet3" in sheet_names else None

            # 合并数据，忽略空数据集
            df_exp = pd.concat([df for df in [sheet1_data, sheet2_data, sheet3_data] if df is not None], ignore_index=True)
        except ValueError:
            raise ValueError("实验状态文件格式有误，请检查是否包含 Sheet1 和 Sheet2 工作表！")

        return df_rest, df_exp

    def process_data(self, df_rest, df_exp):
        df_combined = pd.concat([df_rest, df_exp], ignore_index=True)
        # 从解析好的事件窗口中获取当前实验ID的时间窗口
        if self.experiment_id not in self.event_windows:
            raise ValueError(f"Experiment ID {self.experiment_id} not found in event windows.")

        indices = self.event_windows[self.experiment_id]

        # 按时间窗口划分信号数据并处理
        signals = self.standardize_signals(
            [df_combined[col].values for col in self.signal_labels],  # 直接处理 df_combined 中的信号列
            self.device
        )
        pac_matrix = [self.initialize_pac_matrix(self.num_signals, self.device) for _ in
                      range(len(indices))]
        indices = [0] + indices  # 在 indices 的开头插入 0，确保覆盖第 0 行到 indices[0]
        for i in range(len(indices) - 1):
            start_idx, end_idx = indices[i], indices[i + 1]
            window_signals = [signal[start_idx:end_idx] for signal in signals]
            hilbert_cache = [
                self.hilbert_cuda(torch.tensor(signal, device=self.device)) for signal in window_signals
            ]
            self.process_window(window_signals, hilbert_cache, pac_matrix[i],
                                f'PAC Coupling (Experiment {self.experiment_id}, Window {i + 1})')
        # 保存 PAC 矩阵
        torch.save(pac_matrix, f'./b_event_normal_pt/{self.experiment_id}_pac_matrices.pt')  #a_save_event_networks_pt

    def analyze(self):
        # 读取数据
        df_rest, df_exp = self.load_data()
        # 处理数据
        self.process_data(df_rest, df_exp)
        # 保存数据
        # self.save_data()

def read_non_bold_times(file_path, sheet_name='Sheet1', id_column='实验id'):
    """
    读取Excel文件中非加粗字体的时间值。

    :param file_path: Excel文件路径
    :param sheet_name: 工作表名称
    :param id_column: 实验ID所在的列名
    :return: 包含实验ID及其非加粗时间点的字典
    """
    # 加载工作簿和工作表
    wb = load_workbook(file_path, data_only=True)
    sheet = wb[sheet_name]

    # 初始化结果存储
    event_windows = {}

    # 遍历表格的每一行
    for row in sheet.iter_rows():
        # 提取实验ID（假设实验ID在第一个单元格）
        experiment_id = row[0].value
        if not experiment_id or experiment_id == id_column:  # 跳过标题行
            continue

        # 提取当前行非加粗时间
        time_points = []
        for cell in row[1:]:  # 假设时间点从第二列开始
            if cell.value and not cell.font.bold:  # 检查非加粗字体
                time_points.append(cell.value)

        # 将实验ID和对应的非加粗时间存储
        event_windows[experiment_id] = time_points

    return event_windows

def parse_step_file(file_path, sampling_rate=1200, sheet_name='Sheet1'):
    """
    解析事件文件，并仅处理非加粗字体的时间点。

    :param file_path: Excel文件路径
    :param sampling_rate: 信号采样率，默认为1200Hz
    :param sheet_name: 工作表名称
    :return: 包含实验ID及其时间窗口（采样点索引）的字典
    """
    # 获取非加粗时间点
    event_windows = read_non_bold_times(file_path, sheet_name=sheet_name)

    # 将时间点转换为采样点索引
    parsed_windows = {}
    for experiment_id, time_points in event_windows.items():
        indices = [
            int(pd.to_timedelta(str(t)).total_seconds() * sampling_rate) for t in time_points
        ]
        parsed_windows[experiment_id] = indices

    return parsed_windows


def parse_event_file(event_file, sampling_rate=1200):
    """
    解析事件文件，将时间点转换为采样点索引并按实验ID组织。

    :param event_file: 事件文件路径（Excel）
    :param sampling_rate: 信号采样率，默认为1200Hz
    :return: 包含实验ID及其时间窗口的字典
    """
    # 读取事件文件
    df_event = pd.read_excel(event_file)

    # 转换事件时间为采样点索引（采样率为1200Hz）
    event_windows = {}

    # 获取所有步骤列（从第二列开始，假设第一列为实验ID）
    step_columns = [col for col in df_event.columns if '步' in str(col)]  # 找出所有步骤列名

    for _, row in df_event.iterrows():
        experiment_id = row['实验id']
        # 提取每一行的时间点，按步骤列名提取值
        time_points = [row[step] for step in step_columns if not pd.isna(row[step])]

        # 将时间点转换为采样点索引
        indices = [
            int(pd.to_timedelta(str(t)).total_seconds() * sampling_rate) for t in time_points
        ]
        event_windows[experiment_id] = indices

    return event_windows


def generate_experiment_ids(group, exp, start, end, exclude=None):
    """
    生成一系列实验ID，格式为 'b_i_3'，i的范围由start到end，支持排除特定的ID。

    :param start: 起始的实验编号
    :param end: 结束的实验编号
    :param exclude: 需要排除的实验ID列表（默认没有排除）
    :return: 生成的实验ID列表
    """
    # 生成所有实验ID
    experiment_ids = [f'{group}_{i}_{exp}' for i in range(start, end + 1)]

    # 排除指定的实验ID
    if exclude:
        experiment_ids = [eid for eid in experiment_ids if eid not in exclude]
    return experiment_ids


# 示例使用
group = 'b'
exp = 3
start = 6
end = 19
exclude = []# 'b_2_1', 'b_4_1',  'a_9_1',  'a_9_1' 'a_6_3', 'a_7_3', 'a_10_3' 'b_10_2'
experiment_ids = generate_experiment_ids(group, exp, start, end, exclude)
print(experiment_ids)

# 提前解析事件文件
event_file = './data/b_third.xlsx'
event_windows = parse_event_file(event_file)

# 遍历实验ID并依次运行分析
for experiment_id in experiment_ids:
    sampling_rate = 1200  # 信号采样率
    rest_file = f'./data/rest_{experiment_id}_process.xlsx'
    exp_file = f'./data/exp_{experiment_id}_process.xlsx'
    # 没有输出文件，特征另外一个脚本去处理
    # 创建PACNetworkAnalysis实例
    analysis = PACNetworkAnalysis(sampling_rate, rest_file, exp_file, event_windows, experiment_id, use_gpu=True)
    # 运行分析
    print(f"开始分析 {experiment_id} ...")
    analysis.analyze()
    print(f"{experiment_id} 分析完成！")



