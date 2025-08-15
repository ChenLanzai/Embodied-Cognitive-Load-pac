import pandas as pd
from scipy import stats
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def remove_outliers(data, multiplier=1.5):
    """
    使用四分位数法 (IQR) 剔除离群值。

    参数：
    data (array-like): 输入数据
    multiplier (float): IQR 的倍数，默认是 1.5

    返回：
    np.ndarray: 剔除离群值后的数据
    """
    q1 = np.percentile(data, 25)  # 第 1 四分位数
    q3 = np.percentile(data, 75)  # 第 3 四分位数
    iqr = q3 - q1  # 四分位距
    lower_bound = q1 - multiplier * iqr  # 下界
    upper_bound = q3 + multiplier * iqr  # 上界
    return data[(data >= lower_bound) & (data <= upper_bound)]


def read_and_filter_data(file_path, experiment_slice_pattern='exp_slice'):
    """
    读取并筛选实验数据。

    参数：
    file_path (str): 数据文件路径
    experiment_slice_pattern (str): 实验切片的正则匹配模式

    返回：
    pd.DataFrame: 筛选后的数据
    """
    df = pd.read_excel(file_path)
    return df[df['id'].str.contains(experiment_slice_pattern)]


def perform_ttest(first_values, second_values):
    """
    执行Welch's t检验。

    参数：
    first_values (array-like): 第一个样本数据
    second_values (array-like): 第二个样本数据

    返回：
    t_stat (float): t统计量
    p_value (float): p值
    """
    t_stat, p_value = stats.ttest_ind(first_values, second_values, equal_var=False)
    return t_stat, p_value


def perform_mannwhitneyu(first_values, second_values):
    """
    执行Mann-Whitney U检验。

    参数：
    first_values (array-like): 第一个样本数据
    second_values (array-like): 第二个样本数据

    返回：
    u_stat (float): U统计量
    p_value (float): p值
    """
    u_stat, p_value = mannwhitneyu(first_values, second_values, alternative='two-sided')
    return u_stat, p_value


def compute_cohens_d(first_values, second_values):
    """
    计算Cohen's d效应量。

    参数：
    first_values (array-like): 第一个样本数据
    second_values (array-like): 第二个样本数据

    返回：
    cohens_d (float): Cohen's d效应量
    """
    pooled_std = np.sqrt(((len(first_values) - 1) * first_values.std() ** 2 +
                          (len(second_values) - 1) * second_values.std() ** 2) /
                         (len(first_values) + len(second_values) - 2))
    cohens_d = (first_values.mean() - second_values.mean()) / pooled_std
    return cohens_d


def plot_boxplot(first_values, second_values, feature_name, p_value, cohens_d, label1, label2):
    """
    绘制箱型图并在显著时添加括号连线标注。

    参数：
    first_values (array-like): 第一个样本数据
    second_values (array-like): 第二个样本数据
    feature_name (str): 特征名称
    p_value(float): t检验的 p 值
    cohens_d (float): 效应量大小
    label1 (str): 第一个样本的标签
    label2 (str): 第二个样本的标签
    """
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=[first_values, second_values], palette=['lightblue', 'lightpink'], width=0.7)
    plt.xticks([0, 1], [label1, label2])
    plt.title(f'Comparison of {feature_name}')
    plt.ylabel(feature_name)

    # 如果 p 值小于 0.05，添加显著性标注
    if p_value < 0.05:
        # 获取数据范围，用于计算标注位置
        max_y = max(max(first_values), max(second_values))
        step = (max_y - min(min(first_values), min(second_values))) * 0.1
        bracket_height = max_y + step  # 连线起点的高度
        text_height = bracket_height + step * 0.4  # 标注文本的高度

        # 添加括号样式的显著性连线
        plt.plot([0, 0, 1, 1], [bracket_height, bracket_height + step * 0.3, bracket_height + step * 0.3, bracket_height],
                 color='black', lw=1)  # 绘制括号
        # 添加显著性标注文本
        plt.text(0.5, text_height, f"p<0.05)",
                 horizontalalignment='center', fontsize=12, color='black')

    plt.tight_layout()
    plt.show()


def plot_boxplot_paper(first_exp_features, second_exp_features,  results_df, label1, label2,  title):
    sns.set(style="ticks")  # 设置样式

    features = [
        # 'average_weight',
        # 'total_weight',
        # 'weighted_network_density',
        # 'transitivity',
        'average_shortest_path_length',
        # 'global_efficiency'
        # 添加其他特征...
    ]

    n_features = len(features)

    # 根据特征数量动态确定布局
    if n_features == 1:
        rows, cols = 1, 1
    elif n_features == 2:
        rows, cols = 1, 2
    elif n_features == 3:
        rows, cols = 1, 3
    elif n_features == 4:
        rows, cols = 2, 2
    else:  # 5个及以上特征用2行3列
        rows, cols = 2, 3

    # 创建子图网格
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 5))
    if rows == 1 or cols == 1:  # 确保axes总为二维数组
        axes = np.array(axes).reshape(rows, cols)
    # 新增：设置总标题
    plt.suptitle(title, fontsize=16)
    # 展平axes以便遍历
    flat_axes = axes.flatten()

    for idx, feature in enumerate(features):
        ax = flat_axes[idx]
        data = [
            first_exp_features[feature].values,
            second_exp_features[feature].values
        ]

        # 绘制箱型图
        sns.boxplot(data=data, palette="Set3", ax=ax)
        ax.set_title(feature, fontsize=14)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([label1, label2], fontsize=12)
        ax.grid(False)

        # 获取统计结果
        p_value = results_df.loc[results_df['feature'] == feature, 'p_value'].values[0]

        # 动态计算标注高度
        combined_data = np.concatenate(data)
        max_y = np.max(combined_data)
        min_y = np.min(combined_data)
        step = (max_y - min_y) * 0.1
        current_height = max_y + step

        # 定义标注函数
        def add_bracket(start, end):
            nonlocal current_height
            bracket_height = current_height + step * 0.3
            # 绘制竖线
            ax.plot([start, start], [current_height, bracket_height], color='black', lw=1)
            ax.plot([end, end], [current_height, bracket_height], color='black', lw=1)
            # 绘制横线
            ax.plot([start, end], [bracket_height, bracket_height], color='black', lw=1)
            # 添加标注文本
            ax.text((start + end) / 2, bracket_height + step * 0.1, "p<0.05",
                    ha='center', va='bottom', fontsize=12)
            current_height += step * 1.5  # 更新高度

        # 根据p值添加标注
        if p_value < 0.05:
            add_bracket(0, 1)

    # 隐藏多余子图
    for idx in range(n_features, len(flat_axes)):
        flat_axes[idx].axis('off')

    plt.tight_layout()
    plt.show()


def plot_boxplot_third(first_exp_features, second_exp_features, third_exp_features, results_df, label1, label2, label3):
    # 设置绘图样式
    sns.set(style="ticks")  # 去除网格线

    # 遍历每个特征，单独绘制每个特征的箱型图
    for feature in features_to_compare:
        # 获取当前特征的数据，并剔除离群值
        first_values = remove_outliers(first_exp_features[feature].dropna().values)
        second_values = remove_outliers(second_exp_features[feature].dropna().values)
        third_values = remove_outliers(third_exp_features[feature].dropna().values)

        data = [
            first_values,  # 实验一
            second_values,  # 实验二
            third_values  # 实验三
        ]

        # 获取当前特征对应的 p 值和效应量
        p_value_1_2 = results_df.loc[results_df['feature'] == feature, 'p_value_1_2'].values[0]
        p_value_1_3 = results_df.loc[results_df['feature'] == feature, 'p_value_1_3'].values[0]
        p_value_2_3 = results_df.loc[results_df['feature'] == feature, 'p_value_2_3'].values[0]

        cohens_d_1_2 = results_df.loc[results_df['feature'] == feature, 'cohens_d_1_2'].values[0]
        cohens_d_1_3 = results_df.loc[results_df['feature'] == feature, 'cohens_d_1_3'].values[0]
        cohens_d_2_3 = results_df.loc[results_df['feature'] == feature, 'cohens_d_2_3'].values[0]

        # 创建一个新的图形
        plt.figure(figsize=(8, 6))
        # 绘制箱型图
        sns.boxplot(data=data, palette="Set3")
        # 设置标题
        plt.title(f"{feature}", fontsize=14)
        # 设置x轴标签
        plt.xticks([0, 1, 2], [label1, label2, label3], fontsize=12)
        # 去除网格线
        plt.grid(False)

        # 判断 p 值是否显著，并添加括号连线标注
        max_y = max(np.concatenate(data))  # 获取y轴最大值，用于设置标注位置
        step = (max_y - min(np.concatenate(data))) * 0.1  # 动态高度间距
        current_height = max_y + step  # 初始连线高度

        def add_bracket(start, end):
            """在两组箱型图之间添加括号连线和显著性标注"""
            nonlocal current_height  # 动态调整标注高度
            # 计算连线起点和终点的横坐标
            x = [start, start, end, end]
            # 连线起点和终点的纵坐标
            y = [current_height, current_height + step * 0.3, current_height + step * 0.3, current_height]
            # 画竖线和横线
            plt.plot(x[:2], y[:2], color='black', lw=1)  # 左竖线
            plt.plot(x[2:], y[2:], color='black', lw=1)  # 右竖线
            plt.plot([start, end], [current_height + step * 0.3] * 2, color='black', lw=1)  # 横线
            # 添加标注文本
            plt.text((start + end) / 2, current_height + step * 0.4, f"p<0.05",
                     horizontalalignment='center', fontsize=12, color='black')
            # 更新高度，避免标注重叠
            current_height += step * 1
            # 检查显著性并添加括号连线

        if p_value_1_2 < 0.05:  # 若是，则调用add_bracket函数
            add_bracket(0, 1)
        if p_value_1_3 < 0.05:
            add_bracket(0, 2)
        if p_value_2_3 < 0.05:
            add_bracket(1, 2)

        # 显示图形
        plt.tight_layout()
        plt.show()


def plot_boxplot_third_paper(first_exp_features, second_exp_features, third_exp_features, results_df, label1, label2, label3, title):
    sns.set(style="ticks")  # 设置样式

    features = [
        'average_weight',
        # 'total_weight',
        # 'weighted_network_density',
        # 'transitivity',
        'average_shortest_path_length',
        # 'global_efficiency'
        # 添加其他特征...
    ]

    n_features = len(features)

    # 根据特征数量动态确定布局
    if n_features == 1:
        rows, cols = 1, 1
    elif n_features == 2:
        rows, cols = 1, 2
    elif n_features == 3:
        rows, cols = 1, 3
    elif n_features == 4:
        rows, cols = 2, 2
    else:  # 5个及以上特征用2行3列
        rows, cols = 2, 3

    # 创建子图网格
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 5))
    if rows == 1 or cols == 1:  # 确保axes总为二维数组
        axes = np.array(axes).reshape(rows, cols)
    # 新增：设置总标题
    plt.suptitle(title, fontsize=16, fontfamily="Arial")
    # 展平axes以便遍历
    flat_axes = axes.flatten()

    for idx, feature in enumerate(features):
        ax = flat_axes[idx]
        # data = [
        #     first_exp_features[feature].values,
        #     second_exp_features[feature].values,
        #     third_exp_features[feature].values
        # ]
        first_values = remove_outliers(first_exp_features[feature].dropna().values)
        second_values = remove_outliers(second_exp_features[feature].dropna().values)
        third_values = remove_outliers(third_exp_features[feature].dropna().values)

        data = [
            first_values,  # 实验一
            second_values,  # 实验二
            third_values  # 实验三
        ]

        # 绘制箱型图
        sns.boxplot(data=data, palette="Set3", ax=ax)
        ax.set_title(feature, fontsize=14, fontfamily="Arial")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([label1, label2, label3], fontsize=12, fontfamily="Arial")
        ax.grid(False)

        # 获取统计结果
        p_value_1_2 = results_df.loc[results_df['feature'] == feature, 'p_value_1_2'].values[0]
        p_value_1_3 = results_df.loc[results_df['feature'] == feature, 'p_value_1_3'].values[0]
        p_value_2_3 = results_df.loc[results_df['feature'] == feature, 'p_value_2_3'].values[0]

        # 动态计算标注高度
        combined_data = np.concatenate(data)
        max_y = np.max(combined_data)
        min_y = np.min(combined_data)
        step = (max_y - min_y) * 0.1
        current_height = max_y + step

        # 定义标注函数
        def add_bracket(start, end):
            nonlocal current_height
            bracket_height = current_height + step * 0.3
            # 绘制竖线
            ax.plot([start, start], [current_height, bracket_height], color='black', lw=1)
            ax.plot([end, end], [current_height, bracket_height], color='black', lw=1)
            # 绘制横线
            ax.plot([start, end], [bracket_height, bracket_height], color='black', lw=1)
            # # 添加标注文本
            # ax.text((start + end) / 2, bracket_height + step * 0.1, "p<0.05",
            #         ha='center', va='bottom', fontsize=12)
            current_height += step * 1.5  # 更新高度

        # 根据p值添加标注
        if p_value_1_2 < 0.05:
            add_bracket(0, 1)
        if p_value_1_3 < 0.05:
            add_bracket(0, 2)
        if p_value_2_3 < 0.05:
            add_bracket(1, 2)

    # 隐藏多余子图
    for idx in range(n_features, len(flat_axes)):
        flat_axes[idx].axis('off')

    plt.tight_layout()
    plt.show()


def adjust_pvalues(p_values):
    """
    对p值进行多重检验校正。

    参数：
    p_values (list): 待校正的p值列表

    返回：
    p_corrected (list): 校正后的p值
    """
    _, p_corrected, _, _ = multipletests(p_values, method='fdr_bh')
    return p_corrected


def analyze_feature_comparison_between_groups(first_exp_features, second_exp_features, features_to_compare, lable1, lable2, between_output_file=None):
    """
    分析两个实验（低难度和高难度）下的网络特征差异。

    参数：
    first_exp_features (pd.DataFrame): 第一个实验（低难度）数据
    second_exp_features (pd.DataFrame): 第二个实验（高难度）数据
    features_to_compare (list): 需要比较的特征列表

    返回：
    results_df (pd.DataFrame): 分析结果数据框
    """
    results = {}
    for feature in features_to_compare:
        first_values = first_exp_features[feature].values
        second_values = second_exp_features[feature].values

        # 移除离群点
        first_values = remove_outliers(first_values)
        second_values = remove_outliers(second_values)

        # 计算标准差
        first_std = np.std(first_values)
        second_std = np.std(second_values)

        # 打印出标准差值
        print(f"{feature}: first_std = {first_std}, second_std = {second_std}")

        # 如果标准差接近零，打印警告信息
        if first_std < 1e-5 or second_std < 1e-5:
            print(f"Warning: {feature} has very small standard deviation (near zero).")

        # 1. Welch's t 检验
        t_stat, p_value = perform_ttest(first_values, second_values)
        results[feature] = {'t_statistic': t_stat, 'p_value': p_value}

        # 2. Cohen's d 效应量
        cohens_d = compute_cohens_d(first_values, second_values)
        results[feature]['cohens_d'] = cohens_d

        # 绘制箱型图
        plot_boxplot(first_values, second_values, feature, p_value, cohens_d, lable1, lable2)

    # 结果汇总
    for i, feature in enumerate(features_to_compare):
        results[feature]['significant'] = {
            't_test': results[feature]['p_value'] < 0.05
        }

    # 格式化结果输出
    results_df = pd.DataFrame(results).T
    results_df['significant'] = results_df.apply(
        lambda row: '显著' if row['significant']['t_test'] else '不显著', axis=1
    )
    results_df['effect_size'] = results_df['cohens_d'].apply(
        lambda x: '小效应' if abs(x) <= 0.2 else ('中效应' if abs(x) <= 0.5 else '大效应')
    )
    results_df = results_df[['significant', 't_statistic', 'p_value', 'cohens_d', 'effect_size']]

    # 添加特征名称列
    results_df['feature'] = features_to_compare
    # # 将结果保存到 Excel 文件中
    # results_df.to_excel(between_output_file, index=False)
    return results_df


def analyze_feature_comparison_internal_group(first_exp_features, second_exp_features, third_exp_features, features_to_compare, internal_output_file=None):
    """
    分析三个实验组之间的网络特征差异。
    参数：
    first_exp_features (pd.DataFrame): 第一个实验数据
    second_exp_features (pd.DataFrame): 第二个实验数据
    third_exp_features (pd.DataFrame): 第三个实验数据
    features_to_compare (list): 需要比较的特征列表

    返回：
    results_df (pd.DataFrame): 分析结果数据框
    """
    results = {}

    for feature in features_to_compare:
        first_values = first_exp_features[feature].values
        second_values = second_exp_features[feature].values
        third_values = third_exp_features[feature].values

        # 移除离群点
        first_values = remove_outliers(first_values)
        second_values = remove_outliers(second_values)
        third_values = remove_outliers(third_values)

        # 计算标准差
        first_std = np.std(first_values)
        second_std = np.std(second_values)
        third_std = np.std(third_values)

        # 打印出标准差值
        print(f"{feature}: first_std = {first_std}, second_std = {second_std}, third_std = {third_std}")

        # 如果标准差接近零，打印警告信息
        if first_std < 1e-5 or second_std < 1e-5 or third_std < 1e-5:
            print(f"Warning: {feature} has very small standard deviation (near zero).")

        # 1. Welch's t 检验 (第一组与第二组)
        t_stat_1_2, p_value_1_2 = perform_ttest(first_values, second_values)
        t_stat_1_3, p_value_1_3 = perform_ttest(first_values, third_values)
        t_stat_2_3, p_value_2_3 = perform_ttest(second_values, third_values)

        # Cohen's d 效应量
        cohens_d_1_2 = compute_cohens_d(first_values, second_values)
        cohens_d_1_3 = compute_cohens_d(first_values, third_values)
        cohens_d_2_3 = compute_cohens_d(second_values, third_values)

        # 收集所有 p 值
        p_values = [p_value_1_2, p_value_1_3, p_value_2_3]
        p_corrected = adjust_pvalues(p_values)

        results[feature] = {
            't_stat_1_2': t_stat_1_2, 'p_value_1_2': p_corrected[0],
            't_stat_1_3': t_stat_1_3, 'p_value_1_3': p_corrected[1],
            't_stat_2_3': t_stat_2_3, 'p_value_2_3': p_corrected[2],
            'cohens_d_1_2': cohens_d_1_2, 'cohens_d_1_3': cohens_d_1_3, 'cohens_d_2_3': cohens_d_2_3
        }

    for i, feature in enumerate(features_to_compare):
        # 存储每组之间是否显著
        results[feature]['significant'] = {
            't_test_1_2': results[feature]['p_value_1_2'] < 0.05,
            't_test_1_3': results[feature]['p_value_1_3'] < 0.05,
            't_test_2_3': results[feature]['p_value_2_3'] < 0.05
        }

    # 格式化结果输出
    results_df = pd.DataFrame(results).T
    # 评估效应量大小
    results_df['effect_size_label_1_2'] = results_df.apply(
        lambda row: '小效应' if abs(row['cohens_d_1_2']) <= 0.2 else
                      ('中效应' if abs(row['cohens_d_1_2']) <= 0.5 else '大效应'),
        axis=1
    )

    results_df['effect_size_label_1_3'] = results_df.apply(
        lambda row: '小效应' if abs(row['cohens_d_1_3']) <= 0.2 else
                      ('中效应' if abs(row['cohens_d_1_3']) <= 0.5 else '大效应'),
        axis=1
    )

    results_df['effect_size_label_2_3'] = results_df.apply(
        lambda row: '小效应' if abs(row['cohens_d_2_3']) <= 0.2 else
                      ('中效应' if abs(row['cohens_d_2_3']) <= 0.5 else '大效应'),
        axis=1
    )

    # 对显著性进行标签化：为每一对样本之间的比较添加标签
    results_df['significant_label_1_2'] = results_df.apply(
        lambda row: '显著' if row['significant']['t_test_1_2'] else '不显著', axis=1
    )

    results_df['significant_label_1_3'] = results_df.apply(
        lambda row: '显著' if row['significant']['t_test_1_3'] else '不显著', axis=1
    )

    results_df['significant_label_2_3'] = results_df.apply(
        lambda row: '显著' if row['significant']['t_test_2_3'] else '不显著', axis=1
    )

    # 只保留需要的列
    results_df = results_df[[
                              't_stat_1_2', 'p_value_1_2',
                              't_stat_1_3', 'p_value_1_3',
                              't_stat_2_3', 'p_value_2_3',
                              'significant_label_1_2',
                              'significant_label_1_3',
                              'significant_label_2_3',
                              'cohens_d_1_2', 
                              'cohens_d_1_3', 
                              'cohens_d_2_3', 
                              'effect_size_label_1_2',
                              'effect_size_label_1_3',
                              'effect_size_label_2_3']]  # 保留效应量标签

    # 添加特征名称列
    results_df['feature'] = features_to_compare
    # # 将结果保存到 Excel 文件中
    # results_df.to_excel(internal_output_file, index=False)
    return results_df

# 主程序
if __name__ == "__main__":
    file_path = './no_normal_outcomes_new/a1_event_features_new.xlsx'  #
    first_exp_features = pd.read_excel(file_path, engine='openpyxl')  # 指定 openpyxl 引擎读取
    file_path = './no_normal_outcomes_new/a2_event_features_new.xlsx'
    second_exp_features = pd.read_excel(file_path, engine='openpyxl')  # 指定 openpyxl 引擎读取
    file_path = './no_normal_outcomes_new/a3_event_features_new.xlsx'
    third_exp_features = pd.read_excel(file_path, engine='openpyxl')  # 指定 openpyxl 引擎读取

    # 需要比较的特征
    features_to_compare = [
        'network_density',
        'average_weight',
        'total_weight',
        'weighted_network_density',
        'average_clustering',
        'transitivity',
        'average_shortest_path_length',
        'global_efficiency',
        'degree_assortativity_coefficient',
        # 'global_reaching_centrality'  ## 其权重有物理含义，为路径
    ]

    lable1 = 'free_exp_1'
    lable2 = 'free_exp_2'
    lable3 = 'free_exp_3'
    internal_output_file = 'control_exp_no_normal_1_2_3.xlsx'
    between_output_file = 'free_control_exp_no_normal_1.xlsx'

    # 执行组内对比分析
    results_df = analyze_feature_comparison_internal_group(first_exp_features, second_exp_features, third_exp_features, features_to_compare, internal_output_file)
    # # 输出结果
    # print(results_df)
    # # 调用绘图函数
    # plot_boxplot_third(first_exp_features, second_exp_features, third_exp_features, results_df, lable1, lable2, lable3)

    # # 执行组间对比分析
    # results_between_groups = analyze_feature_comparison_between_groups(first_exp_features, second_exp_features, features_to_compare, lable1, lable2, between_output_file)
    #
    # # 绘制paper中的图
    # #
    # # Intragroup analysis for free  simulated examination
    # # Intergroup analysis for expirement 1
    title = 'Intragroup analysis for free exploration group'
    plot_boxplot_third_paper(first_exp_features, second_exp_features, third_exp_features, results_df, lable1, lable2, lable3, title)
    # plot_boxplot_paper(first_exp_features, second_exp_features,  results_between_groups, lable1, lable2, title)



