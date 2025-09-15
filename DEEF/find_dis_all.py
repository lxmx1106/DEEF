import os
import json
import math
from collections import defaultdict
import numpy as np

def calculate_distance(p1, p2):
    """计算两个点之间的欧氏距离"""
    x1, y1 = p1
    x2, y2 = p2
    return math.sqrt((x1 - x2)**2 + (y1 - y2)**2)
#两个点的余弦值
def calculate_angle_cos(p1, p2):
    """计算两个点之间的角度余弦值"""
    x1, y1 = p1
    x2, y2 = p2
    dot_product = (x1 * x2) + (y1 * y2)
    mag1 = math.sqrt(x1 ** 2 + y1 ** 2)
    mag2 = math.sqrt(x2 ** 2 + y2 ** 2)
    return dot_product / (mag1 * mag2)

# 三个点的余弦值
def calculate_angle_cos_triplet(p1, p_center, p2):
    """计算以 p_center 为顶点的角 <p1, p_center, p2> 的余弦值。"""
    p1 = np.array(p1)
    p_center = np.array(p_center)
    p2 = np.array(p2)
    v1 = p1 - p_center
    v2 = p2 - p_center
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return None
    cos_angle = np.dot(v1, v2) / (norm_v1 * norm_v2)
    return cos_angle
def process_files(folder_path):
    """处理指定文件夹下的所有JSON文件,计算所有点对之间的均值方差"""
    distances = defaultdict(list)
    angles_cos = defaultdict(list)
    kps_scaled = defaultdict(list)
    angles_cos_triplets = {}#用来存三元组角度

    for filename in os.listdir(folder_path):
        if filename.endswith(".json"):
            file_path = os.path.join(folder_path, filename)
            with open(file_path, "r") as f:
                data = json.load(f)
                kps = data["kps"]
                # image_width, image_height 未被使用，但按要求保留
                image_width = data["image_width"]
                image_height = data["image_height"]
                bndbox = data["bndbox"]

                # 将bndbox缩放到[0, 0, 256, 256] (逻辑不变)
                x01, y01, x02, y02 = bndbox
                width, height = x02 - x01, y02 - y01
                # 防止除以零
                scale_x = 256 / width if width > 0 else 0
                scale_y = 256 / height if height > 0 else 0

                # --- 核心修改部分开始 ---

                # 1. 预处理：一次性缩放所有存在的关键点
                #    这极大地提高了效率，并简化了后续循环
                scaled_points = {}
                for i in range(30):
                    p = kps.get(str(i), None)
                    if p is not None:
                        x, y = p
                        x_scaled = (x - x01) * scale_x
                        y_scaled = (y - y01) * scale_y
                        scaled_points[i] = (x_scaled, y_scaled)
                        # 兼容原始的 kps_scaled[i].append(...) 逻辑
                        kps_scaled[i].append((x_scaled, y_scaled))

                # 2. 重构循环以遍历三元组 (i, j, k)
                #    并在此循环中完成所有距离和角度的计算
                #    将存在的点索引存入列表，以避免遍历不存在的点
                existing_indices = sorted(scaled_points.keys())
                num_indices = len(existing_indices)

                for idx_i in range(num_indices):
                    for idx_j in range(idx_i + 1, num_indices):
                        for idx_k in range(idx_j + 1, num_indices):
                            # 获取真实的原始索引
                            i = existing_indices[idx_i]
                            j = existing_indices[idx_j]
                            k = existing_indices[idx_k]

                            # 获取预先计算好的缩放后坐标
                            p_i = scaled_points[i]
                            p_j = scaled_points[j]
                            p_k = scaled_points[k]

                            # --- 新增的逻辑：计算任意三点角度 ---
                            # 计算以 p_j 为顶点的角 <p_i, p_j, p_k> 的余弦值
                            cos_val = calculate_angle_cos_triplet(p_i, p_j, p_k)
                            if cos_val is not None:
                                triplet_key = (i, j, k)
                                if triplet_key not in angles_cos_triplets:
                                    angles_cos_triplets[triplet_key] = []
                                angles_cos_triplets[triplet_key].append(cos_val)

                # 3. 为了兼容原始代码，单独的循环来计算 distances 和 angles_cos
                #    注意：这部分现在是基于预计算的 scaled_points，更高效
                for idx_i in range(num_indices):
                    for idx_j in range(idx_i + 1, num_indices):
                        i = existing_indices[idx_i]
                        j = existing_indices[idx_j]

                        p_i = scaled_points[i]
                        p_j = scaled_points[j]

                        # 填充原始的 distances 结构
                        distances[i, j].append(calculate_distance(p_i, p_j))

                        # 填充原始的 angles_cos 结构 (两点与原点夹角)
                        # 这里的 calculate_angle_cos 需要是接收两个点的版本
                        angles_cos[i, j].append(calculate_angle_cos(p_i, p_j))


    # 计算每个点对之间的距离和角度余弦值的统计指标
    for (i, j), dists in distances.items():
        dist_sum = sum(dists)
        dist_mean = dist_sum / len(dists)
        dist_var = sum((d - dist_mean) ** 2 for d in dists) / len(dists)
        if ((math.sqrt(dist_var)/dist_mean) < 0.10 and len(dists) > 20):
            #print(f"Distance between point {i} and {j}: sum={dist_sum:.2f}, mean={dist_mean:.2f}, var={dist_var:.2f},len  = {len(dists)}")
            print(f"dist[{i}, {j}]: mean = {dist_mean:.2f}, var = {dist_var:.2f}, len  = {len(dists)}")

    # --- 超参数定义 (放在代码开头，方便调整) ---

    # 核心筛选标准
    MAX_VARIANCE = 0.01  # 方差必须小于这个值 (衡量整体离散度)
    MIN_ABSOLUTE_MEAN = 0.4  # 均值绝对值必须大于这个值 (确保特征明确)

    # 鲁棒性增强标准
    MAX_IQR = 0.08  # 四分位距必须小于这个值 (衡量核心数据集中度)
    # 或者，你可以选择使用 MedianAD
    # MAX_MEDIAN_AD = 0.05
    stable_relations = {}
    # 其他标准
    MIN_SAMPLES_COUNT = 30  # 样本量必须足够
    for triplet_key, angle_cos_values in angles_cos_triplets.items():

        # 首先，确保有足够的样本进行统计
        if len(angle_cos_values) < MIN_SAMPLES_COUNT:
            continue  # 跳过样本量不足的关系

        # 将列表转换为numpy数组，以进行高效的向量化计算
        data_array = np.array(angle_cos_values)

        # --- 1. 计算核心统计量 ---
        angle_var = np.var(data_array)
        angle_cos_mean = np.mean(data_array)

        # --- 2. 计算鲁棒的离散度统计量 ---

        # 方法A: 计算四分位距 (IQR) - 推荐，更常用
        q75, q25 = np.percentile(data_array, [75, 25])
        iqr = q75 - q25

        # 方法B: 计算中位数绝对离差 (MedianAD) - 如果你怀疑数据中有非常极端的异常值
        median_val = np.median(data_array)
        median_ad = np.median(np.abs(data_array - median_val))

        # --- 3. 构建组合的 if 条件进行判断 ---

        # 条件1: 核心判断 (方差小 + 均值有意义)
        passes_core_check = (angle_var < MAX_VARIANCE and
                             abs(angle_cos_mean) > MIN_ABSOLUTE_MEAN)

        # 条件2: 鲁棒性判断 (IQR小)
        passes_robust_check_iqr = (iqr < MAX_IQR)

        # 或者使用 MedianAD
        # passes_robust_check_median_ad = (median_ad < MAX_MEDIAN_AD)

        # --- 最终判断：所有条件必须同时满足 ---
        if passes_core_check and passes_robust_check_iqr:
            # 如果通过了所有检查，就认为这是一个高度稳定的关系
            i, j, k = triplet_key

            print(
                f"STABLE (Variance+IQR): Angle <{i},{j},{k}> | mean={angle_cos_mean:.2f}, var={angle_var:.4f}, iqr={iqr:.4f}, len={len(data_array)}")

            # 将结果存入字典，方便后续使用
            stable_relations[triplet_key] = {
                'mean': angle_cos_mean,
                'var': angle_var,
                'iqr': iqr,
                'len': len(data_array)
            }


# 处理指定路径下的所有JSON文件
root_path = "path/to/SPair-71k/ImageAnnotation/"
process_files(root_path)