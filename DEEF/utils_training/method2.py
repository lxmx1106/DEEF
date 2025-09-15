import os
import json
import math
import time
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Arc
import matplotlib.cm as cm
import matplotlib.colors as colors
import cv2  # 用于创建和读取图片
from itertools import combinations  # 导入组合工具
from matplotlib.lines import Line2D  # 用于创建自定义图例


# ==============================================================================
# 辅助函数 (保持不变)
# ==============================================================================
def calculate_distance(p1, p2):
    """计算两个点之间的欧氏距离"""
    x1, y1 = p1
    x2, y2 = p2
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def calculate_angle_vector(p1, p_center, p2):
    """计算以 p_center 为顶点的角 <p1, p_center, p2> 对应的二维单位向量 (cosθ, sinθ)。"""
    p1 = np.array(p1)
    p_center = np.array(p_center)
    p2 = np.array(p2)
    v1 = p1 - p_center
    v2 = p2 - p_center
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return None, None
    cos_theta = np.dot(v1, v2) / (norm_v1 * norm_v2)
    cross_z = v1[0] * v2[1] - v1[1] * v2[0]
    sin_theta = abs(cross_z / (norm_v1 * norm_v2))  # 保证角度在[0,180]
    return cos_theta, sin_theta


# ==============================================================================
# 主要处理函数
# ==============================================================================
def process_files(folder_path, DISTANCE_CV_THRESHOLD, ANGLE_STABILITY_L_THRESHOLD):
    """处理文件夹下的所有JSON文件,计算所有点对之间的均值方差"""
    distances_data = defaultdict(list)
    angle_vectors_triplets = defaultdict(list)
    point_coordinates = defaultdict(list)
    #print("阶段1：正在从所有文件中收集几何数据...")
    for filename in os.listdir(folder_path):
        if filename.endswith(".json"):
            file_path = os.path.join(folder_path, filename)
            with open(file_path, "r") as f:
                data = json.load(f)
                kps = data["kps"]
                bndbox = data["bndbox"]
                x01, y01, x02, y02 = bndbox
                width, height = x02 - x01, y02 - y01
                scale_x = 256 / width if width > 0 else 0
                scale_y = 256 / height if height > 0 else 0
                scaled_points = {}
                for i in range(30):
                    p = kps.get(str(i), None)
                    if p is not None:
                        x, y = p
                        x_scaled = (x - x01) * scale_x
                        y_scaled = (y - y01) * scale_y
                        scaled_points[i] = (x_scaled, y_scaled)
                        point_coordinates[i].append((x_scaled, y_scaled))
                existing_indices = sorted(scaled_points.keys())
                num_indices = len(existing_indices)

                for idx_i in range(num_indices):
                    for idx_j in range(idx_i + 1, num_indices):
                        i, j = existing_indices[idx_i], existing_indices[idx_j]
                        dist = calculate_distance(scaled_points[i], scaled_points[j])
                        distances_data[tuple(sorted((i, j)))].append(dist)
                # 计算角度，遍历所有可能的中间点方法
                for j in range(len(existing_indices)):
                    mid_idx = existing_indices[j]
                    p_j = scaled_points[mid_idx]
                    # 直接生成左右点集（使用切片和索引）
                    for i in existing_indices[:j]:
                        for k in existing_indices[j + 1:]:
                            cos_val, sin_val = calculate_angle_vector(scaled_points[i], p_j, scaled_points[k])
                            if cos_val is not None:
                                angle_vectors_triplets[(i, mid_idx, k)].append((cos_val, sin_val))
    #print(f"数据收集完成。")

    # --- 统计分析与筛选 ---
    MIN_SAMPLES_COUNT = 20  # 符合要求的最小个数
    # DISTANCE_CV_THRESHOLD = 0.10        #距离稳定阈值
    # ANGLE_STABILITY_L_THRESHOLD = 0.99  #角度稳定阈值

    #print("\n--- 计算每个关键点的平均位置 (原型骨架坐标) ---")
    average_positions = {}
    # 对关键点  直接遍历原始键，不排序
    for i in point_coordinates:  # 直接遍历原始键，不排序
        coords_list = point_coordinates[i]
        if coords_list:  # 检查列表是否非空
            coords_array = np.array(coords_list)
            mean_x = np.mean(coords_array[:, 0])
            mean_y = np.mean(coords_array[:, 1])

            average_positions[i] = (mean_x, mean_y)
            # print(f"Keypoint {i}: 平均位置 (x, y) = ({mean_x:.2f}, {mean_y:.2f})")

    #print("\n阶段2a：正在筛选稳定的距离关系...")
    stable_distances = {}  # 稳定关系
    for (i, j), dists in distances_data.items():
        if len(dists) >= MIN_SAMPLES_COUNT:
            dist_mean, dist_std = np.mean(dists), np.std(dists)  # 均值和标准差
            if dist_mean > 1e-6 and (dist_std / dist_mean) < DISTANCE_CV_THRESHOLD:
                # print(
                #    f"  [稳定距离] dist<{i}, {j}>: CV = {dist_std / dist_mean:.3f}, mean = {dist_mean:.2f}, len = {len(dists)}")
                stable_distances[(i, j)] = {'mean': dist_mean, 'std': dist_std, 'len': len(dists)}

    #print("\n阶段2b：正在筛选稳定的角度关系...")
    stable_angles = {}  # 稳定关系
    for triplet_key, vector_list in angle_vectors_triplets.items():
        if len(vector_list) >= MIN_SAMPLES_COUNT:
            vectors = np.array(vector_list)  # 将列表转换为NumPy数组（形状为[N, 2]，N为样本数）
            mean_vector = np.mean(vectors, axis=0)  # 按列计算均值，得到平均向量(mean_cos, mean_sin)
            mean_resultant_length = np.linalg.norm(mean_vector)  # 计算平均合成向量长度
            if mean_resultant_length > ANGLE_STABILITY_L_THRESHOLD:
                i, j, k = triplet_key
                mean_angle_rad = np.arctan2(mean_vector[1], mean_vector[0])  # 弧度角
                mean_angle_deg = np.degrees(mean_angle_rad)  # 角度值
                if mean_angle_deg < 0: mean_angle_deg += 360
                # print(
                #    f"  [稳定角度] Angle<{i},{j},{k}> (vtx at {j}): Stability (L) = {mean_resultant_length:.4f}, Mean Angle ≈ {mean_angle_deg:.1f}°, len = {len(vector_list)}")
                stable_angles[triplet_key] = {'stability_L': mean_resultant_length, 'mean_angle_deg': mean_angle_deg,
                                              'len': len(vector_list)}

    #print("\n统计分析完成！")
    # *** 核心修改：返回筛选结果 ***
    return stable_distances, stable_angles, average_positions


# ==============================================================================
# 新增的可视化函数
# ==============================================================================
def visualize_distances(keypoints, stable_distances, background_image_path=None):
    """
    可视化距离约束，用灰色虚线绘制所有可能的距离，并高亮稳定的距离。
    """
    fig, ax = plt.subplots(1, figsize=(8, 10))
    if background_image_path and os.path.exists(background_image_path):
        ax.imshow(cv2.cvtColor(cv2.imread(background_image_path), cv2.COLOR_BGR2RGB))
    else:
        ax.set_facecolor('white');
        ax.set_aspect('equal', adjustable='box')
        valid_kps = [p for p in keypoints if p]
        if valid_kps:
            all_x, all_y = zip(*valid_kps)
            ax.set_xlim(min(all_x) - 50, max(all_x) + 50)
            ax.set_ylim(max(all_y) + 50, min(all_y) - 50)

    # 准备颜色映射 (仅用于稳定关系)
    if stable_distances:
        sigmas = [math.sqrt(stats['std']) for stats in stable_distances.values()]
        norm = colors.Normalize(vmin=min(sigmas), vmax=max(sigmas))
        colormap = cm.get_cmap('plasma_r')

    # --- 核心修改：第一阶段，绘制所有可能的距离关系作为背景 ---
    num_points = len(keypoints)
    for i, j in combinations(range(num_points), 2):
        # 检查这个关系是否是稳定的
        pair_key = tuple(sorted((i, j)))
        if pair_key not in stable_distances:
            # 如果不稳定，且点存在
            if keypoints[i] and keypoints[j]:
                p1, p2 = keypoints[i], keypoints[j]
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color='gray', linewidth=1,
                        linestyle='--', alpha=0.5, zorder=1)

    # --- 第二阶段，高亮绘制稳定的距离关系 ---
    for (i, j), stats in stable_distances.items():
        if keypoints[i] and keypoints[j]:
            color = colormap(norm(math.sqrt(stats['std'])))
            p1, p2 = keypoints[i], keypoints[j]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, linewidth=3.5,
                    solid_capstyle='round', zorder=2)

    # 绘制点和标签
    valid_kps = [p for p in keypoints if p]
    if valid_kps:
        kps_x, kps_y = zip(*valid_kps)
        ax.scatter(kps_x, kps_y, c='white', s=100, zorder=5, edgecolors='black', linewidth=1.5)
    for i, p in enumerate(keypoints):
        if p:
            ax.text(p[0], p[1] - 15, f'p{i}', color="black", fontsize=12, ha='center',
                    bbox=dict(facecolor='gray', alpha=0.5, pad=2))

    # 更新图例
    if stable_distances:
        sm = cm.ScalarMappable(norm=norm, cmap=colormap)
        cbar = fig.colorbar(sm, ax=ax)
        cbar.set_label('Constraint Stability (Low σ = More Stable)', fontsize=12)

    legend_elements = [
        Line2D([0], [0], color='orange', lw=3.5, label='Stable Relation'),
        Line2D([0], [0], color='gray', lw=1, linestyle='--', label='Unstable/Filtered Relation')
    ]
    # ax.legend(handles=legend_elements, loc='upper right', framealpha=0.7)

    ax.set_title("Visualization of Distance Constraints (Stable Highlighted)", fontsize=16)
    plt.axis('off');
    plt.show()


def visualize_angles(keypoints, stable_angles, background_image_path=None):
    """
    可视化角度约束，用灰色虚线绘制所有可能的角度，并高亮稳定的角度。
    """
    fig, ax = plt.subplots(1, figsize=(8, 10))
    if background_image_path and os.path.exists(background_image_path):
        ax.imshow(cv2.cvtColor(cv2.imread(background_image_path), cv2.COLOR_BGR2RGB))
    else:
        ax.set_facecolor('white');
        ax.set_aspect('equal', adjustable='box')
        valid_kps = [p for p in keypoints if p]
        if valid_kps:
            all_x, all_y = zip(*valid_kps)
            ax.set_xlim(min(all_x) - 50, max(all_x) + 50)
            ax.set_ylim(max(all_y) + 50, min(all_y) - 50)

    # 准备颜色映射 (仅用于稳定关系)
    if stable_angles:
        stability_metric = [1 - stats['stability_L'] for stats in stable_angles.values()]
        norm = colors.Normalize(vmin=min(stability_metric), vmax=max(stability_metric))
        colormap = cm.get_cmap('plasma_r')

    # --- 核心修改：第一阶段，绘制所有可能的角度关系作为背景 ---
    num_points = len(keypoints)
    # 遍历所有可能的三元组
    for i, j, k in combinations(range(num_points), 3):
        # 检查这个关系是否是稳定的 (以j为顶点)
        triplet_key = (i, j, k)
        if triplet_key not in stable_angles:
            if keypoints[i] and keypoints[j] and keypoints[k]:
                p_i, p_j_center, p_k = np.array(keypoints[i]), np.array(keypoints[j]), np.array(keypoints[k])
                v1, v2 = p_i - p_j_center, p_k - p_j_center
                angle1, angle2 = np.degrees(np.arctan2(v1[1], v1[0])), np.degrees(np.arctan2(v2[1], v2[0]))
                radius = 25
                arc = Arc(p_j_center, width=radius * 2, height=radius * 2, angle=0,
                          theta1=min(angle1, angle2), theta2=max(angle1, angle2),
                          color='gray', linewidth=1, linestyle=':', alpha=0.5, zorder=1)
                ax.add_patch(arc)

    # --- 第二阶段，高亮绘制稳定的角度关系 ---
    SHORT_LINE_LENGTH = 80.0
    for (i, j, k), stats in stable_angles.items():
        if keypoints[i] and keypoints[j] and keypoints[k]:
            color = colormap(norm(1 - stats['stability_L']))
            p_i, p_j_center, p_k = np.array(keypoints[i]), np.array(keypoints[j]), np.array(keypoints[k])

            # 绘制指示短线
            v1, v2 = p_i - p_j_center, p_k - p_j_center
            norm_v1, norm_v2 = np.linalg.norm(v1), np.linalg.norm(v2)

            arc_radius = 25
            text_offset = 15
            text_radius = arc_radius + text_offset

            if norm_v1 > 1e-6 and norm_v2 > 1e-6:
                unit_v1 = v1 / norm_v1
                unit_v2 = v2 / norm_v2

                end_point1 = p_j_center + unit_v1 * SHORT_LINE_LENGTH
                end_point2 = p_j_center + unit_v2 * SHORT_LINE_LENGTH
                ax.plot([p_j_center[0], end_point1[0]], [p_j_center[1], end_point1[1]], color=color, linewidth=3,
                        linestyle='-', zorder=2)
                ax.plot([p_j_center[0], end_point2[0]], [p_j_center[1], end_point2[1]], color=color, linewidth=3,
                        linestyle='-', zorder=2)

                # --- 核心修改部分：格式化文本标签 ---

                bisector_vec = unit_v1 + unit_v2
                norm_bisector = np.linalg.norm(bisector_vec)

                if norm_bisector > 1e-6:
                    unit_bisector = bisector_vec / norm_bisector
                    text_pos = p_j_center + unit_bisector * text_radius

                    # 创建带有LaTeX下标的标签字符串
                    # 我们将角度的两个端点 i 和 k作为下标
                    label_text = fr'$θ_{{{i}{j}{k}}}$'

                    # 添加文本
                    ax.text(text_pos[0], text_pos[1], label_text,
                            color=color,
                            fontsize=12,  # 稍微增大字体以便看清下标
                            fontweight='bold',
                            ha='center',
                            va='center',
                            zorder=4)

            # 绘制弧线
            angle1, angle2 = np.degrees(np.arctan2(v1[1], v1[0])), np.degrees(np.arctan2(v2[1], v2[0]))
            arc = Arc(p_j_center, width=arc_radius * 2, height=arc_radius * 2, angle=0,
                      theta1=min(angle1, angle2), theta2=max(angle1, angle2),
                      color=color, linewidth=2.5, linestyle='--', zorder=3)
            ax.add_patch(arc)

    # 绘制点和标签
    valid_kps = [p for p in keypoints if p]
    if valid_kps:
        kps_x, kps_y = zip(*valid_kps)
        ax.scatter(kps_x, kps_y, c='white', s=100, zorder=5, edgecolors='black', linewidth=1.5)
    for i, p in enumerate(keypoints):
        if p:
            ax.text(p[0], p[1] - 15, f'p{i}', color="black", fontsize=12, ha='center',
                    bbox=dict(facecolor='gray', alpha=0.5, pad=2))

    # 更新图例
    if stable_angles:
        sm = cm.ScalarMappable(norm=norm, cmap=colormap)
        cbar = fig.colorbar(sm, ax=ax)
        cbar.set_label('Constraint Stability (Low Directional Std = More Stable)', fontsize=12)

    ax.set_title("Visualization of Angle Constraints (Stable Highlighted)", fontsize=16)
    plt.axis('off');
    plt.show()


def def_main(root_path, dist_threshold, angle_threshold):
    stable_distances_result, stable_angles_result, average_positions_result = process_files(root_path, dist_threshold,
                                                                                            angle_threshold)
    #print(len(stable_distances_result))
    #print(len(stable_angles_result))
    # --- 使用返回的结果进行可视化 ---

    # 定义一个用于可视化的“原型”或“平均”骨架
    # 注意：这些坐标应该与你在 process_files 中使用的 256x256 缩放空间相对应
    # 这里的坐标是为瓶子示例设计的
    # prototype_keypoints = {0: (152, 19), 1: (86, 20),2: (170, 76), 3: (78, 80),4: (213, 100), 5: (35, 106),6: (218, 164), 7: (39, 169),8: (216, 222), 9: (45, 230)}

    # 使用字典以处理可能不连续的索引
    prototype_keypoints = average_positions_result

    # 准备可视化所需的参数
    # 创建一个白色背景图
    bg_path = "visualization_background.jpg"
    cv2.imwrite(bg_path, np.full((256, 256, 3), 255, dtype=np.uint8))

    # 将原型点转换为列表，因为可视化函数需要列表
    # 同时处理可能缺失的点
    max_idx = max(prototype_keypoints.keys()) if prototype_keypoints else -1
    prototype_keypoints_list = [prototype_keypoints.get(i, (0, 0)) for i in range(max_idx + 1)]

    #print("\n--- 开始生成可视化图 ---")
    visualize_distances(prototype_keypoints_list, stable_distances_result, background_image_path=bg_path)
    visualize_angles(prototype_keypoints_list, stable_angles_result, background_image_path=bg_path)


# ==============================================================================
# 主程序入口
# ==============================================================================
#if __name__ == '__main__':
def main_insert():
    # 设置数据路径
    root_path = "path/to/SPair-71k/ImageAnnotation"

    # 遍历文件夹，获取名字，创建数组all_category
    subfolders = [name for name in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, name))]
    all_category = {}
    for name in subfolders:
        all_category[name] = {}

    # 距离和角度稳定阈值
    threshold = {"aeroplane": {"dist_thresh": 0.1, "angle_threshold": 0.99},
                 "bicycle": {"dist_thresh": 0.1, "angle_threshold": 0.99},
                 "bird": {"dist_thresh": 0.1, "angle_threshold": 0.99},
                 "boat": {"dist_thresh": 0.1, "angle_threshold": 0.99}, 
                 "bottle": {"dist_thresh": 0.1, "angle_threshold": 0.99}, 
                 "bus": {"dist_thresh": 0.1, "angle_threshold": 0.99}, 
                 "car": {"dist_thresh": 0.1, "angle_threshold": 0.99},
                 "cat": {"dist_thresh": 0.1, "angle_threshold": 0.99},  
                 "chair": {"dist_thresh": 0.1, "angle_threshold": 0.99}, 
                 "cow": {"dist_thresh": 0.1, "angle_threshold": 0.99}, 
                 "dog": {"dist_thresh": 0.1, "angle_threshold": 0.99},  
                 "horse": {"dist_thresh": 0.1, "angle_threshold": 0.99},  
                 "motorbike": {"dist_thresh": 0.1, "angle_threshold": 0.99}, 
                 "person": {"dist_thresh": 0.1, "angle_threshold": 0.99}, 
                 "pottedplant": {"dist_thresh": 0.1, "angle_threshold": 0.99},
                 "sheep": {"dist_thresh": 0.1, "angle_threshold": 0.99}, 
                 "train": {"dist_thresh": 0.1, "angle_threshold": 0.99}, 
                 "tvmonitor": {"dist_thresh": 0.1, "angle_threshold": 0.99}
                 }
    all  = 0
    if(all == 0):
        #单类
        folder = "train"
        stable_distances_result, stable_angles_result, average_positions_result = process_files(
            os.path.join(root_path, folder), threshold[folder]["dist_thresh"], threshold[folder]["angle_threshold"])
        all_category[folder] = {"dist": stable_distances_result, "angle": stable_angles_result, }
        return all_category
    else:
        #全类
        for folder in subfolders:
            #folder = "bottle"
            folder_path = os.path.join(root_path, folder)
            #print(f"- {folder}")
            #print(threshold[folder])
            # def_main(os.path.join(root_path, folder),threshold[folder]["dist_thresh"],threshold[folder]["angle_threshold"])
            stable_distances_result, stable_angles_result, average_positions_result = process_files(
                folder_path, threshold[folder]["dist_thresh"], threshold[folder]["angle_threshold"])
            all_category[folder] = {"dist": stable_distances_result, "angle": stable_angles_result, }
            #break
            time.sleep(1)
        return all_category
