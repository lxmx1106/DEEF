"""For quantitative evaluation of DHPF"""
from skimage import draw
import numpy as np
import torch
import math
from .method2  import calculate_angle_vector,main_insert
from . import utils


all_category = main_insert()
class Evaluator:
    r"""Computes evaluation metrics of PCK, LT-ACC, IoU"""
    @classmethod
    def initialize(cls, benchmark, alpha=0.1):
        if benchmark == 'caltech':
            cls.eval_func = cls.eval_mask_transfer
        else:
            cls.eval_func = cls.eval_kps_transfer
        cls.alpha = alpha

    @classmethod
    def evaluate(cls, prd_kps, batch):
        r"""Compute evaluation metric"""
        return cls.eval_func(prd_kps, batch)



    @classmethod
    def eval_kps_transfer(cls, prd_kps, batch, kps_ids):
        pck = []
        ids = {}
        alpha = 0.1
        angle_threshold = 1 - alpha
        # for idx, (pk, tk, bbox, kps_ids) in enumerate(zip(prd_kps, batch['src_kps'], batch['src_bbox'],batch['kps_ids'])):
        for idx, (pk, tk) in enumerate(zip(prd_kps, batch['src_kps'])):
            thres = batch['pckthres'][idx]
            npt = batch['n_pts'][idx]
            _1, correct_ids, _2 = cls.classify_prd(pk[:, :npt], tk[:, :npt], thres)  # # 正确点的距离、正确点的索引和错误点的索引

            # 增加代码 ----------------------------------------------------------------------------------
            true_len = len(correct_ids)
            category = batch['category'][idx]
            if(category == 'diningtable'):
                category = 'chair'
            elif (category == 'sofa'):
                category = 'train'

            single_data = all_category[category]
            #if category == 'person':
            if (1):
                true_len = len(correct_ids)  # 已经判断的正确个数
                bbox = batch['trg_bbox'][idx]  # bbox
                i = 0
                temp = {}
                tk = tk[:, :npt]  # 有效的预测点，点tensor([[108.5440, 153.6000, 168.9600],[117.6216,  99.9399,  97.6336]])
                if(kps_ids != 0):
                    kps_id = kps_ids[idx][0]  # 此图片的关键点的id
                else:
                    kps_id = torch.randint(0, 30, (npt,))

                for x, y in zip(tk[0], tk[1]):
                    key = int(kps_id[i].item())
                    value = [int(x), int(y)]
                    temp[key] = value
                    i += 1

                tk_kps = temp  # {0: [108, 117], 7: [153, 99], 11: [168, 97]}

                scale_x = 256 / (bbox[2] - bbox[0])  # 倍数
                scale_y = 256 / (bbox[3] - bbox[1])  # 倍数

                new_tk_kps = {}  # 放缩后的关键点
                for k, v in tk_kps.items():
                    new_x = (v[0] - bbox[0]) * scale_x
                    new_y = (v[1] - bbox[1]) * scale_y
                    new_tk_kps[k] = [new_x, new_y]

                id_to_idx_map = {int(kps_id[i].item()): i for i in range(npt)}
                correct_id = [tensor.item() for tensor in correct_ids]  # [1, 2]，转成list

                correct_id = set(correct_id)

                def calculate_dist(p1, p2):
                    x1, y1 = p1
                    x2, y2 = p2
                    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

                # 或逻辑吗，满足一个条件即可判断对
                
                for dist_key, dist_value in single_data["dist"].items():
                    kp1_id, kp2_id = dist_key  # 这仍然是ID, e.g., 7, 15
                    if kp1_id in new_tk_kps and kp2_id in new_tk_kps:
                        dist = calculate_dist(new_tk_kps[kp1_id], new_tk_kps[kp2_id])
                        lower_bound = dist_value["mean"] - alpha * dist_value["std"]
                        upper_bound = dist_value["mean"] + alpha * dist_value["std"]
                        if lower_bound <= dist <= upper_bound:
                            # 验证通过后，从映射中找到ID对应的【索引】
                            idx1 = id_to_idx_map[kp1_id]
                            idx2 = id_to_idx_map[kp2_id]
                            # 将【索引】添加到集合中
                            correct_id.add(idx1)
                            correct_id.add(idx2)

                for angle_key, angle_value in single_data["angle"].items():
                    kp1_id, kp2_id, kp3_id = angle_key  # 这仍然是ID
                    if kp1_id in new_tk_kps and kp2_id in new_tk_kps and kp3_id in new_tk_kps:
                        pre_angle_uint = calculate_angle_vector(new_tk_kps[kp1_id],new_tk_kps[kp2_id],new_tk_kps[kp3_id])
                        v_angle = angle_value["mean_angle_deg"]
                        v_angle_uint = np.array([np.cos(np.radians(v_angle)), np.sin(np.radians(v_angle))])
                        cosine_similarity = np.dot(pre_angle_uint, v_angle_uint)
                        if cosine_similarity > angle_threshold:
                            # 同样，添加对应的【索引】
                            idx1 = id_to_idx_map[kp1_id]
                            idx2 = id_to_idx_map[kp2_id]
                            idx3 = id_to_idx_map[kp3_id]
                            correct_id.add(idx1)
                            correct_id.add(idx2)
                            correct_id.add(idx3)

                # 新的判断逻辑开始，需要同时满足两个条件，或者不在两个key中 ---------------------------------------------------------------------
                ----------------------------------

                #print("验证通过的关键点 ID 集合:", correct_id)
            #pck.append((len(final_correct_id) / npt.item()) * 100)  # 新的逻辑测试代码
            pck.append((len(correct_id) / npt.item()) * 100)
            ids['npts' + str(idx)] = correct_ids
            #if(len(correct_id) == npt.item()):
            #    print("srcx_filename: "+batch["src_imname"][idx]+",   trg_imname: "+batch["trg_imname"][idx])


        eval_result = {'pck': pck}
        eval_result["ids"] = ids
        return eval_result

    @classmethod
    def eval_kps_transfer_with_correct(cls, prd_kps, batch):
        r"""Compute percentage of correct key-points (PCK) based on prediction"""

        easy_match = {'src': [], 'trg': [], 'dist': []}
        hard_match = {'src': [], 'trg': []}

        pck = []
        correct_id_list = []
        for idx, (pk, tk) in enumerate(zip(prd_kps, batch['src_kps'])):
            thres = batch['pckthres'][idx]
            npt = batch['n_pts'][idx]
            _, correct_ids, _ = cls.classify_prd(pk[:, :npt], tk[:, :npt], thres)
            correct_id_list.append(correct_ids)

            pck.append((len(correct_ids) / npt.item()) * 100)

        eval_result = {'pck': pck}

        return eval_result, correct_id_list

    @classmethod
    def eval_mask_transfer(cls, prd_kps, batch):
        r"""Compute LT-ACC and IoU based on transferred points"""

        ltacc = []
        iou = []

        for idx, prd in enumerate(prd_kps):
            trg_n_pts = (batch['trg_kps'][idx] > 0)[0].sum()
            prd_kp = prd[:, :batch['n_pts'][idx]]
            trg_kp = batch['trg_kps'][idx][:, :trg_n_pts]

            imsize = list(batch['trg_img'].size())[2:]
            trg_xstr, trg_ystr = cls.pts2ptstr(trg_kp)
            trg_mask = cls.ptstr2mask(trg_xstr, trg_ystr, imsize[0], imsize[1])
            prd_xstr, pred_ystr = cls.pts2ptstr(prd_kp)
            prd_mask = cls.ptstr2mask(prd_xstr, pred_ystr, imsize[0], imsize[1])

            ltacc.append(cls.label_transfer_accuracy(prd_mask, trg_mask))
            iou.append(cls.intersection_over_union(prd_mask, trg_mask))

        eval_result = {'ltacc': ltacc,
                       'iou': iou}

        return eval_result

    @classmethod
    def classify_prd(cls, prd_kps, trg_kps, pckthres):
        r"""Compute the number of correctly transferred key-points"""
        l2dist = (prd_kps - trg_kps).pow(2).sum(dim=0).pow(0.5)
        thres = pckthres.expand_as(l2dist).float() * cls.alpha
        correct_pts = torch.le(l2dist, thres)

        correct_ids = utils.where(correct_pts == 1)
        incorrect_ids = utils.where(correct_pts == 0)
        correct_dist = l2dist[correct_pts]

        return correct_dist, correct_ids, incorrect_ids

    @classmethod
    def intersection_over_union(cls, mask1, mask2):
        r"""Computes IoU between two masks"""
        rel_part_weight = torch.sum(torch.sum(mask2.gt(0.5).float(), 2, True), 3, True) / \
                          torch.sum(mask2.gt(0.5).float())
        part_iou = torch.sum(torch.sum((mask1.gt(0.5) & mask2.gt(0.5)).float(), 2, True), 3, True) / \
                   torch.sum(torch.sum((mask1.gt(0.5) | mask2.gt(0.5)).float(), 2, True), 3, True)
        weighted_iou = torch.sum(torch.mul(rel_part_weight, part_iou)).item()

        return weighted_iou

    @classmethod
    def label_transfer_accuracy(cls, mask1, mask2):
        r"""LT-ACC measures the overlap with emphasis on the background class"""
        return torch.mean((mask1.gt(0.5) == mask2.gt(0.5)).double()).item()

    @classmethod
    def pts2ptstr(cls, pts):
        r"""Convert tensor of points to string"""
        x_str = str(list(pts[0].cpu().numpy()))
        x_str = x_str[1:len(x_str)-1]
        y_str = str(list(pts[1].cpu().numpy()))
        y_str = y_str[1:len(y_str)-1]

        return x_str, y_str

    @classmethod
    def pts2mask(cls, x_pts, y_pts, shape):
        r"""Build a binary mask tensor base on given xy-points"""
        x_idx, y_idx = draw.polygon(x_pts, y_pts, shape)
        mask = np.zeros(shape, dtype=np.bool)
        mask[x_idx, y_idx] = True

        return mask

    @classmethod
    def ptstr2mask(cls, x_str, y_str, out_h, out_w):
        r"""Convert xy-point mask (string) to tensor mask"""
        x_pts = np.fromstring(x_str, sep=',')
        y_pts = np.fromstring(y_str, sep=',')
        mask_np = cls.pts2mask(y_pts, x_pts, [out_h, out_w])
        mask = torch.tensor(mask_np.astype(np.float32)).unsqueeze(0).unsqueeze(0).float()

        return mask



def dist(point0, point1):
    return math.sqrt(sum((p1 - p2) ** 2 for p1, p2 in zip(point0, point1)))

def angle(A, B, C):
    angle_ABC = np.degrees(np.arctan2(C[1] - B[1], C[0] - B[0]) - np.arctan2(A[1] - B[1], A[0] - B[0])) % 360
    return min(abs(angle_ABC) % 360, 360 - abs(angle_ABC) % 360)

# 列表C要求其元素不是全在列表A中，但是也不是全在列表B中，A,B没有重复的元素，但是C所有的元素都在A,B中
def check_list(A, B, C):
    # 将列表转换为集合
    set_A = set(A)
    set_B = set(B)
    set_C = set(C)

    # 检查 C 的所有元素是否都在 A 和 B 的并集中
    if not set_C.issubset(set_A.union(set_B)):
        return False

    # 检查 C 的元素是否全部在 A 中
    if set_C.issubset(set_A):
        return False

    # 检查 C 的元素是否全部在 B 中
    if set_C.issubset(set_B):
        return False
    print(A,B,C)
    return True

