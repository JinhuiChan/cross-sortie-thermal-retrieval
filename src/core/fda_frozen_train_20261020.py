#!/usr/bin/env python3
"""
DAC (Deformable Attention / ConvNeXt + 三损失) 在快搜数据上训练 —— 升腾 NPU 版。

忠实复刻 DAC train_sues200.py 的训练步(trainer.py):
  model(query, reference) -> (output1, output2)  5元组(训练态)
    output[-2] = gap 全局特征            -> InfoNCE
    output[1]  = classifier logits 列表  -> cal_loss(分类)
    output[0]  = pfeat_align 空间特征     -> DSA_loss(域空间对齐, mse)
  lossall = 1.0*infoNCE + 0.1*cls + 0.6*DSA

  - 骨干: hand_convnext(convnext_base 官方 22k 预训练, dl.fbaipublicfiles.com 可达)
  - 输入: 384x384; nclasses = 训练场景数(分类头)
  - 评测: 全库 9500 卫星 gallery + val drone 查询, 用 gap 特征, R@1/5/10
  - 设备: NPU 单卡 FP32(不用 AMP)

用法:
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  python3 train_dac_npu.py --data <flight_dir> --epochs 20 --out ./runs/dac_gs-fly1-rgb
"""
import os
import math, sys, time, argparse, json, random, copy, glob
os.environ.setdefault("TIMM_CHECK_FOR_UPDATES", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch, torch_npu
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2

DAC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "baselines", "DAC"))
sys.path.insert(0, DAC)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sample4geo.hand_convnext.model import make_model
from sample4geo.loss.loss import InfoNCE
from sample4geo.loss.DSA_loss import DSA_loss
from sample4geo.loss.adaptive_dsa import AdaptiveDSA, AdaptiveDSA2
from sample4geo.loss.cal_loss import cal_loss
from xview import make_xview, draw_xform, local_corr_loss, GRID     # B0: 已知几何对应的局部项
from scaled_backward import backward_unscaled

MEAN = [0.485, 0.456, 0.406]; STD = [0.229, 0.224, 0.225]


def corrected_s2d(q_feat, g_feat, pos_sets, ks=(1, 5, 10)):
    """去重卫星查询 + 每查询全部同格无人机为正例(一对多)。q_feat(Q,D) g_feat(G,D)。
    pos_sets: list[Q], 每项为该 query 的 g 下标集合。返回 R@k(%) 与 mAP(%)。"""
    q_feat = F.normalize(q_feat, dim=-1); g_feat = F.normalize(g_feat, dim=-1)
    order = (q_feat @ g_feat.T).argsort(dim=1, descending=True)     # (Q,G)
    Q = order.size(0); res = {}
    for k in ks:
        hit = sum(1 for qi in range(Q) if any(int(x) in pos_sets[qi] for x in order[qi, :k].tolist()))
        res[f"R@{k}"] = hit / Q * 100
    aps = []
    for qi in range(Q):
        idx = pos_sets[qi]; hits = 0; ap = 0.0
        for rankpos, gid in enumerate(order[qi].tolist()):
            if gid in idx:
                hits += 1; ap += hits / (rankpos + 1)
        aps.append(ap / len(idx) if idx else 0.0)
    res["mAP"] = float(np.mean(aps)) * 100
    return res


def multi_pos_infonce_smooth(q, r, cells, logit_scale, eps=0.0):
    """同格多正例 InfoNCE + **标签平滑**(2026-09-22)。

    正例**聚合方式与 `multi_pos_infonce` 完全相同**(同格取 logsumexp ⇒ `-log(正例概率和)`),
    只是在此之上加一项均匀平滑。**`eps=0` 时与旧实现逐位等价**(同一批算子、同一顺序)。

    公式(行方向; 列方向对称, 最后取平均):
        logits = s · q̂ · r̂ᵀ ;  p_ij = softmax_j(logits_ij)
        P_i    = { j : cells_j == cells_i }            # 正例集(含自身)
        L_ds,i = (1-eps)·( -log Σ_{j∈P_i} p_ij )  +  (eps/B)·Σ_j ( -log p_ij )
        L      = 0.5·( mean_i L_ds,i + mean_j L_sd,j )

    平滑项定义与 PyTorch `CrossEntropyLoss(label_smoothing=eps)` 一致:
        CE_smooth = (1-eps)(-log p_y) + (eps/K)Σ_k(-log p_k), 此处 K = 批大小 B(列方向对称同理)。

    **退化性**(验收逐条验):
      · eps=0                        ⇒ 与 `multi_pos_infonce` **数学等价**(正例聚合方式逐字保留),
        仅"乘尺度顺序"不同 ⇒ float32 下损失差 ~3e-5(见函数体内的说明);
      · 每行只有一个正例(全格不同)  ⇒ 与当前平滑 InfoNCE 一致(**数值与特征梯度都要验**)。
    """
    q = F.normalize(q, dim=-1)
    r = F.normalize(r, dim=-1)
    # ⚠ **乘尺度的顺序必须与标准 InfoNCE 一致**: `sample4geo/loss/loss.py` 里写的是
    #   `logit_scale * image_features1 @ image_features2.T`, 而 Python 中 `*` 与 `@` **同优先级且左结合**
    #   ⇒ 它实际算的是 `(scale * q̂) @ r̂ᵀ`(先乘尺度), 不是 `scale * (q̂ @ r̂ᵀ)`。
    #   两者数学等价但 float32 舍入不同(实测损失差 ~3e-5)。**这里有意对齐到标准版**,
    #   否则 C(多正例)与 B(标准)之间除"正例聚合方式"外还多一个纯浮点的混杂。
    #   (旧的 `multi_pos_infonce` 用的是后一种顺序 ⇒ C 与它在 float32 上不完全逐位, 见验收脚注。)
    logits = (logit_scale * q) @ r.T                                   # (B,B) [i]=drone_i ~ [j]=sat_j
    mask = (cells[:, None] == cells[None, :]).float()                  # 同格=1

    def _dir(lg, m):
        denom = torch.logsumexp(lg, dim=1)                             # 全部
        numer = torch.logsumexp(lg + (-1e9) * (1.0 - m), dim=1)        # 正例集
        pos = (denom - numer).mean()                                   # = -mean_i log Σ_{j∈P_i} p_ij
        if eps <= 0.0:
            return pos
        unif = (denom[:, None] - lg).mean()                            # = mean_{i,j}(-log p_ij)
        return (1.0 - eps) * pos + eps * unif

    loss_ds = _dir(logits, mask)
    loss_sd = _dir(logits.t(), mask.t())
    return 0.5 * (loss_ds + loss_sd)


def multi_pos_infonce(q, r, cells, logit_scale):
    """同格多正例 InfoNCE(一对多): 同一卫星格内的所有(无人机,卫星)对都为匹配。
    每行 drone_i 的多正例损失 = logsumexp(全部概率) - logsumexp(正例列概率)(即 -log(正例概率和)),
    再对称做 sat→drone; 全格不同时精确退化为标准 InfoNCE。"""
    q = F.normalize(q, dim=-1)                                         # 与标准 InfoNCE 一致: 先归一化再算相似度
    r = F.normalize(r, dim=-1)
    logits = logit_scale * (q @ r.T)                                   # (B,B) [i]=drone_i ~ [j]=sat_j
    mask = (cells[:, None] == cells[None, :]).float()                  # (B,B) 同格=1
    neg = -1e9 * (1.0 - mask)                                          # 屏蔽非正例
    denom_ds = torch.logsumexp(logits, dim=1)                          # 全部 sat
    numer_ds = torch.logsumexp(logits + neg, dim=1)                    # 同格 sat(正例)
    loss_ds = (denom_ds - numer_ds).mean()
    denom_sd = torch.logsumexp(logits, dim=0)                          # 全部 drone
    numer_sd = torch.logsumexp(logits + neg.t(), dim=0)                # 同格 drone(正例)
    loss_sd = (denom_sd - numer_sd).mean()
    return 0.5 * (loss_ds + loss_sd)


def batch_disc_loss(f1, f2, tau, criterion):
    """批内**跨模态判别约束**(B/C 组用)。

    f1, f2: 两模态特征 —— B 组传 DSA 对齐特征 `o[0]`(B,1280,144); C 组传全局特征 `o[-2]`(B,1024)。
      逐样本展平 → L2 归一化 → a_i, b_i;S_ij = a_i·b_j / tau;
      L = ½[CE(S, y) + CE(Sᵀ, y)], y = arange(B), **对角=正例(同格), 非对角=异格候选**。
    展开顺序: DSA_loss 自身用 `transpose(2,1).reshape(b, c*n)`, 而 `reshape(b, -1)` 是同一批元素的一个置换;
      因为 a、b 施加**同一**置换, 点积不变 ⇒ 两者等价(此处用更短的写法)。
    ⚠ 需要**每批格 ID 唯一**(one-per-cell), 否则对角不再是"唯一正例" —— 调用处有断言。
    """
    b = f1.size(0)
    a = F.normalize(f1.reshape(b, -1), dim=-1)
    d = F.normalize(f2.reshape(b, -1), dim=-1)
    s = (a @ d.t()) / tau
    y = torch.arange(b, device=f1.device)
    return 0.5 * (criterion(s, y) + criterion(s.t(), y))


def _l2n(x):
    """手动 L2 归一化; 本环境里 torch.nn.functional.normalize 异常(返回非单位范数), 故不用它."""
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-9)


def hard_neg_infonce(q, r, cells, logit_scale, bank_r, bank_r_cells, k, bank_q, bank_q_cells):
    """InfoNCE + 硬负例(不同格, 同格排除): 对每个 anchor, 除批内随机负例(不同格)外, 再从 bank
    挖 k 个最难(相似但不同格)样本混入分母。对称做 drone→sat(bank_r) 与 sat→drone(bank_q)。
    bank = 定期用训练集特征(no_grad)编码的样本 + 其 cell id。无坐标, 不声明已排除重叠假负例。"""
    q = _l2n(q); r = _l2n(r)

    def _dir(anchor, ref, acells, bkfeat, bkcells):
        a = _l2n(anchor)
        inlog = logit_scale * (a @ _l2n(ref).T)                 # (B,B) 批内
        bsim = a @ _l2n(bkfeat).T                               # (B,Nb)
        same = (acells[:, None] == bkcells[None, :])            # 同格排除(可能还有重叠假负例, 无坐标无法排除)
        safe = bsim.masked_fill(same, -1e9)
        kk = min(k, bkfeat.size(0))
        hidx = safe.topk(kk, dim=1).indices                     # (B,k)
        hlog = logit_scale * (a[:, None, :] * _l2n(bkfeat)[hidx]).sum(-1)   # (B,k)
        comb = torch.cat([inlog, hlog], dim=1)                  # (B,B+k)
        pm = torch.cat([(acells[:, None] == acells[None, :]).float(),
                        torch.zeros(anchor.size(0), kk, device=anchor.device)], dim=1)  # 批内同格=正例; hard 全为负
        neg = -1e9 * (1.0 - pm)
        return (torch.logsumexp(comb, 1) - torch.logsumexp(comb + neg, 1)).mean()

    d2s = _dir(q, r, cells, bank_r, bank_r_cells)               # drone→sat, 挖 bank_r(卫星)
    s2d = _dir(r, q, cells, bank_q, bank_q_cells)               # sat→drone, 挖 bank_q(无人机)
    return 0.5 * (d2s + s2d)


def read_img(p):
    im = cv2.imread(p)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


class DACCitiesDataset(Dataset):
    """快搜 -> DAC 格式: 每行 (query=drone(grd), reference=sat, sat_cell_id, class_label)."""
    def __init__(self, csv_path, data_root, img_size, prob_flip=0.5, prob_rotate=0.75, shuffle_batch_size=16):
        df = pd.read_csv(csv_path, header=None, names=["sat", "ground", "ground_anno"])
        self.data_root = data_root
        self.img_size = img_size
        self.prob_flip, self.prob_rotate, self.shuffle_batch_size = prob_flip, prob_rotate, shuffle_batch_size
        self.sat = df.sat.tolist(); self.ground = df.ground.tolist()
        self.cell = [int(x.split("/")[-1].split(".")[0]) for x in df.sat]
        # class label = index over unique train cells
        self.uniq = sorted(set(self.cell))
        self.cell2cls = {c: i for i, c in enumerate(self.uniq)}
        self.cls = [self.cell2cls[c] for c in self.cell]
        self.nclasses = len(self.uniq)
        self.rows = list(range(len(self.cell)))
        self.rows_by_cell = {}
        for i, c in enumerate(self.cell):
            self.rows_by_cell.setdefault(c, []).append(i)
        self.cells_unique = sorted(set(self.cell))
        self.samples = copy.deepcopy(self.rows)
        self.base_transform = A.Compose([
            A.Resize(self.img_size, self.img_size, interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
            A.Normalize(MEAN, STD), ToTensorV2()])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        i = self.samples[idx]
        q = read_img(os.path.join(self.data_root, self.ground[i]))
        s = read_img(os.path.join(self.data_root, self.sat[i]))
        if random.random() < self.prob_flip:
            q = cv2.flip(q, 1); s = cv2.flip(s, 1)
        q = self.base_transform(image=q)["image"]
        s = self.base_transform(image=s)["image"]
        if random.random() < self.prob_rotate:
            # 无人机与卫星影像用同一旋转(90°步进)增强, 保持相对朝向: 这是无人机航向变化时
            # 真实会发生的几何变换。旧版对卫星 rot90、对无人机 torch.roll(左右平移==非旋转),
            # 不符合无人机旋转几何, 已修正为对二者施加同一个 k*90° 旋转。
            r = random.choice([0, 1, 2, 3])
            s = torch.rot90(s, k=r, dims=(1, 2))
            q = torch.rot90(q, k=r, dims=(1, 2))
        return q, s, torch.tensor(self.cell[i], dtype=torch.long), torch.tensor(self.cls[i], dtype=torch.long)

    def shuffle(self, sim_dict=None, neighbour_select=64, neighbour_range=128):
        """按格唯一采样的批构造(每批不同格, InfoNCE 负样本多样化)."""
        random.shuffle(self.cells_unique)
        batches = []
        batch, used = [], set()
        for c in self.cells_unique:
            if c not in used:
                used.add(c)
                batch.append(c)
                if len(batch) >= self.shuffle_batch_size:
                    batches.extend(batch); batch, used = [], set()
        batches.extend(batch)
        new_samples = []
        for c in batches:
            cand = self.rows_by_cell[c]
            new_samples.append(random.choice(cand))
        self.samples = new_samples

    def shuffle_mp(self, rows_per_cell=2):
        """同格多正例采样: 每格取 rows_per_cell 行(不足则全取), 且同格行连续排列。
        这样每个 batch(大小为 batch_size)内会包含同格多行 —— 使 cell-aware 的多正例
        InfoNCE(见 multi_pos_infonce)能看到"一批无人机对应同一卫星"的 pair 结构。"""
        random.shuffle(self.cells_unique)
        self.samples = []
        for c in self.cells_unique:
            cand = self.rows_by_cell[c]
            grp = random.sample(cand, min(rows_per_cell, len(cand)))
            self.samples.extend(grp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--img-size", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-epochs", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--backbone", default="convnext", choices=["convnext", "swinv2_base", "swinv2_tiny"])
    ap.add_argument("--dsa", default="mse", choices=["mse", "adaptive", "adaptive2"])
    ap.add_argument("--dsa-wmin", type=float, default=0.6, help="AdaptiveDSA2 的保底权重 w_min (1=等同 mse)")
    ap.add_argument("--dsa-gate", type=int, default=1,
                    help="航次级 DSA 二值门控: 1=原始DAC (InfoNCE+0.1cls+0.6*DSA); 0=关闭DSA(消融: InfoNCE+0.1cls), 其余不变. 不引入额外网络.")
    ap.add_argument("--dsa-lambda", type=float, default=0.6,
                    help="DSA 最终系数 λ: L=InfoNCE+0.1*cls+λ*DSA. 实际系数 = --dsa-lambda * --dsa-gate. 0.6=原始基线; 0.3/1.2=强度对照.")
    ap.add_argument("--grad-every", type=int, default=0,
                    help="每多少 epoch 记录一次 检索+分类 与 DSA 的梯度夹角/范数(0=关; 为动态门控打底)")
    ap.add_argument("--backward-scale", type=float, default=1.0,
                    help="Fixed loss scaling; unscale gradients before clipping/step. Default 1 preserves the original path.")
    ap.add_argument("--mp", type=int, default=0,
                    help="**旧开关**(采样与损失同时开, 且多正例平滑=0) ⇒ 与历史 --mp 1 逐位一致。"
                         "新实验请用下面两个解耦的开关。")
    ap.add_argument("--mp-sampling", type=int, default=0, choices=[0, 1],
                    help="**只开同格成组采样**(每格取 2 行, 同格连续排列), **不动检索损失** —— B 组。")
    ap.add_argument("--mp-loss", type=int, default=0, choices=[0, 1],
                    help="**只换成多正例检索损失**(不动采样);配额 配合 --mp-sampling 1 才是 C 组。")
    ap.add_argument("--mp-keep-rows", type=int, default=0,
                    help="**等预算截取**: >0 时在每次采样后只保留前 N 行(= 若干**完整批次**)。"
                         "用途: 成组采样会让 len(ds) 变大 ⇒ steps/epoch 变多 ⇒ 总更新数、热身步数与 LR 轨迹全都变 —— "
                         "那就把训练时长混进了对照。截取到与 A 相同的批数后, 总更新/热身/LR 才与 A 完全一致。"
                         "默认 0 = 不截取(保持旧 --mp 行为)。B/C 用 304(=38×8)。")
    ap.add_argument("--mp-smooth", type=float, default=0.0,
                    help="多正例损失的标签平滑 eps。默认 **0.0** ⇒ 保持旧 --mp 行为逐位不变; C 组用 0.1(=原 DAC 的平滑值)。")
    ap.add_argument("--hard-neg", type=int, default=0, help="硬负例挖掘(MSE 基线上): 1=批内随机负例+从bank挖k个最相似异格样本混合")
    # ---- B0: 已知几何对应的同图额外视图 + 局部对应约束(见 prep/xview.py) ----
    ap.add_argument("--xview", type=int, default=0,
                    help="同图额外视图: 1=每步额外前向一次几何变换后的**无人机视图**(只用于局部项, 不进 InfoNCE 候选库). "
                         "与 --local-lambda 0 组合 = '预算匹配控制组'(前向/步数/RNG 完全相同, 只少一个乘系数)")
    ap.add_argument("--local-lambda", type=float, default=0.0,
                    help="局部对应项系数. 0 = 该项对梯度的贡献逐位为 0(控制组); >0 = B0 实验组")
    ap.add_argument("--local-tau", type=float, default=0.1, help="局部对应的 InfoNCE 温度")
    ap.add_argument("--local-shift", type=int, default=0,
                    help="额外视图附加的整格平移上限(格). 0=只用 rot90/hflip: 两视图完全重叠、无补零带, "
                         "且变换无法从单张图识别, 只能靠内容对应求解(短路径最少)")
    ap.add_argument("--local-every", type=int, default=1, help="每 N 步做一次额外视图前向(1=每步; 控制组同步)")
    ap.add_argument("--eval-xacc", type=int, default=0,
                    help="**默认 0(2026-09-17 起)**。为 1 时在每次 eval 里额外跑 eval_xacc: 它对 8 张图调用 val_t, "
                         "而当前 Albumentations 实现会消耗 **Python `random`**(实测 8 次 val_t = 8 次 random.random()) ⇒ "
                         "会改变其后 epoch 的 cell 顺序与同格图像抽样, 使 '--xview 1' 一侧与 '--xview 0' 的采样不一致。"
                         "**正式训练请保持 0**; 局部准确率改为训练结束后对保存的 checkpoint 离线计算(prep/probe_xacc.py)。")
    ap.add_argument("--xview-isolate", type=int, default=1,
                    help="1(默认)=额外前向包在状态隔离里: 快照并恢复 CPU/NPU RNG, 且把 BN 临时切到 eval 模式"
                         "(从源头不写 running stats), 使主路径的随机条件与 BN 缓冲**完全不受额外前向影响**, "
                         "即 --local-lambda 0 时训练真正退回原 DAC。已验证: 隔离后各量与'原DAC 自身重复'的差异同量级。"
                         "0=旧行为(不隔离), 仅供对照实验")
    ap.add_argument("--cls-lambda", type=float, default=0.1,
                    help="场景分类损失权重(默认 0.1 = 原 DAC)。设为 0 即**关闭分类项**。"
                         "注意: 分类头的**前向仍然执行**(o[1] 照常算出), 只是不进 loss ⇒ "
                         "**Dropout 随机流不被改变**, 与原 DAC 的差异仅在该项的权重上。")
    ap.add_argument("--dsa-grad-target", choices=["both", "drone", "satellite"], default="both",
                    help="**非对称 DSA**: 限制 DSA 损失只向一侧回传梯度(仅在该损失路径上 detach 另一侧的对齐特征)。"
                         "both=原 DAC(默认, 两侧都回传); drone=仅无人机路径回传(= detach 卫星侧 o2[0]); "
                         "satellite=仅卫星路径回传(= detach 无人机侧 o1[0])。"
                         "**全局 InfoNCE 与分类损失的梯度在两侧都完整保留** —— 本开关只作用于 DSA 项。")
    ap.add_argument("--disc-lambda", type=float, default=0.0,
                    help="**B 组**: 对 DSA 对齐特征 o[0] 追加批内跨模态判别约束的系数"
                         "(L = L_DAC + λ·L_disc)。0=不加(默认)。需 one-per-cell(批内格 ID 唯一, 运行时会断言)。")
    ap.add_argument("--gap-disc-lambda", type=float, default=0.0,
                    help="**C 组**: 同温度、同系数的**对照项**, 但作用在全局特征 o[-2] 上 —— "
                         "用于回答'是否只是加强原检索损失就能获得相同收益'。0=不加(默认)。")
    ap.add_argument("--disc-tau", type=float, default=0.1, help="判别约束的温度(固定 0.1, 不扫)")
    ap.add_argument("--diag-eval-guard", type=int, default=0,
                    help="1=在每次评测事件前后打印 **Python/NumPy/torch CPU/NPU 四路 RNG 的联合摘要**, "
                         "并在每个 epoch 开始时打印该 epoch 的采样行号摘要。**只观测, 不改动主评测流程**。"
                         "用途: 发现'评测事件改变后续训练采样'这类问题(2026-09-17 实测 eval_xacc 会消耗 Python random)。")
    ap.add_argument("--diag-steps", type=int, default=0,
                    help="诊断: >0 时只跑前 N 步, 每步打印指纹(批 ID / 输入校验和 / 各损失分量 / 主路径梯度范数 / "
                         "参数更新范数 / BN 缓冲校验和), 然后退出。用于核对控制组是否与同 seed 的原 DAC 逐位一致")
    ap.add_argument("--hn-k", type=int, default=4, help="每个 anchor 挖的硬负例数(默认4, 不取最难1个)")
    ap.add_argument("--hn-sample", type=int, default=512, help="bank 采样数(用训练集特征)")
    ap.add_argument("--hn-every", type=int, default=1, help="每多少 epoch 重建一次 bank")
    ap.add_argument("--loss-s2d", type=float, default=0.0,
                    help="结构性: 在 mse-DSA 之外再加 sat→drone 检索辅损失权重(0=关). "
                         "gap1=drone, gap2=sat, 故 sat→drone 行 = gap2@gap1.T; 侧重该方向以拉高 S@1.")
    ap.add_argument("--stage-gate", choices=["off", "static", "adaptive"], default="off",
                    help="**归一化 + 判别残差保留**模块, 插在 ConvNeXt stage1 输出后 / stage2 前, 两视图共享参数。"
                         "N=(F-mu)/sqrt(var+eps)(无仿射, 逐图逐通道在空间维上), R=F-N, out=N+g*R。"
                         "off=完全绕过(完整 DAC); static=g 为每通道可学习标量(非自适应对照); "
                         "adaptive=g=g_base+MLP(该图每通道空间均值, log std), hidden=max(C/16,8), 末层零初始化。"
                         "两组 gate 均初始化 0.99。**本轮固定: 不扫插入层/宽度/初值**。")
    ap.add_argument("--infonce-smooth", type=float, default=0.1,
                    help="**只作用于检索 InfoNCE** 的标签平滑(默认 0.1 = 原 DAC)。"
                         "分类项的平滑**仍固定 0.1**(它用另一个 criterion 对象) ⇒ 这是**单变量对照**。"
                         "0 = 去掉检索目标里的均匀平滑。**不扫这个系数**, 只比 0.1 与 0。")
    ap.add_argument("--dual-stem", type=int, default=0, choices=[0, 1],
                    help="**双 stem 结构对照**(2026-09-21): 卫星与无人机各一个输入 stem"
                         "(`Conv2d(3→128,4×4,s=4)+LayerNorm`, 共 +6528 参数), **其余完整共享**"
                         "(四个 stage、ClassBlock、proj/DSA 都不动)。两个 stem 由同一预训练 stem deepcopy, "
                         "初始数值相同、参数独立。1=启用;0=原始完整 DAC(默认, 路径与权重键都不变)。"
                         "⚠ dual-stem 模型在 eval 下**必须显式传视图**(sat/drone), 漏传直接报错。")
    ap.add_argument("--sem-align", choices=["off", "uniform", "adaptive"], default="off",
                    help="**地点监督校验的语义对齐**(2026-09-29)。off=完全绕过(完整 DAC, 与 β=0 一起时"
                         "**连钩子都不挂**, 主路径与随机流一字不变)。adaptive=逐对按 [r_s−r_d]_+ 选方向;"
                         "uniform=**逐对总权重匹配**的双向对照(两向各 u/2, u=|r_s−r_d|)。"
                         "教师端与权重 stop-grad, 学生端回传。z 取自全局头 classifier1 在 **Dropout 之前**的 BN 输出。")
    ap.add_argument("--sem-beta", type=float, default=0.0,
                    help="语义对齐项系数 β。**标定值见 RUN_LOG 2026-09-29(续5)**: β*=39.6, 由 P90≤0.20 那一项决定。"
                         "0 = 该项完全不进计算图(与 off 等效)。")
    ap.add_argument("--sem-temp", type=float, default=2.0, help="蒸馏温度 T(原定 2.0)")
    ap.add_argument("--mo-align", choices=["off", "same", "multi"], default="off",
                    help="**同格多观测的原型对齐**(2026-09-30 设计 / 10-07 修订)。off=完全绕过(λ=0 同理)。"
                         "same=B(主批次同一行再读一次,换增强); multi=C(同格**均匀抽**另一行)。"
                         "原型保留全部 B 个地点作候选(j∈E 取两图均值归一化, j∉E 取单图), "
                         "logits 为 k×B、标签是原批次地点索引、分母固定 B ⇒ 每个查询都有 B−1 个负例。"
                         "辅助前向**只取骨干 gap 且在 no_grad 下** ⇒ 不产生额外 BN 更新。")
    ap.add_argument("--mo-lambda", type=float, default=0.0,
                    help="原型项系数 λ。**标定规则**:λ₀=1.0 起, 用固定训练批次测 ρ=‖∇骨干(λ₀L_proto)‖/‖∇骨干(L_DAC)‖, "
                         "取 λ*=λ₀·min(0.05/median(ρ), 0.20/P90(ρ)), **只在 C(multi) 的实现上标定一次, B/C 共用同一个 λ**。")
    ap.add_argument("--mo-seed", type=int, default=20261007,
                    help="辅助流的种子(**专用** random.Random)。B/C 用同一值 ⇒ 抽行与增强参数配对一致, 只允许图像内容不同。")
    ap.add_argument("--rel-align", choices=["off", "uniform"], default="off",
                    help="**跨模态关系对齐**(2026-09-30 设计)。off=完全绕过(与 λ=0 一起时**不进计算图**)。"
                         "uniform=均匀、双侧回传: 对同一批对应地点, 用归一化 gap 描述子定义"
                         " r_ij^v=‖z_i^v−z_j^v‖/mean_{a≠b}‖z_a^v−z_b^v‖, 最小化 SmoothL1(r^s, r^d)。"
                         "不比较分类概率、不按置信度选教师、不要求同格、不增加同格样本。")
    ap.add_argument("--rel-lambda", type=float, default=0.0,
                    help="关系项系数 λ。**标定规则见 RUN_LOG 2026-09-30**:λ₀=1.0 起, 用固定训练批次测"
                         " ρ=‖∇骨干(λ₀L_rel)‖/‖∇骨干(L_DAC)‖, 取 λ*=λ₀·min(0.05/median(ρ), 0.20/P90(ρ))。"
                         "**只按训练批次标定, 不按验证 mAP 搜索。** 0 = 该项完全不进计算图。")
    ap.add_argument("--rel-eps", type=float, default=1e-6, help="关系式分母的 ε")
    ap.add_argument("--init-from", default="",
                    help="**仅用于接线检查**: 从给定 checkpoint 初始化(默认空 = 原预训练初始化)。"
                         "正式四次对照**不使用**本参数。")
    ap.add_argument("--label", default="", help="传感器标识, 如表头用的 ir/rgb")
    ap.add_argument("--seed", type=int, default=42, help="随机种子(复现/多样random)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not math.isfinite(args.backward_scale) or args.backward_scale <= 0:
        raise ValueError("backward-scale must be positive and finite")
    if args.backward_scale != 1.0 and args.dsa != "mse":
        raise ValueError("Fixed backward scaling is only validated for mse DSA")
    if args.mp:                      # 旧开关 = 采样+损失同时开, 且平滑 0 ⇒ 与历史行为逐位一致
        args.mp_sampling = 1
        args.mp_loss = 1

    # 协议审计: 把完整配置打进入日志, 使跨 run 的"协议是否一致"可直接核对(纯 print, 不消耗 RNG, 不影响权重)
    print("[CFG] " + " ".join(f"{k}={v}" for k, v in sorted(vars(args).items())), flush=True)

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    torch.npu.manual_seed_all(args.seed)
    dev = torch.device("npu:0"); torch.npu.synchronize(dev)

    # B0: 额外视图的变换序列用**专用 generator**, 不用全局 RNG —— 这样
    #   ① 控制组(--local-lambda 0)与 B0 在同 seed 下抽到**完全相同**的变换序列;
    #   ② 评测期抽变换不会扰动训练期的变换序列.
    xgen = torch.Generator().manual_seed(args.seed)
    xgen_eval = torch.Generator().manual_seed(args.seed + 10007)

    # ---- 训练数据集 (先建以确定 nclasses) ----
    ds = DACCitiesDataset(os.path.join(args.data, "splits", "train-19zl.csv"), args.data, args.img_size,
                          prob_flip=0.5, prob_rotate=0.75, shuffle_batch_size=args.batch_size)
    nclasses = ds.nclasses
    print(f"Train rows={len(ds)}  cells={len(ds.uniq)}  nclasses={nclasses}", flush=True)

    model = make_model(type("Opt", (), {"views": 2, "nclasses": nclasses, "block": 2,
                                        "triplet_loss": 0.3, "resnet": False,
                                        "backbone": args.backbone, "img_size": args.img_size,
                                        "stage_gate": args.stage_gate,
                                        "dual_stem": bool(args.dual_stem)})()).to(dev)
    model.train()
    os.makedirs(args.out, exist_ok=True)

    # 先采样(每格抽一张 / 每格成组), 使 len(ds) 反映真实每 epoch 样本数, 再建 loader 与调度器
    def _sample_epoch():
        """每轮的采样(含**等预算截取**)。⚠ 截取必须在这里做 —— 调度器用的是 `len(ds)`:
        `steps_per_epoch = len(ds)//bs` ⇒ 不截取的话成组采样会让总更新数、热身步数与 LR 轨迹一起变。"""
        if args.mp_sampling:
            ds.shuffle_mp(rows_per_cell=2)          # 每轮重新打乱格并抽组内样本(不固定子集)
            if args.mp_keep_rows:
                ds.samples = ds.samples[:args.mp_keep_rows]   # 只保留前 N 行 = 若干完整批次
        else:
            ds.shuffle(None, 64, 128)               # 原 one-per-cell(每轮重抽)

    _sample_epoch()
    n_epoch_samples = len(ds)                 # 每 epoch 实际喂的样本数(fly1 mse=488 / mp≈976)
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers,
                        shuffle=False, pin_memory=True, drop_last=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    # **拆开损失对象**(2026-09-21): 检索 InfoNCE 的标签平滑**独立可调**(默认 0.1 = 原 DAC 行为)。
    # ⚠ 绝不能直接改上面那个 `criterion` —— 它还被分类项 `cal_loss`、`--loss-s2d`、`--disc-lambda`,
    #   以及 `DSA_loss` 共用; 改它会把这些一起改掉, 那就不是**单变量**对照了。
    criterion_inf = nn.CrossEntropyLoss(label_smoothing=args.infonce_smooth)
    infonce = InfoNCE(loss_function=criterion_inf, device=dev)
    if args.dsa in ("adaptive", "adaptive2"):
        if args.dsa == "adaptive2":
            ada = AdaptiveDSA2(in_planes=model.model_1.in_planes, w_min=args.dsa_wmin, renorm=True).to(dev)
        else:
            ada = AdaptiveDSA(in_planes=model.model_1.in_planes).to(dev)
        disc_opt = torch.optim.AdamW(ada.disc.parameters(), lr=1e-4)
    else:
        ada = None
        dsa = DSA_loss(loss_function=criterion, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    if args.init_from:      # 仅接线检查用; 正式对照不传此参数 ⇒ 路径完全不变
        _sd = torch.load(args.init_from, map_location="cpu")
        model.load_state_dict(_sd)
        print(f"[init-from] 已从 {args.init_from} 初始化(**仅测试用**)", flush=True)
    # ---- 地点监督校验的语义对齐(2026-09-29): 钩子只在**确实启用**时挂 ----
    # ⚠ `sem_on` 同时要求 `--sem-beta > 0`: 这样 `--sem-align adaptive --sem-beta 0` 与 `off` **完全等价**
    #   (连一次多余的 Linear 都不算), 满足"β=0 能退回原主路径"的验收项。
    from sem_align import sem_logits_hook_holder, sem_align_loss
    sem_on = (args.sem_align != "off") and (args.sem_beta > 0.0)
    SEM = None
    if sem_on:
        _holder, _en, _dis, _h = sem_logits_hook_holder(model.model_1.classifier1)
        SEM = {"holder": _holder, "enable": _en, "disable": _dis}
        print(f"[sem-align] 启用: mode={args.sem_align} β={args.sem_beta} T={args.sem_temp}"
              f"  (教师端与权重 stop-grad;学生侧回传)", flush=True)
    else:
        print("[sem-align] off ⇒ 不挂任何钩子, 路径与完整 DAC 完全相同", flush=True)
    # ---- 跨模态关系对齐(2026-09-30): 同样只在**确实启用**时才进计算图 ----
    from rel_align import rel_align_loss
    rel_on = (args.rel_align != "off") and (args.rel_lambda > 0.0)
    # ---- 同格多观测原型对齐(2026-09-30 / 10-07) ----
    from multi_obs import proto_align_loss, applicable_positions, build_extra_batch
    mo_on = (args.mo_align != "off") and (args.mo_lambda > 0.0)
    # ★ **两条独立专用流**(用户 2026-10-07): 选行与增强分开 ⇒ B/C 的增强参数才能配对一致。
    MO_RNG_AUG = random.Random(args.mo_seed)          # 只用于增强
    MO_RNG_ROW = random.Random(args.mo_seed + 1)      # 只用于 C 的抽行(same 模式不碰)
    if mo_on:
        assert args.stage_gate == "off" and not args.dual_stem, \
            "mo-align 与 stage_gate/dual_stem 同时启用时, 辅助前向取骨干的方式需另行核对"
        print(f"[mo-align] 启用: mode={args.mo_align} λ={args.mo_lambda} mo_seed={args.mo_seed}"
              f"  (原型保留全部 B 个地点; 辅助前向仅取骨干 gap 且 no_grad)", flush=True)
    else:
        print("[mo-align] off ⇒ 该项完全跳过", flush=True)
    print(f"[rel-align] {'启用: mode=' + args.rel_align + ' λ=' + str(args.rel_lambda) + ' ε=' + str(args.rel_eps) + ' (均匀、双侧回传)' if rel_on else 'off ⇒ 该项不进计算图'}",
          flush=True)
    steps_per_epoch = max(1, n_epoch_samples // args.batch_size)   # 与采样后实际步数一致(如 61)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch

    def lr_lambda(s):
        if s < warmup_steps:
            return s / max(1, warmup_steps)
        prog = (s - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * prog)) ** 0.99

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    # **预算行**(纯 print, 不消耗 RNG): 使"总更新/热身/LR 是否与 A 对齐"可从日志直接核验
    print(f"[BUDGET] n_epoch_samples={n_epoch_samples} steps/epoch={steps_per_epoch} "
          f"total_updates={total_steps} warmup_steps={warmup_steps} "
          f"mp_sampling={args.mp_sampling} mp_keep_rows={args.mp_keep_rows}", flush=True)

    # ---- 评测: 全库 9500 gallery + val drone ----
    with open(os.path.join(args.data, "splits", "gallery.json")) as f:
        gallery = json.load(f)
    g_files = [g["glob"] for g in gallery]
    g_idx = torch.tensor([g["idx"] for g in gallery])
    val_df = pd.read_csv(os.path.join(args.data, "splits", "val-19zl.csv"), header=None)
    val_df.columns = ["sat", "ground", "anno"]
    val_q = [os.path.join(args.data, p) for p in val_df.ground.tolist()]
    val_gt = torch.tensor(val_df.sat.map(lambda x: int(x.split("/")[-1].split(".")[0])).tolist())
    sensor = val_df.ground.map(lambda x: "ir" if "/ir/" in x else "rgb")  # 跨传感器 per-sensor 评测
    print(f"ValQuery={len(val_q)}  Gallery={len(gallery)}", flush=True)

    # ---- sat->drone (修正): query=去重卫星, gallery=全体 drone, 正例=同格 val drone ----
    drone_files = sorted(glob.glob(os.path.join(args.data, "drone", "*.jpg")))
    drone_fname = {os.path.basename(p): i for i, p in enumerate(drone_files)}
    uniq_sats = val_df.drop_duplicates("sat").sat.tolist()          # 去重卫星 query
    sat2grounds = {s: val_df[val_df.sat == s].ground.tolist() for s in uniq_sats}
    sat_q = [os.path.join(args.data, s) for s in uniq_sats]
    satellite_pos_sets = [set(drone_fname[os.path.basename(os.path.join(args.data, g))] for g in grounds)
                          for grounds in sat2grounds.values()]
    print(f"  sat->drone(修正): sat_q={len(uniq_sats)}  drone_gallery={len(drone_files)}", flush=True)

    val_t = A.Compose([A.Resize(args.img_size, args.img_size, interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
                       A.Normalize(MEAN, STD), ToTensorV2()])

    EVAL_BATCH = 8  # 384 下 batch 过大会致 NPU 激活不稳定; 用已证稳妥值
    def encode(paths, view=None):
        """`view` 必须与图像类型一致('sat'=卫星, 'drone'=无人机)。
        dual-stem 模型下这是**必需**的(漏传会在 build_convnext.forward 里直接报错);
        非 dual 模型忽略该参数, 路径与原来逐位相同。"""
        feats = []
        model.eval()
        with torch.no_grad():
            for i in range(0, len(paths), EVAL_BATCH):
                x = torch.stack([val_t(image=read_img(p))["image"] for p in paths[i:i + EVAL_BATCH]]).to(dev)
                out = model(x, view=view)           # eval -> (gap, part)
                feats.append(F.normalize(out[-2], dim=-1).cpu())
        return torch.cat(feats)

    def eval_xacc(n_img=8, n_trial=3):
        """留出集"局部内容匹配"这条线的读数: 用 val 无人机图 + **每次新抽**的变换, 算 144 类逐格对应准确率.

        与训练期的区别: (1) 图像是留出集(没训过), (2) 变换用独立 generator,
        故这个数字**不能**靠记住训练场景或记住变换来刷 —— 它涨了才是真的内容对应在变好.
        纯诊断, 不影响训练(no_grad + eval 模式 + 专用 generator)."""
        xs = torch.stack([val_t(image=read_img(p))["image"] for p in val_q[:n_img]]).to(dev)
        model.eval()
        ac = []
        with torch.no_grad():
            fA = model.model_1(xs, view="drone")[-1].flatten(2)   # 诊断只用无人机图 ⇒ 显式 drone
            for _ in range(n_trial):
                kk, ff, di, dj = draw_xform(xgen_eval, args.local_shift)
                xB, src, valid = make_xview(xs, kk, ff, di, dj)
                fB = model.model_1(xB)[-1].flatten(2)
                _, a, _ = local_corr_loss(fA, fB, src, valid, args.local_tau)
                ac.append(a)
        return float(np.mean(ac)) * 100

    def evaluate():
        # ---- drone -> satellite: query=drone, ref=卫星 gallery ----
        g_feat = encode([os.path.join(args.data, g) for g in g_files], view="sat")
        q_feat = encode(val_q, view="drone")
        sim = q_feat @ g_feat.T
        top = sim.topk(10, dim=1).indices
        ir_m = torch.tensor((sensor == "ir").values)
        rgb_m = torch.tensor((sensor == "rgb").values)

        def _sub(mask, name):
            if int(mask.sum()) == 0:
                return
            o = [float((g_idx[top[mask, :r]] == val_gt[mask].unsqueeze(1)).any(1).float().mean()) * 100
                 for r in (1, 5, 10)]
            print(f"    [{name:5s}] R@1/5/10 = {o[0]:.2f}/{o[1]:.2f}/{o[2]:.2f}", flush=True)

        print(f"  [drone->sat {'(' + args.label + ')' if args.label else ''}]", flush=True)
        _sub(torch.ones(len(val_gt), dtype=bool), "mixed")
        _sub(ir_m, "ir")
        _sub(rgb_m, "rgb")
        res = {}
        for r in (1, 5, 10):
            res[f"R@{r}"] = float((g_idx[top[:, :r]] == val_gt.unsqueeze(1)).any(1).float().mean()) * 100

        # ---- satellite -> drone (修正): 去重卫星, 同格多正例, mAP ----
        q2 = encode(sat_q, view="sat")
        d2 = encode(drone_files, view="drone")
        s2d = corrected_s2d(q2, d2, satellite_pos_sets)      # 返回 R@k/mAP; 映射为 S@k
        res.update({"S@1": s2d["R@1"], "S@5": s2d["R@5"], "S@10": s2d["R@10"], "mAP": s2d["mAP"]})
        print(f"    [sat->drone 修正] S@1/5/10 = {res['S@1']:.2f}/{res['S@5']:.2f}/{res['S@10']:.2f}  mAP={res['mAP']:.2f}", flush=True)
        return res

    bank_r = bank_q = bank_cells = None
    if args.hard_neg:
        def build_bank():
            """用训练集特征(no_grad)编码 hn_sample 个样本 → 卫星/drone 特征 bank + cell id(挖硬负例用)."""
            model.eval()
            n = min(args.hn_sample, len(ds.rows))
            idxs = random.sample(range(len(ds.rows)), n)
            sr = encode([os.path.join(args.data, ds.sat[i]) for i in idxs], view="sat").to(dev)
            dq = encode([os.path.join(args.data, ds.ground[i]) for i in idxs], view="drone").to(dev)
            cs = torch.tensor([ds.cell[i] for i in idxs], device=dev)
            model.train()
            return sr, dq, cs
        bank_r, bank_q, bank_cells = build_bank()

    def grad_conflict_diag():
        """记录 检索+分类(loss_main) vs DSA(λ·loss_dsa) 的梯度冲突诊断 —— 为动态门控打底。
        关键: ①**不改变训练更新** —— 用 model.eval() 前向(不更新 BN/running, 关 dropout), 只做 2 次
        backward + 末尾 opt.zero_grad(), 不 opt.step, 不把诊断梯度累积进优化器.grad; 保存/恢复 RNG。
        ②**只用共享参数**统计(两损失都触及的编码器参数), 排除只属 DSA 头/只属分类头的独立参数。
        ③夹角本身不看强度; 强度用 λ·|DSA梯度| / |主任务梯度|。"""
        if not args.dsa_gate or args.dsa in ("adaptive", "adaptive2"):   # 仅 mse + gate=1 时 dsa 模块存在
            return
        # ===== 2026-09-19 修正(用户审计指出, 两个缺口一并补齐) =====
        # ① **快照必须在取批次之前**: `next(iter(loader))` 会创建 DataLoader 迭代器(从全局 torch RNG 抽
        #    base_seed 并起 worker), 本身消耗随机状态 ⇒ 原先快照在它之后, 等于把这部分消耗留在外面。
        # ② **try/finally**: 异常路径也必须还原, 否则中途异常就把污染留在训练里。
        # ③ 一并还原**模型模式**(原先只做 model.train(), 不还原进入前的模式)。
        # ④ Python / NumPy RNG 也纳入快照。
        was_training = model.training
        rng_cpu = torch.random.get_rng_state()
        rng_npu = None
        if hasattr(torch, "npu"):
            try: rng_npu = torch.npu.get_rng_state()
            except Exception: rng_npu = None
        rng_py = random.getstate()
        rng_np = np.random.get_state()
        bn_saved = {m: (m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone())
                    for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)}

        def _restore():   # 还原 RNG(CPU/NPU/Python/NumPy) + BN running stats + 模型模式
            torch.random.set_rng_state(rng_cpu)
            if rng_npu is not None:
                try: torch.npu.set_rng_state(rng_npu)
                except Exception: pass
            random.setstate(rng_py)
            np.random.set_state(rng_np)
            with torch.no_grad():
                for m, (rm, rv, rn) in bn_saved.items():
                    m.running_mean.copy_(rm); m.running_var.copy_(rv); m.num_batches_tracked.copy_(rn)
            model.train(was_training)

        try:
            try:
                q, r, ids, lbl = next(iter(loader))
            except StopIteration:
                return
            q = q.to(dev); r = r.to(dev); lbl = lbl.to(dev)
            model.train()                                 # 必须 train 前向, 才能拿 5元组(o1[0]=pfeat_align 3D)给 DSA_loss
            o1, o2 = model(q, r); gap1, gap2 = o1[-2], o2[-2]
            lmd = args.dsa_lambda * args.dsa_gate
            loss_main = (1.0 * infonce(gap1, gap2, model.logit_scale.exp())
                         + 0.1 * cal_loss(o1[1], lbl, criterion) + 0.1 * cal_loss(o2[1], lbl, criterion))
            loss_dsa_raw = dsa(o1[0], o2[0], model.logit_scale_blocks.exp())    # **未加权**
            loss_dsa_t = lmd * loss_dsa_raw                                     # 加权(训练里用的)
            opt.zero_grad(); loss_main.backward(retain_graph=True)
            mgrads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
            opt.zero_grad(); loss_dsa_raw.backward()             # 对**未加权** DSA 求梯度
            dgrads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
            opt.zero_grad()                                  # 清诊断梯度, 不污染优化器
            shared = [n for n in mgrads if n in dgrads]      # 共享参数(排除只属DSA头/分类头的独立头)
            if not shared:
                return
            gm = torch.cat([mgrads[n].flatten() for n in shared])
            gd = torch.cat([dgrads[n].flatten() for n in shared])       # = ‖∂L_DSA/∂θ‖(**未加权**)
            cos = float(F.cosine_similarity(gm.unsqueeze(0), gd.unsqueeze(0)).item())
            neg = sum(1 for n in shared
                      if float(F.cosine_similarity(mgrads[n].reshape(-1).unsqueeze(0),
                                                   dgrads[n].reshape(-1).unsqueeze(0)).item()) < 0)
            # 2026-09-19 修正(用户审计指出): 原先对**已乘过 λ** 的梯度再乘一次 lmd ⇒ 报出 λ²。
            # 现在 dgrads 取的是**未加权** L_DSA 的梯度, 故两个范数都要报:
            #   未加权比 = ‖∂L_DSA‖/‖∂L_main‖ ;  加权比 = λ·‖∂L_DSA‖/‖∂L_main‖(训练时实际作用强度)
            nm, nd = float(gm.norm()), float(gd.norm())
            print(f"  [grad-conflict] shared={len(shared)} cos(主,DSA)={cos:+.3f} "
                  f"负夹角比例={neg/max(1,len(shared)):.2f}  "
                  f"‖∂L_DSA/∂θ‖/‖∂L_main/∂θ‖={nd/(nm+1e-9):.4f}(未加权)  "
                  f"λ·该比={lmd*nd/(nm+1e-9):.4f}(加权, 训练实际作用)  λ={lmd:.2f} "
                  f"‖gm‖={nm:.4e} ‖gd‖={nd:.4e}", flush=True)
        finally:
            _restore()                                   # 无条件还原(正常/异常/提前 return 都走这里)

    def _bn_list():
        return [m for m in model.modules()
                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]

    # ---- 诊断指纹的辅助函数: 一律用**摘要**, 不用求和 ----
    # 为什么不用求和(用户 2026-09-17 指出, 三条都会把"不同"读成"相同"):
    #   ① 求和相同不能证明样本集合与顺序相同(且本处的 ids 是卫星格号, 区分不了同格的不同无人机图);
    #   ② **旋转/翻转保持像素总和** —— 增强不同也可能通过;
    #   ③ NPU 求和本身的归约顺序有 ~1e-7 相对噪声, 会掩盖小差异。
    def _h16(b):
        import hashlib
        return hashlib.blake2b(b, digest_size=8).hexdigest()

    def _diag_tensor_hash(t):
        """CPU 连续张量的 blake2b 摘要(逐元素敏感; 在 CPU 上算, 避免 NPU 归约顺序噪声)。"""
        if t is None:
            return "-"
        with torch.no_grad():
            a = t.detach().to("cpu", torch.float32).contiguous()
            return _h16(a.numpy().tobytes())

    def _diag_rows_hash(ds, k, bs):
        """该步批次的**有序样本行号 + 图像相对路径**摘要。
        口径: loader 是 shuffle=False + drop_last=True, 故**本 epoch 内**第 k(0-based)批 = ds.samples[k*bs : (k+1)*bs]。
        ⚠ 必须用**本 epoch 内**的批序号: 先前误用全局步计数, 跨 epoch 后 (k*bs) 超出 len(ds.samples),
           Python 切片会安静地返回空列表 ⇒ 哈希恒定不变, 会被误读成"样本一致"。路径一起入摘要, 
          行号相同但对象文件不同也能被发现。"""
        i0, i1 = k * bs, (k + 1) * bs
        rows = ds.samples[i0:i1]
        s = "|".join(f"{i}:{ds.ground[i]}:{ds.sat[i]}" for i in rows)
        return _h16(s.encode())

    def _diag_param_hash(m):
        """**全部参数**按稳定顺序的摘要(元素级、对重排敏感)。这是"逐参数差异检查"的可比量,
        而不是 Σp / Σp² —— 后者对元素重排不敏感。"""
        import hashlib
        h = hashlib.blake2b(digest_size=8)
        with torch.no_grad():
            for name, p in m.named_parameters():
                h.update(name.encode())
                a = p.detach().to("cpu", torch.float32).contiguous()
                h.update(a.numpy().tobytes())
        return h.hexdigest()

    def _diag_bn_hash(m):
        """全部 BN 缓冲(running_mean/var/num_batches_tracked)的摘要。"""
        import hashlib
        h = hashlib.blake2b(digest_size=8)
        with torch.no_grad():
            for name, b in m.named_buffers():
                h.update(name.encode())
                h.update(b.detach().to("cpu").contiguous().numpy().tobytes())
        return h.hexdigest()

    def _diag_grad_hash(m):
        """**选定参数**的梯度摘要(逐元素、对重排敏感)。用户要求: 梯度范数不能替代逐参数差异检查。
        选定方式: 按 named_parameters 顺序等距抽样 + 首尾, 覆盖骨干各段与各分支头部, 共 ~12 个张量;
        不取全部是为了控制每步摘要开销(全部参数梯度另 ~350MB)。"""
        import hashlib
        ps = [(n, p) for n, p in m.named_parameters()]
        idx = sorted(set([0, len(ps) - 1] + list(range(0, len(ps), max(1, len(ps) // 10)))))
        h = hashlib.blake2b(digest_size=8)
        with torch.no_grad():
            for i in idx:
                n, p = ps[i]
                h.update(n.encode())
                if p.grad is None:
                    h.update(b"<none>")
                else:
                    h.update(p.grad.detach().to("cpu", torch.float32).contiguous().numpy().tobytes())
        return h.hexdigest()

    def _guard_rng():
        """Python / NumPy / torch CPU / NPU **四路** RNG 的联合摘要。
        为什么必须含 Python: 数据采样 `DACCitiesDataset.shuffle` 用的是 `random.shuffle/choice`,
        而评测里的 `val_t`(Albumentations)会消耗 Python `random` —— `_diag_rng_hash` 只含 torch 两路, 覆盖不到。"""
        import hashlib, pickle
        h = hashlib.blake2b(digest_size=8)
        h.update(pickle.dumps(random.getstate()))
        # 2026-09-19 修正(用户审计指出): 手选字段永远漏 —— 先前漏了位置, 补上位置后**又漏了
        # `has_gauss` 与 `cached_gaussian`**(两次正态抽样之间算法名/数组/位置可全同, 缓存状态却不同)。
        # ⇒ 直接序列化**完整** get_state(), 不再手选字段。
        h.update(pickle.dumps(np.random.get_state()))
        h.update(torch.get_rng_state().numpy().tobytes())
        try:
            h.update(torch.npu.get_rng_state().cpu().numpy().tobytes())
        except Exception:
            h.update(b"no-npu")
        return h.hexdigest()

    def _guard_rows(ds):
        """该 epoch 的**完整采样行号顺序**摘要(shuffle 之后调用)。"""
        import hashlib
        h = hashlib.blake2b(digest_size=8)
        h.update(repr(list(ds.samples)).encode())
        return h.hexdigest()

    def _diag_rng_hash():
        """**CPU 与 NPU RNG 当前状态的联合摘要**。
        这是隔离是否成功的**最强判据**: 随机数的抽取次数由代码路径唯一决定, 与 NPU 反向的数值噪声无关,
        故"关闭辅助路径"与"开启但隔离"两种情形下, 每步之后的 RNG 状态应**逐位相同**; 不隔离则会分叉。
        比 loss 之类的数值量干净得多(那些带 NPU 重复误差)。"""
        import hashlib
        h = hashlib.blake2b(digest_size=8)
        h.update(torch.get_rng_state().numpy().tobytes())
        try:
            h.update(torch.npu.get_rng_state().cpu().numpy().tobytes())
        except Exception:
            h.update(b"no-npu-rng")
        return h.hexdigest()

    class _isolate_aux:
        """辅助路径的状态隔离: **额外前向不得改变主路径(原 DAC)的随机条件与 BN 统计**.

        为什么需要: 额外前向在 train 模式下会 (a) 消耗主进程 CPU/NPU 的 RNG(dropout),
        (b) 更新 BN 的 running_mean/var/num_batches_tracked。两者都是**跨步持久**的状态:
        前者让之后每一步的 dropout mask 与 DataLoader worker 的增强种子都变了, 后者改的是持久缓冲。
        结果就是"同 seed 的原 DAC 与控制组其实不在同一组随机训练条件上", 于是 λ=0 时训练过程**并不退回 DAC**。

        做法: 进入时快照 RNG 状态, 并把全部 BN 临时切到 **eval 模式**, 退出时**无条件还原**(异常也还原)。
        · **BN 用 eval 模式而不是"事后恢复缓冲"**: 起初我用 `running_mean.copy_()` 把辅助前向写过的
          缓冲恢复回去, 结果触发
          `RuntimeError: one of the variables needed for gradient computation has been modified by an
          inplace operation` —— 因为那是对**主前向 autograd 图所依赖张量**的原地写, 破坏了版本计数器。
          改成 eval 模式后辅助前向**根本不写任何缓冲**, 从源头消除该问题(也无需恢复)。
        · 恢复 RNG  ⇒ 主路径每一步抽到的随机数与"从未发生额外前向"完全一致, 辅助前向自身仍每步拿到
          不同随机数(借该步主前向之后的状态并被还原), 不会退化成固定 mask。
        · BN 走 eval(用 running stats)不改变**辅助分支**的参数梯度, 故 λ>0 时局部项照常生效;
          λ=0 时该分支梯度为 0, 主路径完全不受影响。"""
        def __enter__(self):
            self.rng = torch.get_rng_state()
            self.npu_rng = torch.npu.get_rng_state()
            self.py_rng = random.getstate()          # 防护: 辅助路径目前不消耗 Python random, 但一并隔离
            self.np_rng = np.random.get_state()
            self.bn = [(m, m.training) for m in _bn_list()]
            for m, _ in self.bn:
                m.eval()                     # 辅助前向不得写 running stats
            return self

        def __exit__(self, *exc):
            for m, was in self.bn:
                m.train(was)
            torch.set_rng_state(self.rng)
            torch.npu.set_rng_state(self.npu_rng)
            random.setstate(self.py_rng)
            np.random.set_state(self.np_rng)
            return False

    def xview_step(query, o1):
        """B0: 对**无人机视图**做一次格对齐几何变换, 额外前向一次, 用已知对应算局部项.

        边界(见 prep/xview.py 的设计边界):
         - 额外视图由变换后的 query 单独前向得到, **不进入** InfoNCE 候选库 —— 原批的对比关系完全不变,
           同图异视图不会被当成负例.
         - 局部项作用在 backbone 空间特征 part_features(B,C,12,12) 上, 不是 DSA 的 W 块.
         - 目标由几何映射给出(整格对齐, 无插值); 无平移时是全 144 格的置换, 有平移时只取有效重叠区.
        `--xview-isolate 1`(默认) 时整个额外前向包在 `_isolate_aux` 里, 使 λ_local=0 时训练过程**真正退回 DAC**。
        返回 (loss, acc, n_valid). acc 是 144 类逐格对应的 top-1 准确率, 随机水平 1/144=0.69%."""
        xk, xfl, xdi, xdj = draw_xform(xgen, args.local_shift)   # 专用 generator, 本就不碰主 RNG
        xB, xsrc, xvalid = make_xview(query, xk, xfl, xdi, xdj)
        if args.xview_isolate:
            with _isolate_aux():
                fB = model.model_1(xB)[-1].flatten(2)   # train 模式返回 5 元组; [-1] = part_features
        else:
            fB = model.model_1(xB)[-1].flatten(2)       # 旧行为(不复位), 仅供对照实验
        return local_corr_loss(o1[-1].flatten(2), fB, xsrc, xvalid, args.local_tau)

    best = 0.0
    diag_done = False
    diag_n = 0      # 诊断用**全局**步计数(steps 每 epoch 归零, 不能用它判 diag-steps)
    for epoch in range(1, args.epochs + 1):
        _sample_epoch()                          # 每 epoch 重抽(成组采样时含等预算截取)
        if args.hard_neg and args.hn_every > 0 and epoch % args.hn_every == 0:
            bank_r, bank_q, bank_cells = build_bank()   # 定期用当前模型挖硬负例特征
        if args.diag_eval_guard:
            print(f"[GUARD] ep={epoch} 采样后 rows={_guard_rows(ds)} rng={_guard_rng()}", flush=True)
        t0 = time.time(); ep_loss, ep_inf, ep_cls, ep_dsa, steps = 0, 0, 0, 0, 0
        ep_x, ep_xacc, ep_xn = 0.0, 0.0, 0
        ep_disc = 0.0; ep_gdisc = 0.0
        ep_sem = 0.0; ep_sem_nz = 0.0; ep_sem_n = 0; ep_sd = 0.0; ep_ds = 0.0
        ep_rel = 0.0; ep_rel_n = 0
        ep_mo = 0.0; ep_mo_n = 0; ep_mo_k = 0.0
        model.train()
        for query, reference, ids, labels in loader:
            query = query.to(dev); reference = reference.to(dev); labels = labels.to(dev); ids = ids.to(dev)
            if SEM is not None:
                SEM["enable"]()                      # 只在**本步训练前向**期间捕获侧信道
            o1, o2 = model(query, reference)
            if SEM is not None:
                SEM["disable"]()
            gap1, gap2 = o1[-2], o2[-2]
            if args.mp_loss:
                loss = multi_pos_infonce_smooth(gap1, gap2, ids, model.logit_scale.exp(), args.mp_smooth)
            elif args.hard_neg and bank_r is not None:
                loss = hard_neg_infonce(gap1, gap2, ids, model.logit_scale.exp(),
                                        bank_r, bank_cells, args.hn_k, bank_q, bank_cells)
            else:
                loss = infonce(gap1, gap2, model.logit_scale.exp())
            loss_cls = cal_loss(o1[1], labels, criterion) + cal_loss(o2[1], labels, criterion)
            if args.dsa in ("adaptive", "adaptive2"):
                w = ada.domain_gap_weight(gap1, gap2)                       # detached (B,) 逐样本权重
                loss_dsa = ada(o1[0], o2[0], model.logit_scale_blocks.exp(), w)
                lossall = 1.0 * loss + 0.1 * loss_cls + 0.6 * loss_dsa
                opt.zero_grad(); lossall.backward()
                torch.nn.utils.clip_grad_value_(model.parameters(), 100.0)
                opt.step(); sched.step()
                # 判别器只在 no_grad 的 encoder 特征上学, 不把梯度回传编码器
                disc_opt.zero_grad()
                ada.disc_loss(gap1.detach(), gap2.detach()).backward()
                disc_opt.step()
            else:
                loss_dsa = None
                if args.dsa_gate:
                    # 非对称 DSA(2026-09-19): 只在**本项**上对指定一侧 detach,
                    # 不改损失算子、不改另一项的梯度(o1[-2]/o1[1] 未受影响)。
                    z_d, z_s = o1[0], o2[0]
                    if args.dsa_grad_target == "drone":        # 仅无人机路径回传 ⇒ 卫星侧 detach
                        z_s = z_s.detach()
                    elif args.dsa_grad_target == "satellite":  # 仅卫星路径回传 ⇒ 无人机侧 detach
                        z_d = z_d.detach()
                    loss_dsa = dsa(z_d, z_s, model.logit_scale_blocks.exp())   # 空间特征余弦对齐
                lmd = args.dsa_lambda * args.dsa_gate                                # 实际 DSA 系数 = λ*gate
                # 分类项权重可调(--cls-lambda, 默认 0.1); 设 0 时**仍然计算 loss_cls 供日志观测**,
                # 只把系数置零 —— 前向路径与随机流完全不变。
                lossall = (1.0 * loss + args.cls_lambda * loss_cls +
                           (lmd * loss_dsa if loss_dsa is not None else 0.0))
                # ---- 语义对齐项(默认不启用 ⇒ 不改变任何路径) ----
                loss_sem = None
                if sem_on:
                    _zz = SEM["holder"]["z"]
                    assert len(_zz) == 2, f"语义对齐侧信道应捕获 2 次(先 drone 后 sat), 实际 {len(_zz)}"
                    loss_sem, _sem_stat = sem_align_loss(_zz[0], _zz[1], labels,
                                                         args.sem_align, args.sem_temp)
                    lossall = lossall + args.sem_beta * loss_sem
                    ep_sem += float(loss_sem)
                    ep_sem_nz += _sem_stat["a_nz"]; ep_sem_n += 1
                    ep_sd += _sem_stat["a_sd_sum"]; ep_ds += _sem_stat["a_ds_sum"]
                # ---- 关系对齐项(默认不启用 ⇒ 不改变任何路径) ----
                loss_rel = None
                if rel_on:
                    loss_rel, _rel_stat = rel_align_loss(gap1, gap2, args.rel_eps)
                    lossall = lossall + args.rel_lambda * loss_rel
                    ep_rel += float(loss_rel); ep_rel_n += 1
                # ---- 同格多观测原型项(默认不启用 ⇒ 完全跳过) ----
                loss_mo = None
                if mo_on:
                    # ⚠ 本批各行对应的 CSV 行号: loader 为 shuffle=False + drop_last ⇒ 第 steps 批 = ds.samples[steps*bs:(steps+1)*bs]
                    _rows = ds.samples[steps * args.batch_size:(steps + 1) * args.batch_size]
                    assert len(_rows) == len(ids), f"批行数不符: {len(_rows)} vs {len(ids)}"
                    assert all(ds.cell[_rows[j]] == int(ids[j]) for j in range(len(_rows))), \
                        "ds.samples 切出的行与批内格 ID 不一致(采样口径变了?)"
                    _pos = applicable_positions(ds, _rows)
                    _bak = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                            torch.npu.get_rng_state() if dev.type == "npu" else None)
                    try:
                        _xe, _pos = build_extra_batch(ds, _rows, _pos, args.mo_align, MO_RNG_ROW, MO_RNG_AUG, ds.base_transform)
                        if _xe is not None:
                            with torch.no_grad():      # ★ 只取骨干 gap; 不经分类头 ⇒ 无额外 BN 更新
                                _ge, _ = model.model_1.convnext(_xe.to(dev))
                            loss_mo, _mo_stat = proto_align_loss(gap1, _ge, gap2, _pos,
                                                                 model.logit_scale.exp(), len(ids))
                            lossall = lossall + args.mo_lambda * loss_mo
                            ep_mo += float(loss_mo); ep_mo_n += 1; ep_mo_k += _mo_stat["k"]
                    finally:
                        # ★ 还原全局 RNG(python/numpy/torch/npu) ⇒ 辅助流程**不改变主随机流**
                        random.setstate(_bak[0]); np.random.set_state(_bak[1]); torch.set_rng_state(_bak[2])
                        if _bak[3] is not None:
                            torch.npu.set_rng_state(_bak[3])
                if args.loss_s2d > 0:
                    # 结构性辅助: 强调 sat→drone 方向(卫星 query 检索无人机)。
                    # gap1=drone(参考), gap2=sat(这里作查询), 配对为对角, 负样本为批内其它 drone。
                    f1 = F.normalize(gap1, dim=-1); f2 = F.normalize(gap2, dim=-1)
                    logits_s2d = model.logit_scale.exp() * (f2 @ f1.T)     # (B,B)
                    lbl = torch.arange(f2.size(0), device=dev)
                    s2d_loss = criterion(logits_s2d, lbl)
                    lossall = lossall + args.loss_s2d * s2d_loss
                # ---- B/C 组: 批内跨模态判别约束(默认 λ=0 ⇒ 完全不进计算图, 不改变任何路径) ----
                if args.disc_lambda > 0 or args.gap_disc_lambda > 0:
                    # 断言 one-per-cell: 对角必须是唯一正例, 否则该约束的语义不成立
                    assert ids.unique().numel() == ids.numel(), \
                        f"启用判别约束要求批内格 ID 唯一(one-per-cell), 实际 {ids.tolist()}"
                if args.disc_lambda > 0:
                    loss_disc = batch_disc_loss(o1[0], o2[0], args.disc_tau, criterion)
                    lossall = lossall + args.disc_lambda * loss_disc
                    ep_disc += float(loss_disc)
                if args.gap_disc_lambda > 0:
                    loss_gdisc = batch_disc_loss(o1[-2], o2[-2], args.disc_tau, criterion)
                    lossall = lossall + args.gap_disc_lambda * loss_gdisc
                    ep_gdisc += float(loss_gdisc)
                loss_x = None
                if args.xview and steps % args.local_every == 0:
                    loss_x, xacc, xnv = xview_step(query, o1)
                    lossall = lossall + args.local_lambda * loss_x
                    ep_x += float(loss_x); ep_xacc += xacc; ep_xn += 1
                opt.zero_grad()
                backward_unscaled(lossall, model.parameters(), args.backward_scale)
                torch.nn.utils.clip_grad_value_(model.parameters(), 100.0)
                if args.diag_steps:
                    gn = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum())
                                       for p in model.parameters() if p.grad is not None))
                opt.step(); sched.step()
                if args.diag_steps:
                    diag_n += 1
                    print("[DIAG] " + " ".join([
                        f"ep={epoch}",
                        f"step={steps+1}",
                        f"n={diag_n}",
                        # ↓ 输入同一性: 用**有序样本行号**+**CPU 连续张量的 blake2b 摘要**, 不用求和。
                        #   求和既不能证明样本集合/顺序相同(同格不同无人机图的格号相同), 又对旋转/翻转不变
                        #   (像素总和守恒), 还会被 NPU 归约顺序噪声污染 —— 三条都会把"不同"读成"相同"。
                        f"rows={_diag_rows_hash(ds, steps, args.batch_size)}",
                        f"hQ={_diag_tensor_hash(query)}",
                        f"hR={_diag_tensor_hash(reference)}",
                        f"lbl={_diag_tensor_hash(labels)}",
                        # ↓ 主路径状态: 逐参数摘要(不是求和 —— 求和对元素重排不敏感), 加梯度范数与 BN 摘要
                        f"ph={_diag_param_hash(model)}",
                        f"Linf={float(loss):.7e}",
                        f"Lcls={float(loss_cls):.7e}",
                        f"Ldsa={float(loss_dsa) if loss_dsa is not None else -1.0:.7e}",
                        f"Lx={float(loss_x) if loss_x is not None else -1.0:.7e}",
                        f"gnorm={gn:.7e}",
                        f"gh={_diag_grad_hash(model)}",
                        f"bh={_diag_bn_hash(model)}",
                        f"rh={_diag_rng_hash()}",
                    ]), flush=True)
                    diag_done = diag_n >= args.diag_steps
            ep_loss += lossall.item(); ep_inf += loss.item(); ep_cls += loss_cls.item(); steps += 1
            if loss_dsa is not None: ep_dsa += loss_dsa.item()
            if diag_done:
                break
        if diag_done:
            # 诊断模式:**独立完成标记 + 正常返回**, 不再落到正式结果打印(那里 best_s1 未赋值会抛 UnboundLocalError)
            print(f"[DIAG] DONE 共 {diag_n} 步(全局计数; 此前误写为按 epoch 归零的 steps)", flush=True)
            return
        n = max(1, steps)
        ep_loss /= n; ep_inf /= n; ep_cls /= n; ep_dsa /= n
        ep_sem /= n; _sem_nz = (ep_sem_nz / ep_sem_n) if ep_sem_n else float('nan')
        ep_rel /= n
        ep_mo /= n; _mo_k = (ep_mo_k / ep_mo_n) if ep_mo_n else float('nan')
        xmsg = ""
        if args.disc_lambda > 0: xmsg = f" disc={ep_disc/max(1,steps):.4f}"
        if args.gap_disc_lambda > 0:
            xmsg = (xmsg if args.disc_lambda > 0 else "") + f" gdisc={ep_gdisc/max(1,steps):.4f}"
        if args.xview and ep_xn:
            xmsg = (f" xview={ep_x/ep_xn:.3f} xacc={ep_xacc/ep_xn*100:.2f}%"
                    f"(随机={100.0/(GRID*GRID):.2f}%)")
        _tot_dir = (ep_sd + ep_ds)
        _smsg = (f" sem={ep_sem:.5f} 非零a={_sem_nz:.4f}"
                 f" 方向占比 s→d={ep_sd/_tot_dir if _tot_dir > 0 else float('nan'):.3f}/"
                 f"d→s={ep_ds/_tot_dir if _tot_dir > 0 else float('nan'):.3f}"
                 f" T={args.sem_temp} β={args.sem_beta}" if sem_on else "")
        _rmsg = (f" rel={ep_rel:.6f} λ={args.rel_lambda}" if rel_on else "")
        _mmsg = (f" mo={ep_mo:.6f} k均={_mo_k:.2f} λ={args.mo_lambda}" if mo_on else "")
        print(f"[epoch {epoch}/{args.epochs}] loss={ep_loss:.4f} (inf={ep_inf:.3f} cls={ep_cls:.3f} dsa={ep_dsa:.3f}){xmsg}{_smsg}{_rmsg}{_mmsg} "
              f"lr={opt.param_groups[0]['lr']:.2e} time={time.time()-t0:.0f}s", flush=True)
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            # 跨评测事件的状态检查(**只观测, 不改动主评测流程**) —— 见 --diag-eval-guard 说明
            if args.diag_eval_guard:
                print(f"[GUARD] ep={epoch} 评测前 rng={_guard_rng()}", flush=True)
            res = evaluate()
            if args.xview and args.eval_xacc:
                res["xAcc"] = eval_xacc()        # 留出集逐格对应准确率(%), 随机水平 0.69%
            if args.diag_eval_guard:
                print(f"[GUARD] ep={epoch} 评测后 rng={_guard_rng()}"
                      f"  (两侧不同 ⇒ 该评测事件改变了训练侧的随机状态; 逐 epoch 对比两次 run 的该行即可发现)",
                      flush=True)
            print("  [EVAL]  " + "  ".join(f"{k}={v:.1f}" for k, v in res.items()), flush=True)
            torch.save(model.state_dict(), os.path.join(args.out, f"weights_e{epoch}.pth"))
            if res["mAP"] > best:                     # 按关心方向(sat→drone)的 mAP 挑最优权重
                best = res["mAP"]
                best_s1 = res["S@1"]
                torch.save(model.state_dict(), os.path.join(args.out, "weights_best.pth"))
            if args.grad_every > 0 and epoch % args.grad_every == 0:
                grad_conflict_diag()
        model.train()
    print(f"DONE best_sat2drone_mAP={best:.2f} (S@1={best_s1:.2f}) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
