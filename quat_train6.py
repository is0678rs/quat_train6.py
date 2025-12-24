import os
import time
import json
import traceback
import argparse
from datetime import datetime, timedelta, timezone
from typing import Optional, List, Tuple

import cv2
import numpy as np
import pandas as pd
import requests

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from torchvision.models import resnet50


# ============================================================
# Slackにエラーメッセージを送信
# ============================================================
def slack_post(slack_url: Optional[str], message: str) -> None:
    """Slackにメッセージを投げる（Webhook）"""
    if not slack_url:
        return
    try:
        requests.post(
            slack_url,
            headers={"content-type": "application/json"},
            data=json.dumps({"text": message})
        )
    except Exception:
        pass


def send_error_log(slack_url: Optional[str], message: str) -> None:
    slack_post(slack_url, ":no_entry_sign: " + message)


# ============================================================
# npz load 
# ============================================================
def add_npz(person, labels, path_list, teachers, titles, npz_dir: str):
    """personごとのnpzを読み、labels/path_list/teachers/titles を結合して返す"""
    npz_path = os.path.join(npz_dir, person + ".npz")
    npz_file = np.load(npz_path)

    if labels is None:
        labels = npz_file["labels"]
        path_list = npz_file["path_list"]
        teachers = npz_file["teachers"]
        titles = npz_file["titles"]
    else:
        labels = np.append(labels, npz_file["labels"])
        path_list = np.append(path_list, npz_file["path_list"], axis=0)
        teachers = np.append(teachers, npz_file["teachers"], axis=0)

    print("add_npz:", person, " path_list=", path_list.shape, " teachers=", teachers.shape)
    return labels, path_list, teachers, titles


# ============================================================
# image read 画像読み込み
# ============================================================
def get_image(path: str) -> Optional[np.ndarray]:
    """画像を (1,300,300) float32 で返す（1ch前提）"""
    image = cv2.imread(path, -1)
    if image is None:
        print("Failed to read image at path:", path)
        return None

    # 元コード互換：1ch前提で reshape
    image = np.reshape(image, (1, 300, 300))
    return image.astype(np.float32)


# ============================================================
# 25 -> 23 joints (肘内2点削除)
# ============================================================
KEEP_25 = [0, 1, 2, 3, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
IDX_MAP_25_TO_23 = {old_i: new_i for new_i, old_i in enumerate(KEEP_25)}
ROOT_25 = 14
ROOT_23 = IDX_MAP_25_TO_23[ROOT_25]  # 腹（23点側 index=12）


def to_23joints(x25: torch.Tensor) -> torch.Tensor:
    """(...,25,3) -> (...,23,3)"""
    return x25[..., KEEP_25, :].contiguous()


# ============================================================
# skeleton: parent / edges
# ============================================================
def build_parent_23() -> List[int]:
    """23点の親配列（腹root）"""
    J = 23
    PARENT = [-1] * J
    PARENT[ROOT_23] = -1  # 腹

    # 胴体・頭
    PARENT[1] = 12   # 喉 ← 腹
    PARENT[0] = 1    # 頭 ← 喉

    # 左右の腰
    PARENT[13] = 12  # 左腰 ← 腹
    PARENT[14] = 12  # 右腰 ← 腹

    # 左脚
    PARENT[15] = 13  # 左膝 ← 左腰
    PARENT[17] = 15  # 左足首 ← 左膝
    PARENT[19] = 17  # 左足先 ← 左足首
    PARENT[20] = 17  # 左足踵 ← 左足首

    # 右脚
    PARENT[16] = 14  # 右膝 ← 右腰
    PARENT[18] = 16  # 右足首 ← 右膝
    PARENT[21] = 18  # 右足先 ← 右足首
    PARENT[22] = 18  # 右足踵 ← 右足首

    # 左腕
    PARENT[2] = 1    # 左肩 ← 喉
    PARENT[4] = 2    # 左肘 ← 左肩
    PARENT[6] = 4    # 左手首内 ← 左肘
    PARENT[7] = 6    # 左手首外 ← 左手首内
    PARENT[8] = 6    # 左手先 ← 左手首内

    # 右腕
    PARENT[3] = 1    # 右肩 ← 喉
    PARENT[5] = 3    # 右肘 ← 右肩
    PARENT[9] = 5    # 右手首内 ← 右肘
    PARENT[10] = 9   # 右手首外 ← 右手首内
    PARENT[11] = 9   # 右手先 ← 右手首内

    return PARENT


def topo_edges(parent: List[int], root: int) -> List[Tuple[int, int]]:
    """親→子の順で組み立てできるように (p,c) のedge列を作る（BFS）"""
    children = {i: [] for i in range(len(parent))}
    for c, p in enumerate(parent):
        if p >= 0:
            children[p].append(c)

    order = []
    q = [root]
    seen = set([root])
    while q:
        p = q.pop(0)
        for c in children[p]:
            order.append((p, c))
            if c not in seen:
                seen.add(c)
                q.append(c)
    return order


PARENT_23 = build_parent_23()
EDGES_23 = topo_edges(PARENT_23, ROOT_23)
E = len(EDGES_23)  # bones = 22
J23 = 23


# ============================================================
# Quaternion utils
# ============================================================
def normalize(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return v / (torch.linalg.norm(v, dim=-1, keepdim=True) + eps)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ], dim=-1)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([w, -x, -y, -z], dim=-1)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """q: (...,4) v: (...,3) return: (...,3)"""
    qv = torch.cat([torch.zeros_like(v[..., :1]), v], dim=-1)
    return quat_mul(quat_mul(q, qv), quat_conj(q))[..., 1:]


# ============================================================
# reference bone directions (Tポーズ的な基準方向)
# ============================================================
def make_ref_dirs_standard(edges, device):
    """各ボーンの基準方向ベクトル (E,3) を作る x前後, y左右(左+), z上下(上+)"""
    dirs = []
    for (p, c) in edges:
        # 基本は「下向き」＝ zマイナス
        d = torch.tensor([0.0, 0.0, -1.0], device=device)

        # 腹→喉, 喉→頭 は「上」＝ zプラス
        if (p == 12 and c == 1) or (p == 1 and c == 0):
            d = torch.tensor([0.0, 0.0, 1.0], device=device)

        # 左腕：左＝ yプラス
        if (p == 1 and c == 2) or (p == 2 and c == 4) or (p == 4 and c == 6) or (p == 6 and c in [7, 8]):
            d = torch.tensor([0.0, 1.0, 0.0], device=device)

        # 右腕：右＝ yマイナス
        if (p == 1 and c == 3) or (p == 3 and c == 5) or (p == 5 and c == 9) or (p == 9 and c in [10, 11]):
            d = torch.tensor([0.0, -1.0, 0.0], device=device)

        # 足先/踵：少し前（xプラス）＋ちょい下（zマイナス）
        if (p == 17 and c in [19, 20]) or (p == 18 and c in [21, 22]):
            d = torch.tensor([1.0, 0.0, -0.2], device=device)

        dirs.append(d)

    ref = torch.stack(dirs, dim=0)  # (E,3)
    return normalize(ref)


# ============================================================
# FK: bone_dirs + bone_lengths -> joints
# ============================================================
def fk_from_dirs_root0(bone_dirs_bt: torch.Tensor,
                       bone_lengths_b: torch.Tensor,
                       edges: List[Tuple[int, int]],
                       B: int, T: int) -> torch.Tensor:
    """
    bone_dirs_bt: (B*T,E,3)
    bone_lengths_b: (B,E)  シーケンスごとの骨長
    return: (B,T,J23,3)  root(腹)は(0,0,0)固定
    """
    device = bone_dirs_bt.device
    dtype = bone_dirs_bt.dtype

    joints_bt = torch.zeros((B*T, J23, 3), device=device, dtype=dtype)

    # (B,E) -> (B,T,E) -> (B*T,E)
    bone_lengths_bt = bone_lengths_b[:, None, :].expand(B, T, E).reshape(B*T, E)

    for ei, (p, c) in enumerate(edges):
        vec = bone_dirs_bt[:, ei, :] * bone_lengths_bt[:, ei:ei+1]  # (B*T,3)
        joints_bt[:, c] = joints_bt[:, p] + vec

    return joints_bt.view(B, T, J23, 3)


def compute_pred_fk(q_bt: torch.Tensor,
                    bone_lengths_b: torch.Tensor,
                    ref_dirs_const: torch.Tensor,
                    B: int, T: int) -> torch.Tensor:
    """quat + bone_length から pred_fk(B,T,23,3) を作る クォータニオンと骨長から FK で座標を作成"""
    ref = ref_dirs_const[None, :, :].expand(q_bt.shape[0], E, 3)   # (B*T,E,3)
    bone_dirs_bt = normalize(quat_rotate(q_bt, ref))               # (B*T,E,3)
    pred_fk = fk_from_dirs_root0(bone_dirs_bt, bone_lengths_b, EDGES_23, B, T)
    return pred_fk


# ============================================================
# eval metric (padding除外) 80枚1セットを、評価の時は元の枚数に戻す
    """
    eval用paddingフレームを除外してMSE
    pred/gt: (B,T,J,3)
    valid_len: List[int] length=B
    """
# ============================================================
def masked_mse(pred: torch.Tensor, gt: torch.Tensor, valid_len: List[int]) -> torch.Tensor:
    
    B, T = pred.shape[0], pred.shape[1]
    losses = []
    for b in range(B):
        Tv = int(valid_len[b])
        Tv = max(1, min(Tv, T))
        losses.append(F.mse_loss(pred[b, :Tv], gt[b, :Tv]))
    return torch.stack(losses).mean()

# MPJPE（各関節の位置ズレの大きさを平均したもの）を計算する関数
# ズレを距離（ユークリッド距離）で平均するから、何cmずれてるかが直感的に分かる
def mpjpe(pred: torch.Tensor, gt: torch.Tensor, valid_len: List[int]) -> float:
    """MPJPE: Mean Per Joint Position Error（座標単位のまま） pred/gt: (B,T,J,3) paddingは valid_len で除外"""
    B, T, J, _ = pred.shape # B：シーケンス数 T：最大フレーム数（80） J：関節数（23
    errs = [] # シーケンスごとに評価
    for b in range(B):
        Tv = int(valid_len[b])
        Tv = max(1, min(Tv, T))
        e = torch.linalg.norm(pred[b, :Tv] - gt[b, :Tv], dim=-1)  # (Tv,J)　# pred - gt → 各関節の誤差ベクトル (x,y,z) 結果(Tv,J)
        errs.append(e.mean()) # →そのシーケンスの全フレーム全関節を平均した 1本分のMPJPE
    return float(torch.stack(errs).mean().detach().cpu().item())
    #→バッチ内のシーケンスMPJPEを平均 ensor → Python float に変換(ログ・CSV・printに使いやすい形で返す)

# ============================================================
# Dataset: npz連結配列 -> 動作単位で切る + pad-lastで80へ
# ============================================================
class SequenceDatasetPadLast(Dataset):

    def __init__(self, path_list: np.ndarray, teachers: np.ndarray, seq_len: int = 80):
        self.path_list = np.asarray(path_list)
        self.teachers = np.asarray(teachers)
        self.seq_len = int(seq_len)

        N = len(self.path_list)
        has_frame_id = (self.teachers.ndim == 2 and self.teachers.shape[1] == 76)

        self.segments: List[Tuple[int, int]] = []

        if has_frame_id:
            # frame_id==0 を動作開始とみなして区切る
            frame_id = self.teachers[:, 0].astype(np.int64)
            starts = np.where(frame_id == 0)[0].tolist()

            # 先頭が0でなくても0を入れる
            if len(starts) == 0 or starts[0] != 0:
                starts = [0] + starts

            starts = sorted(set(starts))

            for i, s in enumerate(starts):
                e = starts[i + 1] if i + 1 < len(starts) else N
                if e > s:
                    self.segments.append((s, e))
        else:
            # frame_id無し → 境界が分からないので 80枚固定で切る
            for s in range(0, N, self.seq_len):
                e = min(N, s + self.seq_len)
                if e > s:
                    self.segments.append((s, e))

    def __len__(self):
        return len(self.segments)

    def _slice_teachers_to_25x3(self, t_slice: np.ndarray) -> np.ndarray:
        """t_slice: (L,75) or (L,76) or (L,25,3) -> (L,25,3)"""
        t = np.asarray(t_slice)

        if t.ndim == 3 and t.shape[1:] == (25, 3):
            out = t
        else:
            # (L,76) なら frame_id を落とす
            if t.ndim == 2 and t.shape[1] == 76:
                t = t[:, 1:]

            if t.ndim != 2 or t.shape[1] != 75:
                raise ValueError(f"Unsupported teachers slice shape: {t.shape}")

            out = t.reshape(t.shape[0], 25, 3)

        return out.astype(np.float32)

    def __getitem__(self, idx):
        s, e = self.segments[idx]
        paths = self.path_list[s:e]
        t_raw = self.teachers[s:e]

        valid_len = len(paths)
        if valid_len <= 0:
            raise RuntimeError(f"Empty segment: {(s, e)}")

        # 画像読む（順番はnpzのpath_list通り）
        imgs = []
        for p in paths:
            im = get_image(str(p))
            if im is None:
                raise FileNotFoundError(f"Failed to read image: {p}")
            imgs.append(torch.from_numpy(im))
        x = torch.stack(imgs, dim=0).float()  # (valid_len,1,300,300)

        # teachers -> (valid_len,25,3)
        gt = self._slice_teachers_to_25x3(t_raw)
        gt_25 = torch.from_numpy(gt).float()

        # 画像が80枚未満のとき最後のフレームを繰り返し
        T = self.seq_len
        if valid_len < T:
            pad_n = T - valid_len
            x = torch.cat([x, x[-1:].repeat(pad_n, 1, 1, 1)], dim=0)
            gt_25 = torch.cat([gt_25, gt_25[-1:].repeat(pad_n, 1, 1)], dim=0)

        # 画像が80枚を超えるとき、超えた分をカット
        if valid_len > T:
            x = x[:T]
            gt_25 = gt_25[:T]
            valid_len = T

        return x, gt_25, int(s), int(valid_len)


# ============================================================
# Model: per-frame quaternion + per-seq bone length
# ============================================================
    """
    入力: x_bt (B*T,1,300,300)
    出力:
      q_bt           : (B*T,E,4)   各フレーム各ボーンのquat
      bone_lengths_b : (B,E)       シーケンス共通の骨長（フレーム0から推定）
    """
class PoseNetQuatBoneLen(nn.Module):
    
    def __init__(self, E: int, kernel_size: int = 7):
        super().__init__()

        # torchvisionのバージョン差をなるべく吸収（pretrained引数の有無）
        try:
            self.backbone = resnet50(pretrained=True)
        except TypeError:
            # 新しめtorchvisionだと weights=... が必要な場合がある
            self.backbone = resnet50(weights="DEFAULT")

        # 1ch対応：conv1を差し替え
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=kernel_size, stride=2,
                                        padding=kernel_size//2, bias=False)
        self.backbone.fc = nn.Identity()  # (B*T,2048)

        # head
        self.head_quat = nn.Linear(2048, 4 * E)  # per-frame
        self.head_len = nn.Linear(2048, E)       # frame0 only

    def forward(self, x_bt: torch.Tensor, B: int, T: int):
        feat_bt = self.backbone(x_bt)  # (B*T,2048)

        # quat
        q_bt = self.head_quat(feat_bt).view(-1, E, 4)  # (B*T,E,4)
        q_bt = normalize(q_bt)

        # bone lengths (use first frame feature in each sequence)
        feat_b = feat_bt.view(B, T, 2048).mean(dim=1)  # (B,2048)　80枚平均
        bone_lengths_b = F.softplus(self.head_len(feat_b)) + 1e-6  # (B,E)
        return q_bt, bone_lengths_b


# ============================================================
# Train / Eval functions
# ============================================================
    """
    1epoch分の学習（重み更新あり）
    ※trainは paddingフレーム込みでlossを取ってもOK（pad-lastなので破綻しにくい）
    """
def train_one_epoch(model, loader, optimizer, device, ref_dirs_const) -> float:

    model.train()
    total = 0.0
    n = 0

    for x, gt_25, _start, _valid_len in loader:
        x = x.to(device, non_blocking=True)           # (B,T,1,300,300)
        gt_25 = gt_25.to(device, non_blocking=True)   # (B,T,25,3)

        B, T = x.shape[0], x.shape[1]

        # GT: 25->23 + 腹原点
        gt_23 = to_23joints(gt_25)  # (B,T,23,3)
        gt_23 = gt_23 - gt_23[:, :, ROOT_23:ROOT_23+1, :]  # 腹を原点に

        # ResNet が読める形に reshape
        x_bt = x.view(B*T, 1, 300, 300)

        # モデルで予測（quat+bone length）
        q_bt, bone_lengths_b = model(x_bt, B=B, T=T)
        pred_fk = compute_pred_fk(q_bt, bone_lengths_b, ref_dirs_const, B, T)

        # FKで座標を作り、MSE（trainはpadding含める
        loss = F.mse_loss(pred_fk, gt_23)

        # 逆伝播・更新
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total += float(loss.detach().cpu().item())
        n += 1

    return total / max(1, n)

    """
    評価（重み更新なし）
    - pred_fk を計算
    - padding除外したloss/MPJPEを計算
    - CSVに gt/pred/err を書く（paddingフレームは書かない）
    return: (avg_loss, avg_mpjpe)
    """
@torch.no_grad()
def eval_one_epoch_with_csv(model, loader, device, ref_dirs_const, csv_file) -> Tuple[float, float]:
    model.eval()

    # CSVヘッダ
    csv_file.write("seq_start,frame_in_seq,joint,gt_x,gt_y,gt_z,est_x,est_y,est_z,err_x,err_y,err_z\n")

    total_loss = 0.0
    total_mpjpe = 0.0
    n = 0

    for x, gt_25, start_idx, valid_len in loader:
        x = x.to(device, non_blocking=True)
        gt_25 = gt_25.to(device, non_blocking=True)

        B, T = x.shape[0], x.shape[1]

        # list化
        if torch.is_tensor(valid_len):
            valid_len = valid_len.tolist()
        if torch.is_tensor(start_idx):
            start_idx = start_idx.tolist()

        # GT: 25->23 + 腹原点
        gt_23 = to_23joints(gt_25)
        gt_23 = gt_23 - gt_23[:, :, ROOT_23:ROOT_23+1, :]

        # pred
        x_bt = x.view(B*T, 1, 300, 300)
        q_bt, bone_lengths_b = model(x_bt, B=B, T=T)
        pred_fk = compute_pred_fk(q_bt, bone_lengths_b, ref_dirs_const, B, T)

        # padding除外で評価
        loss = masked_mse(pred_fk, gt_23, valid_len)
        mp = mpjpe(pred_fk, gt_23, valid_len)

        total_loss += float(loss.detach().cpu().item())
        total_mpjpe += float(mp)
        n += 1

        # CSV出力（paddingは書かない）
        gt_cpu = gt_23.detach().cpu()
        pred_cpu = pred_fk.detach().cpu()
        err_cpu = (pred_cpu - gt_cpu)

        for b in range(B):
            s = int(start_idx[b])
            Tv = int(valid_len[b])
            Tv = max(1, min(Tv, T))
            for t in range(Tv):
                for j in range(J23):
                    gx, gy, gz = gt_cpu[b, t, j].tolist()
                    px, py, pz = pred_cpu[b, t, j].tolist()
                    ex, ey, ez = err_cpu[b, t, j].tolist()
                    csv_file.write(f"{s},{t},{j},{gx},{gy},{gz},{px},{py},{pz},{ex},{ey},{ez}\n")

    avg_loss = total_loss / max(1, n)
    avg_mpjpe = total_mpjpe / max(1, n)
    return avg_loss, avg_mpjpe


# ============================================================
# keep-best helpers (test最小lossだけ残す)
# ============================================================

# ファイルが 存在するときだけ削除
def safe_remove(path: str) -> None:
    if os.path.exists(path):
        os.remove(path)

# あるエポックのtestデータを用いた評価結果を削除する
def delete_result_test(results_dir: str, run_name: str, epoch: int) -> None:
    safe_remove(os.path.join(results_dir, f"{run_name}_eval_test_ep{epoch}.csv"))

# あるエポックのモデルを削除する
def delete_model(model_dir: str, run_name: str, epoch: int) -> None:
    safe_remove(os.path.join(model_dir, f"{run_name}_ep{epoch}.model"))
    safe_remove(os.path.join(model_dir, f"{run_name}_ep{epoch}.state"))

# loss_transition.csv に 1epoch 分の結果を追記
def append_loss_transition(csv_path: str,
                           epoch: int,
                           train_loss: float,
                           test_loss: float,
                           train_mpjpe_v: float,
                           test_mpjpe_v: float) -> None:

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if not os.path.exists(csv_path):
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("epoch,train_loss,test_loss,train_mpjpe,test_mpjpe\n")
    with open(csv_path, "a", encoding="utf-8") as f:
        f.write("{},{:.8f},{:.8f},{:.8f},{:.8f}\n".format(
            epoch, train_loss, test_loss, train_mpjpe_v, test_mpjpe_v
        ))


# ============================================================
# learn loop (measure_humanのlearn()相当)
# ============================================================
def learn_quat(n_epoch: int,
              model,
              optimizer,
              device,
              ref_dirs_const,
              train_loader,
              train_eval_loader,
              test_loader,
              writer: SummaryWriter,
              results_dir: str,
              model_dir: str,
              run_name: str,
              slack_url: Optional[str] = None,
              keep_only_best_test: bool = True) -> None:

    loss_csv = os.path.join(results_dir, f"{run_name}_loss_transition.csv")

    for epoch in range(1, n_epoch + 1):

        # --- train（重み更新あり） ---
        print(f"ep: {epoch}, type: train(quaternion)")
        slack_post(slack_url, f"{run_name} epoch {epoch} 学習開始")
        train_loss_running = train_one_epoch(model, train_loader, optimizer, device, ref_dirs_const)
        slack_post(slack_url, f"{run_name} epoch {epoch} 学習終了")

        # --- eval_train (重み更新なし、CSVあり) ---
        print(f"ep: {epoch}, type: eval_train(csv)")
        train_csv = os.path.join(results_dir, f"{run_name}_eval_train_ep{epoch}.csv")
        with open(train_csv, "w", encoding="utf-8") as f:
            train_loss, train_mpjpe_v = eval_one_epoch_with_csv(model, train_eval_loader, device, ref_dirs_const, f)

        # --- eval_test (重み更新なし、CSVあり) ---
        print(f"ep: {epoch}, type: eval_test(csv)")
        test_csv = os.path.join(results_dir, f"{run_name}_eval_test_ep{epoch}.csv")
        with open(test_csv, "w", encoding="utf-8") as f:
            test_loss, test_mpjpe_v = eval_one_epoch_with_csv(model, test_loader, device, ref_dirs_const, f)

        # --- tensorboard記録  ---
        writer.add_scalar("train_loss", train_loss, epoch)
        writer.add_scalar("test_loss", test_loss, epoch)
        writer.add_scalar("train_mpjpe", train_mpjpe_v, epoch)
        writer.add_scalar("test_mpjpe", test_mpjpe_v, epoch)

        # --- consoleモデル保存 ---
        print(f"[epoch {epoch}] train_loss={train_loss:.6f} test_loss={test_loss:.6f} "
              f"train_mpjpe={train_mpjpe_v:.6f} test_mpjpe={test_mpjpe_v:.6f} "
              f"(train_running={train_loss_running:.6f})")

        # --- save model every epoch（削除ロジックで残す/消す） ---
        torch.save(model.state_dict(), os.path.join(model_dir, f"{run_name}_ep{epoch}.model"))
        torch.save(optimizer,          os.path.join(model_dir, f"{run_name}_ep{epoch}.state"))

                # ====== (A) 追記前のbestを読む ======
        if epoch != 1:
            df_before = pd.read_csv(loss_transition, index_col=0)
            train_min_epoch_before = int(df_before["train"].idxmin())
            test_min_epoch_before  = int(df_before["test"].idxmin())
        else:
            train_min_epoch_before = 1
            test_min_epoch_before  = 1

        # ====== (C) 追記後のbestを読む ======
        df_after = pd.read_csv(loss_transition, index_col=0)
        train_min_epoch = int(df_after["train"].idxmin())
        test_min_epoch  = int(df_after["test"].idxmin())

        # ====== (D) train：最小だけ残す ======
        if train_min_epoch_before == train_min_epoch:
            # best変わってない → 今のepochのtrain結果を消す
            if epoch != train_min_epoch:
                delete_result_train(epoch, results_dir, run_name)
        else:
            # best更新 → 前bestを消す
            if train_min_epoch_before != train_min_epoch:
                delete_result_train(train_min_epoch_before, results_dir, run_name)

        # ====== (E) test：最小だけ残す（CSV＋モデル） ======
        if test_min_epoch_before == test_min_epoch:
            # best変わってない → 今のepochがbestじゃないなら消す
            if epoch != test_min_epoch:
                delete_result_test(epoch, results_dir, run_name)
                delete_model(epoch, model_dir, run_name)
        else:
            # best更新 → 前bestを消す
            if test_min_epoch_before != test_min_epoch:
                delete_result_test(test_min_epoch_before, results_dir, run_name)
                delete_model(test_min_epoch_before, model_dir, run_name)

        # --- elapsed time ---
        elapsed = int(time.time() - start_time)
        h = elapsed // 3600
        m = (elapsed % 3600) // 60
        s = elapsed % 60
        time_str = f"{str(h).zfill(2)}h{str(m).zfill(2)}m{str(s).zfill(2)}s"
        print("elapsed_time:", time_str)

        if is_slack_notification:
            slack.notify(text=f"{run_name} 経過時間: {time_str}")


# ============================================================
# loader builder
# ============================================================
def build_loader(path_list, teachers, batchsize_seq: int, seq_len: int, shuffle: bool, num_workers: int):
    ds = SequenceDatasetPadLast(path_list=path_list, teachers=teachers, seq_len=seq_len)
    return DataLoader(
        ds,
        batch_size=batchsize_seq,                 # 1バッチに入れるシーケンス数
        shuffle=shuffle,                          # train=True, eval=False
        drop_last=True if shuffle else False,     # trainは形安定のためdrop_last=True
        num_workers=num_workers,
        pin_memory=True
    )


# ============================================================
# main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", "-g", type=int, default=0, help="GPU ID (negative for CPU)")
    args = parser.parse_args()

    # 実験条件
    n_epoch = 50
    batchsize_seq_train = 2
    batchsize_seq_eval = 1
    seq_len = 80
    num_workers = 0

    # Slack通知（必要ならTrue）
    is_slack_notification = True
    slack_url = ""  
    if not is_slack_notification:
        slack_url = None

    # npz directory
    npz_dir = "render_300_2/path/full"

    # train/testは people list で分ける（measure_humanと同じ思想）
    people_train = [
        "Uesugi", "Ozaki", "Uchida", "SuzukiA", "ItouB", "Saruta", "Ueda", "Kubono",
        "HayashiNew", "Ishii", "Takenaka", "Fuchigami", "Matsui", "Aoki", "Arii",
        "Hayashi", "Kaneko", "Morikawa", "Nagano","Nakamura", "Okazaki", "Houjou", "Okamura",
        "Uchikoshi", "Yamashiro", "Asazuma", "Sakamaki", "Kubota", "Kouno",
        "Kigoshi", #"Noda"
    ]
    people_test = ["Noda"]

    # run name（保存先フォルダ名）
    JST = timezone(timedelta(hours=+9), "JST")
    run_name = datetime.now(JST).strftime("%Y%m%d_%H%M%S")

    # 保存先
    results_dir = os.path.join("./results", run_name)
    model_dir = os.path.join("./models", run_name)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=os.path.join("results", run_name))

    # device
    device = torch.device(f"cuda:{args.gpu}" if args.gpu >= 0 and torch.cuda.is_available() else "cpu")
    print("device:", device)

    # train/test のデータを npz から作る
    labels_train = path_list_train = teachers_train = titles_train = None
    for person in people_train:
        labels_train, path_list_train, teachers_train, titles_train = add_npz(
            person, labels_train, path_list_train, teachers_train, titles_train, npz_dir=npz_dir
        )

    labels_test = path_list_test = teachers_test = titles_test = None
    for person in people_test:
        labels_test, path_list_test, teachers_test, titles_test = add_npz(
            person, labels_test, path_list_test, teachers_test, titles_test, npz_dir=npz_dir
        )

    print("path_list_train.shape =", path_list_train.shape)
    print("teachers_train.shape  =", teachers_train.shape)
    print("path_list_test.shape  =", path_list_test.shape)
    print("teachers_test.shape   =", teachers_test.shape)

    # DataLoader を作る（train / train_eval / test）
    train_loader = build_loader(path_list_train, teachers_train,
                                batchsize_seq=batchsize_seq_train,
                                seq_len=seq_len,
                                shuffle=True,
                                num_workers=num_workers)

    train_eval_loader = build_loader(path_list_train, teachers_train,
                                     batchsize_seq=batchsize_seq_eval,
                                     seq_len=seq_len,
                                     shuffle=False,
                                     num_workers=num_workers)

    test_loader = build_loader(path_list_test, teachers_test,
                               batchsize_seq=batchsize_seq_eval,
                               seq_len=seq_len,
                               shuffle=False,
                               num_workers=num_workers)

    # model / optimizer
    model = PoseNetQuatBoneLen(E=E, kernel_size=7).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # ref_dirs_const基準 を作る
    ref_dirs_const = make_ref_dirs_standard(EDGES_23, device=device)  # (E,3)

    # learn
    slack_post(slack_url, f"{run_name} start (device={device})")

    learn_quat(
        n_epoch=n_epoch,
        model=model,
        optimizer=optimizer,
        device=device,
        ref_dirs_const=ref_dirs_const,
        train_loader=train_loader,
        train_eval_loader=train_eval_loader,
        test_loader=test_loader,
        writer=writer,
        results_dir=results_dir,
        model_dir=model_dir,
        run_name=run_name,
        slack_url=slack_url,
        keep_only_best_test=True
    )

    slack_post(slack_url, f"{run_name} finished")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        msg = traceback.format_exc()
        print(msg)
        raise
