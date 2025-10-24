# -*- coding: utf-8 -*-
"""
PlanetScope (HR, 3m, 4band) と Sentinel-2 (LR, 10m→3mへ) の教師ありSRペアを作る
- フォルダ構成（そのまま使える）:
  C:\...\data
    ├─ P_1\PSScene\*_3B_AnalyticMS_SR_clip.tif, *_3B_udm2_clip.tif
    └─ S_1\<SAFE>\GRANULE\...\IMG_DATA\R10m\T..._B02_10m.jp2 ほか

出力:
  data\pairs\HR\hr_x{col}_y{row}.tif
  data\pairs\LR\lr_x{col}_y{row}.tif
  data\pairs\index.csv
"""

import os
import glob
import csv
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.enums import Resampling
from rasterio.merge import merge as rio_merge
from rasterio.warp import reproject
from tqdm import tqdm

# ======= 設定 =======
ROOT = r"C:\Users\NagaiLabo43\Desktop\MasterProgress\data"
PS_DIR = os.path.join(ROOT, "P_1", "PSScene")
S2_R10_DIR = glob.glob(
    os.path.join(ROOT, "S_1", "S2B_MSIL2A_*", "GRANULE", "*", "IMG_DATA", "R10m")
)[0]

# タイル設定
TILE = 256
STRIDE = 192  # 25%オーバーラップ
MIN_CLEAR_FRAC = 0.90  # UDM2で “Clear” がこの割合未満なら捨てる

# グリッド合わせ
RESAMPLE_TO_PS = True  # True: S2をPSの3mグリッドに完全スナップ
S2_BANDS = ["B02", "B03", "B04", "B08"]  # Blue, Green, Red, NIR
# ====================


def find_planetscope_sr_udm2(ps_dir):
    sr_list = sorted(glob.glob(os.path.join(ps_dir, "*_3B_AnalyticMS_SR_clip.tif")))
    udm_list = sorted(glob.glob(os.path.join(ps_dir, "*_3B_udm2_clip.tif")))
    if len(sr_list) == 0:
        raise FileNotFoundError(
            "PlanetScopeの *_3B_AnalyticMS_SR_clip.tif が見つかりません。"
        )
    # SR と UDM2 をシーンIDで対応付け
    pairs = []
    for sr in sr_list:
        sid = os.path.basename(sr).split("_3B_AnalyticMS_SR_clip.tif")[0]
        cand = [u for u in udm_list if os.path.basename(u).startswith(sid)]
        udm = cand[0] if len(cand) else None
        pairs.append((sr, udm))
    return pairs


def mosaic_if_needed(paths):
    """複数PSシーンがある場合にモザイク。1枚ならそのまま返す。"""
    if len(paths) == 1:
        ds = rasterio.open(paths[0])
        arr = ds.read()
        prof = ds.profile
        ds.close()
        return arr, prof
    # 複数 → merge
    srcs = [rasterio.open(p) for p in paths]
    mosaic, out_transform = rio_merge(srcs)
    prof = srcs[0].profile.copy()
    prof.update(transform=out_transform, width=mosaic.shape[2], height=mosaic.shape[1])
    for s in srcs:
        s.close()
    return mosaic, prof


def stack_s2_r10_to_tif(out_path):
    """S2のB02,B03,B04,B08 (R10m) をスタックしたGeoTIFFを作る。"""
    band_paths = []
    for b in S2_BANDS:
        p = glob.glob(os.path.join(S2_R10_DIR, f"*_{b}_10m.jp2"))
        if not p:
            raise FileNotFoundError(f"S2 R10m の {b} が見つかりません。")
        band_paths.append(p[0])

    # 参照としてB02を開く
    with rasterio.open(band_paths[0]) as ref:
        prof = ref.profile.copy()
        prof.update(count=4, tiled=True, compress="DEFLATE", predictor=2)
        width, height = ref.width, ref.height
        transform, crs = ref.transform, ref.crs

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with rasterio.open(out_path, "w", **prof) as dst:
        for i, bp in enumerate(band_paths, start=1):
            with rasterio.open(bp) as src:
                if src.width != width or src.height != height:
                    raise ValueError("S2の10mバンドのサイズが一致しません。")
                band = src.read(1)
                dst.write(band, i)
    return out_path


def reproject_to_template(src_arr, src_profile, tmpl_profile):
    """配列src_arrをtmpl_profileのグリッド・解像度にリプロジェクション"""
    dst_arr = np.zeros(
        (src_arr.shape[0], tmpl_profile["height"], tmpl_profile["width"]),
        dtype=src_arr.dtype,
    )
    for i in range(src_arr.shape[0]):
        reproject(
            source=src_arr[i],
            destination=dst_arr[i],
            src_transform=src_profile["transform"],
            src_crs=src_profile["crs"],
            dst_transform=tmpl_profile["transform"],
            dst_crs=tmpl_profile["crs"],
            resampling=Resampling.cubic,
        )
    return dst_arr


def crop_to_intersection(a_arr, a_prof, b_arr, b_prof):
    """2画像の共通範囲にクロップ（同一CRS前提）。"""
    from rasterio.coords import BoundingBox

    # bounds
    with rasterio.Env():
        a_bounds = rasterio.transform.array_bounds(
            a_prof["height"], a_prof["width"], a_prof["transform"]
        )
        b_bounds = rasterio.transform.array_bounds(
            b_prof["height"], b_prof["width"], b_prof["transform"]
        )
    # 交差
    left = max(a_bounds[0], b_bounds[0])
    bottom = max(a_bounds[1], b_bounds[1])
    right = min(a_bounds[2], b_bounds[2])
    top = min(a_bounds[3], b_bounds[3])
    if not (left < right and bottom < top):
        raise RuntimeError("PSとS2に共通範囲がありません。AOIを見直してください。")

    # ウィンドウ取得
    a_win = rasterio.windows.from_bounds(left, bottom, right, top, a_prof["transform"])
    b_win = rasterio.windows.from_bounds(left, bottom, right, top, b_prof["transform"])

    a_win = a_win.round_offsets().round_lengths()
    b_win = b_win.round_offsets().round_lengths()

    # 同じピクセル数に合わせる
    H = min(int(a_win.height), int(b_win.height))
    W = min(int(a_win.width), int(b_win.width))
    a_win = Window(a_win.col_off, a_win.row_off, W, H)
    b_win = Window(b_win.col_off, b_win.row_off, W, H)

    # 切り出し
    a_cropped = a_arr[
        :,
        int(a_win.row_off) : int(a_win.row_off + H),
        int(a_win.col_off) : int(a_win.col_off + W),
    ]
    b_cropped = b_arr[
        :,
        int(b_win.row_off) : int(b_win.row_off + H),
        int(b_win.col_off) : int(b_win.col_off + W),
    ]

    # プロファイル更新
    a_prof2 = a_prof.copy()
    b_prof2 = b_prof.copy()
    a_prof2.update(
        {
            "height": H,
            "width": W,
            "transform": rasterio.windows.transform(a_win, a_prof["transform"]),
        }
    )
    b_prof2.update(
        {
            "height": H,
            "width": W,
            "transform": rasterio.windows.transform(b_win, b_prof["transform"]),
        }
    )
    return a_cropped, a_prof2, b_cropped, b_prof2


def main():
    out_dir = os.path.join(ROOT, "pairs")
    hr_dir = os.path.join(out_dir, "HR")
    lr_dir = os.path.join(out_dir, "LR")
    os.makedirs(hr_dir, exist_ok=True)
    os.makedirs(lr_dir, exist_ok=True)

    # --- PlanetScope 読み込み（複数あればモザイク） ---
    ps_pairs = find_planetscope_sr_udm2(PS_DIR)
    ps_sr_paths = [p[0] for p in ps_pairs]
    ps_udm_paths = [p[1] for p in ps_pairs if p[1] is not None]

    # SR（HR）モザイク/読込
    hr_arr, hr_prof = mosaic_if_needed(ps_sr_paths)
    # UDM2（雲マスク）もモザイク（なければ None）
    udm_arr, udm_prof = (None, None)
    if len(ps_udm_paths) > 0:
        udm_arr, udm_prof = mosaic_if_needed(ps_udm_paths)
        # UDM2は1バンドのはず
        if udm_arr.shape[0] > 1:
            udm_arr = udm_arr[0:1, :, :]

    # --- Sentinel-2 スタック作成 & 読込 ---
    s2_stack_path = os.path.join(ROOT, "S_1", "stack", "S2_4band_10m.tif")
    if not os.path.exists(s2_stack_path):
        os.makedirs(os.path.dirname(s2_stack_path), exist_ok=True)
        stack_s2_r10_to_tif(s2_stack_path)

    with rasterio.open(s2_stack_path) as s2_ds:
        s2_arr = s2_ds.read()  # (4,H,W)
        s2_prof = s2_ds.profile

    # --- オプション：S2をPSの3mグリッドへリサンプル ---
    if RESAMPLE_TO_PS:
        # PSグリッドに合わせたプロファイル（3m, PSと同サイズ/transform）
        tmpl_prof = hr_prof.copy()
        tmpl_prof.update(dtype=s2_arr.dtype, count=s2_arr.shape[0])
        s2_arr = reproject_to_template(s2_arr, s2_prof, tmpl_prof)
        s2_prof = tmpl_prof

    # --- 共通範囲へクロップ（安全） ---
    hr_arr, hr_prof, s2_arr, s2_prof = crop_to_intersection(
        hr_arr, hr_prof, s2_arr, s2_prof
    )

    # --- タイル出力 ---
    H, W = hr_prof["height"], hr_prof["width"]
    with open(os.path.join(out_dir, "index.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["hr_path", "lr_path", "x", "y", "clear_frac"])

        for y in tqdm(range(0, H - TILE + 1, STRIDE), desc="Tiling"):
            for x in range(0, W - TILE + 1, STRIDE):
                hr_tile = hr_arr[:, y : y + TILE, x : x + TILE]
                lr_tile = s2_arr[:, y : y + TILE, x : x + TILE]

                # 雲マスク（UDM2）: 1=Clear（PlanetのUDM2は通常 0=cloud, 1=clear）
                clear_frac = 1.0
                if udm_arr is not None:
                    m = udm_arr[0, y : y + TILE, x : x + TILE]
                    total = m.size
                    clear = (m > 0).sum()
                    clear_frac = float(clear) / float(total)
                    if clear_frac < MIN_CLEAR_FRAC:
                        continue  # 雲が多いタイルはスキップ

                # 保存
                hr_name = os.path.join(hr_dir, f"hr_{x}_{y}.tif")
                lr_name = os.path.join(lr_dir, f"lr_{x}_{y}.tif")

                # HR（PS）
                hr_profile = hr_prof.copy()
                hr_profile.update(height=TILE, width=TILE)
                with rasterio.open(hr_name, "w", **hr_profile) as dst:
                    dst.write(hr_tile)

                # LR（S2）
                lr_profile = s2_prof.copy()
                lr_profile.update(height=TILE, width=TILE)
                with rasterio.open(lr_name, "w", **lr_profile) as dst:
                    dst.write(lr_tile)

                writer.writerow([hr_name, lr_name, x, y, f"{clear_frac:.4f}"])

    print("\n✅ 完了：", out_dir)
    print("  HR タイル:", hr_dir)
    print("  LR タイル:", lr_dir)
    print("  インデックス:", os.path.join(out_dir, "index.csv"))


if __name__ == "__main__":
    main()
