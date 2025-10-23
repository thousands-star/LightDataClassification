import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.interpolate import interp1d
import colour

cmfs = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"]
illuminant = colour.SDS_ILLUMINANTS["E"]

def spectrum_features(wavelengths, spectrum, peak_prominence=0.02, peak_distance=3):
    """
    wavelengths: 1D array (e.g., 380..780)
    spectrum:    1D array, same length as wavelengths
    Returns: dict of engineered features (all scalars)
    """
    s = np.asarray(spectrum, dtype=np.float64)
    wl = np.asarray(wavelengths, dtype=np.float64)

    # 防止负值/NaN影响
    s = np.nan_to_num(s, nan=0.0)
    s[s < 0] = 0.0

    # 基本量
    area = np.trapz(s, wl)                         # 总能量(相对)
    max_val = float(s.max())
    min_val = float(s.min())
    mean_val = float(s.mean())
    std_val  = float(s.std(ddof=0))

    # 归一化后计算“形状”量（避免幅度主导）
    s_eps = s + 1e-12
    s_norm = s_eps / s_eps.sum()

    # 光谱质心/带宽（类似一阶、二阶矩）
    centroid = float((wl * s).sum() / (s.sum() + 1e-12))
    bandwidth = float(np.sqrt(((wl - centroid) ** 2 * s).sum() / (s.sum() + 1e-12)))

    # 偏度/峰度（近似）：基于权重的三阶/四阶矩
    m3 = ((wl - centroid) ** 3 * s).sum() / (s.sum() + 1e-12)
    m4 = ((wl - centroid) ** 4 * s).sum() / (s.sum() + 1e-12)
    skewness  = float(m3 / (bandwidth**3 + 1e-12))
    kurtosis_ = float(m4 / (bandwidth**4 + 1e-12))

    # 峰/峰宽（用 prominence 与最小间距控制噪声）
    # 注：prominence 取相对阈值 -> 用 s/max 做比例阈值更鲁棒
    rel = (s / (max_val + 1e-12))
    peaks, props = find_peaks(rel, prominence=peak_prominence, distance=peak_distance)
    n_peaks = int(len(peaks))

    # Top-1/Top-2 峰位与值（若不存在则 0）
    if n_peaks > 0:
        order = np.argsort(rel[peaks])[::-1]
        p1 = peaks[order[0]]
        p1_wl, p1_val = wl[p1], s[p1]
        if n_peaks > 1:
            p2 = peaks[order[1]]
            p2_wl, p2_val = wl[p2], s[p2]
        else:
            p2_wl, p2_val = 0.0, 0.0
    else:
        p1_wl = p1_val = p2_wl = p2_val = 0.0

    # 近似 FWHM：对最高峰做半高宽
    def approx_fwhm(wl, s):
        if s.max() <= 0:
            return 0.0
        half = 0.5 * s.max()
        f = interp1d(wl, s, kind="linear", fill_value="extrapolate")
        # 左侧交点
        left_idx = np.where(s >= half)[0]
        if len(left_idx) == 0:
            return 0.0
        l, r = left_idx[0], left_idx[-1]
        return float(wl[r] - wl[l])

    fwhm = approx_fwhm(wl, s)

    # 近似“亮度” proxy（photopic权重会更准；这里只给相对量：总能量/质心附近能量）
    # 若需要更物理的亮度，可引入 CIE 1931 V(λ) 表进行加权积分，这里先给出相对指标：
    energy_around_centroid = float(
        s[(wl >= centroid - 10) & (wl <= centroid + 10)].sum()
    )
    brightness_proxy = float(area)  # 先用面积作为相对亮度代理

    return {
        "area": area,
        "max": max_val,
        "min": min_val,
        "mean": mean_val,
        "std": std_val,
        "centroid": centroid,
        "bandwidth": bandwidth,
        "skewness": skewness,
        "kurtosis": kurtosis_,
        "n_peaks": n_peaks,
        "peak1_wl": float(p1_wl),
        "peak1_val": float(p1_val),
        "peak2_wl": float(p2_wl),
        "peak2_val": float(p2_val),
        "fwhm_main": fwhm,
        "brightness_proxy": brightness_proxy,
        "energy_±10nm": energy_around_centroid,
    }



def photometric_features(wavelengths, spectrum):
    s = np.asarray(spectrum, dtype=np.float64)
    wl = np.asarray(wavelengths, dtype=np.float64)

    # 1) Peak wavelength
    peak_idx = np.argmax(s)
    peak_wl = wl[peak_idx]
    peak_val = s[peak_idx]

    # 2) XYZ & CCT
    spd = colour.SpectralDistribution(dict(zip(wl, s)), name="sample")
    shape = colour.SpectralShape(380, 780, 1)
    spd = spd.copy().align(shape)

    XYZ = colour.sd_to_XYZ(spd, cmfs=cmfs, illuminant=illuminant)
    xy = colour.XYZ_to_xy(XYZ)

    try:
        cct, _ = colour.xy_to_CCT(xy, method="hernandez1999")
    except Exception:
        cct = 0.0

    # 3) 简化 luminous flux
    lum_flux = float(np.trapz(s, wl))

    return {
        "peak_wl": float(peak_wl),
        "peak_val": float(peak_val),
        "cct": float(cct),
        "lum_flux": lum_flux,
        "chrom_x": float(xy[0]),
        "chrom_y": float(xy[1]),
    }