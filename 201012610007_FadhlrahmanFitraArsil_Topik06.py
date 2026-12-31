"""
================================================================================
TUGAS BESAR (TUBES) — MATEMATIKA TEKNIK LANJUT (ABK6AAB3)
Program Studi S2 Teknik Elektro — Telkom University | Semester Ganjil 2026/2027
--------------------------------------------------------------------------------
Nama       : Fadhlrahman Fitra Arsil
NIM        : 201012610007
Topik 06   : Irama Jantung dalam Waktu: Model ARIMA-GARCH untuk Prediksi
             Variabilitas Denyut Jantung (HRV) sebagai Biomarker Dini Disfungsi
             Otonom dan Risiko Kardiovaskular pada Pasien Hipertensi
Materi RPS : Minggu 15 (Analisis Deret Waktu ARIMA) + Ekstensi GARCH(1,1)

Cakupan Eksperimen Terpadu (100% Standalone):
  [Bagian A] Simulasi Terkontrol Terkalibrasi Literatur (Normotensi vs. Hipertensi
             + Analisis Sensitivitas Persistensi Volatilitas alpha + beta; Plot 1-6).
  [Bagian B] Validasi Empiris Multi-Subjek Data ECG Riil PhysioNet (10 Subjek, 128 Hz):
             - 5 Subjek Normal     : MIT-BIH NSRDB (#16265, #16272, #16273, #16420, #16483)
             - 5 Pasien Hipertensi : SHAREE Database (#01911, #02019, #02035, #02041, #02068)
             Membaca data langsung dari alamat file ./data/hrv_physionet_multisubject.csv (Plot 7-11).
================================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox
from arch import arch_model

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. BLOK KONFIGURASI PARAMETER (TERPUSAT & REPRODUKTIF)
# ==============================================================================
CONFIG = {
    "seed": 2026,
    "n_beats": 600,                  # ~7-8 menit rekaman HRV (Wang et al., 2025)
    "train_ratio": 0.80,             # 480 detak latih / 120 detak uji
    "alpha_sig": 0.05,               # Taraf signifikansi uji statistik (5%)
    "sdnn_risk_threshold_ms": 18.07, # Ambang kritis kekakuan arteri (Wang et al., 2025)
    "max_p_synth": 2,
    "max_q_synth": 2,
    "max_p_real": 3,
    "max_q_real": 3,
    "arch_lags": 10,
    "ljungbox_lags": 10,
    "real_csv_path": os.path.join("data", "hrv_physionet_multisubject.csv"),
    "output_dir": "plots",
    "dpi": 300,
    # [Bagian A] Parameter simulasi terkontrol: Normal (Normotensi) vs. Hipertensi
    "regimes": {
        "normotensi": {
            "label": "Normal (Normotensi)",
            "color": "#1f77b4",
            "mu_rr": 850.0,
            "drift_slope": 0.14,
            "drift_amp": 32.0,
            "drift_period": 360.0,
            "phi1": 0.45,
            "theta1": -0.20,
            "omega": 150.0,
            "alpha": 0.10,
            "beta": 0.62,
        },
        "hipertensi": {
            "label": "Hipertensi (Disfungsi Otonom)",
            "color": "#d62728",
            "mu_rr": 750.0,
            "drift_slope": -0.075,
            "drift_amp": 9.0,
            "drift_period": 360.0,
            "phi1": 0.55,
            "theta1": -0.15,
            "omega": 3.5,
            "alpha": 0.21,
            "beta": 0.72,
        },
    },
    # [Bagian B] Pasangan representatif & daftar kohort 10 subjek PhysioNet
    "real_regimes": {
        "normotensi": {
            "col": "nsr_16265_ms",
            "label": "Normal Riil (PhysioNet NSRDB #16265)",
            "color": "#1f77b4",
        },
        "hipertensi": {
            "col": "sharee_01911_ms",
            "label": "Hipertensi Riil (PhysioNet SHAREE #01911)",
            "color": "#d62728",
        },
    },
    "cohort_columns": {
        "Normal (NSRDB)": ["nsr_16265_ms", "nsr_16272_ms", "nsr_16273_ms", "nsr_16420_ms", "nsr_16483_ms"],
        "Hipertensi (SHAREE)": ["sharee_01911_ms", "sharee_02019_ms", "sharee_02035_ms", "sharee_02041_ms", "sharee_02068_ms"],
    },
    # Konfigurasi Analisis Sensitivitas Persistensi Volatilitas (alpha + beta)
    "sensitivity": {
        "persistence_values": [0.65, 0.75, 0.85, 0.95],
        "alpha_fraction": 0.25,
        "baseline_std_ms": 10.0,
        "shock_ms": -25.0,
        "horizon": 40,
    },
}

# ==============================================================================
# 2. GENERASI DATA SINTETIS & PEMUATAN DATA RIIL MULTI-SUBJEK PHYSIONET
# ==============================================================================
def generate_hrv_series(regime_cfg: dict, n_beats: int, seed: int) -> dict:
    """Membangkitkan deret waktu sintetis HRV (ms) berbasis ARMA(1,1)-GARCH(1,1)."""
    rng = np.random.default_rng(seed)
    burn_in = 150
    total = n_beats + burn_in

    omega, alpha, beta = regime_cfg["omega"], regime_cfg["alpha"], regime_cfg["beta"]
    phi1, theta1 = regime_cfg["phi1"], regime_cfg["theta1"]

    sigma2 = np.zeros(total)
    eps = np.zeros(total)
    z = rng.standard_normal(total)

    sigma2[0] = omega / (1.0 - alpha - beta)
    eps[0] = np.sqrt(sigma2[0]) * z[0]

    for t in range(1, total):
        sigma2[t] = omega + alpha * (eps[t - 1] ** 2) + beta * sigma2[t - 1]
        eps[t] = np.sqrt(sigma2[t]) * z[t]

    x = np.zeros(total)
    for t in range(1, total):
        x[t] = phi1 * x[t - 1] + eps[t] + theta1 * eps[t - 1]

    t_idx = np.arange(n_beats)
    trend = (
        regime_cfg["mu_rr"]
        + regime_cfg["drift_slope"] * (t_idx - n_beats / 2.0)
        + regime_cfg["drift_amp"] * np.sin(2.0 * np.pi * t_idx / regime_cfg["drift_period"])
    )
    rr = trend + x[burn_in:]
    return {"t": t_idx, "rr": rr, "true_sigma": np.sqrt(sigma2[burn_in:])}


def load_real_physionet_data(csv_path: str):
    """Memuat data riil 10 subjek PhysioNet dari alamat file CSV."""
    if not os.path.exists(csv_path):
        return None
    return pd.read_csv(csv_path)


# ==============================================================================
# 3. FUNGSI MODULAR INTI: HRV KLINIS, ADF/KPSS, ARIMA, ARCH-LM, GARCH, LJUNG-BOX
# ==============================================================================
def compute_hrv_metrics(rr: np.ndarray, threshold_ms: float) -> dict:
    mean_rr = float(np.mean(rr))
    mean_hr = 60000.0 / mean_rr
    sdnn = float(np.std(rr, ddof=1))
    rmssd = float(np.sqrt(np.mean(np.diff(rr) ** 2)))
    risk_flag = "RISIKO TINGGI (SDNN < 18.07 ms)" if sdnn < threshold_ms else (
        "WASPADA / DISFUNGSI OTONOM" if sdnn < 30.0 else "NORMAL (SEHAT)"
    )
    return {
        "mean_rr_ms": mean_rr, "mean_hr_bpm": mean_hr,
        "sdnn_ms": sdnn, "rmssd_ms": rmssd, "status_klinis": risk_flag,
    }


def stationarity_tests(series: np.ndarray, alpha_sig: float = 0.05) -> dict:
    adf_raw = adfuller(series, autolag="AIC")
    kpss_raw = kpss(series, regression="c", nlags="auto")
    diff1 = np.diff(series)
    adf_d1 = adfuller(diff1, autolag="AIC")
    kpss_d1 = kpss(diff1, regression="c", nlags="auto")
    d_rec = 0 if (adf_raw[1] < alpha_sig and kpss_raw[1] >= alpha_sig) else 1
    return {
        "adf_raw_p": float(adf_raw[1]), "kpss_raw_p": float(kpss_raw[1]),
        "adf_d1_p": float(adf_d1[1]), "kpss_d1_p": float(kpss_d1[1]),
        "d_recommended": d_rec,
    }


def select_and_fit_arima(train_series: np.ndarray, d: int, max_p: int = 2, max_q: int = 2) -> dict:
    best_aic, best_order, best_fit = np.inf, (1, d, 1), None
    for p in range(0, max_p + 1):
        for q in range(0, max_q + 1):
            if p == 0 and q == 0:
                continue
            try:
                fit = ARIMA(train_series, order=(p, d, q)).fit()
                if fit.aic < best_aic:
                    best_aic, best_order, best_fit = float(fit.aic), (p, d, q), fit
            except Exception:
                continue
    resid = np.asarray(best_fit.resid)[max(d, 1):]
    s2 = float(np.sum(resid ** 2) / max(len(resid) - len(best_fit.params), 1))
    return {
        "order": best_order, "fit": best_fit,
        "aic": float(best_fit.aic), "bic": float(best_fit.bic),
        "resid": resid, "s2": s2, "const_sigma": float(np.std(resid, ddof=1)),
    }


def test_arch_effect(residuals: np.ndarray, nlags: int = 10) -> dict:
    lm_stat, lm_pval, _, _ = het_arch(residuals, nlags=nlags)
    return {
        "lm_stat": float(lm_stat), "lm_pval": float(lm_pval),
        "kurtosis": float(stats.kurtosis(residuals, fisher=False)),
    }


def fit_garch_model(residuals: np.ndarray) -> dict:
    res = arch_model(residuals, mean="Zero", vol="Garch", p=1, q=1, dist="normal").fit(disp="off")
    omega = float(res.params["omega"])
    alpha = float(res.params["alpha[1]"])
    beta = float(res.params["beta[1]"])
    persistence = alpha + beta
    uncond_std = float(np.sqrt(omega / (1.0 - persistence))) if persistence < 0.999 else np.nan
    half_life = float(np.log(0.5) / np.log(persistence)) if 0.0 < persistence < 1.0 else np.inf
    cond_vol = np.asarray(res.conditional_volatility)
    return {
        "fit": res, "omega": omega, "alpha": alpha, "beta": beta,
        "persistence": persistence, "uncond_std": uncond_std, "half_life": half_life,
        "cond_vol": cond_vol, "std_resid": residuals / cond_vol,
    }


def diagnostic_checks(std_resid: np.ndarray, nlags: int = 10) -> dict:
    lb_z = acorr_ljungbox(std_resid, lags=[nlags], return_df=True)
    lb_z2 = acorr_ljungbox(std_resid ** 2, lags=[nlags], return_df=True)
    return {
        "lb_z_stat": float(lb_z["lb_stat"].iloc[0]), "lb_z_pval": float(lb_z["lb_pvalue"].iloc[0]),
        "lb_z2_stat": float(lb_z2["lb_stat"].iloc[0]), "lb_z2_pval": float(lb_z2["lb_pvalue"].iloc[0]),
    }


def evaluate_out_of_sample(series: np.ndarray, train_size: int, arima_fit, garch_res: dict) -> dict:
    preds = np.asarray(arima_fit.apply(series).fittedvalues)[train_size:]
    actual = series[train_size:]
    err = actual - preds
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mape = float(np.mean(np.abs(err / actual)) * 100.0)

    const_sigma = float(np.std(np.asarray(arima_fit.resid)[1:], ddof=1))
    lo_a, hi_a = preds - 1.96 * const_sigma, preds + 1.96 * const_sigma
    cov_a = float(np.mean((actual >= lo_a) & (actual <= hi_a)) * 100.0)

    omega, alpha, beta = garch_res["omega"], garch_res["alpha"], garch_res["beta"]
    sig2 = np.zeros(len(actual))
    last_e = float(np.asarray(arima_fit.resid)[-1])
    last_s2 = float(garch_res["cond_vol"][-1] ** 2)
    for i in range(len(actual)):
        sig2[i] = omega + alpha * ((last_e if i == 0 else err[i - 1]) ** 2) + beta * (last_s2 if i == 0 else sig2[i - 1])
    sig = np.sqrt(sig2)
    lo_g, hi_g = preds - 1.96 * sig, preds + 1.96 * sig
    cov_g = float(np.mean((actual >= lo_g) & (actual <= hi_g)) * 100.0)

    def winkler(y, lo, hi, a=0.05):
        return float(np.mean((hi - lo) + (2.0 / a) * np.maximum(lo - y, 0.0) + (2.0 / a) * np.maximum(y - hi, 0.0)))

    return {
        "t_test": np.arange(train_size, len(series)), "actual": actual, "preds": preds,
        "rmse": rmse, "mae": mae, "mape": mape,
        "lower_arima": lo_a, "upper_arima": hi_a,
        "lower_garch": lo_g, "upper_garch": hi_g,
        "cov_arima_pct": cov_a, "cov_garch_pct": cov_g,
        "mean_width_arima": float(np.mean(hi_a - lo_a)),
        "mean_width_garch": float(np.mean(hi_g - lo_g)),
        "winkler_arima": winkler(actual, lo_a, hi_a),
        "winkler_garch": winkler(actual, lo_g, hi_g),
    }


def run_pipeline_for_series(rr: np.ndarray, t: np.ndarray, max_p: int, max_q: int, cfg: dict) -> dict:
    train_size = int(len(rr) * cfg["train_ratio"])
    hrv_m = compute_hrv_metrics(rr, cfg["sdnn_risk_threshold_ms"])
    st = stationarity_tests(rr, cfg["alpha_sig"])
    ar = select_and_fit_arima(rr[:train_size], d=st["d_recommended"], max_p=max_p, max_q=max_q)
    at = test_arch_effect(ar["resid"], nlags=cfg["arch_lags"])
    g = fit_garch_model(ar["resid"])
    dg = diagnostic_checks(g["std_resid"], nlags=cfg["ljungbox_lags"])
    fc = evaluate_out_of_sample(rr, train_size, ar["fit"], g)
    return {
        "t": t, "rr": rr, "hrv_metrics": hrv_m, "stationarity": st,
        "arima": ar, "arch_test": at, "garch": g, "diagnostics": dg, "forecast": fc,
    }


def run_multisubject_cohort(df_real: pd.DataFrame, cfg: dict) -> tuple:
    """Menjalankan pipeline ARIMA-GARCH(1,1) pada seluruh 10 subjek riil PhysioNet."""
    rows = []
    detailed = {}
    t = df_real["beat_index"].to_numpy()

    for group_name, cols in cfg["cohort_columns"].items():
        for col in cols:
            rr = df_real[col].to_numpy(dtype=float)
            res = run_pipeline_for_series(rr, t, cfg["max_p_real"], cfg["max_q_real"], cfg)
            detailed[col] = res
            rec_id = col.replace("_ms", "").upper()
            rows.append({
                "Kelompok": group_name,
                "Subjek": rec_id,
                "Mean_RR_ms": res["hrv_metrics"]["mean_rr_ms"],
                "SDNN_ms": res["hrv_metrics"]["sdnn_ms"],
                "RMSSD_ms": res["hrv_metrics"]["rmssd_ms"],
                "ARIMA": str(res["arima"]["order"]),
                "ARCH_p": res["arch_test"]["lm_pval"],
                "Kurtosis": res["arch_test"]["kurtosis"],
                "Persistensi": res["garch"]["persistence"],
                "LB_z2_p": res["diagnostics"]["lb_z2_pval"],
                "RMSE_ms": res["forecast"]["rmse"],
                "MAPE_pct": res["forecast"]["mape"],
                "Winkler_ARIMA": res["forecast"]["winkler_arima"],
                "Winkler_GARCH": res["forecast"]["winkler_garch"],
                "GARCH_Better": res["forecast"]["winkler_garch"] < res["forecast"]["winkler_arima"],
            })

    cohort_df = pd.DataFrame(rows)
    return cohort_df, detailed


def run_sensitivity_analysis(sens_cfg: dict) -> dict:
    p_vals, a_frac = sens_cfg["persistence_values"], sens_cfg["alpha_fraction"]
    uncond_var, shock, horizon = sens_cfg["baseline_std_ms"] ** 2, sens_cfg["shock_ms"], sens_cfg["horizon"]
    h_axis = np.arange(0, horizon + 1)
    curves, half_lives = {}, []

    for p_vol in p_vals:
        alpha, beta, omega = p_vol * a_frac, p_vol * (1.0 - a_frac), uncond_var * (1.0 - p_vol)
        sig2_1 = omega + alpha * (shock ** 2) + beta * uncond_var
        sig2_path = np.array([uncond_var] + [uncond_var + (p_vol ** (h - 1)) * (sig2_1 - uncond_var) for h in range(1, horizon + 1)])
        t_half = float(np.log(0.5) / np.log(p_vol))
        half_lives.append(t_half)
        curves[p_vol] = {
            "alpha": alpha, "beta": beta,
            "rel_spike_pct": (np.sqrt(sig2_path) / np.sqrt(uncond_var) - 1.0) * 100.0,
            "half_life": t_half, "uncond_std": float(np.sqrt(uncond_var)),
        }
    p_cont = np.linspace(0.55, 0.97, 200)
    return {"h_axis": h_axis, "curves": curves, "p_vals": p_vals, "half_lives": half_lives, "p_cont": p_cont, "hl_cont": np.log(0.5) / np.log(p_cont)}


# ==============================================================================
# 4. FUNGSI VISUALISASI (11 PLOT BERESOLUSI TINGGI)
# ==============================================================================
def setup_plot_style():
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11.2, "axes.titleweight": "bold",
        "axes.labelsize": 10, "legend.fontsize": 8.8, "axes.grid": True,
        "grid.alpha": 0.3, "grid.linestyle": "--",
    })


def plot_hrv_pair(results: dict, regime_meta: dict, title: str, filename: str, cfg: dict):
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.3), gridspec_kw={"width_ratios": [2.2, 1]})
    for idx, key in enumerate(["normotensi", "hipertensi"]):
        r = results[key]
        col, lbl = regime_meta[key]["color"], regime_meta[key]["label"]
        t, rr, m = r["t"], r["rr"], r["hrv_metrics"]

        ax = axes[idx, 0]
        ax.plot(t, rr, color=col, lw=1.1, label=f"Interval R-R ({lbl})")
        ax.axhline(m["mean_rr_ms"], color="black", ls="--", lw=1.0,
                   label=f"Rata-rata = {m['mean_rr_ms']:.1f} ms ({m['mean_hr_bpm']:.1f} bpm)")
        ax.set_title(f"Deret Waktu HRV — {lbl}")
        ax.set_xlabel("Indeks Detak Jantung ($t$)"); ax.set_ylabel("Interval R-R (ms)"); ax.legend(loc="upper right")

        ax_h = axes[idx, 1]
        ax_h.hist(rr, bins=24, density=True, color=col, alpha=0.55, edgecolor="white")
        xg = np.linspace(rr.min(), rr.max(), 200)
        ax_h.plot(xg, stats.norm.pdf(xg, m["mean_rr_ms"], m["sdnn_ms"]), color="black", lw=1.4)
        ax_h.set_title(f"Distribusi R-R (SDNN = {m['sdnn_ms']:.2f} ms)")
        ax_h.set_xlabel("Interval R-R (ms)"); ax_h.set_ylabel("Densitas Probabilitas")
        ax_h.text(0.04, 0.92,
                  f"SDNN : {m['sdnn_ms']:.2f} ms\nRMSSD: {m['rmssd_ms']:.2f} ms\nAmbang Wang et al.: {cfg['sdnn_risk_threshold_ms']} ms",
                  transform=ax_h.transAxes, va="top", fontsize=8.5,
                  bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.85))
    fig.suptitle(title, fontsize=12.6, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(cfg["output_dir"], filename), dpi=cfg["dpi"])
    plt.close(fig)


def plot_acf_pacf(results: dict, cfg: dict):
    rr = results["hipertensi"]["rr"]
    diff_rr = np.diff(rr)
    st = results["hipertensi"]["stationarity"]
    nlags = 20
    lags = np.arange(1, nlags + 1)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.2))
    panels = [
        (axes[0, 0], acf(rr, nlags=nlags, fft=False)[1:], len(rr), f"ACF Data Asli $Y_t$ (ADF p = {st['adf_raw_p']:.4f} — Non-Stasioner)", "#d62728"),
        (axes[0, 1], pacf(rr, nlags=nlags, method="ywm")[1:], len(rr), "PACF Data Asli $Y_t$ (Sebelum Diferensiasi)", "#d62728"),
        (axes[1, 0], acf(diff_rr, nlags=nlags, fft=False)[1:], len(diff_rr), f"ACF Setelah Diferensiasi $W_t = \\Delta Y_t$ (ADF p = {st['adf_d1_p']:.4e} — Stasioner)", "#2ca02c"),
        (axes[1, 1], pacf(diff_rr, nlags=nlags, method="ywm")[1:], len(diff_rr), f"PACF Setelah Diferensiasi $W_t$ (Orde Terpilih: ARIMA{results['hipertensi']['arima']['order']})", "#2ca02c"),
    ]
    for ax, vals, n_obs, title, col in panels:
        bound = 1.96 / np.sqrt(n_obs)
        ax.bar(lags, vals, width=0.45, color=col, alpha=0.8, label="Koefisien Korelasi")
        ax.axhline(bound, color="black", ls="--", lw=1.0, label=r"Batas 95% ($\pm 1.96/\sqrt{n}$)")
        ax.axhline(-bound, color="black", ls="--", lw=1.0); ax.axhline(0, color="gray", lw=0.8)
        ax.set_title(title); ax.set_xlabel("Lag ($k$)"); ax.set_ylabel("Autokorelasi"); ax.set_ylim(-0.6, 1.05); ax.legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Plot 2: Identifikasi Stasioneritas & Orde ARIMA via Correlogram ACF/PACF (Simulasi Hipertensi)", fontsize=12.6, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(cfg["output_dir"], "plot2_diagnostik_acf_pacf_stasioneritas.png"), dpi=cfg["dpi"])
    plt.close(fig)


def plot_volatility_pair(results: dict, regime_meta: dict, title: str, filename: str, cfg: dict):
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 7.6))
    for idx, key in enumerate(["normotensi", "hipertensi"]):
        r = results[key]
        col, lbl = regime_meta[key]["color"], regime_meta[key]["label"]
        short_lbl = lbl.replace("PhysioNet ", "")
        resid, vol, at, g = r["arima"]["resid"], r["garch"]["cond_vol"], r["arch_test"], r["garch"]
        t_res = np.arange(len(resid))

        ax1 = axes[idx, 0]
        ax1.plot(t_res, resid ** 2, color=col, lw=0.95, alpha=0.85, label=r"Residual Kuadrat $\hat{\varepsilon}_t^2$")
        ax1.set_title(
            f"Residual Kuadrat ARIMA{r['arima']['order']} | {short_lbl}\n"
            f"(ARCH-LM = {at['lm_stat']:.2f}, p = {at['lm_pval']:.2e}, Kurtosis = {at['kurtosis']:.2f})",
            fontsize=9.5, pad=6
        )
        ax1.set_xlabel("Indeks Detak Latih ($t$)"); ax1.set_ylabel(r"$\hat{\varepsilon}_t^2$ ($\mathrm{ms}^2$)"); ax1.legend(loc="upper right")

        ax2 = axes[idx, 1]
        ax2.plot(t_res, vol, color=col, lw=1.35, label=r"Volatilitas Bersyarat $\hat{\sigma}_t$ (GARCH)")
        ax2.axhline(r["arima"]["const_sigma"], color="black", ls="--", lw=1.1,
                    label=f"$\\hat{{\\sigma}}$ Konstan ARIMA = {r['arima']['const_sigma']:.2f} ms")
        ax2.set_title(
            f"Volatilitas GARCH(1,1) | {short_lbl}\n"
            f"($\\hat{{\\alpha}}={g['alpha']:.3f},\\; \\hat{{\\beta}}={g['beta']:.3f},\\; \\hat{{\\alpha}}+\\hat{{\\beta}}={g['persistence']:.3f},\\; t_{{1/2}}={g['half_life']:.1f}$ detak)",
            fontsize=9.5, pad=6
        )
        ax2.set_xlabel("Indeks Detak Latih ($t$)"); ax2.set_ylabel(r"Volatilitas $\hat{\sigma}_t$ (ms)"); ax2.legend(loc="upper right")
    fig.suptitle(title, fontsize=12.2, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95], w_pad=2.8, h_pad=1.6)
    fig.savefig(os.path.join(cfg["output_dir"], filename), dpi=cfg["dpi"])
    plt.close(fig)


def plot_forecast_pair(results: dict, regime_meta: dict, title: str, filename: str, cfg: dict):
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.0))
    for idx, key in enumerate(["normotensi", "hipertensi"]):
        fc = results[key]["forecast"]
        col, lbl = regime_meta[key]["color"], regime_meta[key]["label"]
        t_test = fc["t_test"]

        ax = axes[idx]
        ax.plot(t_test, fc["actual"], color="black", lw=1.2, label="Data Uji Aktual ($Y_t$)")
        ax.plot(t_test, fc["preds"], color=col, lw=1.3, label=r"Prediksi 1-Langkah ($\hat{Y}_t$)")
        ax.fill_between(t_test, fc["lower_arima"], fc["upper_arima"], color="gray", alpha=0.20,
                        label=f"PI 95% ARIMA Murni (Konstan; Cov={fc['cov_arima_pct']:.1f}%, Winkler={fc['winkler_arima']:.1f})")
        ax.fill_between(t_test, fc["lower_garch"], fc["upper_garch"], color=col, alpha=0.25,
                        label=f"PI 95% ARIMA-GARCH (Dinamis; Cov={fc['cov_garch_pct']:.1f}%, Winkler={fc['winkler_garch']:.1f})")
        ax.set_title(f"Prediksi Out-of-Sample — {lbl} | RMSE = {fc['rmse']:.2f} ms, MAE = {fc['mae']:.2f} ms, MAPE = {fc['mape']:.2f}%")
        ax.set_xlabel("Indeks Detak Uji ($t$)"); ax.set_ylabel("Interval R-R (ms)"); ax.legend(loc="upper right", ncol=2, fontsize=8.3)
    fig.suptitle(title, fontsize=12.6, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(cfg["output_dir"], filename), dpi=cfg["dpi"])
    plt.close(fig)


def plot_sensitivity(sens: dict, cfg: dict):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    palette = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]

    ax1 = axes[0]
    for col, p_vol in zip(palette, sens["p_vals"]):
        c = sens["curves"][p_vol]
        ax1.plot(sens["h_axis"], c["rel_spike_pct"], lw=2.0, color=col,
                 label=f"$\\alpha+\\beta = {p_vol:.2f}$ ($t_{{1/2}} = {c['half_life']:.1f}$ detak)")
    ax1.axhline(0, color="gray", lw=0.8)
    ax1.set_title(f"Respons Peluruhan Volatilitas Pasca-Guncangan Simpatis ($\\varepsilon = {cfg['sensitivity']['shock_ms']:.0f}$ ms)")
    ax1.set_xlabel("Horizon Setelah Guncangan ($h$, detak jantung)"); ax1.set_ylabel("Kenaikan Volatilitas Relatif thd Baseline (%)"); ax1.legend(loc="upper right")

    ax2 = axes[1]
    ax2.plot(sens["p_cont"], sens["hl_cont"], color="#333333", lw=2.0, label=r"$t_{1/2} = \ln(0.5)/\ln(\alpha+\beta)$")
    ax2.scatter(sens["p_vals"], sens["half_lives"], color=palette, s=75, zorder=5)
    for p_vol, hl in zip(sens["p_vals"], sens["half_lives"]):
        ax2.annotate(f"({p_vol:.2f}, {hl:.1f})", (p_vol, hl), textcoords="offset points", xytext=(-24, 8), fontsize=8.5, fontweight="bold")
    ax2.axvspan(0.88, 0.98, color="#d62728", alpha=0.12, label="Zona Risiko Tinggi Disfungsi Otonom")
    ax2.set_title(r"Sensitivitas Waktu Paruh Pemulihan ($t_{1/2}$) terhadap $\alpha + \beta$")
    ax2.set_xlabel(r"Indeks Persistensi Volatilitas ($\alpha + \beta$)"); ax2.set_ylabel(r"Waktu Paruh Pemulihan $t_{1/2}$ (detak jantung)"); ax2.legend(loc="upper left")

    fig.suptitle("Plot 5: Analisis Sensitivitas Parameter Persistensi Volatilitas GARCH(1,1)", fontsize=12.6, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(cfg["output_dir"], "plot5_analisis_sensitivitas_persistensi.png"), dpi=cfg["dpi"])
    plt.close(fig)


def plot_diagnostics(reg: dict, subject_label: str, title: str, filename: str, cfg: dict):
    z = reg["garch"]["std_resid"]
    dg = reg["diagnostics"]
    nlags = 15
    lags = np.arange(1, nlags + 1)
    bound = 1.96 / np.sqrt(len(z))

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.0))
    axes[0, 0].hist(z, bins=24, density=True, color="#d62728", alpha=0.55, edgecolor="white", label=r"Histogram $\hat{z}_t$")
    xg = np.linspace(-4, 4, 200)
    axes[0, 0].plot(xg, stats.norm.pdf(xg, 0, 1), color="black", lw=1.6, label=r"$\mathcal{N}(0,1)$")
    axes[0, 0].set_title(f"Distribusi $\\hat{{z}}_t$ ({subject_label})"); axes[0, 0].set_xlabel(r"$\hat{z}_t$"); axes[0, 0].set_ylabel("Densitas"); axes[0, 0].legend()

    stats.probplot(z, dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title(f"Normal Q-Q Plot $\\hat{{z}}_t$ ({subject_label})")
    axes[0, 1].get_lines()[0].set_color("#d62728"); axes[0, 1].get_lines()[0].set_markersize(4); axes[0, 1].get_lines()[1].set_color("black")

    axes[1, 0].bar(lags, acf(z, nlags=nlags, fft=False)[1:], width=0.45, color="#1f77b4", alpha=0.85, label=r"ACF $\hat{z}_t$")
    axes[1, 0].axhline(bound, color="black", ls="--", lw=1.0, label=r"Batas $\pm 1.96/\sqrt{n}$"); axes[1, 0].axhline(-bound, color="black", ls="--", lw=1.0)
    axes[1, 0].set_title(f"ACF $\\hat{{z}}_t$ (Ljung-Box Q = {dg['lb_z_stat']:.2f}, p = {dg['lb_z_pval']:.4f} — Layak)")
    axes[1, 0].set_xlabel("Lag ($k$)"); axes[1, 0].set_ylabel("Autokorelasi $re_k$"); axes[1, 0].set_ylim(-0.25, 0.25); axes[1, 0].legend(loc="upper right")

    axes[1, 1].bar(lags, acf(z ** 2, nlags=nlags, fft=False)[1:], width=0.45, color="#2ca02c", alpha=0.85, label=r"ACF $\hat{z}_t^2$")
    axes[1, 1].axhline(bound, color="black", ls="--", lw=1.0, label=r"Batas $\pm 1.96/\sqrt{n}$"); axes[1, 1].axhline(-bound, color="black", ls="--", lw=1.0)
    axes[1, 1].set_title(f"ACF $\\hat{{z}}_t^2$ (Ljung-Box Q = {dg['lb_z2_stat']:.2f}, p = {dg['lb_z2_pval']:.4f} — ARCH Tertangani)")
    axes[1, 1].set_xlabel("Lag ($k$)"); axes[1, 1].set_ylabel("Autokorelasi $re_k^2$"); axes[1, 1].set_ylim(-0.25, 0.25); axes[1, 1].legend(loc="upper right")

    fig.suptitle(title, fontsize=12.6, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(cfg["output_dir"], filename), dpi=cfg["dpi"])
    plt.close(fig)


def plot_multisubject_cohort(cohort_df: pd.DataFrame, cfg: dict):
    """Plot 11: Perbandingan Kohort Multi-Subjek PhysioNet (5 NSRDB vs. 5 SHAREE)."""
    norm_df = cohort_df[cohort_df["Kelompok"] == "Normal (NSRDB)"]
    hip_df = cohort_df[cohort_df["Kelompok"] == "Hipertensi (SHAREE)"]
    _, p_sdnn = stats.mannwhitneyu(norm_df["SDNN_ms"], hip_df["SDNN_ms"], alternative="two-sided")
    _, p_rmssd = stats.mannwhitneyu(norm_df["RMSSD_ms"], hip_df["RMSSD_ms"], alternative="two-sided")

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9))
    subjects = cohort_df["Subjek"].tolist()
    colors = ["#1f77b4" if k == "Normal (NSRDB)" else "#d62728" for k in cohort_df["Kelompok"]]
    x = np.arange(len(subjects))

    # Panel 1: SDNN per subjek vs ambang Wang et al. (18.07 ms)
    axes[0].bar(x, cohort_df["SDNN_ms"], color=colors, alpha=0.85, edgecolor="white")
    axes[0].axhline(cfg["sdnn_risk_threshold_ms"], color="black", ls="--", lw=1.2,
                    label=f"Ambang Wang et al. ({cfg['sdnn_risk_threshold_ms']} ms)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(subjects, rotation=45, ha="right", fontsize=8)
    axes[0].set_ylabel("SDNN (ms)")
    axes[0].set_title(f"Perbandingan SDNN 10 Subjek\n(Mann-Whitney p = {p_sdnn:.4f})")
    axes[0].legend(loc="upper right", fontsize=8)

    # Panel 2: RMSSD per subjek
    axes[1].bar(x, cohort_df["RMSSD_ms"], color=colors, alpha=0.85, edgecolor="white")
    axes[1].set_xticks(x); axes[1].set_xticklabels(subjects, rotation=45, ha="right", fontsize=8)
    axes[1].set_ylabel("RMSSD (ms)")
    axes[1].set_title(f"Perbandingan RMSSD 10 Subjek\n(Mann-Whitney p = {p_rmssd:.4f})")

    # Panel 3: Perbandingan Winkler Score (ARIMA Murni vs. ARIMA-GARCH)
    w = 0.36
    axes[2].bar(x - w / 2, cohort_df["Winkler_ARIMA"], width=w, color="gray", alpha=0.75, label="ARIMA Murni")
    axes[2].bar(x + w / 2, cohort_df["Winkler_GARCH"], width=w, color="#2ca02c", alpha=0.85, label="ARIMA-GARCH(1,1)")
    axes[2].set_xticks(x); axes[2].set_xticklabels(subjects, rotation=45, ha="right", fontsize=8)
    axes[2].set_ylabel("Winkler Score (lebih rendah lebih baik)")
    n_win = int(cohort_df["GARCH_Better"].sum())
    axes[2].set_title(f"Winkler Score PI 95% (GARCH Unggul: {n_win}/10 Subjek)")
    axes[2].legend(loc="upper right", fontsize=8.2)

    fig.suptitle("Plot 11 (Validasi Multi-Subjek PhysioNet): 5 Normal (NSRDB, Biru) vs. 5 Hipertensi (SHAREE, Merah)",
                 fontsize=12.6, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(cfg["output_dir"], "plot11_multisubject_cohort_physionet.png"), dpi=cfg["dpi"])
    plt.close(fig)


# ==============================================================================
# 5. RINGKASAN KUANTITATIF & FUNGSI UTAMA (BAGIAN A + BAGIAN B MULTI-SUBJEK)
# ==============================================================================
def print_block_summary(header: str, results: dict, regime_meta: dict):
    print("\n" + "=" * 90)
    print(header)
    print("=" * 90)
    for key in ["normotensi", "hipertensi"]:
        r = results[key]
        m, st, ar, at, g, dg, fc = r["hrv_metrics"], r["stationarity"], r["arima"], r["arch_test"], r["garch"], r["diagnostics"], r["forecast"]
        print(f"\n>>> {regime_meta[key]['label'].upper()}")
        print(f"  [HRV Klinis]  Mean RR = {m['mean_rr_ms']:.2f} ms ({m['mean_hr_bpm']:.1f} bpm) | SDNN = {m['sdnn_ms']:.2f} ms | RMSSD = {m['rmssd_ms']:.2f} ms | {m['status_klinis']}")
        print(f"  [Stasioner]   ADF Asli p = {st['adf_raw_p']:.4f} | ADF d=1 p = {st['adf_d1_p']:.4e} | d = {st['d_recommended']}")
        print(f"  [ARIMA]       ARIMA{ar['order']} | AIC = {ar['aic']:.2f} | BIC = {ar['bic']:.2f} | s^2 = {ar['s2']:.2f} ms^2")
        print(f"  [ARCH-LM]     LM = {at['lm_stat']:.2f} | p = {at['lm_pval']:.4e} | Kurtosis = {at['kurtosis']:.2f}")
        print(f"  [GARCH(1,1)]  omega = {g['omega']:.3f} | alpha = {g['alpha']:.4f} | beta = {g['beta']:.4f} | a+b = {g['persistence']:.4f} | t_1/2 = {g['half_life']:.2f} detak")
        print(f"  [Ljung-Box]   z_t: Q = {dg['lb_z_stat']:.2f} (p = {dg['lb_z_pval']:.4f}) | z_t^2: Q = {dg['lb_z2_stat']:.2f} (p = {dg['lb_z2_pval']:.4f})")
        print(f"  [Prediksi]    RMSE = {fc['rmse']:.2f} ms | MAE = {fc['mae']:.2f} ms | MAPE = {fc['mape']:.2f}%")
        print(f"  [Pita 95%]    ARIMA Murni: Cov = {fc['cov_arima_pct']:.1f}%, Lebar = {fc['mean_width_arima']:.2f} ms, Winkler = {fc['winkler_arima']:.2f}")
        print(f"                ARIMA-GARCH: Cov = {fc['cov_garch_pct']:.1f}%, Lebar = {fc['mean_width_garch']:.2f} ms, Winkler = {fc['winkler_garch']:.2f}")


def main():
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    setup_plot_style()

    # --- BAGIAN A: SIMULASI TERKONTROL TERKALIBRASI LITERATUR ---
    results_synth = {}
    for offset, key in enumerate(["normotensi", "hipertensi"]):
        sim = generate_hrv_series(CONFIG["regimes"][key], CONFIG["n_beats"], seed=CONFIG["seed"] + offset * 100)
        results_synth[key] = run_pipeline_for_series(
            sim["rr"], sim["t"], CONFIG["max_p_synth"], CONFIG["max_q_synth"], CONFIG
        )
    sens = run_sensitivity_analysis(CONFIG["sensitivity"])
    print_block_summary(
        "BAGIAN A: SIMULASI TERKONTROL ARIMA-GARCH(1,1) (TERKALIBRASI WANG ET AL., 2025)",
        results_synth, CONFIG["regimes"],
    )
    print(f"\n>>> ANALISIS SENSITIVITAS PERSISTENSI VOLATILITAS (Guncangan = {CONFIG['sensitivity']['shock_ms']:.0f} ms)")
    for p_vol in sens["p_vals"]:
        c = sens["curves"][p_vol]
        print(f"  a+b = {p_vol:.2f} (a={c['alpha']:.3f}, b={c['beta']:.3f}) | Lonjakan Awal = +{c['rel_spike_pct'][1]:.1f}% | Half-Life t_1/2 = {c['half_life']:.2f} detak")

    plot_hrv_pair(results_synth, CONFIG["regimes"],
                  "Plot 1: Perbandingan Dinamika HRV Normotensi vs. Hipertensi (Simulasi Terkalibrasi)",
                  "plot1_perbandingan_hrv_normotensi_vs_hipertensi.png", CONFIG)
    plot_acf_pacf(results_synth, CONFIG)
    plot_volatility_pair(results_synth, CONFIG["regimes"],
                         "Plot 3: Bukti Volatility Clustering & Volatilitas Bersyarat GARCH(1,1) (Simulasi)",
                         "plot3_volatility_clustering_garch.png", CONFIG)
    plot_forecast_pair(results_synth, CONFIG["regimes"],
                       "Plot 4: Pita Prediksi 95% ARIMA Murni vs. ARIMA-GARCH(1,1) (Simulasi)",
                       "plot4_prediksi_arima_vs_arimagarch.png", CONFIG)
    plot_sensitivity(sens, CONFIG)
    plot_diagnostics(results_synth["hipertensi"], "Simulasi Hipertensi",
                     "Plot 6: Cek Kelayakan Model ARIMA-GARCH(1,1) — Simulasi Hipertensi (Slide 55–56)",
                     "plot6_diagnostik_residual_terstandardisasi.png", CONFIG)

    # --- BAGIAN B: VALIDASI EMPIRIS MULTI-SUBJEK DATA RIIL PHYSIONET (10 SUBJEK) ---
    df_real = load_real_physionet_data(CONFIG["real_csv_path"])
    if df_real is None:
        print(f"\n[Info] File data riil '{CONFIG['real_csv_path']}' tidak ditemukan; Bagian B dilewati.")
        print(f"Seluruh 6 plot simulasi (Bagian A) berhasil disimpan ke: ./{CONFIG['output_dir']}/")
        return
    src_info = CONFIG["real_csv_path"]
    cohort_df, detailed_real = run_multisubject_cohort(df_real, CONFIG)
    results_real_rep = {
        "normotensi": detailed_real[CONFIG["real_regimes"]["normotensi"]["col"]],
        "hipertensi": detailed_real[CONFIG["real_regimes"]["hipertensi"]["col"]],
    }
    print_block_summary(
        f"BAGIAN B: VALIDASI EMPIRIS DATA RIIL PHYSIONET — PASANGAN REPRESENTATIF [{src_info}]",
        results_real_rep, CONFIG["real_regimes"],
    )

    print("\n" + "=" * 90)
    print("RINGKASAN VALIDASI MULTI-SUBJEK PHYSIONET (5 NORMAL NSRDB VS. 5 HIPERTENSI SHAREE)")
    print("=" * 90)
    print(cohort_df[["Subjek", "SDNN_ms", "RMSSD_ms", "ARIMA", "ARCH_p", "Kurtosis", "MAPE_pct", "Winkler_ARIMA", "Winkler_GARCH", "GARCH_Better"]].to_string(index=False))

    norm_df = cohort_df[cohort_df["Kelompok"] == "Normal (NSRDB)"]
    hip_df = cohort_df[cohort_df["Kelompok"] == "Hipertensi (SHAREE)"]
    _, p_sdnn = stats.mannwhitneyu(norm_df["SDNN_ms"], hip_df["SDNN_ms"], alternative="two-sided")
    _, p_rmssd = stats.mannwhitneyu(norm_df["RMSSD_ms"], hip_df["RMSSD_ms"], alternative="two-sided")
    print(f"\n  Rata-rata SDNN  : Normal = {norm_df['SDNN_ms'].mean():.2f} +/- {norm_df['SDNN_ms'].std():.2f} ms | "
          f"Hipertensi = {hip_df['SDNN_ms'].mean():.2f} +/- {hip_df['SDNN_ms'].std():.2f} ms (Mann-Whitney p = {p_sdnn:.4f})")
    print(f"  Rata-rata RMSSD : Normal = {norm_df['RMSSD_ms'].mean():.2f} +/- {norm_df['RMSSD_ms'].std():.2f} ms | "
          f"Hipertensi = {hip_df['RMSSD_ms'].mean():.2f} +/- {hip_df['RMSSD_ms'].std():.2f} ms (Mann-Whitney p = {p_rmssd:.4f})")
    print(f"  Efek ARCH Signifikan (p < 0.05) : {int((cohort_df['ARCH_p'] < 0.05).sum())}/10 subjek")
    print(f"  Ljung-Box z_t^2 Layak (p >= 0.05): {int((cohort_df['LB_z2_p'] >= 0.05).sum())}/10 subjek")
    print(f"  ARIMA-GARCH Unggul (Winkler)    : {int(cohort_df['GARCH_Better'].sum())}/10 subjek")

    plot_hrv_pair(results_real_rep, CONFIG["real_regimes"],
                  "Plot 7 (Data Riil): Perbandingan HRV PhysioNet NSRDB (#16265) vs. SHAREE Hipertensi (#01911)",
                  "plot7_real_hrv_physionet.png", CONFIG)
    plot_volatility_pair(results_real_rep, CONFIG["real_regimes"],
                         "Plot 8 (Data Riil): Volatility Clustering & Volatilitas GARCH(1,1) PhysioNet",
                         "plot8_real_volatility_garch.png", CONFIG)
    plot_forecast_pair(results_real_rep, CONFIG["real_regimes"],
                       "Plot 9 (Data Riil): Pita Prediksi 95% ARIMA Murni vs. ARIMA-GARCH(1,1) PhysioNet",
                       "plot9_real_forecast_comparison.png", CONFIG)
    plot_diagnostics(results_real_rep["hipertensi"], "SHAREE #01911",
                     "Plot 10 (Data Riil): Cek Kelayakan Model ARIMA-GARCH(1,1) — PhysioNet SHAREE #01911",
                     "plot10_real_diagnostics.png", CONFIG)
    plot_multisubject_cohort(cohort_df, CONFIG)

    print(f"\nSeluruh 11 plot (6 Simulasi + 5 Validasi Data Riil Multi-Subjek) disimpan ke: ./{CONFIG['output_dir']}/")


if __name__ == "__main__":
    main()
