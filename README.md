# Irama Jantung dalam Waktu: Model ARIMA-GARCH(1,1) untuk Prediksi HRV Pasien Hipertensi

Repositori ini memuat kode Python, data klinis PhysioNet, 11 grafik hasil, serta pemetaan literatur (*State of the Arts* dan *Research Gap*) untuk **Tugas Besar Matematika Teknik Lanjut (`ABK6AAB3`)**, Program Studi Magister Teknik Elektro, Universitas Telkom.

- **Nama:** Fadhlrahman Fitra Arsil
- **NIM:** `201012610007`
- **Topik 06 (Teknik Biomedis):** *Irama Jantung dalam Waktu: Model ARIMA-GARCH untuk Prediksi Variabilitas Denyut Jantung (HRV) sebagai Biomarker Dini Disfungsi Otonom dan Risiko Kardiovaskular pada Pasien Hipertensi*
- **Kaitan Materi Kuliah:** Pertemuan 9 (Teori Peluang), Pertemuan 10 (Peubah Acak dan Distribusi), Pertemuan 11 (Proses Stokastik), dan **Pertemuan 13 / RPS Minggu 15 (Analisis Deret Waktu ARIMA)**

---

## Ringkasan Proyek

Hipertensi mengganggu keseimbangan sistem saraf otonom jantung. Gangguan ini tampak jelas dari turunnya *Heart Rate Variability* (**HRV**), yaitu variasi selang waktu antardetak jantung (interval R-R dalam milidetik). Dalam praktik klinis, dokter biasa mengukur HRV memakai dua angka statis: **SDNN** (simpangan baku seluruh detak normal, mengukur kelenturan total saraf otonom) dan **RMSSD** (selisih antardetak berurutan, mengukur kerja saraf parasimpatis).

Namun, satu angka statis memadatkan ratusan detak menjadi satu nilai rata-rata. Akibatnya, perubahan detak ke detak serta periode lonjakan gejolak yang muncul berkelompok (*volatility clustering*) menjadi hilang.

Proyek ini membangun model dua lapisan **ARIMA($p,d,q$)-GARCH(1,1)** untuk:
1. **Memprediksi arah rata-rata interval R-R** dari detak ke detak memakai persamaan **ARIMA($p,d,q$)**.
2. **Melacak gejolak varians bersyarat ($\sigma_t$)** memakai persamaan **GARCH(1,1)** dan menghasilkan dua penanda dini gangguan otonom:
   - **Indeks Persistensi Volatilitas:** $P_{\text{vol}} = \alpha + \beta$ (makin dekat ke $1$, makin lambat jantung kembali tenang).
   - **Waktu Paruh Pemulihan:** $t_{1/2} = \frac{\ln(0{,}5)}{\ln(\alpha + \beta)}$ (jumlah detak hingga lonjakan gejolak turun setengahnya).
3. **Membentuk pita prediksi 95% dinamis** ($\hat{Y}_t \pm 1{,}96\hat{\sigma}_t$) yang melebar saat terjadi stres simpatis dan menyempit saat irama jantung tenang.

---

## Ringkasan Hasil Utama

### 1. Simulasi Terkontrol ($N = 600$ detak, 80% data latih dan 20% data uji)

| Indikator | Normal (Sehat) | Hipertensi | Makna |
| :--- | :---: | :---: | :--- |
| Rata-rata R-R (Laju Jantung) | $855{,}82\text{ ms}$ ($70{,}1\text{ bpm}$) | $751{,}69\text{ ms}$ ($79{,}8\text{ bpm}$) | Detak pasien hipertensi lebih cepat |
| SDNN / RMSSD | $38{,}84\text{ ms}$ / $28{,}81\text{ ms}$ | **$17{,}83\text{ ms}$** / $9{,}67\text{ ms}$ | Di bawah batas aman kekakuan arteri ($18{,}07\text{ ms}$) |
| Uji Engle ARCH-LM | $p = 0{,}1863$ | **$p = 3{,}34 \times 10^{-16}$** | Gejolak muncul berkelompok sangat kuat |
| Persistensi ($\hat{\alpha}+\hat{\beta}$) dan $t_{1/2}$ | $0{,}819$ ($3{,}48\text{ detak}$) | **$0{,}918$ ($8{,}09\text{ detak}$)** | Pemulihan otonom $2{,}3\times$ lebih lambat |
| Akurasi Data Uji (RMSE / MAPE) | $23{,}18\text{ ms}$ / $2{,}06\%$ | **$8{,}05\text{ ms}$ / $0{,}87\%$** | Rata-rata kesalahan prediksi kurang dari 1% |
| *Winkler Score* Pita 95% (ARIMA berbanding GARCH) | $114{,}41$ / $118{,}09\text{ ms}$ | $37{,}18$ / **$35{,}50\text{ ms}$** | Pita dinamis GARCH lebih akurat dan ramping |
| Uji Kelayakan Ljung-Box ($\hat{z}_t$ / $\hat{z}_t^2$) | $0{,}387$ / $0{,}553$ (Layak) | **$0{,}815$ / $0{,}663$ (Layak)** | Tidak ada pola penting yang terlewat |

### 2. Validasi pada 10 Rekaman ECG Manusia Nyata (PhysioNet, $f_s = 128\text{ Hz}$)
- **Kelompok Sehat (`nsrdb`, 5 orang):** `#16265`, `#16272`, `#16273`, `#16420`, `#16483` menghasilkan $\text{SDNN} = 46{,}76 \pm 4{,}78\text{ ms}$.
- **Kelompok Hipertensi (`shareedb`, 5 pasien):** `#01911`, `#02019`, `#02035`, `#02041`, `#02068` menghasilkan $\text{SDNN} = 21{,}85 \pm 6{,}78\text{ ms}$.
- **Pemisahan 100% bersih:** uji Mann-Whitney mencatat $p = 0{,}0079$ (perbedaan nyata secara statistik). Seluruh 5 pasien hipertensi memiliki lonjakan ekstrem (kurtosis $3{,}33$ hingga $4{,}83$), dan **10 dari 10 subjek lulus uji kelayakan Ljung-Box $\hat{z}_t^2$ ($p \ge 0{,}05$)**.

![Perbandingan Kelompok 10 Subjek PhysioNet](plots/plot11_multisubject_cohort_physionet.png)

---

## *State of the Arts* (SotA) dan *Research Gap*

Kajian literatur menelaah **8 jurnal penelitian primer (tahun 2021 hingga 2025)** terindeks Scopus dan WoS serta 2 referensi fondasi ARCH/GARCH (Engle, 1982 dan Bollerslev, 1986). Tabel lengkap tersedia pada [`SotA dan GAP/SotA_Topik06.csv`](SotA%20dan%20GAP/SotA_Topik06.csv) dan [`SotA dan GAP/Research_Gap_Topik06.csv`](SotA%20dan%20GAP/Research_Gap_Topik06.csv). Seluruh berkas PDF jurnal tersimpan di folder `paper SotA/`.

| No | Peneliti (Tahun) | Fokus dan Temuan Utama | Keterbatasan (Gap) |
| :-: | :--- | :--- | :--- |
| 1 | Faal & Almasganj (2021) | ARIMA-EGARCH pada ECG mentah *sleep apnea* membuktikan sinyal berekor tebal (kurtosis $5{,}15$ hingga $281{,}45$). | Orde tinggi pada ECG mentah *sleep apnea*, bukan HRV hipertensi. |
| 2 | Staffini et al. (2022) | AR(3) mengungguli LSTM dan ConvLSTM ($p < 0{,}010$) pada prediksi detak sensor *wearable*. | Hanya memakai AR(3) varians tetap pada populasi umum. |
| 3 | Svane et al. (2023) | Optimasi ARIMA dan SVR unggul menjaga SDNN (galat $0{,}28\%$) saat mengisi data HRV kosong. | Hanya untuk interpolasi varians tetap, tanpa pengelompokan volatilitas. |
| 4 | Mojtahed et al. (2023) | Model linear (AR, GLM-IG) unggul pada aktivitas homogen ($22$ subjek sehat). | Tanpa pasien hipertensi; model *deep learning* sulit ditelusuri. |
| 5 | Sohara Banu & Nagaveni (2024) | Seleksi fitur HRV IMW-mRMR + NN meraih akurasi $94{,}6\%$ untuk deteksi dini hipertensi. | Klasifikasi statis fitur gabungan, tanpa dinamika detak ke detak. |
| 6 | Bouwmeester et al. (2025) | Studi HELIUS ($N = 4.910$): penurunan xBRS memprediksi hipertensi baru; HRV statis terbatas. | Studi epidemiologi tanpa model stokastik waktu nyata. |
| 7 | Wang et al. (2025) | Studi $N = 1.132$: SDNN ($23{,}01\text{ ms}$) berbanding terbalik dengan kekakuan arteri; ambang kritis $18{,}07\text{ ms}$. | Pengamatan satu waktu, hanya memakai SDNN statis. |
| 8 | Guo et al. (2025) | Penurunan signifikan daya spektrum HRV (TP, LF, HF; $p < 0{,}001$) pada pasien hipertensi. | Studi deskriptif ($n = 20$ hipertensi) tanpa prediksi deret waktu. |
| **9** | **Penelitian Ini (2026)** | **ARIMA($p,d,q$)-GARCH(1,1) pada HRV hipertensi (simulasi + 10 ECG PhysioNet): SDNN $17{,}83\text{ ms}$, $\hat{\alpha}+\hat{\beta}=0{,}918$, MAPE $0{,}87\%$, 10/10 lulus Ljung-Box $\hat{z}_t^2$.** | **Menutup 5 dimensi gap: Model, Populasi, Validasi, Integrasi penanda $\alpha+\beta$ dan $t_{1/2}$, serta Rekayasa peringatan dini.** |

---

## Struktur Repositori

```text
.
├── 201012610007_FadhlrahmanFitraArsil_Topik06.py       # Skrip Python utama (Simulasi + Validasi PhysioNet)
├── 201012610007_FadhlrahmanFitraArsil_Topik06.ipynb    # Jupyter Notebook interaktif (44 sel, 11 grafik)
├── README.md                                           # Dokumentasi utama repositori
├── data/
│   ├── hrv_physionet_multisubject.csv                  # Data interval R-R bersih 10 subjek PhysioNet
│   ├── hrv_physionet_real.csv                          # Data pasangan representatif NSRDB #16265 & SHAREE #01911
│   └── README_physionet_metadata.txt                   # Metadata sumber rekaman PhysioNet
├── plots/                                              # 11 grafik hasil simulasi & validasi (300 DPI)
├── SotA dan GAP/
│   ├── SotA_Topik06.csv                                # Tabel pemetaan State of the Arts (2021 hingga 2025)
│   └── Research_Gap_Topik06.csv                        # Tabel 5 dimensi Research Gap
└── paper SotA/                                         # 10 artikel jurnal PDF referensi SotA & fondasi ARCH/GARCH
```

---

## Dataset

Proyek ini memakai dua sumber data yang saling melengkapi:

### 1. Data Simulasi Terkontrol (Bagian A)
- Skrip Python membangkitkan data sintetis secara otomatis (`seed = 2026`) sepanjang **$N = 600$ detak** (setelah 150 detak tahap pemanasan).
- Skrip membagi data secara berurutan menjadi **80% data latih (480 detak)** dan **20% data uji (120 detak)**.
- Simulasi membandingkan kondisi **Normal** ($\mu_{\text{RR}} = 850\text{ ms}$, target $\alpha+\beta = 0{,}72$) dan **Hipertensi** ($\mu_{\text{RR}} = 750\text{ ms}$, target $\alpha+\beta = 0{,}93$).

### 2. Data ECG Manusia Nyata dari PhysioNet (Bagian B)
Data siap pakai tersimpan pada [`data/hrv_physionet_multisubject.csv`](data/hrv_physionet_multisubject.csv) dan [`data/hrv_physionet_real.csv`](data/hrv_physionet_real.csv), dengan keterangan sumber pada [`data/README_physionet_metadata.txt`](data/README_physionet_metadata.txt):

| Basis Data | Sumber Resmi PhysioNet | Kelompok | ID Subjek (10 Orang) | Frekuensi dan Panjang |
| :--- | :--- | :--- | :--- | :--- |
| **`nsrdb`** | [MIT-BIH Normal Sinus Rhythm Database](https://physionet.org/content/nsrdb/1.0.0/) | Sehat (Kontrol Normal) | `#16265`, `#16272`, `#16273`, `#16420`, `#16483` | $f_s = 128\text{ Hz}$, $600$ detak/orang |
| **`shareedb`** | [SHAREE Database](https://physionet.org/content/shareedb/1.0.0/) | Pasien Hipertensi | `#01911`, `#02019`, `#02035`, `#02041`, `#02068` | $f_s = 128\text{ Hz}$, $600$ detak/orang |

**Prapemrosesan data riil:**
- Skrip menghitung interval R-R dari anotasi puncak gelombang R ($\text{RR}_t = \frac{s_{t+1}-s_t}{f_s}\times 1000\text{ ms}$).
- Skrip hanya menyimpan pasangan detak sinus normal (`N-N`) pada rentang fisiologis **420 hingga 1450 ms** dan menyaring lompatan detak menyimpang ($|\Delta\text{RR}| < 180\text{ ms}$).
- Skrip menjaga satuan asli milidetik ($\text{ms}$) tanpa normalisasi skala agar perbandingan terhadap ambang klinis $\text{SDNN} = 18{,}07\text{ ms}$ tetap akurat.

---

## Library yang Dipakai

Proyek ini berjalan di **Python 3.14** (kompatibel Python 3.10+) memakai pustaka berikut:

| Library | Versi Teruji | Peran dalam Proyek |
| :--- | :---: | :--- |
| `numpy` | `2.5.5` | Operasi matriks, pembangkitan simulasi ARMA-GARCH, serta perhitungan SDNN dan RMSSD. |
| `scipy` | `1.18.1` | Uji statistik Mann-Whitney U, perhitungan kurtosis, dan Q-Q plot Normal. |
| `statsmodels` | `0.15.0` | Uji stasioneritas ADF dan KPSS, grafik ACF/PACF, estimasi ARIMA($p,d,q$), uji ARCH-LM, dan Ljung-Box $Q$. |
| `arch` | `9.0.0` | Estimasi *Maximum Likelihood Estimation* (MLE) untuk model varians GARCH(1,1). |
| `matplotlib` | `3.11.2` | Pembuatan 11 grafik hasil simulasi dan validasi beresolusi tinggi (`300 DPI`). |
| `pandas` | *(opsional)* | Membaca dan memeriksa tabel data CSV (`hrv_physionet_multisubject.csv`). |
| `wfdb` | `7.0.0` | Membaca berkas anotasi ECG PhysioNet (`.hea`, `.atr`, `.qrs`) saat pengunduhan data mentah. |
| `jupyter` / `ipykernel` | *(notebook)* | Menjalankan versi interaktif `201012610007_FadhlrahmanFitraArsil_Topik06.ipynb`. |

---

## Cara Menjalankan

### 1. Clone Repositori
```powershell
git clone <URL-REPOSITORI-GITHUB-ANDA>
cd tubes
```

### 2. Buat dan Aktifkan *Virtual Environment*
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Pasang Seluruh Library
```powershell
pip install numpy scipy matplotlib statsmodels arch pandas wfdb jupyter ipykernel
```

### 4. Jalankan Skrip Utama (`.py`)
```powershell
python 201012610007_FadhlrahmanFitraArsil_Topik06.py
```
**Hasil keluaran:**
- Program mencetak ringkasan lengkap Bagian A (Simulasi) dan Bagian B (10 Subjek PhysioNet) langsung ke terminal dalam beberapa detik tanpa membutuhkan GPU.
- Program menyimpan seluruh **11 grafik (`plot1` hingga `plot11`)** otomatis ke folder `plots/` dalam resolusi `300 DPI`.
- Jika folder `data/` tidak tersedia, program tetap menjalankan Bagian A (simulasi) secara normal tanpa *error*.

### 5. Jalankan Versi Interaktif (`.ipynb`)
1. Buka `201012610007_FadhlrahmanFitraArsil_Topik06.ipynb` di VS Code atau jalankan `jupyter lab`.
2. Pilih kernel Python dari `.venv`.
3. Klik **Run All** untuk menjalankan seluruh 44 sel (penjelasan, kode, analisis, dan 11 grafik tertanam).

---

## Referensi Utama

- R. F. Engle, "Autoregressive Conditional Heteroscedasticity with Estimates of the Variance of United Kingdom Inflation," *Econometrica*, vol. 50, no. 4, pp. 987–1007, 1982.
- T. Bollerslev, "Generalized Autoregressive Conditional Heteroskedasticity," *Journal of Econometrics*, vol. 31, no. 3, pp. 307–327, 1986.
- M. Faal and F. Almasganj, "ECG Signal Modeling Using Volatility Properties," *Journal of Healthcare Engineering*, 2021.
- A. Staffini et al., "Heart Rate Modeling and Prediction Using Autoregressive Models and Deep Learning," *Sensors*, vol. 22, no. 1, 2022.
- T. Wang et al., "Association between autonomic dysfunction and arterial stiffness in patients with essential hypertension," *Scientific Reports*, 2025.
- T. A. Bouwmeester et al., "Autonomic cardiac control independently predicts incident hypertension (HELIUS study)," *European Journal of Preventive Cardiology*, 2025.
- PhysioNet Databases: *MIT-BIH Normal Sinus Rhythm Database* (`nsrdb`) dan *SHAREE Database* (`shareedb`).
