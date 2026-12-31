# Irama Jantung dalam Waktu: Model ARIMA-GARCH(1,1) untuk Prediksi HRV Pasien Hipertensi

Repositori ini memuat kode Python, Jupyter Notebook interaktif, data klinis PhysioNet, 11 grafik hasil, ilustrasi perangkat *wearable* ECG, pemetaan literatur (*State of the Arts* dan *Research Gap*), serta berkas PDF laporan dan presentasi untuk **Tugas Besar Matematika Teknik Lanjut (`ABK6AAB3`)**, Program Studi Magister Teknik Elektro, Universitas Telkom.

- **Nama:** Fadhlrahman Fitra Arsil
- **NIM:** `201012610007`
- **Topik 06 (Teknik Biomedis):** *Irama Jantung dalam Waktu: Model ARIMA-GARCH untuk Prediksi Variabilitas Denyut Jantung (HRV) sebagai Biomarker Dini Disfungsi Otonom dan Risiko Kardiovaskular pada Pasien Hipertensi*
- **Kaitan Materi Kuliah:** Pertemuan 9 (Teori Peluang), Pertemuan 10 (Peubah Acak dan Distribusi), Pertemuan 11 (Proses Stokastik), dan **Pertemuan 13 / RPS Minggu 15 (Analisis Deret Waktu ARIMA)**

---

## Ringkasan Proyek

Hipertensi mengganggu keseimbangan sistem saraf otonom jantung. Saraf pemacu (simpatis) bekerja terlalu aktif, sementara saraf penenang (parasimpatis) melemah. Gangguan ini tampak lebih awal dari penurunan *Heart Rate Variability* (**HRV**), yaitu variasi jarak waktu antardetak jantung (interval R-R dalam milidetik). Dalam praktik medis, dokter biasa menilai HRV melalui dua ukuran statis:
- **SDNN:** simpangan baku seluruh jarak detak normal yang mencerminkan kelenturan total saraf otonom.
- **RMSSD:** ukuran perubahan jarak antardetak berurutan yang mencerminkan kekuatan saraf penenang.

Namun, ukuran statis merangkum ratusan detak menjadi satu angka tunggal. Cara ini menghilangkan dinamika dari detak ke detak serta lonjakan gejolak yang datang bergerombol (*volatility clustering*). Model deret waktu terdahulu (AR atau ARIMA murni) juga menganggap besar gejolak galat selalu tetap sepanjang waktu.

Proyek ini membangun model dua lapisan **ARIMA($p,d,q$)-GARCH(1,1)** yang ringan (5 hingga 7 parameter, berjalan di bawah 0,1 detik tanpa GPU) untuk:
1. **Memprediksi arah rata-rata interval R-R** dari detak ke detak memakai persamaan **ARIMA($p,d,q$)**.
2. **Melacak naik-turunnya gejolak bersyarat ($\sigma_t$)** memakai persamaan **GARCH(1,1)** dan menurunkan dua penanda pemulihan saraf otonom:
   - **Daya Tahan Gejolak (Persistensi):** $P_{\text{vol}} = \alpha + \beta$ (makin mendekati 1, makin lama jantung kembali tenang; zona bahaya ditetapkan pada $\alpha + \beta > 0{,}88$).
   - **Waktu Paruh Pemulihan:** $t_{1/2} = \frac{\ln(0{,}5)}{\ln(\alpha + \beta)}$ (jumlah detak hingga lonjakan gejolak menyusut separuhnya).
3. **Membentuk pita prediksi 95% dinamis** ($\hat{Y}_t \pm 1{,}96\hat{\sigma}_t$) yang melebar saat terjadi kejutan simpatis dan menyempit rapi saat kondisi jantung tenang.

---

## Ringkasan Hasil Utama

### 1. Simulasi Terkontrol ($N = 600$ detak, 80% data latih dan 20% data uji baru)

| Indikator | Normal (Sehat) | Hipertensi | Makna Hasil |
| :--- | :---: | :---: | :--- |
| Rata-rata R-R (Laju Jantung) | $855{,}82\text{ ms}$ ($70{,}1\text{ bpm}$) | $751{,}69\text{ ms}$ ($79{,}8\text{ bpm}$) | Jantung pasien hipertensi berdetak lebih cepat |
| Kelenturan SDNN / RMSSD | $38{,}84\text{ ms}$ / $28{,}81\text{ ms}$ | **$17{,}83\text{ ms}$** / $9{,}67\text{ ms}$ | Di bawah batas aman kekakuan pembuluh darah ($18{,}07\text{ ms}$) |
| Gejolak Bergerombol (ARCH-LM) | $p = 0{,}1863$ | **$p = 3{,}34 \times 10^{-16}$** | Lonjakan galat datang bergerombol sangat kuat |
| Kepekaan Kejutan ($\hat{\alpha}$) | $0{,}057$ | **$0{,}280$** | Kepekaan terhadap kejutan hampir 5 kali normal |
| Persistensi ($\hat{\alpha}+\hat{\beta}$) dan $t_{1/2}$ | $0{,}819$ ($3{,}48\text{ detak}$) | **$0{,}918$ ($8{,}09\text{ detak}$)** | Pemulihan saraf otonom 2,3 kali lebih lambat |
| Kesalahan Prediksi (RMSE / MAPE) | $23{,}18\text{ ms}$ / $2{,}06\%$ | **$8{,}05\text{ ms}$ / $0{,}87\%$** | Akurasi tinggi dengan rata-rata galat di bawah 1% |
| *Winkler Score* Pita 95% (ARIMA / GARCH) | $114{,}41$ / $118{,}09\text{ ms}$ | $37{,}18$ / **$35{,}50\text{ ms}$** | Pita GARCH lebih ramping ($31{,}09$ berbanding $33{,}06\text{ ms}$) |
| Uji Kelayakan Ljung-Box ($\hat{z}_t$ / $\hat{z}_t^2$) | $0{,}387$ / $0{,}553$ (Layak) | **$0{,}815$ / $0{,}663$ (Layak)** | Tidak ada pola penting yang terlewat |

### 2. Validasi pada 10 Rekaman ECG Manusia Nyata (PhysioNet, $f_s = 128\text{ Hz}$)
- **Kelompok Sehat (`nsrdb`, 5 orang):** `#16265`, `#16272`, `#16273`, `#16420`, `#16483` menghasilkan rata-rata $\text{SDNN} = 46{,}76 \pm 4{,}78\text{ ms}$.
- **Kelompok Hipertensi (`shareedb`, 5 pasien):** `#01911`, `#02019`, `#02035`, `#02041`, `#02068` menghasilkan rata-rata $\text{SDNN} = 21{,}85 \pm 6{,}78\text{ ms}$.
- **Pemisahan 100% bersih:** uji Mann-Whitney mencatat $p = 0{,}0079$ (perbedaan nyata secara statistik). Seluruh 5 pasien hipertensi mengalami lonjakan ekstrem (kurtosis $3{,}33$ hingga $4{,}83$), dan **10 dari 10 subjek lulus uji kelayakan Ljung-Box $\hat{z}_t^2$ ($p \ge 0{,}05$)**.

![Perbandingan Kelompok 10 Subjek PhysioNet](plots/plot11_multisubject_cohort_physionet.png)

---

## *State of the Arts* (SotA) dan *Research Gap*

Kajian pustaka memetakan **8 jurnal penelitian primer (tahun 2021 hingga 2025)** terindeks Scopus dan WoS beserta 2 referensi dasar ARCH/GARCH (Engle, 1982; Bollerslev, 1986). Tabel lengkap tersedia pada [`SotA dan GAP/SotA_Topik06.csv`](SotA%20dan%20GAP/SotA_Topik06.csv) dan [`SotA dan GAP/Research_Gap_Topik06.csv`](SotA%20dan%20GAP/Research_Gap_Topik06.csv), sedangkan berkas PDF referensi tersimpan pada folder `paper SotA/`.

| No | Peneliti (Tahun) | Metode dan Temuan Utama | Keterbatasan / Posisi Penelitian |
| :-: | :--- | :--- | :--- |
| 1 | Faal & Almasganj (2021) | ARIMA-EGARCH pada sinyal ECG *sleep apnea* menunjukkan lonjakan ekstrem (kurtosis $5{,}15$ hingga $281{,}45$). | Orde tinggi pada ECG mentah *sleep apnea*, bukan HRV hipertensi. |
| 2 | Staffini et al. (2022) | Model AR(3) mengungguli LSTM dan ConvLSTM ($p < 0{,}010$) pada perangkat *wearable*. | Menganggap gejolak tetap pada populasi umum. |
| 3 | Svane et al. (2023) | Optimasi ARIMA dan SVR menambal data SDNN hilang dengan galat $0{,}28\%$. | Hanya untuk pengisian data kosong dengan gejolak tetap. |
| 4 | Mojtahed et al. (2023) | Model linear (AR, GLM-IG) unggul pada $22$ subjek sehat. | Belum menguji pasien hipertensi; model *deep learning* sulit ditelusuri. |
| 5 | Sohara Banu & Nagaveni (2024) | Seleksi fitur HRV (IMW-mRMR) dan jaringan saraf mencapai akurasi $94{,}6\%$ untuk deteksi hipertensi. | Klasifikasi fitur statis tanpa prediksi detak ke detak. |
| 6 | Bouwmeester et al. (2025) | Kohort HELIUS ($N = 4.910$): penurunan refleks pengatur tekanan darah (xBRS) memprediksi hipertensi. | Studi epidemiologi tanpa model deret waktu berjalan. |
| 7 | Wang et al. (2025) | Studi $N = 1.132$: SDNN ($23{,}01\text{ ms}$) berbanding terbalik dengan kekakuan pembuluh darah; batas kritis $18{,}07\text{ ms}$. | Pengamatan satu waktu yang hanya memakai SDNN statis. |
| 8 | Guo et al. (2025) | Penurunan daya frekuensi HRV (TP, LF, HF; $p < 0{,}001$) pada hipertensi ($n = 20$). | Studi deskriptif tanpa prediksi deret waktu. |
| **9** | **Penelitian Ini (2026)** | **ARIMA($p,d,q$)-GARCH(1,1) pada HRV normal dan hipertensi (simulasi dan 10 ECG nyata): SDNN $17{,}83\text{ ms}$, $\hat{\alpha}+\hat{\beta}=0{,}918$, MAPE $0{,}87\%$, 10/10 lulus Ljung-Box $\hat{z}_t^2$.** | **Menutup 5 celah penelitian: Model, Populasi, Validasi, Integrasi penanda $\alpha+\beta$ dan $t_{1/2}$, serta Rekayasa peringatan dini ($< 0{,}1\text{ dtk}$).** |

---

## Dokumen Laporan, Presentasi, dan Video

Berkas final laporan dan *slide* presentasi tersedia di folder `laporan, ppt, vidio/`, sedangkan video presentasi tersimpan di Google Drive:
- **Video Presentasi (Google Drive):** [Folder Google Drive Video Presentasi Topik 06](https://drive.google.com/drive/folders/1Ckqcw4wS0Jb5uFryfPpd9_FYa3DHfTd4?usp=sharing)
- **Laporan Lengkap (PDF):** [`laporan matematika Teknik Lanjut-Fadhlrahman Fitra Arsil-201012610007.pdf`](laporan%2C%20ppt%2C%20vidio/laporan%20matematika%20Teknik%20Lanjut-Fadhlrahman%20Fitra%20Arsil-201012610007.pdf)
- **Slide Presentasi (PDF):** [`ppt matematika teknik lanjut-fadhlrahman fitra arsil-201012610007.pdf`](laporan%2C%20ppt%2C%20vidio/ppt%20matematika%20teknik%20lanjut-fadhlrahman%20fitra%20arsil-201012610007.pdf)

---

## Struktur Repositori

```text
.
├── 201012610007_FadhlrahmanFitraArsil_Topik06.py       # Skrip Python utama (Simulasi dan Validasi PhysioNet)
├── 201012610007_FadhlrahmanFitraArsil_Topik06.ipynb    # Jupyter Notebook interaktif (44 sel, 11 grafik)
├── README.md                                           # Dokumentasi utama repositori
├── data/
│   ├── hrv_physionet_multisubject.csv                  # Data interval R-R bersih 10 subjek PhysioNet
│   ├── hrv_physionet_real.csv                          # Data pasangan contoh NSRDB #16265 & SHAREE #01911
│   └── README_physionet_metadata.txt                   # Keterangan sumber rekaman PhysioNet
├── plots/
│   ├── plot1_...png hingga plot11_...png               # 11 grafik hasil simulasi & validasi (300 DPI)
│   └── ilustrasi_alat_wearable_hrv.svg                 # Ilustrasi vektor perangkat wearable ECG
├── laporan, ppt, vidio/
│   ├── laporan matematika Teknik Lanjut-Fadhlrahman Fitra Arsil-201012610007.pdf
│   └── ppt matematika teknik lanjut-fadhlrahman fitra arsil-201012610007.pdf
├── SotA dan GAP/
│   ├── SotA_Topik06.csv                                # Tabel pemetaan State of the Arts (2021 hingga 2025)
│   └── Research_Gap_Topik06.csv                        # Tabel 5 dimensi Research Gap
└── paper SotA/                                         # 10 artikel jurnal PDF referensi SotA & ARCH/GARCH
```

---

## Dataset

Proyek ini memakai dua sumber data yang saling melengkapi:

### 1. Data Simulasi Terkontrol (Bagian A)
- Skrip Python membangkitkan data sintetis secara otomatis (`seed = 2026`) sepanjang **$N = 600$ detak** (setara 7 hingga 8 menit, memenuhi standar klinis HRV minimal 5 menit) setelah 150 detak pemanasan awal.
- Data dibagi secara berurutan menjadi **80% data latih (480 detak)** dan **20% data uji baru (120 detak)** tanpa kebocoran data.
- Simulasi membandingkan kondisi **Normal** ($\mu_{\text{RR}} = 850\text{ ms}$, target $\alpha+\beta = 0{,}72$) dan **Hipertensi** ($\mu_{\text{RR}} = 750\text{ ms}$, target $\alpha+\beta = 0{,}93$).

### 2. Data ECG Manusia Nyata dari PhysioNet (Bagian B)
Data siap pakai tersimpan pada [`data/hrv_physionet_multisubject.csv`](data/hrv_physionet_multisubject.csv) dan [`data/hrv_physionet_real.csv`](data/hrv_physionet_real.csv), dengan metadata sumber pada [`data/README_physionet_metadata.txt`](data/README_physionet_metadata.txt):

| Basis Data | Sumber Resmi PhysioNet | Kelompok | ID Subjek (10 Orang) | Frekuensi dan Panjang |
| :--- | :--- | :--- | :--- | :--- |
| **`nsrdb`** | [MIT-BIH Normal Sinus Rhythm Database](https://physionet.org/content/nsrdb/1.0.0/) | Sehat (Normal) | `#16265`, `#16272`, `#16273`, `#16420`, `#16483` | $f_s = 128\text{ Hz}$, 600 detak per orang |
| **`shareedb`** | [SHAREE Database](https://physionet.org/content/shareedb/1.0.0/) | Pasien Hipertensi | `#01911`, `#02019`, `#02035`, `#02041`, `#02068` | $f_s = 128\text{ Hz}$, 600 detak per orang |

**Tahap pembersihan data nyata:**
- Menghitung jarak detak R-R dari anotasi puncak gelombang R ($\text{RR}_t = \frac{s_{t+1}-s_t}{f_s}\times 1000\text{ ms}$).
- Menyimpan hanya pasangan detak sinus normal (`N-N`) pada rentang wajar **420 hingga 1450 ms** dan membuang lompatan menyimpang ($|\Delta\text{RR}| \ge 180\text{ ms}$).
- Menjaga satuan asli milidetik ($\text{ms}$) tanpa mengubah skala agar perbandingan terhadap ambang klinis $\text{SDNN} = 18{,}07\text{ ms}$ tetap tepat.

---

## Pustaka (*Library*) yang Dipakai

Proyek ini berjalan di **Python 3.14** (kompatibel Python 3.10 ke atas) dengan pustaka berikut:

| Pustaka | Versi Teruji | Peran dalam Proyek |
| :--- | :---: | :--- |
| `numpy` | `2.5.5` | Operasi matriks, pembangkitan simulasi ARMA-GARCH, serta perhitungan SDNN dan RMSSD. |
| `scipy` | `1.18.1` | Uji statistik Mann-Whitney U, perhitungan kurtosis, dan grafik Normal Q-Q. |
| `statsmodels` | `0.15.0` | Uji kestabilan ADF dan KPSS, grafik ACF/PACF, estimasi ARIMA($p,d,q$), uji ARCH-LM, dan Ljung-Box $Q$. |
| `arch` | `9.0.0` | Estimasi *Maximum Likelihood Estimation* (MLE) untuk model varians GARCH(1,1). |
| `matplotlib` | `3.11.2` | Pembuatan 11 grafik hasil simulasi dan validasi beresolusi tinggi (`300 DPI`). |
| `pandas` | *(opsional)* | Membaca dan memeriksa tabel CSV (`hrv_physionet_multisubject.csv`). |
| `wfdb` | `7.0.0` | Membaca berkas anotasi ECG PhysioNet (`.hea`, `.atr`, `.qrs`) saat mengunduh data mentah. |
| `jupyter` / `ipykernel` | *(notebook)* | Menjalankan versi interaktif `201012610007_FadhlrahmanFitraArsil_Topik06.ipynb`. |

---

## Cara Menjalankan

### 1. Salin (*Clone*) Repositori
```powershell
git clone https://github.com/Fadhlrahman/ARIMA-GARCH-HIPERTENSI.git
cd ARIMA-GARCH-HIPERTENSI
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

### 3. Pasang Seluruh Pustaka
```powershell
pip install numpy scipy matplotlib statsmodels arch pandas wfdb jupyter ipykernel
```

### 4. Jalankan Skrip Utama (`.py`)
```powershell
python 201012610007_FadhlrahmanFitraArsil_Topik06.py
```
**Hasil keluaran:**
- Program mencetak ringkasan lengkap Bagian A (Simulasi) dan Bagian B (10 Subjek PhysioNet) ke terminal dalam beberapa detik tanpa GPU.
- Program menyimpan seluruh **11 grafik (`plot1` hingga `plot11`)** secara otomatis ke folder `plots/` pada resolusi `300 DPI`.
- Jika folder `data/` tidak tersedia, program tetap menjalankan Bagian A (simulasi) secara normal tanpa galat.

### 5. Jalankan Versi Interaktif (`.ipynb`)
1. Buka `201012610007_FadhlrahmanFitraArsil_Topik06.ipynb` di VS Code atau jalankan `jupyter lab`.
2. Pilih kernel Python dari `.venv`.
3. Klik **Run All** untuk menjalankan seluruh 44 sel (penjelasan, kode, analisis, dan 11 grafik).

---

## Referensi Utama

- R. F. Engle, "Autoregressive Conditional Heteroscedasticity with Estimates of the Variance of United Kingdom Inflation," *Econometrica*, vol. 50, no. 4, pp. 987–1007, 1982.
- T. Bollerslev, "Generalized Autoregressive Conditional Heteroskedasticity," *Journal of Econometrics*, vol. 31, no. 3, pp. 307–327, 1986.
- M. Faal and F. Almasganj, "ECG Signal Modeling Using Volatility Properties: Its Application in Sleep Apnea Syndrome," *Journal of Healthcare Engineering*, vol. 2021, Art. no. 4894501, 2021.
- A. Staffini et al., "Heart Rate Modeling and Prediction Using Autoregressive Models and Deep Learning," *Sensors*, vol. 22, no. 1, Art. no. 34, 2022.
- J. Wang et al., "Association between autonomic dysfunction and arterial stiffness in hypertensive patients," *Scientific Reports*, vol. 15, Art. no. 28076, 2025.
- T. A. Bouwmeester et al., "Autonomic cardiac control independently predicts incident hypertension and systolic blood pressure in a multi-ethnic population: The HELIUS study," *European Journal of Preventive Cardiology*, vol. 33, pp. 1116–1124, 2026 (published online Jan. 2025).
- PhysioNet Databases: *MIT-BIH Normal Sinus Rhythm Database* (`nsrdb`) dan *SHAREE Database* (`shareedb`).
