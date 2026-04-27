# DESIGN.md — QHBM Speech Enhancement System

## Daftar Isi

1. [Gambaran Umum Sistem](#1-gambaran-umum-sistem)
2. [Arsitektur Pipeline](#2-arsitektur-pipeline)
3. [Antarmuka CLI (Command-Line Interface)](#3-antarmuka-cli-command-line-interface)
4. [Struktur Proyek & Pemisahan Modul](#4-struktur-proyek--pemisahan-modul)
5. [BLOK 1 — Input Signal Acquisition](#5-blok-1--input-signal-acquisition)
6. [BLOK 2 — Pre-processing (Hamming Window & FFT)](#6-blok-2--pre-processing-hamming-window--fft)
7. [BLOK 3 — Noise Analysis & VAD](#7-blok-3--noise-analysis--vad)
8. [BLOK 4 — Noise Suppression (Wiener Filter)](#8-blok-4--noise-suppression-wiener-filter)
9. [BLOK 5 — QHBM Optimization Engine](#9-blok-5--qhbm-optimization-engine)
10. [BLOK 6 — Dynamic Triggering Mechanism](#10-blok-6--dynamic-triggering-mechanism)
11. [BLOK 7 — Speech Reconstruction](#11-blok-7--speech-reconstruction)
12. [BLOK 8 — Evaluation Module](#12-blok-8--evaluation-module)
13. [Output & Codec](#13-output--codec)
14. [Alur Mode Offline](#14-alur-mode-offline)
15. [Alur Mode Realtime](#15-alur-mode-realtime)
16. [Diagram Alir](#16-diagram-alir)
17. [Target Performa](#17-target-performa)

---

## 1. Gambaran Umum Sistem

Sistem ini adalah **speech enhancement berbasis QHBM (Quantum-inspired Honey Bee Mating)** yang menggabungkan pipeline DSP klasik (Wiener Filter) dengan optimasi meta-heuristik untuk menghasilkan sinyal suara bersih dari sinyal berderau. Sistem mendukung dua mode operasi:

| Aspek | Mode Offline | Mode Realtime |
|---|---|---|
| **Input** | File audio (`.wav`) | Perangkat audio (microphone) |
| **Output** | File audio enhanced (`.wav`) + evaluasi | Perangkat audio (speaker) + monitoring |
| **Sub-mode** | `--deterministic` / `--stochastic` | — |
| **Evaluasi** | Spectrogram, Waveform, STOI, PESQ | Spectrogram, Waveform, Latensi, Jitter |

---

## 2. Arsitektur Pipeline

```
┌─────────────┐   ┌─────────────┐   ┌─────────────────┐   ┌──────────────────┐
│   BLOK 1    │──▶│   BLOK 2    │──▶│     BLOK 3      │──▶│     BLOK 4       │
│ Input Signal│   │Pre-processing│   │ Noise Analysis  │   │ Noise Suppression│
│ Acquisition │   │Hamming + FFT│   │    & VAD        │   │ (Wiener Filter)  │
└─────────────┘   └─────────────┘   └────────┬────────┘   └────────┬─────────┘
                                              │                     │
                                              ▼                     ▼
                                    ┌─────────────────┐   ┌─────────────────┐
                                    │     BLOK 6      │◀──│     BLOK 5      │
                                    │    Dynamic      │   │  QHBM Optimize  │
                                    │   Triggering    │──▶│    Engine       │
                                    └─────────────────┘   └─────────────────┘
                                                                  │
                                              ┌───────────────────┘
                                              ▼
                                    ┌─────────────────┐   ┌─────────────────┐
                                    │     BLOK 7      │──▶│     BLOK 8      │
                                    │    Speech       │   │   Evaluation    │
                                    │ Reconstruction  │   │    Module       │
                                    └────────┬────────┘   └─────────────────┘
                                             │
                                             ▼
                                    ┌─────────────────┐
                                    │     OUTPUT      │
                                    │  Enhanced ŝ(n)  │
                                    │   OPUS Codec    │
                                    └─────────────────┘
```

**Legenda warna (sesuai diagram):**

| Warna | Kategori |
|---|---|
| 🟦 Biru muda | DSP Pipeline Klasik (Blok 1, 2, 4, 7) |
| 🟨 Kuning | Noise Analysis & Trigger (Blok 3) |
| 🟧 Oranye | Dynamic Triggering Mechanism (Blok 6) |
| 🟪 Ungu muda | Evaluation Module (Blok 8) |
| 🟩 Hijau | QHBM Optimization Engine (Blok 5) |

---

## 3. Antarmuka CLI (Command-Line Interface)

Seluruh sistem dijalankan melalui satu entry point `main.py` dengan argument parsing berbasis `argparse`.

### 3.1 Mode Offline

```bash
# Mode Deterministic
python main.py offline \
    --clean-path "path/to/clean_audio.wav" \
    --noise-path "path/to/noise_audio.wav" \
    --deterministic

# Mode Stochastic
python main.py offline \
    --clean-path "path/to/clean_audio.wav" \
    --noise-path "path/to/noise_audio.wav" \
    --stochastic
```

#### Mekanisme Sub-mode Offline

| Sub-mode | Pembentukan Noisy | Proses | Output |
|---|---|---|---|
| `--deterministic` | `noisy(n) = clean(n) + noise(n)` | Noisy diolah melalui pipeline BLOK 1–7 | Audio enhanced deterministik |
| `--stochastic` | `noisy_synth(n) = clean(n) + wiener_synthetic_noise(n)` | Noisy sintetik diolah melalui pipeline BLOK 1–7 | Audio enhanced stokastik |

**Wiener Synthetic Noise** pada mode stochastic: noise sintetik dihasilkan dari profil spektral noise asli yang difilter melalui Wiener filter, menghasilkan variasi noise yang lebih terkontrol untuk evaluasi robustness sistem.

### 3.2 Mode Realtime

```bash
# Mode Realtime
python main.py realtime \
    --input-device 1 \
    --output-device 3
```

### 3.3 Argument Lengkap

```
usage: main.py [-h] {offline,realtime} ...

QHBM Speech Enhancement System

positional arguments:
  {offline,realtime}       Mode operasi

offline:
  --clean-path PATH        Path ke file audio bersih (WAV)
  --noise-path PATH        Path ke file audio noise (WAV)
  --deterministic          Mode deterministik: clean + noise = noisy
  --stochastic             Mode stokastik: clean + synthetic wiener noise = noisy
  --output-dir DIR         Direktori output (default: ./output)
  --sample-rate INT        Sample rate (default: 16000)

realtime:
  --input-device ID        Device ID perangkat input (microphone)
  --output-device ID       Device ID perangkat output (speaker)
  --sample-rate INT        Sample rate (default: 48000)
  --list-devices           Tampilkan daftar perangkat audio yang tersedia

optional (global):
  -h, --help               Tampilkan bantuan
  --frame-size INT         Ukuran frame dalam sampel (default: 960)
  --overlap FLOAT          Rasio overlap (default: 0.5)
  --verbose                Mode verbose logging
```

> **Catatan:** `--deterministic` dan `--stochastic` bersifat *mutually exclusive* — hanya salah satu yang boleh dipilih pada satu eksekusi.

---

## 4. Struktur Proyek & Pemisahan Modul

```
QHBM-Evaluation-Opus/
│
├── main.py                         # Entry point CLI (argparse)
│
├── core/                           # Core: semua rumus & algoritma (TIDAK ada I/O)
│   ├── __init__.py
│   ├── dsp.py                      # Hamming window, FFT/IFFT, PSD, OLA
│   ├── vad.py                      # Voice Activity Detection, SFM, energy-based VAD
│   ├── wiener.py                   # Wiener filter, min-statistics, decision-directed SNR
│   ├── qhbm.py                     # QHBM optimization engine
│   ├── triggering.py               # Dynamic triggering mechanism
│   └── reconstruction.py           # Speech reconstruction (IFFT + OLA + synthesis window)
│
├── pipeline/                       # Pipeline: orkestrasi blok-blok core
│   ├── __init__.py
│   ├── offline_pipeline.py         # Pipeline mode offline (deterministic & stochastic)
│   └── realtime_pipeline.py        # Pipeline mode realtime (streaming)
│
├── evaluation/                     # Evaluasi: metrik & visualisasi
│   ├── __init__.py
│   ├── metrics.py                  # PESQ, STOI, LSD, latensi, jitter
│   ├── visualization.py           # Spectrogram, waveform plotting
│   └── report.py                   # Laporan evaluasi (offline & realtime)
│
├── io_handler/                     # I/O: file & device audio
│   ├── __init__.py
│   ├── file_io.py                  # Baca/tulis WAV, normalisasi, resampling
│   ├── device_io.py                # Streaming audio dari/ke device (sounddevice/PyAudio)
│   └── codec.py                    # Encoder/decoder OPUS
│
├── utils/                          # Utilitas umum
│   ├── __init__.py
│   ├── noise_generator.py          # Generator synthetic Wiener noise (untuk mode stochastic)
│   └── logger.py                   # Logging konfigurasi
│
├── output/                         # Direktori output default
│   ├── enhanced/                   # File audio enhanced
│   ├── plots/                      # Spectrogram & waveform
│   └── reports/                    # Laporan evaluasi
│
├── DESIGN.md                       # Dokumen ini
├── requirements.txt                # Dependencies Python
└── README.md                       # Panduan penggunaan
```

### Prinsip Pemisahan

| Layer | Tanggung Jawab | Contoh |
|---|---|---|
| **`core/`** | Semua rumus matematika & algoritma murni. **Tidak ada I/O, tidak ada state global.** Hanya menerima array numpy dan mengembalikan array numpy. | `core/dsp.py`: fungsi `hamming_window()`, `fft_frame()`, `compute_psd()` |
| **`pipeline/`** | Orkestrasi urutan pemanggilan fungsi core. Menghubungkan blok-blok. | `pipeline/offline_pipeline.py`: memanggil core secara berurutan |
| **`evaluation/`** | Menghitung metrik kualitas dan menghasilkan visualisasi. | `evaluation/metrics.py`: `compute_pesq()`, `compute_stoi()` |
| **`io_handler/`** | Semua operasi I/O: baca/tulis file, streaming device, codec. | `io_handler/file_io.py`: `read_wav()`, `write_wav()` |
| **`utils/`** | Fungsi pendukung yang tidak masuk kategori lain. | `utils/noise_generator.py`: `generate_wiener_synthetic_noise()` |

---

## 5. BLOK 1 — Input Signal Acquisition

### Deskripsi

Akuisisi sinyal input berupa sinyal campuran (noisy) yang terdiri dari sinyal bersih dan derau.

### Model Sinyal

```
y(n) = s(n) + d(n)
```

| Simbol | Deskripsi |
|---|---|
| `y(n)` | Sinyal campuran (noisy) pada domain waktu |
| `s(n)` | Sinyal bersih (speech) |
| `d(n)` | Sinyal derau (noise) |
| `n` | Indeks sampel diskrit |

### Parameter

| Parameter | Nilai | Keterangan |
|---|---|---|
| `fs` | 48 kHz (realtime) / 16 kHz (offline) | Sample rate |
| `N_frame` | 960 sampel | Jumlah sampel per frame |
| `T_frame` | 20 ms | Durasi satu frame |

### Hubungan Parameter

```
T_frame = N_frame / fs
```

- Pada `fs = 48000 Hz`: `T_frame = 960 / 48000 = 0.02 s = 20 ms` ✓
- Pada `fs = 16000 Hz`: `N_frame = fs × T_frame = 16000 × 0.02 = 320 sampel`

### Implementasi per Mode

**Offline — Deterministic:**
```python
# clean dan noise dibaca dari file
y[n] = clean[n] + noise[n]       # noisy deterministik
```

**Offline — Stochastic:**
```python
# noise sintetik dihasilkan dari profil Wiener
synthetic_noise = generate_wiener_synthetic_noise(noise, clean)
y[n] = clean[n] + synthetic_noise[n]   # noisy sintetik
```

**Realtime:**
```python
# sinyal langsung dari microphone (sudah berupa y[n])
y[n] = capture_from_device(input_device_id)
```

### Lokasi Kode

- **Core:** —  (akuisisi bukan rumus, hanya I/O)
- **I/O:** `io_handler/file_io.py` → `read_wav(path) → np.ndarray`
- **I/O:** `io_handler/device_io.py` → `capture_frame(device_id, n_frame) → np.ndarray`
- **Util:** `utils/noise_generator.py` → `generate_wiener_synthetic_noise(noise, clean) → np.ndarray`

---

## 6. BLOK 2 — Pre-processing (Hamming Window & FFT)

### Deskripsi

Sinyal domain-waktu dipotong menjadi frame-frame, dikalikan dengan Hamming window, lalu ditransformasi ke domain frekuensi menggunakan FFT.

### 6.1 Framing

Sinyal `y(n)` dibagi menjadi frame-frame dengan overlap 50%:

```
frame_m = y[m × hop_size : m × hop_size + N_frame]
```

| Parameter | Rumus | Nilai |
|---|---|---|
| `hop_size` | `N_frame × (1 - overlap)` | `960 × 0.5 = 480` sampel |
| `overlap` | 50% | `0.5` |

### 6.2 Hamming Window

```
w(n) = 0.54 − 0.46 × cos(2πn / (N_frame − 1)),    n = 0, 1, ..., N_frame − 1
```

Windowed frame:

```
y_w(n, m) = y(n, m) × w(n)
```

| Simbol | Deskripsi |
|---|---|
| `w(n)` | Koefisien Hamming window pada indeks `n` |
| `y_w(n, m)` | Frame ke-`m` setelah windowing |

### 6.3 FFT (Fast Fourier Transform)

```
Y(k, m) = FFT{y_w(n, m)} = Σ[n=0 → N_frame-1] y_w(n, m) × e^(−j2πkn/N_frame)
```

| Simbol | Deskripsi |
|---|---|
| `Y(k, m)` | Koefisien spektrum kompleks pada bin frekuensi `k`, frame `m` |
| `k` | Indeks bin frekuensi, `k = 0, 1, ..., N_frame/2` |
| `m` | Indeks frame |

### 6.4 PSD (Power Spectral Density)

```
P_Y(k, m) = |Y(k, m)|²
```

| Simbol | Deskripsi |
|---|---|
| `P_Y(k, m)` | Power Spectral Density pada bin `k`, frame `m` |

### Lokasi Kode

- **Core:** `core/dsp.py`
  - `hamming_window(n_frame: int) → np.ndarray`
  - `frame_signal(signal: np.ndarray, n_frame: int, hop_size: int) → np.ndarray`
  - `apply_window(frame: np.ndarray, window: np.ndarray) → np.ndarray`
  - `fft_frame(windowed_frame: np.ndarray) → np.ndarray`
  - `compute_psd(spectrum: np.ndarray) → np.ndarray`

---

## 7. BLOK 3 — Noise Analysis & VAD

### Deskripsi

Analisis noise dan Voice Activity Detection (VAD) untuk mendeteksi keberadaan speech dalam setiap frame, mengklasifikasi tipe noise, serta men-trigger QHBM optimization ketika perubahan noise signifikan terdeteksi.

### 7.1 Energy-based VAD

```
E(m) = Σ[k=0 → K-1] |Y(k, m)|²
```

Deteksi speech:

```
VAD(m) = 1    jika E(m) ≥ T_P(k, m)
VAD(m) = 0    jika E(m) < T_P(k, m)
```

| Simbol | Deskripsi |
|---|---|
| `E(m)` | Energi total frame ke-`m` |
| `T_P(k, m)` | Threshold adaptif berbasis estimasi noise |
| `K` | Jumlah bin frekuensi (`N_frame / 2 + 1`) |

### 7.2 SFM (Spectral Flatness Measure)

```
SFM(m) = (∏[k=0 → K-1] |Y(k, m)|²)^(1/K) / (1/K × Σ[k=0 → K-1] |Y(k, m)|²)
```

Atau dalam skala logaritmik:

```
SFM_dB(m) = 10 × log₁₀(SFM(m))
```

| Nilai SFM | Interpretasi |
|---|---|
| `SFM → 1` (0 dB) | Noise putih (white noise), spektrum flat |
| `SFM → 0` (−∞ dB) | Sinyal tonal / speech, spektrum non-flat |

Digunakan untuk mengklasifikasi **tipe noise**: `SFM(m) → tipe_noise`

### 7.3 Trigger Conditions

QHBM optimization di-trigger ketika kondisi noise berubah secara signifikan:

```
Trigger QHBM jika:
    ΔSNR > 3 dB
    ATAU
    ΔSFM > 0.15
```

| Kondisi | Threshold | Deskripsi |
|---|---|---|
| `ΔSNR > 3 dB` | 3 dB | Perubahan SNR lebih dari 3 dB antar frame |
| `ΔSFM > 0.15` | 0.15 | Perubahan SFM lebih dari 0.15 (perubahan karakteristik noise) |

Dimana:

```
ΔSNR(m) = |SNR(m) − SNR(m−1)|
ΔSFM(m) = |SFM(m) − SFM(m−1)|
```

### Lokasi Kode

- **Core:** `core/vad.py`
  - `compute_frame_energy(spectrum: np.ndarray) → float`
  - `compute_sfm(spectrum: np.ndarray) → float`
  - `vad_decision(energy: float, threshold: float) → bool`
  - `compute_delta_snr(snr_current: float, snr_prev: float) → float`
  - `compute_delta_sfm(sfm_current: float, sfm_prev: float) → float`
  - `should_trigger_qhbm(delta_snr: float, delta_sfm: float) → bool`

---

## 8. BLOK 4 — Noise Suppression (Wiener Filter)

### Deskripsi

Filter Wiener parametrik yang gain-nya dikontrol oleh vektor keputusan `θ(m)` dari QHBM optimizer. Menggunakan estimasi noise berbasis minimum statistics dan estimasi SNR decision-directed.

### 8.1 Wiener Filter Gain

```
G(k, m) = ξ(k, m) / (ξ(k, m) + 1)
```

| Simbol | Deskripsi |
|---|---|
| `G(k, m)` | Gain Wiener filter pada bin `k`, frame `m` |
| `ξ(k, m)` | A priori SNR estimate |

### 8.2 Minimum Statistics Noise Estimation

Estimasi PSD noise menggunakan metode minimum statistics:

```
P_D(k, m) = min{P_Y(k, l)}    untuk l ∈ [m − L + 1, m]
```

| Simbol | Deskripsi |
|---|---|
| `P_D(k, m)` | Estimasi PSD noise pada bin `k`, frame `m` |
| `L` | Panjang window minimum statistics (jumlah frame look-back) |

### 8.3 A Posteriori SNR

```
γ(k, m) = P_Y(k, m) / P_D(k, m)
```

| Simbol | Deskripsi |
|---|---|
| `γ(k, m)` | A posteriori SNR |

### 8.4 Decision-Directed A Priori SNR Estimation

```
ξ(k, m) = α(m) × |G(k, m−1)|² × γ(k, m−1) + (1 − α(m)) × max(γ(k, m) − 1, 0)
```

| Simbol | Deskripsi |
|---|---|
| `α(m)` | Smoothing factor (dikontrol QHBM), `0 < α < 1` |

### 8.5 Gain yang Dikontrol QHBM

Parameter Wiener filter dikontrol oleh vektor keputusan `θ*(m)` yang dioptimasi QHBM:

```
G_optimized(k, m) = f(Y(k,m), P_D(k,m), θ*(m))
```

Dimana `θ*(m) = [α*(m), β*(m), η*(m)]` adalah parameter optimal dari QHBM.

| Parameter θ | Pengaruh pada Wiener Filter |
|---|---|
| `α(m)` | Smoothing factor untuk decision-directed SNR estimation |
| `β(m)` | Over-subtraction factor / noise overestimation |
| `η(m)` | Spectral floor / minimum gain constraint |

### Lokasi Kode

- **Core:** `core/wiener.py`
  - `minimum_statistics_noise_est(psd_history: np.ndarray) → np.ndarray`
  - `compute_posteriori_snr(psd_signal: np.ndarray, psd_noise: np.ndarray) → np.ndarray`
  - `decision_directed_snr(prev_gain: np.ndarray, prev_gamma: np.ndarray, curr_gamma: np.ndarray, alpha: float) → np.ndarray`
  - `wiener_gain(xi: np.ndarray) → np.ndarray`
  - `apply_wiener_filter(spectrum: np.ndarray, gain: np.ndarray) → np.ndarray`

---

## 9. BLOK 5 — QHBM Optimization Engine

### Deskripsi

Mesin optimasi meta-heuristik berbasis Quantum-inspired Honey Bee Mating (QHBM) yang mengoptimalkan parameter Wiener filter secara adaptif per frame. QHBM harus selesai dalam constraint waktu real-time.

### 9.1 Parameter QHBM

| Parameter | Simbol | Nilai | Deskripsi |
|---|---|---|---|
| Populasi | `N` | 20 | Jumlah worker bees |
| Iterasi maks | `I` | ≤ 10 | Jumlah iterasi maksimum |
| Dimensi | `d` | 3 | Dimensi vektor keputusan |
| Constraint waktu | `T_QHBM` | ≤ 16 ms | Waktu komputasi maks per frame |

### 9.2 Vektor Keputusan

```
θ(m) = [α(m), β(m), η(m)]
```

| Komponen | Simbol | Rentang | Deskripsi |
|---|---|---|---|
| Smoothing factor | `α(m)` | `[0, 1]` | Kontrol smoothing pada SNR estimation |
| Over-subtraction | `β(m)` | `[0, ∞)` | Faktor overestimasi noise |
| Spectral floor | `η(m)` | `[0, 1]` | Minimum gain (lantai spektral) |

### 9.3 Update Lebah (Worker Bee Update)

```
θ(t+1) = θ(t) + φ × [θ_queen − θ(t)] + r_e × explore
```

| Simbol | Deskripsi |
|---|---|
| `θ(t)` | Posisi worker bee pada iterasi `t` |
| `θ(t+1)` | Posisi worker bee pada iterasi `t+1` |
| `φ` | Koefisien tarik (attraction coefficient) menuju queen |
| `θ_queen` | Posisi queen (solusi terbaik saat ini) |
| `r_e` | Koefisien eksplorasi acak |
| `explore` | Vektor eksplorasi random |

### 9.4 Migrasi Ratu (Queen Migration)

```
θ_queen = argmax F(θ)    jika F_best < F_threshold
```

| Simbol | Deskripsi |
|---|---|
| `θ_queen` | Posisi queen bee (solusi terbaik) |
| `F_best` | Fitness terbaik saat ini |
| `F_threshold` | Threshold fitness untuk memicu migrasi queen |
| `argmax F(θ)` | Posisi θ yang memaksimalkan fungsi fitness |

Queen di-update jika fitness terbaik di bawah threshold, memaksa eksplorasi lebih luas.

### 9.5 Fungsi Fitness

```
F(θ) = w₁ × PESQ(s, s') + w₂ × STOI(s, s') − w₃ × LSD(s, s')
```

| Simbol | Deskripsi |
|---|---|
| `F(θ)` | Nilai fitness untuk parameter θ |
| `s` | Sinyal bersih (referensi) |
| `s'` | Sinyal enhanced (hasil filter dengan parameter θ) |
| `w₁` | Bobot untuk PESQ |
| `w₂` | Bobot untuk STOI |
| `w₃` | Bobot untuk LSD (dikurangi karena LSD harus diminimalkan) |
| `PESQ(s, s')` | Perceptual Evaluation of Speech Quality |
| `STOI(s, s')` | Short-Time Objective Intelligibility |
| `LSD(s, s')` | Log-Spectral Distance |

**Catatan:** Pada mode **realtime** (tanpa sinyal referensi `s`), fitness dihitung menggunakan proxy metrics berbasis estimasi internal.

### 9.6 LSD (Log-Spectral Distance)

```
LSD(s, s') = √(1/K × Σ[k=0 → K-1] (10 × log₁₀(|S(k)|² / |S'(k)|²))²)
```

| Simbol | Deskripsi |
|---|---|
| `LSD` | Log-Spectral Distance (dB) |
| `S(k)` | Spektrum sinyal bersih |
| `S'(k)` | Spektrum sinyal enhanced |

### Lokasi Kode

- **Core:** `core/qhbm.py`
  - `class QHBMOptimizer`
    - `__init__(n_workers: int, max_iter: int, dim: int, time_limit_ms: float)`
    - `initialize_population() → np.ndarray`
    - `compute_fitness(theta: np.ndarray, clean_spectrum: np.ndarray, noisy_spectrum: np.ndarray, noise_psd: np.ndarray) → float`
    - `update_workers(workers: np.ndarray, queen: np.ndarray, phi: float, r_e: float) → np.ndarray`
    - `migrate_queen(workers: np.ndarray, fitnesses: np.ndarray, f_threshold: float) → np.ndarray`
    - `optimize(clean_spectrum, noisy_spectrum, noise_psd) → np.ndarray`

---

## 10. BLOK 6 — Dynamic Triggering Mechanism

### Deskripsi

Mekanisme untuk menentukan kapan QHBM optimization perlu di-trigger ulang. Menghindari komputasi QHBM pada setiap frame untuk efisiensi — hanya di-trigger saat kondisi noise berubah secara signifikan.

### 10.1 Spectral Change Detection

```
γ̂(m) = (1/K) × Σ[k=0 → K-1] |Y(k, m)|
```

| Simbol | Deskripsi |
|---|---|
| `γ̂(m)` | Rata-rata magnitudo spektral frame `m` |
| `K` | Jumlah bin frekuensi |

### 10.2 Kondisi Trigger

```
Trigger QHBM jika:
    |ΔY| > δ    DAN    SNR ≥ 3 dB
    ATAU
    ΔSFM > 0.15
```

Dimana:

```
ΔY(m) = γ̂(m) − γ̂(m−1)
```

| Kondisi | Threshold | Deskripsi |
|---|---|---|
| `|ΔY| > δ` | `δ` (adaptif) | Perubahan magnitudo spektral melebihi threshold |
| `SNR ≥ 3 dB` | 3 dB | SNR masih dalam rentang yang memerlukan enhancement |
| `ΔSFM > 0.15` | 0.15 | Perubahan karakteristik noise signifikan |

### 10.3 Kondisi Berhenti (Early Stopping)

```
Stop QHBM jika:
    ε < 0.001    (konvergensi fitness)
    ATAU
    t ≥ 10       (iterasi maksimum tercapai)
```

| Kondisi | Threshold | Deskripsi |
|---|---|---|
| `ε < 0.001` | 0.001 | Perubahan fitness antar iterasi sangat kecil (konvergen) |
| `t ≥ 10` | 10 | Jumlah iterasi QHBM mencapai batas |

Dimana:

```
ε = |F(θ, t) − F(θ, t−1)|
```

### Lokasi Kode

- **Core:** `core/triggering.py`
  - `compute_spectral_mean(spectrum: np.ndarray) → float`
  - `compute_delta_y(gamma_current: float, gamma_prev: float) → float`
  - `should_trigger(delta_y: float, delta_threshold: float, snr: float, delta_sfm: float) → bool`
  - `should_stop(epsilon: float, iteration: int, eps_threshold: float, max_iter: int) → bool`

---

## 11. BLOK 7 — Speech Reconstruction

### Deskripsi

Rekonstruksi sinyal enhanced dari domain frekuensi kembali ke domain waktu menggunakan IFFT, overlap-add (OLA), dan synthesis window.

### 11.1 Penerapan Gain & IFFT

```
ŝ(n, m) = IFFT{G(k, m) × Y(k, m) × e^(jφ(k,m))}
```

| Simbol | Deskripsi |
|---|---|
| `ŝ(n, m)` | Sinyal enhanced pada domain waktu, frame `m` |
| `G(k, m)` | Gain Wiener filter (dioptimasi QHBM) |
| `Y(k, m)` | Spektrum noisy |
| `e^(jφ(k,m))` | Fase asli dari sinyal noisy (phase-preserved) |
| `φ(k, m)` | Fase sinyal noisy: `φ(k,m) = angle(Y(k,m))` |

### 11.2 Synthesis Window

```
w_syn(n) = w(n) / Σ[l] w²(n − l × hop_size)
```

| Simbol | Deskripsi |
|---|---|
| `w_syn(n)` | Synthesis window (normalisasi COLA) |
| `w(n)` | Analysis window (Hamming) |

### 11.3 Overlap-Add (OLA)

```
ŝ(n) = Σ[m] ŝ(n, m) × w_syn(n − m × hop_size)
```

| Simbol | Deskripsi |
|---|---|
| `ŝ(n)` | Sinyal enhanced final pada domain waktu |

Proses OLA menyatukan semua frame yang di-overlap menjadi sinyal kontinu.

### Lokasi Kode

- **Core:** `core/reconstruction.py`
  - `apply_gain_and_phase(gain: np.ndarray, magnitude: np.ndarray, phase: np.ndarray) → np.ndarray`
  - `ifft_frame(spectrum: np.ndarray) → np.ndarray`
  - `synthesis_window(analysis_window: np.ndarray, hop_size: int) → np.ndarray`
  - `overlap_add(frames: np.ndarray, hop_size: int, synthesis_win: np.ndarray) → np.ndarray`
- **Core:** `core/dsp.py`
  - `extract_phase(spectrum: np.ndarray) → np.ndarray`
  - `extract_magnitude(spectrum: np.ndarray) → np.ndarray`

---

## 12. BLOK 8 — Evaluation Module

### Deskripsi

Modul evaluasi mengukur kualitas enhancement dan performa sistem. Metrik dan visualisasi berbeda antara mode offline dan realtime.

### 12.1 Metrik Mode Offline

| Metrik | Rentang | Deskripsi | Rumus |
|---|---|---|---|
| **PESQ** | 1.0 – 4.5 | Perceptual Evaluation of Speech Quality | ITU-T P.862 |
| **STOI** | 0 – 1 | Short-Time Objective Intelligibility | Taal et al. 2011 |
| **LSD** | ≥ 0 dB | Log-Spectral Distance | Lihat §9.6 |
| **ΔPESQ** | — | Peningkatan PESQ: `PESQ(enhanced) − PESQ(noisy)` | — |
| **ΔSTOI** | — | Peningkatan STOI: `STOI(enhanced) − STOI(noisy)` | — |

**Visualisasi Mode Offline:**

| Visualisasi | Deskripsi |
|---|---|
| **Spectrogram** | Perbandingan spectrogram: clean vs noisy vs enhanced |
| **Waveform** | Perbandingan waveform: clean vs noisy vs enhanced |

**Constraint proses:**

```
T_proc < 20 ms    (waktu pemrosesan per frame harus di bawah 20 ms)
```

### 12.2 Metrik Mode Realtime

| Metrik | Deskripsi | Rumus |
|---|---|---|
| **Latensi** | Delay end-to-end per frame | `T_latency = T_capture + T_process + T_playback` |
| **Jitter** | Variabilitas latensi antar frame | `J(m) = |T_latency(m) − T_latency(m−1)|` |

**Visualisasi Mode Realtime:**

| Visualisasi | Deskripsi |
|---|---|
| **Spectrogram** | Spectrogram realtime (live updating) |
| **Waveform** | Waveform realtime (live updating) |

### 12.3 Rumus Latensi & Jitter

**Latensi per frame:**

```
T_latency(m) = t_output(m) − t_input(m)
```

| Simbol | Deskripsi |
|---|---|
| `t_input(m)` | Timestamp saat frame `m` mulai di-capture |
| `t_output(m)` | Timestamp saat frame `m` selesai di-playback |

**Jitter:**

```
J(m) = |T_latency(m) − T_latency(m−1)|
```

**Mean Jitter:**

```
J_mean = (1/M) × Σ[m=1 → M] J(m)
```

### Lokasi Kode

- **Evaluation:** `evaluation/metrics.py`
  - `compute_pesq(clean: np.ndarray, enhanced: np.ndarray, fs: int) → float`
  - `compute_stoi(clean: np.ndarray, enhanced: np.ndarray, fs: int) → float`
  - `compute_lsd(clean_spectrum: np.ndarray, enhanced_spectrum: np.ndarray) → float`
  - `compute_delta_pesq(pesq_enhanced: float, pesq_noisy: float) → float`
  - `compute_delta_stoi(stoi_enhanced: float, stoi_noisy: float) → float`
  - `compute_latency(t_input: float, t_output: float) → float`
  - `compute_jitter(latencies: np.ndarray) → np.ndarray`
  - `compute_mean_jitter(jitters: np.ndarray) → float`
- **Evaluation:** `evaluation/visualization.py`
  - `plot_spectrogram(signal: np.ndarray, fs: int, title: str, save_path: str)`
  - `plot_waveform(signal: np.ndarray, fs: int, title: str, save_path: str)`
  - `plot_comparison(clean, noisy, enhanced, fs, save_dir)`
  - `plot_realtime_spectrogram(buffer, fs)` — live updating
  - `plot_realtime_waveform(buffer, fs)` — live updating
- **Evaluation:** `evaluation/report.py`
  - `generate_offline_report(metrics: dict, plots_dir: str) → str`
  - `generate_realtime_report(latencies, jitters, duration) → str`

---

## 13. Output & Codec

### Sinyal Output

```
Output: ŝ(n) — sinyal enhanced
```

Sinyal dikirim ke pengguna melalui **codec OPUS** (untuk mode realtime streaming).

### OPUS Codec Parameters

| Parameter | Nilai |
|---|---|
| Codec | OPUS (RFC 6716) |
| Application | `VOIP` atau `AUDIO` |
| Bitrate | 24–64 kbps (adaptif) |
| Frame size | 20 ms |
| Channels | 1 (mono) |

### Lokasi Kode

- **I/O:** `io_handler/codec.py`
  - `opus_encode(pcm_frame: np.ndarray, sample_rate: int) → bytes`
  - `opus_decode(encoded: bytes, sample_rate: int) → np.ndarray`

---

## 14. Alur Mode Offline

### 14.1 Mode Deterministic

```
┌─────────────────────────────────────────────┐
│              MODE OFFLINE DETERMINISTIC      │
├─────────────────────────────────────────────┤
│                                             │
│  1. Baca clean.wav → s(n)                   │
│  2. Baca noise.wav → d(n)                   │
│  3. Bentuk noisy: y(n) = s(n) + d(n)        │
│  4. Pipeline BLOK 1–7 → ŝ(n)               │
│  5. Simpan enhanced.wav                     │
│  6. Evaluasi:                               │
│     - PESQ(s, ŝ)                            │
│     - STOI(s, ŝ)                            │
│     - LSD(s, ŝ)                             │
│     - ΔPESQ, ΔSTOI                          │
│     - Spectrogram (clean vs noisy vs enh.)  │
│     - Waveform (clean vs noisy vs enh.)     │
│  7. Generate laporan                        │
│                                             │
└─────────────────────────────────────────────┘
```

### 14.2 Mode Stochastic

```
┌─────────────────────────────────────────────┐
│              MODE OFFLINE STOCHASTIC         │
├─────────────────────────────────────────────┤
│                                             │
│  1. Baca clean.wav → s(n)                   │
│  2. Baca noise.wav → d(n)                   │
│  3. Generate Wiener synthetic noise:        │
│     d_synth(n) = wiener_filter(d(n))        │
│  4. Bentuk noisy sintetik:                  │
│     y(n) = s(n) + d_synth(n)               │
│  5. Pipeline BLOK 1–7 → ŝ(n)               │
│  6. Simpan enhanced_stochastic.wav          │
│  7. Evaluasi (sama dengan deterministic)    │
│  8. Generate laporan                        │
│                                             │
└─────────────────────────────────────────────┘
```

### 14.3 Wiener Synthetic Noise Generation (untuk mode Stochastic)

```
D_synth(k) = G_wiener(k) × D(k) × e^(jφ_random(k))

d_synth(n) = IFFT{D_synth(k)}
```

| Simbol | Deskripsi |
|---|---|
| `D(k)` | Spektrum noise asli |
| `G_wiener(k)` | Gain dari Wiener filter yang diterapkan pada noise |
| `φ_random(k)` | Fase acak uniform `[0, 2π)` untuk memperkenalkan variasi stokastik |
| `D_synth(k)` | Spektrum noise sintetik |
| `d_synth(n)` | Noise sintetik pada domain waktu |

---

## 15. Alur Mode Realtime

```
┌──────────────────────────────────────────────────────┐
│                   MODE REALTIME                       │
├──────────────────────────────────────────────────────┤
│                                                      │
│  1. Buka stream input (--input-device)               │
│  2. Buka stream output (--output-device)             │
│  3. Loop per frame:                                  │
│     a. Capture frame dari microphone → y(n)          │
│     b. Catat t_input                                 │
│     c. BLOK 2: Windowing + FFT → Y(k,m)             │
│     d. BLOK 3: Noise Analysis & VAD                  │
│     e. BLOK 6: Check trigger condition               │
│        - Jika trigger → BLOK 5: QHBM optimize θ*    │
│        - Jika tidak → gunakan θ* sebelumnya          │
│     f. BLOK 4: Wiener filter dengan θ*               │
│     g. BLOK 7: IFFT + OLA → ŝ(n)                    │
│     h. Encode OPUS (opsional)                        │
│     i. Playback ke speaker                           │
│     j. Catat t_output                                │
│     k. Hitung latensi & jitter                       │
│     l. Update visualisasi realtime                   │
│  4. Tampilkan statistik akhir                        │
│                                                      │
└──────────────────────────────────────────────────────┘
```

---

## 16. Diagram Alir

### 16.1 Diagram Alir Utama (Entry Point)

```mermaid
flowchart TD
    A[main.py] --> B{Mode?}
    B -->|offline| C{Sub-mode?}
    B -->|realtime| D[Realtime Pipeline]
    
    C -->|--deterministic| E[Offline Deterministic]
    C -->|--stochastic| F[Offline Stochastic]
    
    E --> G["noisy = clean + noise"]
    F --> H["noisy = clean + wiener_synthetic_noise"]
    
    G --> I[Pipeline BLOK 1-7]
    H --> I
    
    I --> J[Enhanced Audio ŝ_n]
    J --> K["Evaluasi Offline:<br/>Spectrogram, Waveform,<br/>PESQ, STOI"]
    
    D --> L[Capture dari Mic]
    L --> M[Pipeline BLOK 2-7 per frame]
    M --> N[Playback ke Speaker]
    N --> O["Evaluasi Realtime:<br/>Spectrogram, Waveform,<br/>Latensi, Jitter"]
    O --> L
```

### 16.2 Diagram Alir Pipeline DSP

```mermaid
flowchart LR
    B1["BLOK 1<br/>Input Acquisition"] --> B2["BLOK 2<br/>Hamming + FFT"]
    B2 --> B3["BLOK 3<br/>Noise Analysis & VAD"]
    B3 --> B4["BLOK 4<br/>Wiener Filter"]
    
    B3 --> B6["BLOK 6<br/>Dynamic Trigger"]
    B6 -->|trigger| B5["BLOK 5<br/>QHBM Optimizer"]
    B5 --> B4
    B6 -->|no trigger| B4
    
    B4 --> B7["BLOK 7<br/>Speech Reconstruction"]
    B7 --> B8["BLOK 8<br/>Evaluation"]
    B7 --> OUT["OUTPUT<br/>ŝ_n via OPUS"]
```

---

## 17. Target Performa

| Metrik | Target | Kondisi |
|---|---|---|
| **PESQ** | > 3.0 | @ 0 dB SNR |
| **STOI** | > 0.85 | @ 0 dB SNR |
| **T_proc** (per frame) | < 20 ms | Waktu pemrosesan total |
| **T_QHBM** | ≤ 16 ms | Waktu QHBM optimization per trigger |
| **Latensi end-to-end** (realtime) | < 40 ms | Input-to-output delay |
| **Jitter** (realtime) | < 5 ms | Variabilitas latensi |

---

## Dependensi Python

```
numpy>=1.24
scipy>=1.10
sounddevice>=0.4
soundfile>=0.12
matplotlib>=3.7
pesq>=0.0.4
pystoi>=0.3
opuslib>=3.0         # Binding OPUS codec
```

---

## Ringkasan Rumus Kunci

| # | Rumus | Lokasi |
|---|---|---|
| 1 | `y(n) = s(n) + d(n)` | BLOK 1 |
| 2 | `w(n) = 0.54 − 0.46 × cos(2πn/(N−1))` | BLOK 2 |
| 3 | `Y(k,m) = FFT{y_w(n,m)}` | BLOK 2 |
| 4 | `P_Y(k,m) = \|Y(k,m)\|²` | BLOK 2 |
| 5 | `E(m) = Σ\|Y(k,m)\|²` | BLOK 3 |
| 6 | `SFM(m) = GeometricMean / ArithmeticMean` | BLOK 3 |
| 7 | `G(k,m) = ξ(k,m) / (ξ(k,m) + 1)` | BLOK 4 |
| 8 | `ξ(k,m) = α×\|G(k,m−1)\|²×γ(k,m−1) + (1−α)×max(γ(k,m)−1, 0)` | BLOK 4 |
| 9 | `P_D(k,m) = min{P_Y(k,l)}, l ∈ [m−L+1, m]` | BLOK 4 |
| 10 | `θ(m) = [α(m), β(m), η(m)]` | BLOK 5 |
| 11 | `θ(t+1) = θ(t) + φ[θ_queen − θ(t)] + r_e·explore` | BLOK 5 |
| 12 | `θ_queen = argmax F(θ) jika F_best < F_threshold` | BLOK 5 |
| 13 | `F(θ) = w₁·PESQ(s,s') + w₂·STOI(s,s') − w₃·LSD(s,s')` | BLOK 5 |
| 14 | `γ̂(m) = (1/K)Σ\|Y(k,m)\|` | BLOK 6 |
| 15 | `ŝ(n,m) = IFFT{G(k,m)·Y(k,m)·e^(jφ)}` | BLOK 7 |
| 16 | `ŝ(n) = Σ_m ŝ(n,m)·w_syn(n − m·hop)` | BLOK 7 |
| 17 | `LSD = √(1/K × Σ(10·log₁₀(\|S\|²/\|S'\|²))²)` | BLOK 8 |
| 18 | `J(m) = \|T_latency(m) − T_latency(m−1)\|` | BLOK 8 |
