# QHBM Speech Enhancement System

Sistem speech enhancement berbasis **QHBM (Quantum-inspired Honey Bee Mating)** yang menggabungkan pipeline DSP klasik (Wiener Filter) dengan optimasi meta-heuristik untuk meningkatkan kualitas sinyal suara.

---

## Arsitektur Pipeline

```
BLOK 1 (Input) → BLOK 2 (Hamming+FFT) → BLOK 3 (VAD+Noise) → BLOK 4 (Wiener Filter)
                                               ↓                        ↑
                                         BLOK 6 (Trigger) ──→ BLOK 5 (QHBM) → θ*(m)
                                                                         ↓
                                         BLOK 7 (Reconstruction) → BLOK 8 (Evaluation) → OUTPUT
```

---

## BLOK 1 — Input Signal Acquisition

**Rumus:**
```
y(n) = s(n) + d(n)
```

| Parameter | Nilai |
|-----------|-------|
| fs (offline default) | 16 kHz |
| fs (realtime default) | 48 kHz |
| N_frame | `int(fs × 0.02)` sampel (20 ms) |
| T_frame | 20 ms |
| Overlap | 50% |

Contoh: fs=16kHz → N_frame=320; fs=48kHz → N_frame=960.

**Implementasi:**
- [`pipeline/offline_pipeline.py`](pipeline/offline_pipeline.py) — `run_offline_deterministic()`, `run_offline_stochastic()`
- [`io_handler/file_io.py`](io_handler/file_io.py) — `read_wav()`, `resample()`

---

## BLOK 2 — Pre-processing (Hamming Window & FFT)

**Rumus:**

| Rumus | Formula |
|-------|---------|
| Hamming Window | `w(n) = 0.54 − 0.46 × cos(2πn / (N_frame − 1))` |
| Windowing | `y_w(n,m) = y(n,m) × w(n)` |
| FFT | `Y(k,m) = FFT{y_w(n,m)}` |
| PSD | `P_Y(k,m) = \|Y(k,m)\|²` |
| Overlap | 50% — hop = N_frame / 2 |

**Implementasi:**
- [`core/dsp.py`](core/dsp.py):
  - `hamming_window()` — Hamming window generator
  - `frame_signal()` — framing dengan 50% overlap
  - `apply_window()` — windowing per frame
  - `fft_frame()` — `np.fft.rfft` → Y(k,m)
  - `compute_psd()` — `|Y|²`
  - `extract_magnitude()`, `extract_phase()`

---

## BLOK 3 — Noise Analysis & VAD

**Rumus:**

| Rumus | Formula |
|-------|---------|
| VAD | `VAD(m) = 1 jika E(m) ≥ T_P(k,m)` |
| Frame Energy | `E(m) = (1/K) × Σ[k=0→K-1] \|Y(k,m)\|²` |
| Noise Threshold | `T_P = 1.5 × mean(P_D)` |
| SFM | `SFM(m) = geometric_mean(\|Y(k)\|²) / arithmetic_mean(\|Y(k)\|²)` |
| SFM (dB) | `SFM_dB(m) = 10 × log₁₀(SFM(m))` |
| ΔSNR | `ΔSNR(m) = \|SNR(m) − SNR(m−1)\|` |
| ΔSFM | `ΔSFM(m) = \|SFM(m) − SFM(m−1)\|` |

**Noise PSD Estimation:**

```
Offline:  P_D(k, m) = (1/L) × Σ[l=m-L+1→m] |D(k,l)|²   (L = 15 frame, dari sinyal d(n))
Realtime: P_D(k, m) = min{ P_Y(k, l) }  untuk l ∈ [m-L+1, m]  (minimum statistics)
```

Dalam mode offline, noise PSD dihitung langsung dari sinyal noise `d(n)` yang tersedia dan di-smooth dengan rata-rata L=15 frame. Dalam mode realtime, minimum statistics digunakan karena `d(n)` tidak tersedia.

**VAD-based Suppression:**

Ketika VAD mendeteksi frame non-speech (`is_speech = False`), gain Wiener di-clamp ke spectral floor:
```
G(k) = min(G(k), η)     jika VAD(m) = 0  (silence)
```
Ini memastikan frame keheningan tidak meneruskan noise residual.

**Implementasi:**
- [`core/vad.py`](core/vad.py):
  - `compute_frame_energy()` — E(m)
  - `compute_sfm()` — SFM
  - `compute_sfm_db()` — SFM dalam dB
  - `vad_decision()` — E(m) ≥ T_P?
  - `compute_delta_snr()` — ΔSNR(m)
  - `compute_delta_sfm()` — ΔSFM(m)
  - `estimate_noise_threshold()` — T_P = 1.5 × mean(P_D)
- [`core/wiener.py`](core/wiener.py) — `minimum_statistics_noise_est()` (realtime)
- [`pipeline/offline_pipeline.py`](pipeline/offline_pipeline.py) — noise PSD smoothing + VAD suppression

---

## BLOK 4 — Noise Suppression (Wiener Filter)

**Rumus:**

| Rumus | Formula |
|-------|---------|
| A Posteriori SNR | `γ(k,m) = P_Y(k,m) / P_D(k,m)` |
| Decision-Directed SNR | `ξ(k,m) = α × \|G(k,m−1)\|² × γ(k,m−1) + (1−α) × max(γ(k,m)−1, 0)` |
| Classic Wiener Gain | `G(k,m) = ξ(k,m) / (ξ(k,m) + 1)` |
| Parameterised Gain | `G(k) = max( ξ(k) / (ξ(k) + β), η )` |
| Gain Control | `θ*(m) = [α(m), β(m), η(m)]` — dikontrol oleh QHBM |

Parameterised gain digunakan dalam implementasi, dengan parameter θ* dioptimasi oleh QHBM (BLOK 5).

**Implementasi:**
- [`core/wiener.py`](core/wiener.py):
  - `compute_posteriori_snr()` — γ = P_Y / P_D
  - `decision_directed_snr()` — ξ dengan DD-SNR
  - `wiener_gain()` — classic: ξ/(ξ+1)
  - `wiener_gain_parameterised()` — max(ξ/(ξ+β), η)
  - `apply_wiener_filter()` — G × Y (complex)
- [`pipeline/offline_pipeline.py`](pipeline/offline_pipeline.py) — aplikasi gain + VAD suppression per frame

---

## BLOK 5 — QHBM Optimization Engine

**Parameter:**

| Parameter | Nilai |
|-----------|-------|
| Populasi (N) | 20 worker bees |
| Iterasi maks (I) | ≤ 10 |
| Dimensi (d) | 3 (α, β, η) |
| T_QHBM | ≤ 16 ms |
| φ (attraction) | 0.7 |
| r_e (exploration) | 0.3 |
| F_threshold | 0.5 |

**Rumus:**

| Rumus | Formula |
|-------|---------|
| Vektor Keputusan | `θ(m) = [α(m), β(m), η(m)]` |
| Update Lebah | `θ(t+1) = θ(t) + φ × [θ_queen − θ(t)] + r_e × explore` |
| Migrasi Ratu | `θ_queen = argmax F(θ)  jika F_best < F_threshold` |
| Fitness | `F(θ) = w₁ × PESQ(s,s') + w₂ × STOI(s,s') − w₃ × LSD(s,s')` |
| Early Stop | `ε < 0.001  OR  t ≥ 10` |

**Batas Pencarian:**
```
α ∈ [0, 1]       — smoothing factor
β ∈ [0.8, 3.0]   — over-subtraction factor
η ∈ [0.001, 0.3] — spectral floor (minimum gain)
```

**Default θ* (sebelum QHBM pertama trigger):**
```
θ* = [0.85, 1.5, 0.05]   — moderate suppression
```

**Bobot Fitness:**
```
w₁ (PESQ) = 0.35
w₂ (STOI) = 0.50
w₃ (LSD)  = 0.15
```

> **Catatan:** Dalam implementasi, fitness menggunakan proxy ringan agar tetap dalam batas waktu 16 ms:
> - PESQ proxy → segmental SNR
> - STOI proxy → korelasi spektral
> - LSD → dihitung langsung per-bin

**QHBM Warmup:**

Untuk 10 frame pertama (`_QHBM_WARMUP_FRAMES = 10`), QHBM selalu dijalankan tanpa menunggu trigger dari BLOK 6. Ini memastikan θ* yang optimal tersedia sebelum noise estimate stabil.

**Implementasi:**
- [`core/qhbm.py`](core/qhbm.py):
  - `QHBMOptimizer.__init__()` — parameter optimizer
  - `initialize_population()` — N=20 workers + seed known-good regions
  - `compute_fitness()` — F(θ) dengan proxy (offline, ada clean reference)
  - `compute_fitness_realtime()` — F(θ) proxy tanpa clean reference
  - `update_workers()` — `θ(t+1) = θ(t) + φ[θ_q−θ(t)] + r_e·explore`
  - `migrate_queen()` — `θ_queen = argmax F(θ)`
  - `optimize()` — loop utama + early stopping

---

## BLOK 6 — Dynamic Triggering Mechanism

**Rumus:**

| Rumus | Formula |
|-------|---------|
| Mean Spektral | `γ̂(m) = (1/K) × Σ[k=0→K-1] \|Y(k,m)\|` |
| Perubahan Spektral | `ΔY(m) = γ̂(m) − γ̂(m−1)` |
| Trigger Condition | `(\|ΔY\| > δ  AND  SNR ≥ 3 dB)  OR  (ΔSFM > 0.15)` |
| Stop Condition | `ε < 0.001  /  t ≥ 10` |

> **Catatan penting:** BLOK 6 menggunakan **SNR absolut frame saat ini** (bukan ΔSNR) sebagai kondisi kedua trigger.
> ΔSNR yang dihitung di BLOK 3 adalah metrik analisis perubahan noise, bukan kondisi trigger BLOK 6.
> Ini konsisten dengan realtime pipeline dan diagram — SNR ≥ 3 dB memastikan ada konten speech yang cukup sebelum QHBM dijalankan.

QHBM hanya dijalankan ketika BLOK 6 men-trigger (atau selama warmup 10 frame pertama). Jika tidak ter-trigger, parameter θ* dari frame sebelumnya digunakan.

**Implementasi:**
- [`core/triggering.py`](core/triggering.py):
  - `compute_spectral_mean()` — `γ̂ = mean(|Y|)`
  - `compute_delta_y()` — `ΔY = γ̂(m) − γ̂(m−1)`
  - `should_trigger()` — kondisi trigger: `(|ΔY|>δ AND SNR≥3) OR ΔSFM>0.15`
  - `should_stop()` — early stopping QHBM
- [`pipeline/offline_pipeline.py`](pipeline/offline_pipeline.py) — trigger → QHBM warmup + conditional run

---

## BLOK 7 — Speech Reconstruction

**Rumus:**

| Rumus | Formula |
|-------|---------|
| Enhanced Spectrum | `S'(k) = G(k,m) × \|Y(k,m)\| × e^(jφ(k))` |
| IFFT | `ŝ(n,m) = IFFT{S'(k,m)}` |
| Synthesis Window | `w_syn(n) = w(n) / Σ_l w²(n − l × hop)` |
| Overlap-Add | `ŝ(n) = Σ_m ŝ(n,m) × w_syn(n − m × hop)` |

**Implementasi:**
- [`core/reconstruction.py`](core/reconstruction.py):
  - `apply_gain_and_phase()` — `G × |Y| × e^jφ`
  - `ifft_frame()` — `np.fft.irfft`
  - `synthesis_window()` — `w_syn = w / Σw²` (COLA-normalised)
  - `overlap_add()` — OLA reconstruction

---

## BLOK 8 — Evaluation Module

**Metrik:**

| Metrik | Rentang |
|--------|---------|
| PESQ | 1.0 – 4.5 |
| STOI | 0 – 1 |
| LSD | dB |
| T_proc | ≤ 20 ms per frame |
| ΔPESQ | PESQ(enhanced) − PESQ(noisy) |
| ΔSTOI | STOI(enhanced) − STOI(noisy) |

**Rumus LSD:**
```
LSD = √( (1/K) × Σ[k] (10 × log₁₀(|S(k)|² / |S'(k)|²))² )
```

**Implementasi:**
- [`evaluation/metrics.py`](evaluation/metrics.py):
  - `compute_pesq()` — ITU-T P.862 (mode `wb` untuk 16kHz, `nb` lainnya)
  - `compute_stoi()` — STOI
  - `compute_lsd_framewise()` — LSD per-frame, dirata-rata
  - `compute_delta_pesq()`, `compute_delta_stoi()`
- [`evaluation/visualization.py`](evaluation/visualization.py) — plot spectrogram & waveform
- [`evaluation/report.py`](evaluation/report.py) — laporan evaluasi

---

## Alur Data Pipeline (Detail)

```
┌─────────────────────────────────────────────────────────────────────┐
│  Untuk setiap frame m:                                              │
│                                                                     │
│  1. BLOK 2: y_w = y(m) × w(n)  →  Y(k,m) = FFT{y_w}              │
│             P_Y = |Y|²                                              │
│                                                                     │
│  2. BLOK 3: P_D(k,m) dari noise (offline: mean; realtime: min-stat)│
│             SNR = 10×log₁₀(mean(P_Y - P_D) / mean(P_D))           │
│             E(m) = mean(|Y|²),  SFM(m)                             │
│             VAD: is_speech = E(m) ≥ 1.5 × mean(P_D)               │
│             ΔSNR = |SNR(m) − SNR(m-1)|  [metrik analisis BLOK 3]  │
│             ΔSFM = |SFM(m) − SFM(m-1)|                             │
│                                                                     │
│  3. BLOK 6: γ̂(m) = mean(|Y|),  ΔY = γ̂(m) − γ̂(m-1)               │
│             Trigger? (|ΔY|>δ AND SNR≥3dB) OR ΔSFM>0.15            │
│                                                                     │
│  4. BLOK 5: Jika trigger ATAU m < 10 (warmup):                     │
│               QHBM optimize → θ* = [α*, β*, η*]                   │
│             Jika tidak: gunakan θ* frame sebelumnya                 │
│                                                                     │
│  5. BLOK 4: γ = P_Y / P_D                                          │
│             ξ = α|G_{m-1}|²γ_{m-1} + (1-α)max(γ-1, 0)             │
│             G = max(ξ/(ξ+β), η)                                    │
│             Jika not is_speech: G = min(G, η)  [VAD suppression]   │
│                                                                     │
│  6. BLOK 7: S' = G × |Y| × e^{jφ}                                 │
│             ŝ(n,m) = IFFT{S'}                                       │
│                                                                     │
│  Setelah semua frame:                                               │
│  7. BLOK 7: w_syn → OLA → ŝ(n)                                    │
│  8. BLOK 8: PESQ, STOI, LSD, ΔPESQ, ΔSTOI                        │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Struktur Proyek

```
QHBM-Evaluation-Opus/
├── main.py                      # Entry point CLI
├── DESIGN.md                    # Dokumentasi teknis lengkap
│
├── core/                        # Algoritma murni (no I/O)
│   ├── dsp.py                   # BLOK 2: Hamming, FFT, PSD
│   ├── vad.py                   # BLOK 3: VAD, SFM, ΔSNR, ΔSFM
│   ├── wiener.py                # BLOK 4: Wiener filter, DD-SNR
│   ├── qhbm.py                  # BLOK 5: QHBM optimizer
│   ├── triggering.py            # BLOK 6: Dynamic triggering
│   └── reconstruction.py        # BLOK 7: IFFT, OLA, synthesis window
│
├── pipeline/                    # Orkestrasi BLOK 1–8
│   ├── offline_pipeline.py      # Mode offline (deterministic + stochastic)
│   └── realtime_pipeline.py     # Mode realtime (streaming)
│
├── evaluation/                  # BLOK 8: Evaluasi
│   ├── metrics.py               # PESQ, STOI, LSD, latency, jitter
│   ├── visualization.py         # Spectrogram & waveform comparison
│   └── report.py                # Laporan evaluasi
│
├── io_handler/                  # BLOK 1: I/O
│   ├── file_io.py               # Baca/tulis WAV, resample, normalize
│   ├── device_io.py             # Audio device (realtime)
│   └── codec.py                 # OPUS codec
│
├── utils/                       # Utilitas
│   ├── noise_generator.py       # Wiener synthetic noise (mode stochastic)
│   └── logger.py                # Logging
│
├── assets/                      # File audio input
│   ├── clean.wav                # Sinyal bersih s(n)
│   └── noise.wav                # Sinyal noise d(n)
│
└── output/                      # Output
    ├── enhanced/                # Audio enhanced (.wav)
    ├── plots/                   # Spectrogram & waveform (.png)
    └── reports/                 # Laporan evaluasi (.txt)
```

---

## Instalasi

```bash
pip install -r requirements.txt
```

**Dependencies:** `numpy`, `scipy`, `matplotlib`, `pesq`, `pystoi`

> **Catatan:** `opuslib` memerlukan library `libopus` (opus.dll / libopus.so) terinstall di sistem.

---

## Penggunaan

### Mode Offline — Deterministic

```bash
python main.py offline \
    --clean-path "assets/clean.wav" \
    --noise-path "assets/noise.wav" \
    --deterministic
```

### Mode Offline — Stochastic

```bash
python main.py offline \
    --clean-path "assets/clean.wav" \
    --noise-path "assets/noise.wav" \
    --stochastic
```

Opsi offline tambahan:

| Opsi | Default | Keterangan |
|------|---------|------------|
| `--output-dir` | `./output` | Direktori output |
| `--sample-rate` | `16000` | Sample rate Hz |

### Mode Realtime

```bash
# Lihat daftar perangkat audio
python main.py realtime --list-devices

# Jalankan realtime
python main.py realtime \
    --input-device 1 \
    --output-device 3
```

Opsi realtime tambahan:

| Opsi | Default | Keterangan |
|------|---------|------------|
| `--sample-rate` | `48000` | Sample rate Hz |
| `--frame-size` | `960` | Ukuran frame dalam sampel |
| `--overlap` | `0.5` | Rasio overlap |

### Opsi Global

| Opsi | Keterangan |
|------|------------|
| `--verbose` | Mode verbose logging |

---

## Target Performa

| Metrik | Target |
|--------|--------|
| PESQ | > 3.0 @ 0 dB SNR |
| STOI | > 0.85 |
| T_proc (per frame) | ≤ 20 ms |
| T_QHBM | ≤ 16 ms |
| Latensi (realtime) | < 40 ms |
| Jitter (realtime) | < 5 ms |

---

## Hasil Spectrogram

Perilaku **Enhanced** yang diharapkan per pipeline:

| Region | Perilaku |
|--------|----------|
| Pre-speech (silence) | Near-black — VAD mute gain ke η (spectral floor) |
| Speech region | Formant structure jelas, noise berkurang signifikan |
| High-freq residual | Normal — batas alami Wiener filter; η floor selalu ada |
| Enhanced ≠ Clean | Expected — tidak ada perfect recovery; tujuan: PESQ > 3.0, STOI > 0.85 |

---

## Referensi

Lihat [DESIGN.md](DESIGN.md) untuk dokumentasi teknis lengkap.
