"""
core/qhbm.py — Quantum-inspired Honey Bee Mating (QHBM) optimisation engine.

BLOK 5/9 — Optimises the Wiener filter parameter vector
θ = [α_M, λ_DD, α_smooth, β_floor] for each frame (or when triggered).
"""

import time
import numpy as np

from core.wiener import (decision_directed_snr,
                          wiener_gain_with_floor, smooth_gain_temporal)
from core.dsp import extract_magnitude, compute_psd


def _dynamic_weights(snr: float):
    """
    Frame-adaptive fitness weights (new diagram Eq. 17).

    Base: w = [0.35, 0.20, 0.30, 0.15] for [SNR_imp, ER, SD, MN].
    Adjust by frame SNR: high SNR → penalise artifacts more;
    very low SNR → push suppression harder.
    """
    w1, w2, w3, w4 = 0.35, 0.20, 0.30, 0.15
    if snr > 10.0:
        w1 -= 0.05; w4 += 0.05   # clean speech: care more about musical noise
    elif snr < 0.0:
        w2 += 0.05; w4 -= 0.05   # very noisy: emphasise energy suppression
    return w1, w2, w3, w4


class QHBMOptimizer:
    """
    QHBM meta-heuristic optimizer for Wiener filter parameters.

    Parameters
    ----------
    n_workers     : int   — Number of worker bees (population).
    max_iter      : int   — Maximum iterations per optimisation call.
    dim           : int   — Dimension of decision vector (4: α_M, λ_DD, α_smooth, β_floor).
    time_limit_ms : float — Hard wall-clock budget per call.
    """

    # Search-space bounds for each dimension:
    #   α_M ∈ [0.80, 0.99]  — noise PSD memory ≥ 5 frames (1/0.20)
    #   λ_DD ∈ [0.50, 0.98] — decision-directed smoothing
    #   α_smooth ∈ [0.0, 0.85] — temporal gain smoothing (capped to prevent onset hole)
    #   β_floor ∈ [0.01, 0.15] — minimum gain floor
    LOWER = np.array([0.80, 0.50, 0.00, 0.050])
    UPPER = np.array([0.99, 0.98, 0.85, 0.150])

    # Base fitness weights (new diagram Eq. 17); dynamic adjustment via _dynamic_weights()
    # F(θ) = w₁·SNR_imp + w₂·ER − w₃·SD − w₄·MN
    W_SNR  = 0.35
    W_ER   = 0.20
    W_SD   = 0.30
    W_MN   = 0.15

    def __init__(self,
                 n_workers: int = 20,
                 max_iter: int = 10,
                 dim: int = 3,
                 time_limit_ms: float = 16.0):
        self.n_workers = n_workers
        self.max_iter = max_iter
        self.dim = dim
        self.time_limit_ms = time_limit_ms

        # Coefficients
        self.phi = 0.7       # attraction coefficient towards queen
        self.r_e = 0.3       # exploration coefficient
        self.f_threshold = 0.5  # queen migration fitness threshold

    # -----------------------------------------------------------------
    # Population helpers
    # -----------------------------------------------------------------
    def initialize_population(self) -> np.ndarray:
        """
        Initialise *n_workers* random solutions within bounds.
        Seeds a few workers near known-good parameter sets to
        accelerate convergence within the time budget.

        Returns shape (n_workers, dim).
        """
        pop = np.random.rand(self.n_workers, self.dim)
        workers = self.LOWER + pop * (self.UPPER - self.LOWER)

        # Seed known-good regions for θ = [α_M, λ_DD, α_smooth, β_floor]
        seeds = np.array([
            [0.92, 0.85, 0.50, 0.05],   # standard
            [0.97, 0.92, 0.70, 0.05],   # high noise smoothing, moderate gain smooth
            [0.85, 0.70, 0.30, 0.08],   # lower smoothing, higher floor
            [0.90, 0.78, 0.40, 0.05],   # balanced
        ])
        n_seeds = min(len(seeds), self.n_workers)
        workers[:n_seeds] = seeds[:n_seeds]
        return workers

    def _clip(self, theta: np.ndarray) -> np.ndarray:
        """Clip a solution vector (or matrix) to the feasible bounds."""
        return np.clip(theta, self.LOWER, self.UPPER)

    # -----------------------------------------------------------------
    # Fitness
    # -----------------------------------------------------------------
    def compute_fitness(self,
                        theta: np.ndarray,
                        clean_spectrum: np.ndarray,
                        noisy_spectrum: np.ndarray,
                        noise_psd: np.ndarray,
                        prev_gain: np.ndarray | None = None,
                        prev_gamma: np.ndarray | None = None,
                        snr: float = 0.0) -> float:
        """
        Evaluate the fitness of a single θ = [α_M, λ_DD, α_smooth, β_floor].

        4-term composite proxy (new diagram Eq. 17):
          F(θ) = w₁·SNR_imp/10 + w₂·ER − w₃·SD/10 − w₄·MN
        where weights adapt to frame SNR via _dynamic_weights().
        """
        alpha_m, lambda_dd, alpha_smooth, beta_floor = theta

        noisy_psd = compute_psd(noisy_spectrum)
        # α_M simulation: blend stored noise_psd with current noisy_psd
        # — gives QHBM a gradient signal for the smoothing parameter
        noise_psd_eff = alpha_m * noise_psd + (1.0 - alpha_m) * noisy_psd
        safe_noise = np.maximum(noise_psd_eff, 1e-30)
        curr_gamma = noisy_psd / safe_noise

        if prev_gain is None:
            prev_gain = np.ones_like(curr_gamma)
        if prev_gamma is None:
            prev_gamma = curr_gamma.copy()

        xi = decision_directed_snr(prev_gain, prev_gamma, curr_gamma, lambda_dd)
        gain_raw = wiener_gain_with_floor(xi, beta_floor)
        gain = smooth_gain_temporal(prev_gain, gain_raw, alpha_smooth)
        enhanced_mag = gain * extract_magnitude(noisy_spectrum)

        clean_mag = extract_magnitude(clean_spectrum)
        clean_mag_safe = np.maximum(clean_mag, 1e-30)
        enhanced_mag_safe = np.maximum(enhanced_mag, 1e-30)

        # SD — log spectral distance
        sd_per_bin = (10.0 * np.log10(clean_mag_safe ** 2 / enhanced_mag_safe ** 2)) ** 2
        sd = float(np.sqrt(np.mean(sd_per_bin)))

        # SNR_imp — segmental SNR proxy
        signal_power = float(np.mean(clean_mag ** 2))
        error_power = float(np.mean((clean_mag - enhanced_mag) ** 2))
        if signal_power < 1e-30 or error_power < 1e-30:
            snr_imp = 0.0
        else:
            snr_imp = float(np.clip(10.0 * np.log10(signal_power / error_power), -40.0, 40.0))

        # ER — fraction of clean energy retained by enhanced (capped at 1.0).
        # mean(gain²) alone rewards no-suppression; this bounds ER at 1.0 so
        # passing noise through does not inflate the score.
        clean_power_er = float(np.mean(clean_mag ** 2)) + 1e-30
        enhanced_power_er = float(np.mean(enhanced_mag ** 2))
        er = float(min(enhanced_power_er / clean_power_er, 1.0))

        # MN — musical noise penalty: gain spectral variance
        mn = float(np.var(gain))

        w1, w2, w3, w4 = _dynamic_weights(snr)
        fitness = w1 * snr_imp / 10.0 + w2 * er - w3 * sd / 10.0 - w4 * mn

        if np.isnan(fitness) or np.isinf(fitness):
            return -100.0

        return fitness

    def compute_fitness_realtime(self,
                                theta: np.ndarray,
                                noisy_spectrum: np.ndarray,
                                noise_psd: np.ndarray,
                                prev_gain: np.ndarray | None = None,
                                prev_gamma: np.ndarray | None = None,
                                snr: float = 0.0) -> float:
        """
        Proxy fitness for realtime mode (no clean reference).

        3-term composite (no SD — no clean reference available):
          F = w₁·SNR_proxy/10 + w₂·ER − w₄·MN
        """
        alpha_m, lambda_dd, alpha_smooth, beta_floor = theta

        noisy_psd = compute_psd(noisy_spectrum)
        noise_psd_eff = alpha_m * noise_psd + (1.0 - alpha_m) * noisy_psd
        safe_noise = np.maximum(noise_psd_eff, 1e-30)
        curr_gamma = noisy_psd / safe_noise

        if prev_gain is None:
            prev_gain = np.ones_like(curr_gamma)
        if prev_gamma is None:
            prev_gamma = curr_gamma.copy()

        xi = decision_directed_snr(prev_gain, prev_gamma, curr_gamma, lambda_dd)
        gain_raw = wiener_gain_with_floor(xi, beta_floor)
        gain = smooth_gain_temporal(prev_gain, gain_raw, alpha_smooth)

        enhanced_psd = (gain ** 2) * noisy_psd
        residual_noise = np.maximum(noisy_psd - enhanced_psd, 1e-30)
        snr_proxy = float(np.mean(10.0 * np.log10(enhanced_psd / residual_noise)))

        er = float(np.mean(gain ** 2))
        mn = float(np.var(gain))

        w1, w2, _, w4 = _dynamic_weights(snr)
        fitness = w1 * snr_proxy / 10.0 + w2 * er - w4 * mn

        if np.isnan(fitness) or np.isinf(fitness):
            return -100.0

        return fitness

    # -----------------------------------------------------------------
    # Bee updates
    # -----------------------------------------------------------------
    def update_workers(self,
                       workers: np.ndarray,
                       queen: np.ndarray,
                       phi: float,
                       r_e: float) -> np.ndarray:
        """
        Move worker bees towards the queen + random exploration.

        θ(t+1) = θ(t) + φ × [θ_queen − θ(t)] + r_e × explore

        Parameters
        ----------
        workers : (n_workers, dim)
        queen   : (dim,)
        phi     : attraction coefficient
        r_e     : exploration coefficient

        Returns
        -------
        updated workers, clipped to bounds.
        """
        explore = np.random.uniform(-1, 1, size=workers.shape)
        new_workers = (workers
                       + phi * (queen[None, :] - workers)
                       + r_e * explore)
        return self._clip(new_workers)

    def migrate_queen(self,
                      workers: np.ndarray,
                      fitnesses: np.ndarray) -> np.ndarray:
        """
        Queen migration: θ_queen = argmax F(θ).

        Called only when F_best < F_threshold (checked by caller).
        """
        best_idx = int(np.argmax(fitnesses))
        return workers[best_idx].copy()

    # -----------------------------------------------------------------
    # Main optimisation loop
    # -----------------------------------------------------------------
    def optimize(self,
                 clean_spectrum: np.ndarray | None,
                 noisy_spectrum: np.ndarray,
                 noise_psd: np.ndarray,
                 prev_gain: np.ndarray | None = None,
                 prev_gamma: np.ndarray | None = None,
                 snr: float = 0.0) -> np.ndarray:
        """
        Run the full QHBM optimisation loop.

        Parameters
        ----------
        clean_spectrum : complex spectrum of clean signal (None for realtime).
        noisy_spectrum : complex spectrum of noisy frame.
        noise_psd      : estimated noise PSD.
        prev_gain      : |G(k, m-1)| from previous frame.
        prev_gamma     : γ(k, m-1) from previous frame.
        snr            : frame-level SNR (dB) for dynamic weight adjustment.

        Returns
        -------
        theta_star : optimal [α_M*, λ_DD*, α_smooth*, β_floor*] (shape (4,)).
        """
        is_realtime = clean_spectrum is None

        workers = self.initialize_population()
        # Initial fitnesses
        fitnesses = np.array([
            (self.compute_fitness_realtime(w, noisy_spectrum, noise_psd,
                                          prev_gain, prev_gamma, snr)
             if is_realtime
             else self.compute_fitness(w, clean_spectrum, noisy_spectrum,
                                       noise_psd, prev_gain, prev_gamma, snr))
            for w in workers
        ])

        queen_idx = int(np.argmax(fitnesses))
        queen = workers[queen_idx].copy()
        best_fitness = fitnesses[queen_idx]

        t0 = time.perf_counter()

        for t in range(self.max_iter):
            # Time guard
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if elapsed_ms >= self.time_limit_ms:
                break

            # Update workers
            workers = self.update_workers(workers, queen, self.phi, self.r_e)

            # Evaluate fitness
            fitnesses = np.array([
                (self.compute_fitness_realtime(w, noisy_spectrum, noise_psd,
                                              prev_gain, prev_gamma, snr)
                 if is_realtime
                 else self.compute_fitness(w, clean_spectrum, noisy_spectrum,
                                           noise_psd, prev_gain, prev_gamma, snr))
                for w in workers
            ])

            new_best_idx = int(np.argmax(fitnesses))
            new_best_fitness = fitnesses[new_best_idx]

            # Early stopping (convergence)
            if np.isnan(new_best_fitness) or np.isnan(best_fitness):
                if not np.isnan(new_best_fitness):
                    queen = workers[new_best_idx].copy()
                    best_fitness = new_best_fitness
                break

            epsilon = abs(new_best_fitness - best_fitness)
            if epsilon < 0.001:
                queen = workers[new_best_idx].copy()
                break

            # Queen migration
            if new_best_fitness > best_fitness:
                queen = workers[new_best_idx].copy()
                best_fitness = new_best_fitness
            elif best_fitness < self.f_threshold:
                queen = self.migrate_queen(workers, fitnesses)
                best_fitness = fitnesses[int(np.argmax(fitnesses))]

        return queen
