"""
SciAgent Core Compute Engine — portable numerical solvers.
All functions are pure NumPy/SciPy, no API dependency.
"""
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class StressResult:
    sigma: np.ndarray
    principal_stresses: tuple[float, float]
    principal_directions: tuple[float, float]  # angles in degrees
    invariants: tuple[float, float, float]     # I1, I2, I3
    max_shear: float

    def summary(self) -> str:
        I1, I2, I3 = self.invariants
        s1, s2 = self.principal_stresses
        a1, a2 = self.principal_directions
        return (
            f"主应力: σ₁ = {s1:.4f} MPa, σ₂ = {s2:.4f} MPa\n"
            f"主方向: θ₁ = {a1:.2f}°, θ₂ = {a2:.2f}°\n"
            f"应力不变量: I₁ = {I1:.4f}, I₂ = {I2:.4f}, I₃ = {I3:.4f}\n"
            f"最大剪应力: τ_max = {self.max_shear:.4f} MPa"
        )


@dataclass
class WaveResult:
    t: np.ndarray
    x: np.ndarray
    u_history: list[np.ndarray]
    courant_number: float
    stability_ok: bool
    energy_conserved: bool

    def summary(self) -> str:
        return (
            f"Courant数: {self.courant_number:.4f} "
            f"({'稳定' if self.stability_ok else '不稳定!'})\n"
            f"能量守恒: {'是' if self.energy_conserved else '否'}\n"
            f"时间步数: {len(self.t)}, 空间格点: {len(self.x)}"
        )


class ComputeEngine:
    """Pure numerical solvers for scientific computing."""

    # ── 2D Stress Analysis ──────────────────────────────────────

    @staticmethod
    def analyze_stress(sigma_xx: float, sigma_yy: float,
                       tau_xy: float) -> StressResult:
        """
        Analyze a 2D plane-stress state.
        Returns principal stresses, directions, invariants, and max shear.
        """
        sigma = np.array([[sigma_xx, tau_xy], [tau_xy, sigma_yy]], dtype=float)
        eigenvalues, eigenvectors = np.linalg.eigh(sigma)

        s1, s2 = float(eigenvalues[1]), float(eigenvalues[0])
        # Direction of major principal stress from x-axis
        vec1 = eigenvectors[:, 1]
        theta1 = float(np.degrees(np.arctan2(vec1[1], vec1[0])))
        theta2 = theta1 + 90.0

        I1 = sigma_xx + sigma_yy
        I2 = sigma_xx * sigma_yy - tau_xy ** 2
        I3 = float(np.linalg.det(sigma))
        max_shear = abs(s1 - s2) / 2.0

        return StressResult(
            sigma=sigma,
            principal_stresses=(s1, s2),
            principal_directions=(theta1, theta2),
            invariants=(I1, I2, I3),
            max_shear=max_shear,
        )

    @staticmethod
    def lame_ellipse(sigma_xx: float, sigma_yy: float, tau_xy: float,
                     n_points: int = 500) -> tuple[np.ndarray, np.ndarray]:
        """Generate Lame's stress ellipse coordinates."""
        s1, s2 = np.linalg.eigvalsh(
            np.array([[sigma_xx, tau_xy], [tau_xy, sigma_yy]])
        )
        theta = np.linspace(0, 2 * np.pi, n_points)
        sigma_n = s1 * np.cos(theta)
        tau_n = s2 * np.sin(theta)
        return sigma_n, tau_n

    # ── 1D Wave Equation (Finite Difference) ─────────────────────

    @staticmethod
    def solve_wave_1d(
        length: float = 10.0,
        wave_speed: float = 1000.0,
        duration: float = 0.05,
        nx: int = 101,
        source_position: float = 0.5,  # fraction of length
        source_freq: float = 200.0,    # Hz
        courant_safety: float = 0.5,
    ) -> WaveResult:
        """
        Solve 1D wave equation ∂²u/∂t² = c² ∂²u/∂x² using FDM.
        Gaussian source at specified position.
        """
        c = wave_speed
        x = np.linspace(0, length, nx)
        dx = x[1] - x[0]

        # CFL condition: c*dt/dx <= 1
        dt_max = dx / c
        dt = courant_safety * dt_max
        courant = (c * dt / dx) ** 2

        nt = int(duration / dt)
        t = np.arange(nt) * dt

        u = np.zeros(nx)
        u_old = np.zeros_like(u)
        u_new = np.zeros_like(u)

        source_idx = int(source_position * nx)
        t0 = duration * 0.1
        tau = 1.0 / source_freq

        u_history = []
        energy_initial = None
        energy_final = None

        for n in range(nt):
            for i in range(1, nx - 1):
                u_new[i] = (2 * u[i] - u_old[i]
                             + courant * (u[i + 1] - 2 * u[i] + u[i - 1]))
            u_new[0], u_new[-1] = 0.0, 0.0

            tn = n * dt
            u_new[source_idx] += np.exp(-((tn - t0) / tau) ** 2)

            u_old, u = u, u_new.copy()

            if n == 0:
                energy_initial = 0.5 * np.sum((u[1:] - u[:-1]) ** 2)
            if n % 10 == 0:
                u_history.append(u.copy())

        energy_final = 0.5 * np.sum((u[1:] - u[:-1]) ** 2)
        energy_ratio = energy_final / energy_initial if energy_initial > 0 else 0

        return WaveResult(
            t=t,
            x=x,
            u_history=u_history,
            courant_number=courant,
            stability_ok=courant <= 1.0,
            energy_conserved=0.5 < energy_ratio < 2.0,
        )

    # ── 2D Heat Conduction ──────────────────────────────────────

    @staticmethod
    def solve_heat_2d(
        width: float = 1.0,
        height: float = 1.0,
        nx: int = 50,
        ny: int = 50,
        alpha: float = 0.01,
        duration: float = 1.0,
        hot_spot_temp: float = 100.0,
    ) -> dict:
        """
        Solve 2D heat equation ∂T/∂t = α∇²T using explicit FDM.
        Returns final temperature field and metrics.
        """
        dx = width / (nx - 1)
        dy = height / (ny - 1)

        dt_max = 0.25 * min(dx, dy) ** 2 / alpha
        dt = 0.5 * dt_max
        nt = int(duration / dt)

        T = np.zeros((ny, nx))
        # Hot spot in center
        T[ny // 2, nx // 2] = hot_spot_temp

        for _ in range(nt):
            T_new = T.copy()
            T_new[1:-1, 1:-1] = T[1:-1, 1:-1] + alpha * dt * (
                (T[2:, 1:-1] - 2 * T[1:-1, 1:-1] + T[:-2, 1:-1]) / dx ** 2
                + (T[1:-1, 2:] - 2 * T[1:-1, 1:-1] + T[1:-1, :-2]) / dy ** 2
            )
            T = T_new

        return {
            "temperature": T,
            "x": np.linspace(0, width, nx),
            "y": np.linspace(0, height, ny),
            "max_temp": float(T.max()),
            "total_energy": float(T.sum()) * dx * dy,
        }

    # ── Convergence Analysis ─────────────────────────────────────

    @staticmethod
    def convergence_study(
        solver_func,
        grid_levels: list[int],
        reference_solution: Optional[np.ndarray] = None,
    ) -> dict[str, np.ndarray]:
        """
        Run solver on multiple grid resolutions and compute L2 error.
        Used by Analysis Reviewer to verify solution quality.
        """
        errors = []
        for n in grid_levels:
            result = solver_func(nx=n)
            if reference_solution is not None:
                from scipy.interpolate import interp1d
                interp = interp1d(
                    np.linspace(0, 1, len(result)),
                    result,
                    kind="cubic",
                )
                ref_interp = interp1d(
                    np.linspace(0, 1, len(reference_solution)),
                    reference_solution,
                    kind="cubic",
                )
                error = np.sqrt(np.mean((interp(np.linspace(0, 1, n))
                                         - ref_interp(np.linspace(0, 1, n))) ** 2))
                errors.append(error)

        return {
            "grids": np.array(grid_levels),
            "errors": np.array(errors) if errors else np.array([]),
            "order": (np.polyfit(np.log(grid_levels), np.log(errors), 1)[0]
                      if errors else 0.0),
        }
