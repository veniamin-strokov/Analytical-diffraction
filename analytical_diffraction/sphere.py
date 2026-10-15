import numpy as np
import scipy.special as sp
from .parameters import BodyParameters, ObservationParameters
import hashlib
import os
import time

def xi(n: int, z: complex) -> complex: # x * h1_n(x)
    if np.ndim(z) == 0 and z == 0:
        return 0.0 + 0j
    return z * (sp.spherical_jn(n, z) + 1j * sp.spherical_yn(n, z))

def xi_derivative(n: int, z: complex) -> complex: # derivative of x * h1_n(x)
    if np.ndim(z) == 0 and z == 0:
        return 0.0 + 0j
    return z * (sp.spherical_jn(n, z, derivative=True) + 1j * sp.spherical_yn(n, z, derivative=True)) + (sp.spherical_jn(n, z) + 1j * sp.spherical_yn(n, z))

def psi(n: int, z: complex) -> complex: # x * j_n(x)
    if np.ndim(z) == 0 and z == 0:
        return 0.0 + 0j
    return z * sp.spherical_jn(n, z)

def psi_derivative(n: int, z: complex) -> complex: # derivative of x * j_n(x)
    if np.ndim(z) == 0 and z == 0:
        return 0.0 + 0j
    return z * sp.spherical_jn(n, z, derivative=True) + sp.spherical_jn(n, z)

def assoc_legendre_derivative(n: int, m: int, x: float) -> float:
    # Use the same identity as in the vectorized variant.
    # Accepts either scalar or array-like `n` and returns an array-like result.
    # Protect the x value near +-1 to avoid division by zero.
    x_safe = (x - 1e-10) if np.isclose(x, 1.0) else x
    n_arr = np.asarray(n)
    # lpmv can accept array `n` and returns values accordingly
    result = (n_arr * x_safe * sp.lpmv(m, n_arr, x_safe) - (n_arr + m) * sp.lpmv(m, n_arr - 1, x_safe)) / (x_safe ** 2 - 1.0)
    result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
    return result

def assoc_legendre_derivative_vectorized(n: int, m: int, x: np.ndarray) -> np.ndarray:
    x = np.where(np.isclose(x, 1.0), x - 1e-10, x)
    result = (n * x * sp.lpmv(m, n, x) - (n + m) * sp.lpmv(m, n - 1, x)) / (x ** 2 - 1.0)
    result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
    return result



def _riccati_bessel(n_orders: int, z: complex):
    """psi, psi', xi, xi' for orders 0..n_orders-1, one Bessel evaluation per kind."""
    z = complex(z)
    if z == 0:
        zeros = np.zeros(n_orders, dtype=np.complex128)
        return zeros, zeros.copy(), zeros.copy(), zeros.copy()

    orders = np.arange(n_orders)
    j = sp.spherical_jn(orders, z)
    h = sp.hankel1(orders + 0.5, z) * np.sqrt(np.pi / (2.0 * z))

    psi_n = z * j
    xi_n = z * h

    # (z f_n)' = z f_{n-1} - n f_n
    dpsi_n = np.empty_like(psi_n)
    dxi_n = np.empty_like(xi_n)
    dpsi_n[0] = np.cos(z)
    dxi_n[0] = np.exp(1j * z)
    dpsi_n[1:] = z * j[:-1] - orders[1:] * j[1:]
    dxi_n[1:] = z * h[:-1] - orders[1:] * h[1:]

    return psi_n, dpsi_n, xi_n, dxi_n


def _series_length(body: BodyParameters, k: float, n_max: int) -> int:
    """Number of orders to evaluate: Wiscombe's criterion for the outer size
    parameter, extended by the largest inner argument |k sqrt(eps) r|, capped at n_max."""
    x_outer = abs(k * np.sqrt(body.eps[-1]) * body.r[-1])
    x_inner = k * np.max(np.abs(np.sqrt(body.eps))) * body.r[-1]
    n_stop = max(x_outer + 4.0 * x_outer ** (1.0 / 3.0) + 2.0, x_inner) + 15
    return int(min(n_max, np.ceil(n_stop) + 1))


def _calculate_R_for_conducting_center(k, eps, r, n_max = 128):

    arg_R = k * np.sqrt(eps[1]) * r[0]
    psi_R, dpsi_R, xi_R, dxi_R = _riccati_bessel(n_max, arg_R)

    R_m = - psi_R / xi_R
    R_e = - dpsi_R / dxi_R

    return R_m, R_e

def _calculate_R_for_dielectric_center(k, eps, r, n_max = 128):

    R_m = np.zeros(n_max, dtype=np.complex128)
    R_e = np.zeros(n_max, dtype=np.complex128)
    arg_R1 = k * np.sqrt(eps[1]) * r[0]
    arg_R0 = k * np.sqrt(eps[0]) * r[0]

    if(abs(arg_R1 - arg_R0) < 1e-14):
        return R_m, R_e

    psi_R0, dpsi_R0, _, _ = _riccati_bessel(n_max, arg_R0)
    psi_R1, dpsi_R1, xi_R1, dxi_R1 = _riccati_bessel(n_max, arg_R1)

    numerator = np.sqrt(eps[1]) * dpsi_R1 * psi_R0 - np.sqrt(eps[0]) * psi_R1 * dpsi_R0
    denominator = np.sqrt(eps[0]) * xi_R1 * dpsi_R0 - np.sqrt(eps[1]) * dxi_R1 * psi_R0
    np.divide(numerator, denominator, where=denominator != 0, out=R_m)

    numerator = np.sqrt(eps[0]) * dpsi_R1 * psi_R0 - np.sqrt(eps[1]) * psi_R1 * dpsi_R0
    denominator = np.sqrt(eps[1]) * xi_R1 * dpsi_R0 - np.sqrt(eps[0]) * dxi_R1 * psi_R0
    np.divide(numerator, denominator, where=denominator != 0, out=R_e)

    return R_m, R_e


def _propagate(T: np.ndarray, A: np.ndarray, B: np.ndarray) -> None:
    """In place T[n] <- B[n]^-1 A[n] T[n] for every order; orders with singular B keep T[n]."""
    det = B[:, 0, 0] * B[:, 1, 1] - B[:, 0, 1] * B[:, 1, 0]
    regular = det != 0
    B_inv = np.empty_like(B)
    B_inv[:, 0, 0] = B[:, 1, 1]
    B_inv[:, 0, 1] = -B[:, 0, 1]
    B_inv[:, 1, 0] = -B[:, 1, 0]
    B_inv[:, 1, 1] = B[:, 0, 0]
    B_inv[regular] /= det[regular, None, None]
    T[regular] = B_inv[regular] @ A[regular] @ T[regular]


def calculate_coefficients(
        body: BodyParameters,
        k: float,
        n_max: int = 128,
        threshold: float = 1e-50,
    ) -> tuple[np.ndarray, np.ndarray, int]:

    eps = body.eps
    r = body.r
    conducting_core = body.conducting_core

    layers_number = len(r)
    D_e = np.zeros(n_max, dtype=np.complex128)
    D_m = np.zeros(n_max, dtype=np.complex128)

    n_use = _series_length(body, k, n_max)

    T_e = np.broadcast_to(np.eye(2, dtype=np.complex128), (n_use, 2, 2)).copy()
    T_m = np.broadcast_to(np.eye(2, dtype=np.complex128), (n_use, 2, 2)).copy()

    for i in range(1, layers_number):

        if(abs(eps[i] - eps[i + 1]) < 1e-14):
            continue

        sqrt_A = np.sqrt(eps[i])
        sqrt_B = np.sqrt(eps[i + 1])
        psi_A, dpsi_A, xi_A, dxi_A = _riccati_bessel(n_use, k * sqrt_A * r[i])
        psi_B, dpsi_B, xi_B, dxi_B = _riccati_bessel(n_use, k * sqrt_B * r[i])

        A_m = np.empty((n_use, 2, 2), dtype=np.complex128)
        A_m[:, 0, 0] = psi_A
        A_m[:, 0, 1] = xi_A
        A_m[:, 1, 0] = sqrt_A * dpsi_A
        A_m[:, 1, 1] = sqrt_A * dxi_A

        A_e = A_m.copy()
        A_e[:, 0, :] *= eps[i]  # A_e is A_m with first row multiplied by eps[i]

        B_m = np.empty((n_use, 2, 2), dtype=np.complex128)
        B_m[:, 0, 0] = psi_B
        B_m[:, 0, 1] = xi_B
        B_m[:, 1, 0] = sqrt_B * dpsi_B
        B_m[:, 1, 1] = sqrt_B * dxi_B

        B_e = B_m.copy()
        B_e[:, 0, :] *= eps[i + 1]  # B_e is B_m with first row multiplied by eps[i + 1]

        _propagate(T_m, A_m, B_m)
        _propagate(T_e, A_e, B_e)

    if(conducting_core):
        R_m, R_e = _calculate_R_for_conducting_center(k, eps, r, n_use)
    else:
        R_m, R_e = _calculate_R_for_dielectric_center(k, eps, r, n_use)

    n = np.arange(1, n_use)
    c_n = (1j ** (n - 1)) / (k ** 2) * (2 * n + 1) / (n * (n + 1))
    T_e, T_m, R_e, R_m = T_e[1:], T_m[1:], R_e[1:], R_m[1:]
    D_e[1:n_use] = c_n * (T_e[:, 1, 0] + T_e[:, 1, 1] * R_e) / (T_e[:, 0, 0] + T_e[:, 0, 1] * R_e)
    D_m[1:n_use] = c_n * (T_m[:, 1, 0] + T_m[:, 1, 1] * R_m) / (T_m[:, 0, 0] + T_m[:, 0, 1] * R_m)

    # truncate at the first order where either coefficient becomes negligible
    converged_at = n_use - 1
    small = (np.abs(D_e[1:n_use]) < threshold) | (np.abs(D_m[1:n_use]) < threshold)
    if np.any(small):
        converged_at = int(np.argmax(small)) + 1
        D_e[converged_at + 1:] = 0
        D_m[converged_at + 1:] = 0

    return D_e, D_m, converged_at

def calculate_S(
        body: BodyParameters,
        observation: ObservationParameters,
        n_max: int = 128,
    ) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the far-field scattering amplitude functions S_theta and S_phi
    at the wavelengths and angles described by ``observation``.

    The angular dependence is fully vectorized: there is no Python loop over
    angles. The wavelength loop is unavoidable (the wave number, and hence the
    Mie coefficients, change per wavelength), but the angle-dependent Legendre
    terms are computed once and reused across wavelengths.

    Angles theta = 0 (forward) and theta = pi (backward) are handled via
    asymptotic formulas because the general term is singular there. Detection
    is automatic (boolean masks) and invisible to the caller.

    Parameters
    ----------
    body : BodyParameters
        The physical layered sphere.
    observation : ObservationParameters
        Wavelengths and angles to evaluate.
    n_max : int
        Maximum series order (passed through to ``calculate_coefficients``).

    Returns
    -------
    S_th, S_ph : ndarray of shape (n_wavelengths, n_angles), dtype complex128
        Scattering amplitudes. For a single-wavelength observation index
        ``[0, :]`` for the angular profile.
    """
    angles = observation.angles
    wavelengths = observation.wavelengths
    n_wl = len(wavelengths)
    n_ang = len(angles)

    cos_t = np.cos(angles)
    sin_t = np.sin(angles)

    fwd_mask = np.isclose(angles, 0.0)
    bck_mask = np.isclose(angles, np.pi)
    gen_mask = ~fwd_mask & ~bck_mask

    # --- Legendre terms: angle-dependent only, computed once for all wavelengths ---
    # first[n, g] = P_n^1(cos θ_g) / sin θ_g ; second[n, g] = (dP_n^1/dx) · sin θ_g
    orders = np.arange(n_max)
    if np.any(gen_mask):
        ct = cos_t[gen_mask]                              # (G,)
        st = sin_t[gen_mask]
        P = sp.lpmv(1, orders[:, None], ct[None, :])      # (n_max, G)
        dP = assoc_legendre_derivative_vectorized(orders[:, None], 1, ct[None, :])
        first_full = np.where(np.isfinite(P), P, 0.0) / st[None, :]
        second_full = np.where(np.isfinite(dP), dP, 0.0) * st[None, :]
        first_full = np.where(np.isfinite(first_full), first_full, 0.0)
        second_full = np.where(np.isfinite(second_full), second_full, 0.0)
    else:
        first_full = second_full = None

    S_th = np.zeros((n_wl, n_ang), dtype=np.complex128)
    S_ph = np.zeros((n_wl, n_ang), dtype=np.complex128)

    for wi, k in enumerate(observation.k):
        D_e, D_m, N = calculate_coefficients(body, k, n_max=n_max)

        n = np.arange(1, N)
        i_pow = (-1j) ** n                  # (-i)^n
        n_pair = n * (n + 1) / 2            # n(n+1)/2

        # --- theta = 0 (forward scattering): asymptotic limit ---
        if np.any(fwd_mask):
            s_ph0 = np.sum(i_pow * n_pair * (D_m[1:N] + D_e[1:N]))
            S_ph[wi, fwd_mask] = s_ph0
            S_th[wi, fwd_mask] = -s_ph0

        # --- theta = pi (backscattering): asymptotic limit ---
        if np.any(bck_mask):
            alternating = (-1) ** n
            s_th_pi = np.sum(i_pow * alternating * n_pair * (D_e[1:N] - D_m[1:N]))
            S_th[wi, bck_mask] = s_th_pi
            S_ph[wi, bck_mask] = s_th_pi

        # --- general angles: vectorized matmul over the series ---
        if first_full is not None:
            first = first_full[1:N]         # (N-1, G)
            second = second_full[1:N]
            cm = i_pow * D_m[1:N]           # (N-1,)
            ce = i_pow * D_e[1:N]
            S_th[wi, gen_mask] = cm @ first - ce @ second
            S_ph[wi, gen_mask] = cm @ second - ce @ first

    return S_th, S_ph


def calculate_electric_field_far(
        body: BodyParameters,
        observation: ObservationParameters,
        phi = np.pi * 0,
    ) -> tuple[np.ndarray, np.ndarray]:
    k = observation.k[:, None]                  # (n_wl, 1)

    S_th, S_ph = calculate_S(body, observation)  # (n_wl, n_ang)

    x = body.r[-1] * 10
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)

    E_theta = S_th * k**2 * (np.exp(1j * k * x) * cos_phi / (k * x))
    E_phi =   S_ph * k**2 * (np.exp(1j * k * x) * sin_phi / (k * x))

    return E_theta, E_phi


# deprecated, better use the next one
def calculate_electric_field_close(body: BodyParameters, k: float, limits:list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # arrays of complex128 elements
    phi = 0

    N_x = N_y = 300
    x_min, x_max, y_min, y_max = limits
    x_values = np.linspace(x_min, x_max, N_x)
    y_values = np.linspace(y_min, y_max, N_y)

    vE_theta = np.zeros((N_x,N_y),dtype=np.complex128)
    vE_phi = np.zeros((N_x,N_y),dtype=np.complex128)
    vE_r = np.zeros((N_x,N_y),dtype=np.complex128)

    vD_e, vD_m, N = calculate_coefficients(body, k)

    cos_phi = np.cos(phi)

    for i, x in enumerate(x_values):
        for j, y in enumerate(y_values):
            R = np.sqrt(x**2 + y**2)
            if R < body.r[-1] or x == 0:
                continue

            theta = np.arctan2(y, x)
            E_r, E_th, E_ph = 0, 0, 0
            
            cos_th = np.cos(theta)
            sin_th = np.sin(theta)
            
            kR = k * R
            inv_R2 = 1 / R**2

            for n in range(1, N):

                E_r += vD_e[n] * n * (n + 1) * inv_R2 * xi(n, kR) * sp.lpmv(1, n, cos_th) * cos_phi

                E_th += vD_e[n] * xi_derivative(n, kR) * (assoc_legendre_derivative(n, 1, cos_th) * (-sin_th)) + 1j * vD_m[n] / sin_th * xi(n, kR) * sp.lpmv(1,n,cos_th)

                E_ph += vD_e[n] / sin_th * xi_derivative(n, kR) *sp.lpmv(1,n,cos_th) + 1j * vD_m[n] * xi(n, kR) * (assoc_legendre_derivative(n, 1, cos_th) * (-sin_th))
            
            E_th *=  k / R * np.cos(phi)
            E_ph *= -k / R * np.sin(phi)
            
            vE_r[i,j] = E_r
            vE_theta[i,j] = E_th
            vE_phi[i,j] = E_ph

    return vE_r, vE_theta, vE_phi


def calculate_electric_field_close_vectorized(body: BodyParameters, k: float, coordinates_limits:list[float])-> tuple[np.ndarray, np.ndarray, np.ndarray]:  # arrays of complex128 elements
        
    def load_or_compute_field_terms(cos_th: np.ndarray, kR: np.ndarray, N: int):

        def generate_cache_filename(cos_th: np.ndarray, kR: np.ndarray, N: int, cache_dir="field_cache"):
            os.makedirs(cache_dir, exist_ok=True)
            h = hashlib.sha256()
            h.update(cos_th.astype(np.float32).tobytes())
            h.update(kR.astype(np.float32).tobytes())
            h.update(str(N).encode())
            hash_str = h.hexdigest()
            return os.path.join(cache_dir, f"field_cache_{hash_str}.npz")
        
        filename = generate_cache_filename(cos_th, kR, N)

        if os.path.exists(filename):
            data = np.load(filename, allow_pickle=True)
            return data['Pnm'], data['dPnm'], data['hankel'], data['hankel_deriv']

        shape = kR.shape
        Pnm = np.empty((N, *shape), dtype=np.float64)
        dPnm = np.empty_like(Pnm)
        hankel = np.empty((N, *shape), dtype=np.complex128)
        hankel_deriv = np.empty_like(hankel)

        for n in range(1, N):
            Pnm[n] = sp.lpmv(1, n, cos_th)
            dPnm[n] = assoc_legendre_derivative_vectorized(n, 1, cos_th)

            jn = sp.spherical_jn(n, kR)
            yn = sp.spherical_yn(n, kR)
            jn_p = sp.spherical_jn(n, kR, derivative=True)
            yn_p = sp.spherical_yn(n, kR, derivative=True)

            hankel[n] = kR * (jn + 1j * yn)
            hankel_deriv[n] = kR * (jn_p + 1j * yn_p) + (jn + 1j * yn)


        np.savez_compressed(filename, Pnm=Pnm, dPnm=dPnm, hankel=hankel, hankel_deriv=hankel_deriv)
        return Pnm, dPnm, hankel, hankel_deriv

    start = time.time()
    phi = 0

    cos_phi = np.cos(phi)

    N_x = N_y = 200
    x_min, x_max, y_min, y_max = coordinates_limits
    x_values = np.linspace(x_min, x_max, N_x)
    y_values = np.linspace(y_min, y_max, N_y)

    start_coefficient = time.time()
    vD_e, vD_m, N = calculate_coefficients(body, k)
    end_coefficients = time.time()

    X, Y = np.meshgrid(x_values, y_values, indexing='ij')
    R = np.sqrt(X**2 + Y**2)
    theta = np.arctan2(Y, X)
    mask = (R >= body.r[-1]) & (X != 0)

    E_r = np.zeros_like(R, dtype=np.complex128)
    E_theta = np.zeros_like(R, dtype=np.complex128)
    E_phi = np.zeros_like(R, dtype=np.complex128)

    cos_th = np.cos(theta)
    sin_th = np.sin(theta)
    kR = k * R
    start_field_terms = time.time()
    Pnm_vals, dPnm_vals, hankel_vals, hankel_deriv_vals = load_or_compute_field_terms(cos_th, kR, N)
    end_field_terms = time.time()
    inv_R2 = np.zeros_like(R)
    inv_R2[mask] = 1 / R[mask]**2
    for n in range(1, N):

        term_Er = vD_e[n] * n * (n + 1) * inv_R2 * hankel_vals[n] * Pnm_vals[n] * cos_phi
        term_Eth = (
            vD_e[n] * hankel_deriv_vals[n] * dPnm_vals[n] * (-sin_th) +
            1j * vD_m[n] / sin_th * hankel_vals[n] * Pnm_vals[n]
        )
        #term_Eph = (vD_e[n] / sin_th * hankel_deriv * Pnm +
        #            1j * vD_m[n] * hankel * dPnm * (-sin_th))

        E_r[mask] += term_Er[mask]
        E_theta[mask] += term_Eth[mask]
        #E_phi[mask] += term_Eph[mask]

    E_theta *= k / R * cos_phi
    #E_phi *= -k / R * np.sin(phi)
    end = time.time()

    # print("coefficients tiem", end_coefficients - start_coefficient)
    # print("field terms", end_field_terms - start_field_terms)
    # print("loop", end - end_field_terms)
    # print("whole time", end-start)

    return E_r, E_theta, E_phi