# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exact hard-disc collection windows for the field the nonlinearity generated.

A collection window is a hard hole: in momentum, at each frequency, a disc of radius
``R = (D/2) omega / (c z_mask)`` about ``k_c = (x_h, y_h) omega / (c z_mask)``. On the
momentum grid it has to be rendered, and every rendering
(:func:`pnps.beams.chromatic_mask`) carries a quadrature error that grows as the disc
spans fewer bins: a few 1e-4 of the trace's peak for a 0.5 mm window on the production
grid (``docs/windows.md``). This module removes that error for a field whose real-space
support is compact.

The field a window sees is the nonlinear part ``N`` of the state
(:func:`pnps.simulate.visit_nonlinear`): behind compact input holes no linear light
reaches a signal window. ``N`` is driven by products of focal fields, so it is confined
near the focus, far inside the transverse box. A field of compact support on the grid's
periodic real-space box has a spectrum that is a finite Fourier series in ``k``,

``N(k) = sum_l n_l exp(-i k x_l)``,

with ``n_l`` its real-space samples. Integrals of such a series over a disc are exact:

- *on-axis spectrum* (linear in ``N``): ``int_disc N(k) exp(i k x_c) d^2k = sum_l n_l
  W(x_c - x_l)``, with ``x_c`` the grid's centre and ``W(r) = int_disc exp(-i k r) d^2k
  = exp(-i k_c r) 2 pi R J1(R |r|) / |r|`` the disc's transform;
- *collected energy* (quadratic): ``eta(k) |N(k)|^2`` is the series of the
  autocorrelation ``A = ifft2(eta |N|^2)`` over the lags ``Delta x``, exact when that
  autocorrelation does not wrap round the box, that is when ``N`` occupies less than
  half the box in each direction; then ``int_disc eta |N|^2 d^2k = sum_Dx A(Dx)
  W(Dx)``.

The admittance ``eta`` (:mod:`pnps.flux`) is smooth across a window, so multiplying by
it keeps the support compact. Both results are returned in the units of the grid sums of
:func:`pnps.extraction.extract_observables` (an integral over ``d^2k`` divided by the
pixel area ``dk^2``), so the two are compared directly. :func:`wrap_share` reports the
share of ``|N|^2`` in the outer part of the box, the measure of how well the support
condition holds.
"""

import numpy as np
from jaxtyping import Complex, Float, Int
from scipy.constants import c
from scipy.special import j1

from pnps.extraction import WindowSpec
from pnps.flux import axial_admittance
from pnps.grids import SpaceGrid

__all__ = ["disc_transform", "exact_window_spectra", "wrap_share"]


def disc_transform(
    radius: float,
    centre: tuple[float, float],
    rx: Float[np.ndarray, "*_"],
    ry: Float[np.ndarray, "*_"],
) -> Complex[np.ndarray, "*_"]:
    """Return the disc's transform, the integral of ``exp(-i k r)`` over the disc.

    Parameters
    ----------
    radius : float
        The disc's radius in momentum, rad/m.
    centre : tuple of float
        Its centre ``(k_x, k_y)``, rad/m.
    rx, ry : numpy.ndarray
        The displacement ``r``, m; the two broadcast together.

    Returns
    -------
    numpy.ndarray
        ``exp(-i k_c . r) 2 pi R J1(R |r|) / |r|``, which is ``pi R^2`` at ``r = 0``.

    Examples
    --------
    >>> import numpy as np
    >>> float(disc_transform(2.0, (0.0, 0.0), np.array(0.0), np.array(0.0)).real)
    12.566370614359172
    """
    r = np.hypot(rx, ry)
    safe = np.where(r > 0.0, r, 1.0)
    profile = np.where(
        r > 0.0, 2 * np.pi * radius * j1(radius * safe) / safe, np.pi * radius**2
    )
    return np.asarray(profile * np.exp(-1j * (centre[0] * rx + centre[1] * ry)))


def exact_window_spectra(
    nonlinear: Complex[np.ndarray, "n_y n_x n_omega"],
    sgrid: SpaceGrid,
    omega: Float[np.ndarray, " n_omega"],
    k2: Complex[np.ndarray, " n_omega"],
    windows: tuple[WindowSpec, ...],
    bins: Int[np.ndarray, " n_bins"] | None = None,
) -> tuple[
    Float[np.ndarray, "n_windows n_omega"], Float[np.ndarray, "n_windows n_omega"]
]:
    """Integrate a compact field over each window's exact hard disc.

    Parameters
    ----------
    nonlinear : numpy.ndarray
        The nonlinear part of the state, ``(n, n, nt)``: zero at the input arms, and
        of compact real-space support (:func:`wrap_share`).
    sgrid : SpaceGrid
        The transverse grid.
    omega : numpy.ndarray
        Absolute angular frequency, FFT-ordered, ``(nt,)``, rad/s.
    k2 : numpy.ndarray
        The material wavenumber squared, ``(nt,)``, complex, rad^2/m^2, zero off the
        band (the admittance is zero there).
    windows : tuple of WindowSpec
        The collection windows; only their position, diameter, mask distance and
        achromatic wavelength enter: each is its nominal hard hole.
    bins : numpy.ndarray or None, optional
        The frequency bins to integrate; None takes every positive frequency on the
        band. The others are returned as zero.

    Returns
    -------
    tuple of numpy.ndarray
        ``(i_omega_win, i_omega_reimaged)``, each ``(n_windows, nt)``: the collected
        flux and the on-axis spectrum paired with its magnetic closure, as
        :func:`pnps.extraction.extract_observables` defines them, in its units.
    """
    n = sgrid.n
    dx = sgrid.delta_x
    kx = sgrid.kx
    dk = float(kx[1] - kx[0])
    index = np.arange(n)
    # The lags of the autocorrelation, on the minimal image: index l is lag l dx.
    lag = (index - n * np.round(index / n)) * dx
    # Real-space positions measured from the grid's centre (index n/2), the point the
    # on-axis spectrum samples.
    pos = (index - n // 2) * dx
    kperp2 = kx[:, None] ** 2 + kx[None, :] ** 2
    if bins is None:
        bins = np.flatnonzero((omega > 0.0) & (np.real(k2) > 0.0))
    energy = np.zeros((len(windows), len(omega)))
    axis = np.zeros((len(windows), len(omega)))
    for b in np.asarray(bins, dtype=int):
        om = float(omega[b])
        y = axial_admittance(np.array([k2[b]]), kperp2[:, :, None], np.array([om]))[
            :, :, 0
        ]
        field = nonlinear[:, :, b]
        autocorrelation = np.fft.ifft2(np.real(y) * np.abs(field) ** 2)
        samples = np.fft.ifft2(field)
        closure = np.fft.ifft2(np.conj(y) * field)
        for iw, w in enumerate(windows):
            mapped = (
                om
                if w.achromatic_wavelength is None
                else 2 * np.pi * c / (w.achromatic_wavelength)
            )
            scale = mapped / (c * w.zmask)
            radius = w.holediam / 2 * scale
            centre = (w.holex * scale, w.holey * scale)
            # |M(k)|^2 = sum_l A_l exp(-i k lag_l), so its disc integral weights each
            # lag by the transform at +lag (rows are y, columns x).
            w_lag = disc_transform(radius, centre, lag[None, :], lag[:, None])
            energy[iw, b] = float(np.real(np.sum(autocorrelation * w_lag))) / dk**2
            # N(k) exp(i k x_c) = sum_l n_l exp(-i k (x_l - x_c)), with x_l - x_c the
            # position from the centre.
            w_pos = disc_transform(radius, centre, pos[None, :], pos[:, None])
            amplitude = np.sum(samples * w_pos) / (dk**2 * n**2)
            magnetic = np.sum(closure * w_pos) / (dk**2 * n**2)
            axis[iw, b] = float(np.real(amplitude * np.conj(magnetic)))
    return energy, axis


def wrap_share(
    nonlinear: Complex[np.ndarray, "n_y n_x n_omega"], fraction: float = 0.25
) -> float:
    """Return the share of ``|N|^2`` beyond ``fraction`` of the box from its centre.

    The collected energy of :func:`exact_window_spectra` is exact when ``N`` occupies
    less than half the box in each direction (its autocorrelation then does not wrap),
    so with the default ``fraction`` this is the energy outside that region.

    Parameters
    ----------
    nonlinear : numpy.ndarray
        The nonlinear part of the state, ``(n, n, nt)``.
    fraction : float, optional
        The half-width of the central square, as a fraction of the box, in (0, 0.5).

    Returns
    -------
    float
        The share of ``sum |N(x)|^2`` outside the central square, summed over
        frequency; zero for a zero field.
    """
    real = np.fft.ifft2(nonlinear, axes=(0, 1))
    n = real.shape[0]
    distance = np.abs(np.arange(n) - n // 2)
    outside = (distance[:, None] > fraction * n) | (distance[None, :] > fraction * n)
    power = np.sum(np.abs(real) ** 2, axis=-1)
    total = float(power.sum())
    return float(power[outside].sum()) / total if total > 0.0 else 0.0
