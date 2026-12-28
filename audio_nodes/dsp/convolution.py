"""Uniformly partitioned convolution with no added latency.

The impulse response is cut into partitions of ``partition`` samples and each
is kept as the spectrum of a 2 * partition FFT. The input runs through a
frequency-domain delay line (overlap-save). Within a partition the output is
computed from the partly filled input, so any block length gives the samples
of the plain linear convolution with no delay.
"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

F64Array: TypeAlias = NDArray[np.float64]
C128Array: TypeAlias = NDArray[np.complex128]


class PartitionedConvolver:
    """Convolve a mono signal with a multichannel impulse response, block by block.

    ``ir`` has shape (samples, channels); the output has the same channel count.
    """

    def __init__(self, ir: F64Array, partition: int = 1024):
        if ir.ndim != 2 or len(ir) == 0:
            raise ValueError("ir must have shape (samples, channels) with samples > 0")
        if partition < 16:
            raise ValueError("partition must be >= 16")
        self.partition = p = int(partition)
        self.channels = ir.shape[1]
        count = -(-len(ir) // p)
        padded = np.zeros((count, 2 * p, self.channels))
        for k in range(count):
            part = ir[k * p : (k + 1) * p]
            padded[k, : len(part)] = part
        # spectra[c, k, bin]: partition k of channel c
        self._spectra: C128Array = np.fft.rfft(padded, axis=1).transpose(2, 0, 1).copy()
        bins = p + 1
        self._history: C128Array = np.zeros((max(count - 1, 0), bins), dtype=np.complex128)
        # The later partitions' spectra, contiguous, and the products with the
        # delay line: the tail is their sum over the partitions (an elementwise
        # multiply and a sum along a middle axis are vectorized; einsum's
        # complex "kb,ckb->cb" is not, and took 2.8 times as long).
        self._later: C128Array = self._spectra[:, 1:, :].copy()
        self._products: C128Array = np.empty_like(self._later)
        self._tail: C128Array = np.zeros((self.channels, bins), dtype=np.complex128)
        self._window: F64Array = np.zeros(2 * p)  # [previous partition, current partition]
        self._fill = 0
        # Zero input samples since the last non-zero one. A non-zero sample
        # stays in the window for two partitions and in the delay line for
        # count - 1 more, so after (count + 2) partitions of zeros every array
        # of the state is exactly zero (the FFT of zeros is zeros).
        self._zero_run = 0
        self._settle = (count + 2) * p

    @property
    def settled(self) -> bool:
        """True when the state is all zeros: zero input gives exactly zero output."""
        return self._zero_run >= self._settle

    def skip(self, n: int) -> bool:
        """Take ``n`` zero samples without computing, if the state is settled.

        Returns True (the ``n`` output samples are zeros) when it is; otherwise
        it does nothing and returns False, and the caller runs ``process``.
        """
        if not self.settled:
            return False
        self._fill = (self._fill + n) % self.partition  # the window holds zeros wherever it is filled to
        return True

    def process(self, x: F64Array) -> F64Array:
        """Return the next ``len(x)`` output samples, shape (len(x), channels)."""
        p = self.partition
        hot = np.flatnonzero(x)
        self._zero_run = self._zero_run + len(x) if len(hot) == 0 else len(x) - 1 - int(hot[-1])
        out = np.empty((len(x), self.channels))
        pos = 0
        while pos < len(x):
            take = min(p - self._fill, len(x) - pos)
            start = self._fill
            self._window[p + start : p + start + take] = x[pos : pos + take]
            self._fill += take
            spectrum = np.fft.rfft(self._window)
            acc = spectrum[None, :] * self._spectra[:, 0, :] + self._tail
            y = np.fft.irfft(acc, n=2 * p, axis=1)
            out[pos : pos + take] = y[:, p + start : p + start + take].T
            pos += take
            if self._fill == p:
                self._close(spectrum)
        return out

    def _close(self, spectrum: C128Array) -> None:
        """The current partition is full: move it into the delay line."""
        p = self.partition
        if len(self._history):
            self._history[1:] = self._history[:-1]
            self._history[0] = spectrum
            np.multiply(self._later, self._history, out=self._products)
            self._tail = self._products.sum(axis=1)
        self._window[:p] = self._window[p:]
        self._window[p:] = 0.0
        self._fill = 0
