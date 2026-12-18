"""Opt-in model edits for listening experiments. No note identification."""
import numpy as np


def shape_partials(state, spread=0., partial_trim=None, beat_control=False):
    if not np.isfinite(spread) or not 0 <= spread <= 1:
        raise ValueError("spread must be between 0 and 1")
    f, a = state.sine_freqs, state.sine_amps
    log = {}
    if partial_trim is not None:
        hz, delta = partial_trim
        if not (0 < hz < state.fs/2 and -60 <= delta <= 0):
            raise ValueError("Expected (frequency in Hz, trim in [-60,0] dB)")
        if len(f):
            k = int(np.argmin(abs(f-hz)))
            if abs(f[k]-hz) <= 3:
                a[k] *= 10**(delta/20)
                log["trim"] = (float(f[k]), delta)
    diffuse = np.full(len(a), spread, dtype=float)
    if beat_control and len(a)>1:
        # For a two-tone power cross term, rank by its share of mean tonal power.
        # Limit to one conspicuous high-frequency pair. Thresholds are experimental.
        i,j = np.triu_indices(len(a),1)
        gap = abs(f[i]-f[j])
        score = 2*a[i]*a[j]/max(float(a@a),1e-30)
        eligible = (np.minimum(f[i],f[j])>=1000)&(gap>=18)&(gap<=40)&(score>=.08)
        if eligible.any():
            r = int(np.argmax(np.where(eligible,score,-1)))
            u,v = i[r],j[r]
            k = u if a[u]>a[v] else v
            diffuse[k] = 1.-(1.-spread)*.1
            log["pair"] = (float(f[u]),float(f[v]),float(score[r]),float(f[k]))
    if not diffuse.any():
        return log
    n = state.n_fft
    grid = np.arange(len(state.noise_env))*state.fs/n
    psd = state.noise_env**2
    for k in np.flatnonzero(diffuse):
        kernel = np.exp(-.5*((grid-f[k])/12.)**2)
        kernel[[0,-1]]=0.
        if kernel.sum() == 0:
            diffuse[k]=0.
            continue
        psd += (diffuse[k]*a[k]**2*n/4)*(kernel/kernel.sum())
    state.noise_env=np.sqrt(psd)
    state.sine_amps=a*np.sqrt(1.-diffuse)
    return log
