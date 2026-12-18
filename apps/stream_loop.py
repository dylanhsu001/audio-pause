"""Causal waveform sustain. No pitch estimation or vocal separation."""
import numpy as np
from audio_pause.freeze import Freezer

class WaveformLoop(Freezer):
    name = "waveform_loop"
    pause_fade = "linear"

    def __init__(self, x, fs, t0, seed=0):
        super().__init__(x, fs, t0)
        end = round(fs*t0)
        m = min(round(.015*fs), end//3)
        self.rng = np.random.default_rng(seed)
        self.offset = 0
        self.current = 0
        if m < 2:
            self.pieces = [np.zeros(1)]
            self.lags = [1]
        else:
            # Find earlier 15 ms windows matching the last 15 ms in shape AND energy.
            hi = min(round(.095*fs), end-m)
            lo = min(round(.040*fs), hi)
            data = np.asarray(x[end-hi-m:end],dtype=float)
            ref = data[-m:]
            power = np.cumsum(np.r_[0.,data*data])
            energy = (power[m:]-power[:-m])[::-1]
            score = 2*np.correlate(data,ref,mode="valid")[::-1]/np.maximum(energy+ref@ref,1e-16)
            score[:lo] = -np.inf
            self.lags = []
            best = score.max()
            # Keep up to three distinct high-quality joins to reduce regular buzzing.
            for _ in range(3):
                k = int(score.argmax())
                if score[k] < best-.10 or (self.lags and score[k]<.45):
                    break
                self.lags.append(k)
                gap = max(1,round(.003*fs))
                score[max(0,k-gap):k+gap+1] = -np.inf
            fade = .5-.5*np.cos(np.linspace(0,np.pi,m))
            self.pieces = []
            for k in self.lags:
                # Every piece starts with the same reference fading into
                # its own earlier window. End just before the reference.
                mix = (1-fade)*ref + fade*data[-k-m:-k]
                self.pieces.append(np.r_[mix, data[-k:-m]])
            # Skip the first overlap to continue immediately after t0.
            self.offset = m

    def render(self,n_samples):
        if n_samples < 0:
            raise ValueError("Negative length")
        if len(self.pieces)==1:
            v=self.pieces[0]
            out=v[(np.arange(n_samples,dtype=np.int64)+self.offset)%len(v)]
            self.offset=(self.offset+n_samples)%len(v)
            return out
        out=np.empty(n_samples)
        p=0
        while p<n_samples:
            v=self.pieces[self.current]
            count=min(n_samples-p,len(v)-self.offset)
            out[p:p+count]=v[self.offset:self.offset+count]
            self.offset+=count
            p+=count
            if self.offset==len(v):
                self.current=int(self.rng.integers(len(self.pieces)))
                self.offset=0
        return out
