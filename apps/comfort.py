"""Phase 2. Block-driven synthesis with continuous gain, decay, modulation and pitch."""
from dataclasses import dataclass, replace, fields
import numpy as np
from audio_pause.freeze import SineNoiseFreezer, _FrameFreezer

# Piece-specific trims belong only to these two audition presets.
PRESETS = {
    "standard": {},
    "vocal": dict(n_fft=3072,n_frames=3,vocal_band=True),
    "soft": dict(spread=.15),
    "bow": dict(spread=.25),
    "vivaldi_low2": dict(partial_trim=(234.56,-6.)),
    "vivaldi_bow4": dict(spread=.25, partial_trim=(234.56,-6.)),
}

@dataclass(frozen=True)
class Controls:
    sine: float = 1.
    noise: float = 1.
    pitch: float = 0.          # semitones
    sine_decay: float = 0.     # dB per second, 0 holds current level
    noise_decay: float = 0.
    drift: float = 2.          # cents
    am: float = 1.             # dB

    def __post_init__(self):
        for key,lo,hi in (("sine",0,2),("noise",0,2),("pitch",-12,12),
                          ("sine_decay",0,120),("noise_decay",0,120),
                          ("drift",0,20),("am",0,6)):
            if not lo <= getattr(self,key) <= hi:
                raise ValueError(f"{key} outside [{lo}, {hi}]")

class _Ramp:
    def __init__(self,v):
        self.value=self.goal=v
        self.left=0

    def set(self,v,n):
        if v!=self.goal:
            self.goal=v
            self.left=n

    def read(self,n):
        k=min(n,self.left)
        a=np.full(n,self.goal,dtype=float)
        if k:
            step=(self.goal-self.value)/self.left
            a[:k]=self.value+step*np.arange(k)
            self.left-=k
            self.value=self.value+k*step if self.left else self.goal
        return a

from audio_pause.freeze import analyze
from audio_pause.transient import SteadyPoint
from audio_pause.sinusoidal import Lfo
from apps.comfort_texture import shape_partials


class ComfortBase(SineNoiseFreezer):
    """Apply the listening adjustments locally without changing pitch_freezer."""
    def __init__(self,x,fs,t0,*,spread=0.,partial_trim=None,vocal_band=False,
                 beat_control=False,transient="back",n_fft=4096,seed=None,**kw):
        self.tone_window=n_fft
        self._shape=(spread,partial_trim,beat_control)
        self._vocal_band=vocal_band
        self._split=transient=="split"
        self._seed=seed
        super().__init__(x,fs,t0,n_fft=n_fft,transient=transient,seed=seed,**kw)

    def _analysis_point(self,*args):
        result=super()._analysis_point(*args)
        if self.t0-self.steady.t>.120000001:
            self.steady=SteadyPoint(self.t0,args[3],None,False)
            return round(self.t0*self.fs),args[3]
        return result

    def _start(self,n_fft,overlap):
        # After analysis, before the shared base builds its synthesis buffers.
        if self._split and self.steady.moved and self.steady.onset is not None:
            available=int((self.t0-self.steady.onset-.005)*self.fs/1.25)
            if 1024<=available<self.tone_window:
                self.tone_window=4*(available//4)
                now=analyze(self.x,self.fs,self.t0,n_fft=self.tone_window,n_syn=n_fft,n_frames=2)
                now.noise_env=self.state.noise_env
                self.state=now
        s=self.state
        if self._vocal_band:
            keep=s.sine_freqs<min(18000.,.465*self.fs)
            s.sine_freqs=s.sine_freqs[keep]
            s.sine_amps=s.sine_amps[keep]
            s.sine_phases=s.sine_phases[keep]
        if self._vocal_band or self._split:
            rng=np.random.default_rng(None if self._seed is None else [self._seed,1])
            self._drift_lfo=Lfo.random(rng,(),3.)
            self._am_lfo=Lfo.random(rng,(len(s.sine_freqs),),3.)
        self.texture_log=shape_partials(s,*self._shape)
        super()._start(n_fft,overlap)


class ControlledFreeze(ComfortBase):
    """Call set_controls between blocks on the rendering thread. No device I/O."""
    def __init__(self,x,fs,t0,*,preset="standard",controls=None,smooth_ms=25.,**kw):
        if preset not in PRESETS or not 1<=smooth_ms<=250:
            raise ValueError("Unknown preset or invalid transition duration")
        self.controls=controls if controls is not None else Controls()
        self.ramps={f.name:_Ramp(getattr(self.controls,f.name)) for f in fields(Controls)}
        self._smooth=max(1,round(fs*smooth_ms/1000))
        self._loss=np.zeros(2)
        self._clock=0.
        self._grid=None
        self._pitch_at_hop=self.controls.pitch
        if {"sine_gain","noise_gain","drift_cents","am_db"} & kw.keys():
            raise ValueError("Pass a Controls instance for adjustable parameters")
        super().__init__(x,fs,t0,**{**PRESETS[preset],**kw})
        self.preset=preset
        self._grid=np.arange(len(self._mag))
        if self.controls.pitch:
            self._reset()

    def set_controls(self,**changes):
        updated=replace(self.controls,**changes)
        for k in changes:
            self.ramps[k].set(getattr(updated,k),self._smooth)
        self.controls=updated

    def _next_frame(self):
        if self._grid is None or not self._pitch_at_hop:
            return super()._next_frame()
        # Pitch the noise envelope too, including the textured wings around each tone.
        ratio=2**(self._pitch_at_hop/12)
        mag=np.sqrt(np.interp(self._grid/ratio,self._grid,self._mag**2,right=0.)/ratio)
        phase=self._rng.uniform(0.,2*np.pi,len(mag))
        phase[0]=phase[-1]=0.
        return np.fft.irfft(mag*np.exp(1j*phase),n=self.n_fft)*self.window

    def _block(self,n):
        r={k:v.read(n) for k,v in self.ramps.items()}
        t=(self._n+np.arange(n))/self.fs
        edge=np.r_[t,t[-1]+1/self.fs]
        lfo=self._drift_lfo
        integral=lfo.integral(edge)-lfo.value(np.zeros(1))[0]*.5*(1-np.exp(-edge/.5))
        dt=2**(r["pitch"]/12)*(1/self.fs+np.log(2)/1200*r["drift"]*np.diff(integral))
        clock=self._clock+np.r_[0.,np.cumsum(dt)]
        self._clock=clock[-1]
        state=self.state
        freq=state.sine_freqs[:,None]
        phases=state.sine_phases[:,None]+2*np.pi*freq*clock[None,:-1]
        u=np.clip(t/.5,0.,1.)
        depth=r["am"]*u*u*(3.-2.*u)
        amp=state.sine_amps[:,None]
        if np.any(depth):
            am=self._am_lfo.value(t)
            amp=amp*10**(am*depth/20)*np.exp(-.25*(depth*np.log(10)/10)**2)
        # Fade out partials approaching Nyquist instead of folding them back.
        if len(freq) and freq.max()*np.max(dt)>.47:
            amp=amp*np.clip((.5-freq*dt)/.03,0.,1.)
        tone=np.sum(amp*np.cos(phases),axis=0)
        pieces=[]
        pos=0
        while pos<n:
            if not len(self._fifo):
                self._pitch_at_hop=r["pitch"][pos]
            m=min(n-pos,len(self._fifo) or self.hop)
            pieces.append(_FrameFreezer.render(self,m))
            pos+=m
        noise=np.concatenate(pieces)
        self._n+=n
        loss=self._loss[:,None]+np.cumsum(np.column_stack((np.zeros(2),
            np.stack((r["sine_decay"],r["noise_decay"]))/self.fs)),axis=1)
        self._loss=np.minimum(300.,loss[:,-1])
        gain=10**(-np.minimum(300.,loss[:,:-1])/20)
        return tone*gain[0]*r["sine"],noise*gain[1]*r["noise"]

    def render_split(self,n_samples):
        if n_samples<0:
            raise ValueError("Negative length")
        if not n_samples:
            return np.empty(0),np.empty(0)
        if n_samples<=1024:
            return self._block(n_samples)
        ab=[self._block(min(1024,n_samples-k)) for k in range(0,n_samples,1024)]
        return tuple(np.concatenate(ch) for ch in zip(*ab))

def comfort_freezer(x,fs,t0,*,preset="standard",controls=None,transient="back",seed=0):
    """Team interface. Standard by default, pass preset="vocal" for vocals."""
    return ControlledFreeze(x,fs,t0,preset=preset,controls=controls,transient=transient,seed=seed)
