"""Transport and synthesis. The audio worker owns this object exclusively."""
from dataclasses import asdict
from pathlib import Path
import math, time
import numpy as np
from scipy.signal import resample_poly
from apps.comfort import ControlledFreeze, Controls, comfort_freezer
from audio_pause.freeze import FREEZERS
from apps.stream_loop import WaveformLoop

FS=48000
FADE=1440
METHODS=("sine_noise","phase_vocoder","random_phase","waveform_loop")

def read_track(path):
    import soundfile as sf
    x,fs=sf.read(path,always_2d=True)
    x=x.mean(axis=1)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Empty or invalid track")
    if fs!=FS:
        g=math.gcd(FS,fs)
        x=resample_poly(x,FS//g,fs//g)
    return x

class Transport:
    def __init__(self,x):
        if x.ndim!=1 or not len(x):
            raise ValueError("Expected a nonempty mono track")
        self.x=x
        self.pos=0
        self.playing=False
        self.voice=None
        self.method=METHODS[0]
        self.preset="standard"
        self.transient="back"
        self.controls=Controls()
        self.mix=0.
        self.direction=0
        self.analysis_ms=0.
        self.mark=None
        self.level=0.
        self.gain=.32
        self.peak=0.
        self.last=np.zeros(2048)
        self.elapsed=0

    @property
    def frozen(self):
        return self.voice is not None and self.direction>=0

    def seek(self,seconds):
        self.pos=max(0,min(len(self.x),round(seconds*FS)))
        self.voice=None
        self.mix=self.direction=0
        self.elapsed=0
        self.mark=None
        self.level=0.

    def audition(self,seconds):
        target=min(len(self.x),round(seconds*FS))
        if target<=0:
            raise ValueError("Choose a target above 0 seconds.")
        self.seek(max(0,target-2*FS)/FS)
        self.mark=target
        self.playing=True

    def update(self,**kw):
        from dataclasses import replace
        self.controls=replace(self.controls,**kw)
        if isinstance(self.voice,ControlledFreeze):
            self.voice.set_controls(**kw)

    def make_voice(self):
        t=self.pos/FS
        if self.method=="sine_noise":
            return comfort_freezer(self.x,FS,t,seed=0,controls=self.controls,preset=self.preset,transient=self.transient)
        if self.method=="waveform_loop":
            return WaveformLoop(self.x,FS,t,seed=0)
        return FREEZERS[self.method](self.x,FS,t,seed=0,transient=bool(self.transient))

    def freeze(self):
        if self.voice is not None:
            self.direction=-1 if self.frozen else 1
        else:
            if not self.pos:
                raise ValueError("Play or seek past the start before freezing.")
            start=time.perf_counter()
            self.voice=self.make_voice()
            self.analysis_ms=(time.perf_counter()-start)*1000
            self.mix=0.
            self.direction=1
            self.elapsed=0
        self.mark=None
        self.playing=True

    def read(self,n):
        if not self.playing:
            return np.zeros(n)
        out=np.zeros(n)
        p=0
        while p<n:
            if not self.voice:
                if self.mark is not None and self.pos>=self.mark:
                    self.freeze()
                    continue
                k=min(n-p,len(self.x)-self.pos)
                if self.mark is not None:
                    k=min(k,self.mark-self.pos)
                out[p:p+k]=self.x[self.pos:self.pos+k]
                p+=k
                self.pos+=k
                if self.pos==len(self.x) and self.mark is None:
                    self.playing=False
                    break
            elif not self.direction:
                out[p:]=self.voice.render(n-p)
                self.elapsed+=n-p
                p=n
            else:
                rising=self.direction>0
                k=min(n-p,int(FADE-self.mix if rising else self.mix))
                if k:
                    u=(self.mix+self.direction*(np.arange(k)+.5))/FADE
                    start=self.pos+int(self.mix) if rising else self.pos
                    raw=np.zeros(k)
                    v=self.x[start:start+k]
                    raw[:len(v)]=v
                    a,b=self.voice.render_split(k)
                    if rising:
                        out[p:p+k]=raw*(1-u)+a*u+b*np.sin(u*np.pi/2) if self.voice.pause_fade=="linear" else raw*np.cos(u*np.pi/2)+(a+b)*np.sin(u*np.pi/2)
                    else:
                        out[p:p+k]=raw*np.cos(u*np.pi/2)+(a+b)*np.sin(u*np.pi/2)
                        self.pos=min(len(self.x),self.pos+k)
                    self.elapsed+=k
                    self.mix+=self.direction*k
                    p+=k
                if self.mix<=0 or self.mix>=FADE:
                    self.direction=0
                    if self.mix<=0:
                        self.voice=None
                        self.elapsed=0
        # Independent master volume, with short ramp and peak protection.
        out*=np.linspace(self.level,self.gain,n)
        self.level=self.gain
        self.peak=float(np.max(abs(out)))
        out=np.clip(out,-.99,.99)
        self.last=np.r_[self.last,out][-2048:]
        return out
