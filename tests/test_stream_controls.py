import numpy as np
import pytest
from apps.comfort import ControlledFreeze,Controls,PRESETS
from apps.comfort import ComfortBase as SineNoiseFreezer

FS=48000
T=np.arange(FS)/FS
X=.3*np.cos(2*np.pi*440*T)+.02*np.random.default_rng(3).normal(size=FS)
def make(**kw):
    return ControlledFreeze(X,FS,1.,seed=0,**kw)

@pytest.mark.parametrize("preset",list(PRESETS))
def test_phase1_parity(preset):
    a=make(preset=preset).render(5000)
    b=SineNoiseFreezer(X,FS,1.,seed=0,**PRESETS[preset]).render(5000)
    np.testing.assert_allclose(a,b,atol=1e-9)

@pytest.mark.parametrize("pitch,expected",[(12,880),(-12,220),(0,440)])
def test_pitch(pitch,expected):
    f=make(controls=Controls(noise=0,am=0,drift=0,pitch=pitch))
    y=f.render(FS)
    assert np.argmax(abs(np.fft.rfft(y)))==expected

def test_dynamic():
    a,b=[make(preset="vivaldi_bow4") for _ in range(2)]
    for opts in [dict(pitch=7,sine=.6),dict(am=2,drift=3,noise_decay=5),
                 dict(sine_decay=9,noise=.3,pitch=-5),dict(pitch=0,noise_decay=0)]:
        for obj in a,b:
            obj.set_controls(**opts)
        np.testing.assert_allclose(a.render(3550),np.r_[b.render(16),b.render(573),b.render(2961)],atol=1e-9)

def test_rates():
    a=make(controls=Controls(sine_decay=6,noise_decay=12))
    b=make()
    for y,x,rate in zip(a.render_split(FS),b.render_split(FS),(6,12)):
        np.testing.assert_allclose(y,x*10**(-T*rate/20),atol=1e-9)
    a.set_controls(noise_decay=0)
    a.render(1500)
    before=a._loss[1]
    a.render(300)
    assert a._loss[1]==before

def test_ramp_and_transition():
    f=make()
    f.render(101)
    f.set_controls(sine=0)
    a,b=f.render_split(1800)
    assert np.max(abs(a[1200:]))==0 and np.std(b)>0
    f=ControlledFreeze(.3*np.sin(2*np.pi*440*T),FS,1.,controls=Controls(am=0,drift=0,noise=0))
    first=f.render(1391)
    f.set_controls(pitch=12)
    second=f.render(4200)
    assert np.max(abs(np.diff(np.r_[first,second])))<.036
    assert abs(f.ramps['pitch'].value-12)<1e-10

def test_anti_fold():
    x=.3*np.cos(2*np.pi*16000*T)
    f=ControlledFreeze(x,FS,1.,controls=Controls(noise=0,pitch=12))
    assert np.std(f.render(4000))<1e-5

def test_invalid():
    f=make()
    with pytest.raises(ValueError):
        f.set_controls(sine=0,pitch=13)
    assert f.controls==Controls()
    assert not f.render(0).size

def test_silence():
    f=ControlledFreeze(np.zeros(FS),FS,.5)
    f.set_controls(pitch=12,drift=20)
    assert not np.any(f.render(FS//5))
