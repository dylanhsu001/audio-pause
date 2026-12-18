import numpy as np
import pytest
from apps.stream_transport import FS
from apps.stream_loop import WaveformLoop

def test_clean_sine_join():
    t=np.arange(FS*2)/FS
    x=.4*np.sin(2*np.pi*250*t)
    f=WaveformLoop(x,FS,1.)
    np.testing.assert_allclose(f.render(FS),x[FS:],atol=1e-10)

@pytest.mark.parametrize("n",[1,6,150,4500,FS])
def test_silence(n):
    assert not WaveformLoop(np.zeros(n),FS,n/FS).render(3400).any()

def test_causal_chunk_invariance():
    x=np.cos(2*np.pi*np.arange(FS*2)*280/FS)
    a=WaveformLoop(x,FS,1.)
    assert len(a.lags)>1
    target=a.render(FS)
    x[FS:]=7
    b=WaveformLoop(x,FS,1.)
    actual=np.concatenate([b.render(n) for n in (0,1,55,512,24000,FS-24568)])
    np.testing.assert_array_equal(actual,target)
    assert np.max(abs(actual))<=1.00001
