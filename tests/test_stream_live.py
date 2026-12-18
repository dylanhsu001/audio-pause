import numpy as np
import pytest
from apps.stream_transport import FS, FADE, Transport, METHODS,read_track
from pathlib import Path

X=.3*np.sin(2*np.pi*220*np.arange(12*FS)/FS)

@pytest.mark.parametrize("method",METHODS)
def test_basic(method):
    t=Transport(X)
    t.method=method
    t.seek(6)
    t.freeze()
    assert t.frozen
    y=t.read(12345)
    assert t.pos==6*FS and np.std(y)>.0001 and np.isfinite(y).all()
    t.playing=False
    assert not np.any(t.read(512)) and t.elapsed==12345
    t.playing=True
    t.freeze()
    y=t.read(4000)
    assert t.pos==6*FS+4000 and not t.voice
    np.testing.assert_allclose(y[FADE:],t.gain*X[6*FS+FADE:6*FS+4000])

def test_armed():
    t=Transport(X)
    t.playing=True
    t.seek(5.995)
    t.mark=6*FS
    t.read(512)
    assert t.mark is None and t.frozen and t.pos==6*FS
    t.seek(1)
    assert t.voice is None and t.pos==FS and t.mark is None

def test_quick():
    t=Transport(X)
    t.seek(2)
    t.freeze()
    t.read(100)
    t.freeze()
    t.read(700)
    assert t.pos==2*FS+700 and not t.voice
    t.freeze()
    t.freeze()
    assert np.isfinite(t.read(1024)).all()

def test_edges():
    t=Transport(X)
    with pytest.raises(ValueError):
        t.freeze()
    t.seek(12)
    t.freeze()
    t.read(3000)
    t.freeze()
    assert not np.any(t.read(3000)[FADE:])
    assert not t.playing
