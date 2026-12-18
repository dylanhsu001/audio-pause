import pytest
pytest.importorskip("PyQt5")
import queue
import numpy as np
from apps.stream_transport import Transport, FS
from apps.stream_output import Worker
from apps.comfort import ControlledFreeze

x=.1*np.sin(np.arange(FS*8)*2*np.pi*220/FS)

@pytest.mark.parametrize("sec",[.101, 3.987, 8.])
def test_exact(sec):
    t=Transport(x)
    t.preset="vocal"
    t.transient=False
    t.audition(sec)
    assert t.pos==max(0,round(sec*FS)-2*FS)
    for _ in range(194):
        assert np.isfinite(t.read(512)).all()
    assert t.frozen and t.pos==round(sec*FS)
    t.freeze()
    t.read(2048)
    assert t.voice is None

def test_jump():
    w=Worker(queue.Queue(),x)
    w.command("jump",5)
    assert w.t.pos==5*FS
    w.command("freeze",None)
    w.command("jump",5)
    assert w.t.pos==len(x) and not w.t.frozen
    for _ in range(2):
        w.command("jump",-5)
    assert w.t.pos==0
    with pytest.raises(ValueError):
        w.t.audition(0)

def test_vocal_dynamic():
    f=ControlledFreeze(x,FS,4,preset="vocal",seed=0)
    assert f.tone_window==3072
    f.set_controls(pitch=12,noise=0)
    y=f.render(FS)
    assert np.argmax(abs(np.fft.rfft(y)))==440
