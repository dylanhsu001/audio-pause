import pytest
pytest.importorskip("PyQt5")
import numpy as np
from apps.stream_scope import waveform_indices

@pytest.mark.parametrize("samples,width", [
    (11093752,934), (11093752,3840), (48000*3600,1920),
    (48000*12,934), (480,934), (1,934), (100,1)])
def test_waveform_indices(samples,width):
    ix=waveform_indices(samples,width)
    count=min(samples,width)
    assert ix.tolist()==[i*samples//count for i in range(count)]
    assert ix[0]==0 and ix[-1]<samples and np.all(np.diff(ix)>0)

def test_full_song_extrema():
    x=np.zeros(11093752,dtype=np.int8)
    ix=waveform_indices(len(x),934)
    x[ix[194]]=10
    x[-1]=-10
    assert np.maximum.reduceat(x,ix)[194]==10
    assert np.minimum.reduceat(x,ix)[-1]==-10
