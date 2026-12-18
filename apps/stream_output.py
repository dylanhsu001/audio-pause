"""PyQt5 audio worker. GUI enqueues messages. Only this thread writes audio."""
from queue import Empty
import numpy as np
from PyQt5 import QtCore as Q, QtMultimedia as M
from dataclasses import asdict
from apps.stream_transport import FS,Transport
from apps.comfort import ControlledFreeze

class Worker(Q.QObject):
    info=Q.pyqtSignal(object)
    error=Q.pyqtSignal(str)
    def __init__(self,queue,x):
        super().__init__()
        self.q=queue
        self.t=Transport(x)
        self.out=None
        self.pending=b""
        self.count=0
        self.blocks=self.underruns=0
        self.had_error=False

    @Q.pyqtSlot()
    def start(self):
        if hasattr(self,'timer'):
            self.timer.stop()
            self.timer.deleteLater()
        if self.out:
            self.out.stop()
            self.out.deleteLater()
            self.out=None
        self.pending=b""
        self.t.level=0.
        fmt=M.QAudioFormat()
        fmt.setCodec("audio/pcm")
        fmt.setChannelCount(2)
        fmt.setSampleRate(FS)
        fmt.setSampleType(fmt.SignedInt)
        fmt.setSampleSize(16)
        fmt.setByteOrder(fmt.LittleEndian)
        d=M.QAudioDeviceInfo.defaultOutputDevice()
        if not d.isFormatSupported(fmt):
            self.error.emit("Select a 48 kHz / 16-bit stereo device and click Reconnect audio.")
            return
        self.out=M.QAudioOutput(d,fmt,self)
        self.out.setBufferSize(24576)
        import os
        if os.environ.get('AUDIOPAUSE_SILENT_TEST')=='1':
            self.out.setVolume(0.)
        self.io=self.out.start()
        if self.io is None or self.out.error()!=M.QAudio.NoError:
            self.error.emit("Check the Windows output device and click Reconnect audio.")
            return
        self.timer=Q.QTimer(self)
        self.timer.setTimerType(Q.Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.start(5)
        self.tick()

    @Q.pyqtSlot()
    def shutdown(self):
        if hasattr(self,'timer'):
            self.timer.stop()
        if self.out:
            self.out.stop()
        Q.QThread.currentThread().quit()

    def command(self,key,value):
        t=self.t
        if key=='load':
            new=Transport(value)
            new.gain=t.gain
            new.controls=t.controls
            new.method,new.preset,new.transient=t.method,t.preset,t.transient
            self.t=new
        elif key=='play':
            if t.pos>=len(t.x) and t.voice is None:
                t.seek(0)
            t.playing=not t.playing
        elif key=='seek':
            t.seek(value)
        elif key=='jump':
            t.seek(t.pos/FS+value)
        elif key=='audition':
            t.audition(value)
        elif key=='stop':
            t.playing=False
            t.seek(0)
        elif key=='freeze':
            t.freeze()
        elif key=='demo':
            t.seek(3)
            t.mark=6*FS
            t.playing=True
        elif key=='controls':
            t.update(**value)
        elif key in ('method','preset','transient','gain'):
            setattr(t,key,value)

    @Q.pyqtSlot()
    def tick(self):
        try:
            while True:
                try:
                    cmd=self.q.get_nowait()
                except Empty:
                    break
                self.command(*cmd)
            t=self.t
            err=self.out.error()
            if err==M.QAudio.UnderrunError:
                if not self.had_error and self.blocks:
                    self.underruns+=1
                self.had_error=True
            elif err!=M.QAudio.NoError:
                self.timer.stop()
                self.error.emit("Output lost. Click Reconnect audio.")
                return
            else:
                self.had_error=False
            for _ in range(10):
                if not self.pending:
                    if self.out.bytesFree()<2048:
                        break
                    y=t.read(512)
                    self.pending=np.repeat(np.rint(32767*y).astype('<i2'),2).tobytes()
                    self.blocks+=1
                n=self.io.write(self.pending)
                if n<0:
                    raise IOError("Audio write failed")
                self.pending=self.pending[n:]
                if not n:
                    break
            self.count+=1
            if self.count%9==1:
                f=t.voice
                self.info.emit(dict(pos=t.pos,play=t.playing,freeze=t.frozen,armed=t.mark is not None,
                    method=f.name if f else '',ms=t.analysis_ms,elapsed=t.elapsed,peak=t.peak,
                    partials=len(f.state.sine_freqs) if isinstance(f,ControlledFreeze) else None,
                    analysis=f.steady.t if f else None,signal=t.last.copy() if t.playing else np.zeros(2048),
                    blocks=self.blocks,drops=self.underruns,processed=self.out.processedUSecs()))
        except Exception as exc:
            self.t.playing=False
            self.t.mark=None
            self.error.emit(str(exc))
