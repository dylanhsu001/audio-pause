"""Desktop player. Run python apps/stream.py."""
import sys,queue
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PyQt5 import QtWidgets as W, QtCore as Q, QtGui as G
from scipy.io import wavfile
import subprocess, tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from apps.stream_transport import FS,METHODS,read_track,Transport
from apps.stream_output import Worker
from apps.comfort import PRESETS,Controls

CLIPS=ROOT/'data'/'clips'
DEMO=CLIPS/'Strings-12s.wav'
VOCAL=CLIPS/'Vocal-7s.wav'

def demo_track(path):
    if path.is_file():
        return read_track(path)
    # Fresh clone: generated chord instead of tracked music.
    t=np.arange(12*FS)/FS
    return sum(.09*np.sin(2*np.pi*k*t) for k in (220,277.18,329.63,440))

def stamp(s):
    return f"{int(s//60):02d}:{s%60:06.3f}"

from apps.stream_scope import Scope

class Window(W.QWidget):
    finished=Q.pyqtSignal(object)
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Audio Pause 4B   /   ASAS 2026")
        self.resize(970,720)
        self.setStyleSheet("""
        QWidget {background:#242628;color:#e6e6e6;font:10pt 'Segoe UI'}
        QPushButton,QComboBox {background:#34373a;border:1px solid #4b4e51;border-radius:3px;padding:5px 10px}
        QPushButton:hover{background:#474b4e} QPushButton:disabled,QComboBox:disabled{color:#84888b}
        QPushButton#main{background:#ffba51;color:#191b1c;font-weight:bold}
        QLabel#title{font: bold 16pt 'Segoe UI';color:#ffffff}
        QLabel#state{color:#ffba51;font-weight:bold}
        QSlider::groove:horizontal{height:5px;background:#45484a;border-radius:2px}
        QSlider::sub-page:horizontal{background:#a3bfcc}
        QSlider::handle:horizontal{background:#f0f1f2;width:13px;margin:-5px 0;border-radius:6px}
        """)
        self.q=queue.Queue()
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.finished.connect(self.receive)
        self.frozen=False
        self.stats={}
        self.path=DEMO
        try:
            self.x=demo_track(DEMO)
        except Exception:
            self.x=np.zeros(12*FS)
        self.duration=len(self.x)/FS
        main=W.QVBoxLayout(self)
        main.setContentsMargins(18,12,18,12)
        main.setSpacing(8)
        def row():
            r=W.QHBoxLayout()
            main.addLayout(r)
            return r
        def button(r,title,fn):
            b=W.QPushButton(title)
            b.clicked.connect(lambda _:fn())
            r.addWidget(b)
            return b
        r=row()
        title=W.QLabel("Audio Pause")
        title.setObjectName("title")
        r.addWidget(title)
        self.state=W.QLabel("READY")
        self.state.setObjectName("state")
        r.addWidget(self.state)
        r.addStretch()
        self.open=button(r,"Open file",self.choose)
        self.vocal=button(r,"Vocal demo",self.vocal_demo)
        self.demo=button(r,"Strings demo" if DEMO.exists() else "Chord demo",self.auto)
        button(r,"Reconnect audio",self.reconnect)
        self.export=button(r,"Export 5 s",self.save)
        r=row()
        self.name=W.QLabel(DEMO.name if DEMO.exists() else "Synthetic chord")
        r.addWidget(self.name)
        r.addStretch()
        self.time=W.QLabel()
        self.time.setFont(G.QFont("Consolas",11))
        r.addWidget(self.time)
        r.addSpacing(14)
        r.addWidget(W.QLabel("Waveform"))
        button(r,"−",lambda:self.scope.zoom(.5))
        button(r,"+",lambda:self.scope.zoom(2))
        button(r,"Fit",lambda:self.scope.zoom(0))
        self.scope=Scope(self)
        self.scope.load(self.x)
        main.addWidget(self.scope,1)
        self.seek=W.QSlider(Q.Qt.Horizontal)
        self.seek.setRange(0,100000)
        self.seek.sliderReleased.connect(lambda:self.send('seek',self.duration*self.seek.value()/100000))
        self.seek.actionTriggered.connect(lambda _: Q.QTimer.singleShot(0,self.scrub) if not self.seek.isSliderDown() else None)
        main.addWidget(self.seek)
        r=row()
        button(r,"−5 s",lambda:self.send("jump",-5))
        self.play=button(r,"Play",lambda:self.send("play"))
        self.freeze=button(r,"Freeze",lambda:self.send("freeze"))
        self.freeze.setObjectName("main")
        button(r,"Stop",lambda:self.send("stop"))
        button(r,"+5 s",lambda:self.send("jump",5))
        r.addStretch()
        r.addSpacing(10)
        r.addWidget(W.QLabel("Volume"))
        self.volume=W.QSlider(Q.Qt.Horizontal)
        self.volume.setRange(0,100)
        self.volume.setValue(32)
        self.volume.setFixedWidth(150)
        self.volume.valueChanged.connect(lambda v:self.send('gain',v/100))
        r.addWidget(self.volume)
        self.meter=W.QLabel()
        r.addWidget(self.meter)
        r=row()
        r.addWidget(W.QLabel("Target (s)"))
        self.target=W.QDoubleSpinBox()
        self.target.setLocale(Q.QLocale.c())
        self.target.setDecimals(3)
        self.target.setMaximum(self.duration)
        self.target.setSingleStep(.01)
        self.target.setMinimumWidth(116)
        self.target.setValue(6)
        self.target.setStyleSheet("font:12pt Consolas; padding:3px; background:#141617")
        r.addWidget(self.target)
        button(r,"Use position",lambda:self.target.setValue(self.stats.get('pos',0)/FS))
        button(r,"Go",lambda:self.send("seek",self.target.value()))
        button(r,"Freeze at target",self.audition)
        r.addStretch()
        self.notes=button(r,"Transcribe target",self.transcribe)
        self.notes.setToolTip("Run the team transcription tool at Target (s). Use position copies the playhead.")
        r=row()
        self.boxes=[]
        for key,label,names,values in [('method','Method',['Sine + Noise','Phase Vocoder','Random Phase','Waveform Loop'],METHODS),
                ('preset','Preset',['Standard','Vocal','Soft','Bow','Vivaldi · Low 2','Vivaldi · Bow 4'],list(PRESETS)),
                ('transient','Transient',['Back','Split','Off'],['back','split',False])]:
            r.addWidget(W.QLabel(label))
            b=W.QComboBox()
            b.addItems(names)
            b.currentIndexChanged.connect(lambda i,k=key,v=values:self.send(k,v[i]))
            r.addWidget(b,1)
            self.boxes.append(b)
        self.method,self.preset,self.trans=self.boxes
        self.method.currentIndexChanged.connect(self.method_changed)
        grid=W.QGridLayout()
        grid.setHorizontalSpacing(12)
        main.addLayout(grid)
        self.sliders={}
        self.defaults={}
        for i,(key,label,lo,hi,v,scale,unit) in enumerate([
            ('sine','Sine level',0,150,100,100,'%'),('noise','Noise level',0,150,100,100,'%'),
            ('sine_decay','Sine decay',0,30,0,1,' dB/s'),('noise_decay','Noise decay',0,30,0,1,' dB/s'),
            ('pitch','Pitch',-12,12,0,1,' st'),('drift','Pitch drift',0,10,2,1,' cent'),
            ('am','Level motion',0,40,10,10,' dB')]):
            s=W.QSlider(Q.Qt.Horizontal)
            s.setRange(lo,hi)
            s.setValue(v)
            value=W.QLabel()
            fmt=lambda n,sc=scale,u=unit:f"{n if u=='%' else n/sc:g}{u}"
            value.setText(fmt(v))
            value.setMinimumWidth(73)
            s.valueChanged.connect(lambda n,k=key,sc=scale,l=value,fmt=fmt:(l.setText(fmt(n)),self.send('controls',{k:n/sc})))
            self.sliders[key]=s,scale
            self.defaults[key]=v
            col=(i%2)*3
            for j,item in enumerate([W.QLabel(label),s,value]):
                grid.addWidget(item,i//2,col+j)
        reset=W.QPushButton("Reset controls")
        reset.clicked.connect(self.reset)
        grid.addWidget(reset,3,3,1,3)
        self.details=W.QLabel()
        main.addWidget(self.details)
        self.note=W.QLabel("Open a file or try a demo. Pause mutes playback. Freeze sustains the sound.")
        self.sliders['drift'][0].setToolTip("Slow pitch variation. 100 cents = one semitone. Set to 0 to disable.")
        self.sliders['am'][0].setToolTip("Slow variation in the level of each partial. Set to 0 to disable.")
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color:#b2b8bc")
        main.addWidget(self.note)
        self.thread=Q.QThread()
        self.worker=Worker(self.q,self.x)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.start)
        self.worker.info.connect(self.refresh)
        self.worker.error.connect(self.note.setText)
        self.thread.finished.connect(self.worker.deleteLater)
        self.thread.start()
    def event(self,e):
        if e.type()==Q.QEvent.WindowDeactivate:
            for slider in self.findChildren(W.QSlider):
                if slider.isSliderDown():
                    slider.setSliderDown(False)
        return super().event(e)
    def reconnect(self):
        self.note.setText("Reopening the default audio output. Your settings are preserved.")
        Q.QMetaObject.invokeMethod(self.worker,"start",Q.Qt.QueuedConnection)
    def audition(self):
        self.target.interpretText()
        self.send("audition",self.target.value())
        self.note.setText("Playing up to the target. Stop to change presets, then click Freeze at target again.")
    def send(self,key,val=None):
        self.q.put((key,val))
    def scrub(self):
        if not self.seek.isSliderDown():
            self.send("seek",self.duration*self.seek.value()/100000)
    def reset(self):
        for key,(s,_) in self.sliders.items():
            s.setValue(self.defaults[key])
    def method_changed(self):
        self.note.setText("Waveform Loop uses the original mix. Only Volume applies." if self.method.currentIndex()==3 else
                          "Sine + Noise controls active." if not self.method.currentIndex() else
                          "Comparison mode. Select Sine + Noise to enable the synthesis sliders.")
        if self.method.currentIndex() and self.trans.currentIndex()==1:
            self.trans.setCurrentIndex(0)
        self.trans.model().item(1).setEnabled(not self.method.currentIndex())
    def vocal_demo(self):
        path=VOCAL
        if not path.is_file():
            self.note.setText("Add Vocal-7s.wav locally to data/clips or use Open file and select Vocal with Noise 35%.")
            return
        try:
            self.loaded(path,read_track(path))
        except Exception as exc:
            self.note.setText(str(exc))
            return
        self.reset()
        self.method.setCurrentIndex(0)
        self.preset.setCurrentIndex(1)
        self.trans.setCurrentIndex(2)
        self.sliders["noise"][0].setValue(35)
        self.target.setValue(4)
        self.send("audition",4.)
        self.note.setText("Vocal B  /  Noise 35%  /  Clip 4.000 s = original 18.987 s. Resume to continue.")
    def auto(self):
        try:
            self.loaded(DEMO,demo_track(DEMO))
        except Exception as exc:
            self.note.setText(str(exc))
            return
        self.reset()
        self.method.setCurrentIndex(0)
        self.preset.setCurrentIndex(5)
        self.trans.setCurrentIndex(0)
        self.send("demo")
        self.note.setText("Demo starts at 3 s and freezes at 6 s. Click Resume to continue.")
    def loaded(self,path,x):
        self.x,self.path=x,path
        self.name.setText(path.name[:52] if path.exists() else "Synthetic chord")
        self.duration=len(x)/FS
        self.target.setMaximum(np.floor(1000*self.duration)/1000)
        self.target.setValue(min(6,self.duration))
        self.scope.load(x)
        self.send("load",x)
        if path!=DEMO and self.preset.currentIndex()>3:
            self.preset.setCurrentIndex(0)
    def choose(self):
        path,_=W.QFileDialog.getOpenFileName(self,"Open file","","Audio (*.wav *.mp3)")
        if path:
            self.task(lambda:(Path(path),read_track(path)))
    def transcribe(self):
        path=self.path
        t=self.target.value()
        if not path.is_file() or not 0<t<self.duration:
            self.note.setText("Open a local track and select a target inside the track.")
            return
        def run():
            base=ROOT/"outputs"
            base.mkdir(exist_ok=True)
            out=Path(tempfile.mkdtemp(prefix="notes_",dir=base))
            cmd=[sys.executable,str(ROOT/"apps"/"transcribe.py"),str(path.resolve()),
                 "--t0",str(t),"--out",str(out),"--name","target"]
            result=subprocess.run(cmd,capture_output=True,timeout=120)
            (out/"run.log").write_bytes(result.stdout+result.stderr)
            if result.returncode:
                raise RuntimeError(f"Transcription failed. See outputs/{out.name}/run.log")
            return f"Target {t:.3f} s: keyboard, notes and audio in outputs/{out.name}"
        self.task(run)

    def task(self,fn):
        self.note.setText("Working...")
        for b in [self.open,self.demo,self.vocal,self.export,self.notes]:
            b.setEnabled(False)
        def work():
            try:
                msg=fn()
            except Exception as e:
                msg=str(e)
            self.finished.emit(msg)
        self.pool.submit(work)
    def receive(self,msg):
        for b in [self.open,self.demo,self.vocal,self.export,self.notes]:
            b.setEnabled(True)
        if isinstance(msg,tuple):
            self.loaded(*msg)
            msg="Track loaded. Select a preset and press Play or enter a target time." 
        self.note.setText(msg)
    def save(self):
        if not self.frozen:
            self.note.setText("Freeze first, then export a new 5-second WAV.")
            return
        t=Transport(self.x)
        t.pos=self.stats['pos']
        t.method=METHODS[self.method.currentIndex()]
        t.preset=list(PRESETS)[self.preset.currentIndex()]
        t.transient=['back','split',False][self.trans.currentIndex()]
        t.controls=Controls(**{k:s.value()/sc for k,(s,sc) in self.sliders.items()})
        (ROOT/"outputs").mkdir(exist_ok=True)
        path,_=W.QFileDialog.getSaveFileName(self,"Save freeze",str(ROOT/"outputs"/"Freeze.wav"),"WAV (*.wav)")
        if path:
            def render():
                y=t.make_voice().render(5*FS)
                y*=min(1.,.98/max(1e-12,abs(y).max()))
                y[:480]*=np.linspace(0,1,480)
                y[-480:]*=np.linspace(1,0,480)
                wavfile.write(path,FS,np.rint(y*32767).astype(np.int16))
                return "Saved "+path
            self.task(render)
    def refresh(self,d):
        if d["freeze"] and not self.frozen:
            self.note.setText("Resume returns to the track. Stop unlocks preset selection and keeps your target time.")
        self.stats=d
        self.frozen=d['freeze']
        self.play.setText('Pause' if d['play'] else 'Play')
        self.freeze.setText('Resume' if self.frozen else 'Freeze')
        self.state.setText(('FROZEN' if d['play'] else 'HOLD') if self.frozen else 'AUTO' if d['armed'] else 'PLAYING' if d['play'] else 'READY')
        self.time.setText(stamp(d['pos']/FS)+"  /  "+stamp(self.duration))
        self.scope.follow(d['pos']/len(self.x))
        if not self.seek.isSliderDown():
            self.seek.setValue(round(self.scope.pos*100000))
        mag=abs(np.fft.rfft(d['signal']*np.hanning(2048)))/512
        idx=np.geomspace(2,768,85).astype(int)
        self.scope.bars=np.clip((20*np.log10(np.maximum(np.maximum.reduceat(mag[:768],idx[:-1]),1e-6))+78)/78,0,1)

        sn=self.method.currentIndex()==0
        self.method.setEnabled(not d['method'])
        self.preset.setEnabled(sn and not d['method'])
        self.trans.setEnabled(not d['method'] and self.method.currentIndex()!=3)
        for s,_ in self.sliders.values():
            s.setEnabled(sn)
        self.meter.setText("PEAK" if d["peak"]>=.99 else "     ")
        self.details.setText(("Analysis end %.3f s   ·   Partials %s   ·   Analysis %.1f ms   ·   Held %.1f s"%
            (d['analysis'],d['partials'] if d['partials'] is not None else '—',d['ms'],d['elapsed']/FS)
            if d['method'] else "48 kHz   ·   Mono   ·   Select a method and preset before freezing") + f"   ·   Underruns {d['drops']}")
    def closeEvent(self,event):
        self.pool.shutdown(wait=True)
        if self.thread.isRunning():
            Q.QMetaObject.invokeMethod(self.worker,"shutdown",Q.Qt.QueuedConnection)
            self.thread.wait()
        event.accept()

if __name__=='__main__':
    app=W.QApplication(sys.argv)
    window=Window()
    window.show()
    sys.exit(app.exec_())
