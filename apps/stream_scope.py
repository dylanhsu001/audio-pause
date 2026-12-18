"""Peak envelope of the source and a separate rolling output spectrum."""
import numpy as np
from PyQt5 import QtCore as Q, QtWidgets as W, QtGui as G
from apps.stream_transport import FS

def waveform_indices(samples, width):
    """Map each display column to the first sample in its nonempty bin."""
    columns = min(samples, width)
    # NumPy 1.x on Windows defaults to int32. Widen BEFORE multiplying.
    return np.arange(columns, dtype=np.int64) * samples // columns

class Scope(W.QWidget):
    def __init__(self,owner):
        super().__init__()
        self.o=owner
        self.pos=0
        self.bars=np.zeros(84)
        self.setMinimumHeight(180)
        self.setCursor(Q.Qt.CrossCursor)
        self.setToolTip("Wheel to zoom around the pointer. Click the waveform to seek.")
    def load(self,x):
        self.source=x
        self.peak=max(1e-6,float(np.max(np.abs(x))))
        self.start=self.pos=0
        self.span=len(x)
        self.cache=None
        self.update()
    def zoom(self,factor,anchor=None):
        if anchor is None:
            anchor=np.clip((self.pos*len(self.source)-self.start)/self.span,0,1)
        n=len(self.source)
        span=min(n,max(FS//100,round(self.span/factor))) if factor else n
        self.start=int(np.clip(self.start+anchor*(self.span-span),0,n-span))
        self.span=span
        self.update()
    def follow(self,pos):
        if pos!=self.pos:
            self.pos=pos
            i=round(pos*len(self.source))
            if not self.start<=i<=self.start+self.span:
                self.start=max(0,min(len(self.source)-self.span,i-self.span//4))
        self.update()
    def wheelEvent(self,e):
        self.zoom(2 if e.angleDelta().y()>0 else .5,e.x()/self.width())
    def mousePressEvent(self,e):
        if e.button()==Q.Qt.LeftButton and e.y()<self.height()*.62:
            self.o.send("seek",(self.start+self.span*e.x()/self.width())/FS)
    def paintEvent(self,e):
        p=G.QPainter(self)
        w,h=self.width(),self.height()
        mid=int(h*.62)
        p.fillRect(self.rect(),G.QColor('#141617'))
        p.setFont(G.QFont("Consolas",9))
        key=self.start,self.span,w,mid
        if key!=self.cache:
            x=self.source[self.start:self.start+self.span]
            ix=waveform_indices(len(x),w)
            y=(mid+24)//2
            scale=(mid-28)*.48/self.peak
            hi=y-np.maximum.reduceat(x,ix)*scale
            lo=y-np.minimum.reduceat(x,ix)*scale
            self.lines=[Q.QLine(i*w//len(ix),int(a),i*w//len(ix),int(b)+1) for i,(a,b) in enumerate(zip(hi,lo))]
            self.cache=key
        for i in range(8):
            left=i*w//8
            p.setPen(G.QColor('#34373a'))
            p.drawLine(left,21,left,mid)
            p.setPen(G.QColor('#afb6bb'))
            p.drawText(left+5,15,f"{(self.start+self.span*i/8)/FS:.3f}")
        p.setPen(G.QColor('#a3bfcc'))
        p.drawLines(self.lines)
        p.setPen(G.QColor('#ffba51'))
        cursor=round((self.pos*len(self.source)-self.start)*w/self.span)
        p.drawLine(min(w-1,cursor),21,min(w-1,cursor),mid)
        p.fillRect(0,mid,w,h-mid,G.QColor('#1c1e20'))
        p.setPen(G.QColor('#b6babc'))
        p.drawText(7,mid+16,"OUTPUT SPECTRUM   47 Hz - 18 kHz")
        p.drawText(w-182,mid+16,f"Visible: {self.span/FS:.3f} s")
        color=G.QColor('#eab15f' if self.o.frozen else '#a3bfcc')
        for i,b in enumerate(self.bars):
            d=int((h-mid-28)*b)
            p.fillRect(i*w//84,h-4-d,max(1,w//84-2),d,color)
        p.end()
