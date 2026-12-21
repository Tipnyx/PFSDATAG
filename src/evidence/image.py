"""Raster baseline for the fixed-style engineering_compact_v1 drawings.

This module consumes images only.  The separate align() function is used by
the evaluator *after* extraction. The OCR alphabet and short-stroke templates
are specific to the synthetic drawing convention, not general-purpose OCR.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import os
import string

import numpy as np

FILES = {"plan": "plan.png", "side": "side_elevation.png",
         "front": "front_elevation.png"}


def _deps():
    try:
        import cv2
        from scipy.optimize import linear_sum_assignment
        from PIL import ImageFont
    except ImportError as exc:
        raise RuntimeError(
            "PNG 模式需要 opencv-python-headless、scipy 和 Pillow，"
            '请运行 python -m pip install -e ".[association-image]"'
        ) from exc
    return cv2, linear_sum_assignment, ImageFont


def _glyph(crop):
    cv2, _, _ = _deps()
    y, x = np.nonzero(crop > 52)
    if not x.size:
        return np.zeros((24, 16), np.float32)
    glyph = crop[y.min():y.max()+1, x.min():x.max()+1]
    g = cv2.resize(glyph, (16, 24), interpolation=cv2.INTER_LINEAR)
    g = cv2.GaussianBlur(g.astype(np.float32), (3, 3), 0.8)
    return g / (np.linalg.norm(g) + 1e-8)


@lru_cache(maxsize=4)
def _templates(chars):
    """Render local font glyphs at the annotation sizes used on these sheets."""
    from PIL import Image, ImageDraw
    _, _, font_loader = _deps()
    custom = os.getenv("ASSOCIATION_OCR_FONT")
    fonts = [custom] if custom else [
        "C:/Windows/Fonts/simfang.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "DejaVuSerif.ttf",
    ]
    labels, glyphs = [], []
    for font in fonts:
        try:
            for size in (27, 30, 33):
                face = font_loader.truetype(font, size)
                for ch in chars:
                    tile = Image.new("L", (64, 64))
                    ImageDraw.Draw(tile).text((5, 5), ch, font=face, fill=255)
                    glyphs.append(_glyph(np.asarray(tile)))
                    labels.append(ch)
        except OSError:
            continue
        break
    if not glyphs:
        raise RuntimeError("未找到本地字体，请设置 ASSOCIATION_OCR_FONT 为生成图纸所用的字体路径。")
    return labels, np.stack(glyphs)


def _recognize(tile, chars=string.digits):
    labels, glyphs = _templates(chars)
    similarities = (glyphs * _glyph(tile)).sum(axis=(1, 2))
    best = int(np.argmax(similarities))
    return labels[best], float(np.clip(similarities[best], 0, 1))


def _bubbles(ink):
    """Locate axis bubbles and read their actual glyphs, without inferring IDs by rank."""
    cv2, _, _ = _deps()
    contours, _ = cv2.findContours((ink > 42).astype("uint8"),
                                    cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    centers = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if (47 <= w <= 61 and abs(w-h) <= 3 and
                .71 <= cv2.contourArea(contour) / (w*h) <= .84):
            u, r = round(x + (w-1)/2), round(y + (h-1)/2)
            if all(abs(u-i)+abs(r-j)>6 for i, j in centers):
                centers.append((u, r))
    return sorted(centers)


def _axis_label(ink, x, y, alphabet):
    cv2, _, _ = _deps()
    patch = ink[y-15:y+16, x-17:x+18]
    if patch.shape != (31, 35):
        return None
    stats = cv2.connectedComponentsWithStats((patch > 56).astype("uint8"))[2]
    parts = sorted((a, b, w, h) for a,b,w,h,_ in stats[1:]
                   if 5 <= w <= 21 and 15 <= h <= 29)
    if not 1 <= len(parts) <= 2:
        return None
    text = [_recognize(patch[b:b+h, a:a+w], alphabet) for a,b,w,h in parts]
    if min(score for _, score in text) < .67:
        return None
    return "".join(c for c,_ in text)


def _axis_refs(ink, view):
    h, w = ink.shape
    bubbles = _bubbles(ink)
    refs = []
    for x,y in bubbles:
        if sum(abs(y-r)<4 for _,r in bubbles) >= 2:
            axis = "x"
            q = "transverse" if view == "front" else "longitudinal"
        elif view == "plan" and sum(abs(x-u)<4 for u,_ in bubbles) >= 2:
            axis, q = "y", "transverse"
        else:
            continue
        chars = string.digits if q == "longitudinal" else string.ascii_uppercase
        label = _axis_label(ink, x, y, chars)
        # Limit support to the actually visible portion along this axis line.
        profile = (ink[:,x-2:x+3].max(axis=1)[::-1] if axis=="x"
                   else ink[y-2:y+3].max(axis=0))
        visible = np.flatnonzero(profile > 78)
        if not visible.size:
            continue
        refs.append(dict(kind="grid", axis=axis, x=x if axis=="x" else h-1-y,
                         spans=[[int(visible.min()), int(visible.max())]],
                         label=label,q=q,angle=0.0))
    return refs


def _tick_points(ink):
    """Normalized correlation with a 15x18 px oblique tick at a line intersection."""
    cv2, _, _ = _deps()
    yy, xx = np.mgrid[-13:14,-13:14]
    diagonal = np.clip(1.75-np.abs(.768*xx+.64*yy),0,1)
    diagonal *= np.clip(12-np.abs(.64*xx-.768*yy),0,1)
    kernel = np.maximum(diagonal, ((xx==0)|(yy==0))*.66).astype("float32")
    response = cv2.matchTemplate(ink.astype("float32"), kernel, cv2.TM_CCOEFF_NORMED)
    local = cv2.dilate(response, np.ones((13,13),np.uint8))
    return [(int(x)+13,int(y)+13) for y,x in np.argwhere(
            (response>=.605) & (response==local))]


def _clusters(records, key, tol):
    groups = []
    for r in sorted(records,key=key):
        if not groups or key(r)-key(groups[-1][0])>tol:
            groups.append([])
        groups[-1].append(r)
    return groups


def _numeric_words(ink):
    """Detect digit strings in both text orientations; keep pixel coordinates."""
    cv2, _, _ = _deps()
    stats = cv2.connectedComponentsWithStats((ink>60).astype("uint8"))[2]
    words = []
    for vertical in (False, True):
        glyphs = []
        for x,y,w,h,_ in stats[1:].tolist():
            a,b = (h,w) if vertical else (w,h)
            if not (6<=a<=16 and 16<=b<=25 and a/b<.87):
                continue
            tile = ink[y:y+h,x:x+w]
            digit, conf = _recognize(np.rot90(tile,-1) if vertical else tile)
            if conf<.64:
                continue
            s,t = (-(y+h/2),x+w/2) if vertical else (x+w/2,y+h/2)
            glyphs.append((s,t,x,y,w,h,digit,conf))
        for line in _clusters(glyphs,lambda r:r[1],3):
            runs = []
            for glyph in sorted(line):
                if not runs or glyph[0]-runs[-1][-1][0] > 21:
                    runs.append([])
                runs[-1].append(glyph)
            for run in runs:
                if not (2<=len(run)<=7):
                    continue
                text = "".join(a[6] for a in run)
                x0,y0 = min(a[2] for a in run),min(a[3] for a in run)
                x1,y1 = max(a[2]+a[4] for a in run),max(a[3]+a[5] for a in run)
                words.append(dict(text=text, confidence=min(a[7] for a in run),
                                  center=((x0+x1)/2,(y0+y1)/2),
                                  box=[x0-5,y0-5,x1+5,y1+5], vertical=vertical))
    return words


def _intervals(ink, points):
    """Adjacent ticks must share an actual drawn line, not just a coordinate."""
    height, width=ink.shape
    for axis in ("x","y"):
        j=int(axis=="y")
        for group in _clusters(points,lambda p:p[1-j],4):
            row=round(float(np.median([p[1-j] for p in group])))
            ordered=sorted(p[j] for p in group)
            profile=ink.T if j else ink
            for lo,hi in zip(ordered,ordered[1:]):
                if hi-lo<13 or np.mean(profile[row-3:row+4,lo:hi].max(axis=0)>35)<.72:
                    continue
                a,b,t=(lo,hi,height-1-row) if not j else (height-1-hi,height-1-lo,row)
                yield dict(axis=axis,a=a,b=b,t=t,ticks=[f"{axis}:{t}:{s}" for s in (a,b)],
                           wit=[None,None],center=None,box=None,text="",value=None,target="unknown")


def _read_sheet(ink,view):
    _,linear,_=_deps()
    height,width=ink.shape
    refs=_axis_refs(ink,view)
    dims=list(_intervals(ink,_tick_points(ink)))
    words=_numeric_words(ink)
    matrix=np.full((len(dims),len(dims)+len(words)),1e5)
    for i,d in enumerate(dims):
        d["id"]=f"t{i}"
        matrix[i,len(words)+i]=3.
        for k,w in enumerate(words):
            x,y=w["center"]
            s,t=(x,height-1-y) if d["axis"]=="x" else (height-1-y,x)
            if not d["a"]-10<=s<=d["b"]+10 or abs(t-d["t"])>100:
                continue
            matrix[i,k]=abs(t-d["t"])/42+abs(s-(d["a"]+d["b"])/2)/max(32,d["b"]-d["a"])
    for i,k in zip(*linear(matrix)):
        if k<len(words):
            word,d=words[k],dims[i]
            x,y=word["center"]
            d.update(center=x if d["axis"]=="x" else height-1-y,box=word["box"],
                     confidence=word["confidence"],text=word["text"],value=float(word["text"]))
    hs=[min(d["box"][2]-d["box"][0],d["box"][3]-d["box"][1]) for d in dims if d["box"]]
    h=float(np.median(hs)) if hs else 0.
    # A missing witness leaves f2 disabled. Estimate the visible tip by scanning
    # from the tick towards the linework. Never use design coordinates.
    for d in dims:
        xaxis=d["axis"]=="x"
        for j,s in enumerate([d["a"],d["b"]]):
            line=(ink[::-1,s-2:s+3] if xaxis else ink[height-3-s:height+2-s,:].T)
            if line.size:
                mask=line.max(axis=1)>40
                tips=[]
                for sign in [-1,1]:
                    t=d["t"]
                    while 0<=t<len(mask) and mask[t]:
                        t+=sign
                    tips.append(t-sign)
                far=max(tips,key=lambda p:abs(p-d["t"]))
                if abs(far-d["t"])>18:
                    d["wit"][j]=far
        if all(any(r["axis"]==d["axis"] and abs(r["x"]-pos)<=.25*h for r in refs)
               for pos in [d["a"],d["b"]]):
            d["target"]="grid_distance"
    for i,r in enumerate(refs):
        r.update(obj=f"o{i}",id=f"r{i}",label_valid=bool(r["label"]))
    return {"w":width,"height":height,"h":h,"dims":dims,"refs":refs,"alpha":None}


def extract(folder,scale=1.,occlusion=0.,seed=42,view=None):
    cv2,_,_=_deps()
    cv2.setNumThreads(1)
    views={}
    for v,filename in FILES.items():
        if view and view!=v:
            continue
        file=Path(folder)/"engineering"/filename
        img=cv2.imdecode(np.frombuffer(file.read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Cannot read {file}")
        h,w=img.shape
        if scale!=1:
            img=cv2.resize(cv2.resize(img,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA),
                           (w,h),interpolation=cv2.INTER_LINEAR)
        if occlusion:
            rng=np.random.default_rng(seed)
            # random tiles sampled without replacement
            xs,ys=np.linspace(0,w,21,dtype=int),np.linspace(0,h,11,dtype=int)
            for n in rng.permutation(200)[:round(200*occlusion)]:
                i,j=divmod(n,20)
                img[ys[i]:ys[i+1],xs[j]:xs[j+1]]=255
        views[v]=_read_sheet(255-img,v)
    return dict(id=Path(folder).name,views=views)


def _match(left,right,cost):
    _,linear,_=_deps()
    if not left or not right:
        return {}
    matrix=np.array([[cost(a,b) for b in right] for a in left],float)
    return {i:j for i,j in zip(*linear(matrix)) if matrix[i,j]<1e5}


def _iou(a,b):
    if not a or not b:
        return 0.
    area=lambda r:(r[2]-r[0])*(r[3]-r[1])
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return intersection/max(1,area(a)+area(b)-intersection)


def align(public,given,truth):
    """Evaluator only: obtain identities from a one-to-one geometric assignment."""
    out={}
    for v,sheet in public["views"].items():
        g=given["views"][v]
        h=g["h"]
        gt=list(truth[v].values())
        def refcost(a,b):
            if (a["axis"]!=b["axis"] or a["kind"]!=b["kind"] or a.get("label")!=b.get("label")
                or abs(a["x"]-b["x"])>.25*h):
                return 1e6
            return abs(a["x"]-b["x"])
        ids=_match(g["refs"],sheet["refs"],refcost)
        lookup={g["refs"][i]["id"]:sheet["refs"][j]["id"] for i,j in ids.items()}
        def dimcost(a,b):
            err=max(abs(a["a"]-b["a"]),abs(a["b"]-b["b"]))
            dt=abs(a["t"]-b["t"])
            return (err+dt) if a["axis"]==b["axis"] and err<=.25*h and dt<=.5*h else 1e6
        pairs=_match(gt,sheet["dims"],dimcost)
        def boxcost(a,b):
            z=_iou(a["box"],b["box"])
            return 1-z if a["axis"]==b["axis"] and z>=.5 else 1e6
        boxes=_match(gt,sheet["dims"],boxcost)
        out[v]={}
        for i,t in enumerate(gt):
            idx=sheet["dims"][pairs[i]]["id"] if i in pairs else f"missing{i}"
            pair=[lookup.get(z,"missing_"+z) for z in t["pair"]] if t["pair"] else None
            out[v][idx]=dict(t,pair=pair,box_ok=i in boxes and boxes[i]==pairs.get(i))
    return out
