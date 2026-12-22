#!/usr/bin/env python3
"""Procedural single-line handwriting renderer; emits timed pen strokes and PNG/SVG."""
from __future__ import annotations
import argparse, json, math, random, re
from pathlib import Path

# Glyphs are stroke centerlines in a 10x14 cell (origin at top-left, baseline y=12).
# A short, deliberately simple monoline alphabet; per-glyph jitter/lean/spacing prevent typeset regularity.
G = {
'a': [[(0,5),(2,3),(5,3),(7,5),(7,12),(7,7),(5,4),(2,4),(0,7),(1,11),(4,12),(7,10)]],
'b': [[(1,0),(1,12),(1,7),(3,4),(6,4),(8,6),(8,10),(6,12),(3,12),(1,10)]],
'c': [[(8,5),(6,4),(3,4),(1,6),(0,9),(2,12),(5,12),(8,10)]],
'd': [[(8,0),(8,12),(8,7),(6,4),(3,4),(1,6),(0,9),(2,12),(5,12),(8,10)]],
'e': [[(0,8),(8,7),(7,5),(5,4),(2,5),(0,8),(1,11),(4,12),(8,10)]],
'f': [[(3,12),(4,3),(6,1),(8,1)],[(1,6),(7,6)]],
'g': [[(8,5),(6,4),(3,4),(1,6),(0,9),(2,12),(5,12),(8,9),(8,14),(6,16),(2,16)]],
'h': [[(1,0),(1,12),(1,7),(3,4),(6,4),(8,6),(8,12)]],
'i': [[(2,5),(2,12)],[(2,1),(2.1,1)]],
'j': [[(5,5),(5,14),(3,16),(1,15)],[(5,1),(5.1,1)]],
'k': [[(1,0),(1,12)],[(7,4),(1,9),(4,8),(8,12)]],
'l': [[(3,0),(3,9),(4,12),(6,12)]],
'm': [[(1,4),(1,12),(1,7),(3,4),(5,5),(5,12),(5,7),(7,4),(9,5),(9,12)]],
'n': [[(1,4),(1,12),(1,7),(3,4),(6,4),(8,6),(8,12)]],
'o': [[(4,4),(1,5),(0,8),(1,11),(4,12),(7,11),(8,8),(7,5),(4,4)]],
'p': [[(1,16),(1,4),(1,7),(3,4),(6,4),(8,6),(8,9),(6,12),(3,12),(1,10)]],
'q': [[(8,16),(8,4),(8,7),(6,4),(3,4),(1,6),(0,9),(2,12),(5,12),(8,10)]],
'r': [[(1,12),(1,4),(1,7),(3,4),(6,4),(8,6)]],
's': [[(8,5),(6,4),(3,4),(1,5),(2,7),(6,8),(8,10),(6,12),(3,12),(0,11)]],
't': [[(4,1),(3,9),(4,12),(7,12)],[(1,6),(7,6)]],
'u': [[(1,4),(1,9),(2,12),(5,12),(8,9),(8,4),(8,12)]],
'v': [[(0,4),(3,12),(5,12),(9,4)]],
'w': [[(0,4),(2,12),(4,12),(5,7),(7,12),(9,12),(11,4)]],
'x': [[(0,4),(8,12)],[(8,4),(0,12)]],
'y': [[(0,4),(3,12),(5,12),(9,4),(7,12),(5,16),(3,16)]],
'z': [[(0,5),(8,4),(1,12),(9,12)]],
'0': [[(4,1),(1,2),(0,7),(1,12),(4,13),(7,12),(8,7),(7,2),(4,1)]],
'1': [[(1,4),(4,1),(4,13)],[(1,13),(8,13)]],
'2': [[(0,4),(2,1),(6,1),(8,4),(7,7),(0,13),(9,13)]],
'3': [[(1,2),(7,1),(8,4),(5,7),(7,8),(8,11),(6,13),(0,12)]],
'4': [[(6,13),(6,1),(0,9),(9,9)]],
'5': [[(8,1),(2,1),(1,7),(5,6),(8,8),(8,11),(5,13),(1,12)]],
'6': [[(7,1),(3,2),(1,7),(1,11),(4,13),(7,12),(8,9),(6,7),(2,7)]],
'7': [[(0,1),(9,1),(3,13)]],
'8': [[(4,7),(1,5),(2,2),(5,1),(8,3),(7,6),(4,7),(1,9),(1,12),(5,13),(8,11),(8,9),(4,7)]],
'9': [[(7,7),(3,7),(1,5),(2,2),(5,1),(8,3),(8,7),(6,12),(2,13)]],
'.': [[(2,12),(2.1,12)]], ',': [[(3,11),(2,14)]], '!': [[(2,1),(2,9)],[(2,13),(2.1,13)]], '?': [[(0,3),(2,1),(6,1),(8,3),(7,6),(4,8),(4,10)],[(4,13),(4.1,13)]], '-': [[(1,8),(7,8)]], ':': [[(2,5),(2.1,5)],[(2,12),(2.1,12)]], ';': [[(2,5),(2.1,5)],[(3,11),(2,14)]], "'": [[(3,1),(2,4)]], '"': [[(2,1),(1,4)],[(6,1),(5,4)]], '(': [[(5,1),(2,5),(1,9),(3,13)]], ')': [[(1,1),(4,5),(5,9),(3,13)]], '/': [[(8,0),(0,14)]], '&': [[(8,12),(2,4),(3,1),(6,2),(6,4),(1,9),(1,11),(3,13),(7,11),(8,9)]], '+': [[(4,3),(4,11)],[(0,7),(8,7)]], '=': [[(1,5),(8,5)],[(1,10),(8,10)]],
}
UPPER={c: [[(x, y-1) for x,y in stroke] for stroke in G[c.lower()]] for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'}
# Uppercase is scaled vertically and raised; lowercase stays naturally compact.

def expand_text(text):
    return (text.replace('ä','ae').replace('ö','oe').replace('ü','ue').replace('Ä','Ae').replace('Ö','Oe').replace('Ü','Ue').replace('ß','ss').replace('ẞ','SS'))

def make_strokes(text, seed=0):
    rng=random.Random(seed); strokes=[]; cursor=0.; baseline=20.; prev=''
    for char in expand_text(text):
        if char=='\n': baseline+=27; cursor=0.; prev=''; continue
        if char=='\t': cursor+=28; prev=''; continue
        if char==' ':
            cursor+=rng.uniform(8.0,11.0); prev=' '; continue
        key=char.lower(); glyph=G.get(key)
        if glyph is None: cursor+=10; prev=char; continue
        cap=char.isupper(); sx=rng.uniform(.91,1.10); sy=rng.uniform(.94,1.07); lean=rng.uniform(-.11,.11)
        # Character-specific dimensions: capitals reach higher, descenders lower.
        scale_y=1.12 if cap else 1.0
        top=baseline-(17 if cap else 12)
        advance=(12 if key in 'mw' else 8.8 if key in 'iltfj' else 10.1) * rng.uniform(.92,1.08)
        # A small overlap in neighboring letters produces a connected cursive rhythm.
        if prev and prev not in ' .,!?;:' and key not in ' .,!?;:' and key not in 'mw': cursor-=rng.uniform(.25,.9)
        if prev in '.,!?': cursor+=1.1
        angle=rng.uniform(-.035,.035); ca,sa=math.cos(angle),math.sin(angle)
        for path in (UPPER[char] if cap else glyph):
            pts=[]
            for x,y in path:
                px=x*sx; py=y*sy*scale_y
                px+=lean*(12-py)
                X=cursor+px; Y=top+py
                # Per-point movement and slant variation are subtle, not destructive.
                X+=rng.gauss(0,.12); Y+=rng.gauss(0,.12)
                pts.append((X,Y))
            if len(pts)>1:
                for i in range(1,len(pts)):
                    pts[i]=(pts[i][0]+(pts[i-1][0]-pts[i][0])*.035,pts[i][1]+(pts[i-1][1]-pts[i][1])*.035)
            strokes.append(pts)
        cursor+=advance; prev=char
    if not strokes: strokes=[[(1,1),(1.1,1.1)]]
    allp=[p for s in strokes for p in s]; minx=min(p[0] for p in allp); maxx=max(p[0] for p in allp); miny=min(p[1] for p in allp); maxy=max(p[1] for p in allp)
    # Keep a generous page margin and center vertically.
    dx=12-minx; dy=14-miny
    strokes=[[(x+dx,y+dy) for x,y in s] for s in strokes]
    width=maxx-minx+24; height=max(44,maxy-miny+28)
    # Timed samples, interpolated to represent a plausible digital pen trajectory.
    timed=[]; t=0.; pen_speed=1.0
    for si,s in enumerate(strokes):
        timed.append({'pen_down':False,'x':round(s[0][0],3),'y':round(s[0][1],3),'t_ms':round(t,1),'pressure':0.0})
        for i,(x,y) in enumerate(s):
            if i:
                px,py=s[i-1]; dist=math.hypot(x-px,y-py); steps=max(1,math.ceil(dist/1.4))
                for j in range(1,steps+1):
                    q=j/steps; t+=dist/steps*pen_speed
                    timed.append({'pen_down':True,'x':round(px+(x-px)*q,3),'y':round(py+(y-py)*q,3),'t_ms':round(t,1),'pressure':round(rng.uniform(.38,.68),2)})
            else:
                t+=rng.uniform(15,38)
                timed.append({'pen_down':True,'x':round(x,3),'y':round(y,3),'t_ms':round(t,1),'pressure':round(rng.uniform(.38,.68),2)})
        t+=rng.uniform(45,105)
    return {'format':'texttohandwriting-strokes-v1','text':text,'units':'px','canvas':{'width':round(width,2),'height':round(height,2)},'strokes':timed}

def svg_content(data, scale=4, stroke_width=0.72):
    w=data['canvas']['width']; h=data['canvas']['height']; groups=[]; current=[]
    for p in data['strokes']:
        if not p['pen_down']:
            if len(current)>1: groups.append(current)
            current=[(p['x'],p['y'])]
        else: current.append((p['x'],p['y']))
    if len(current)>1: groups.append(current)
    paths=[]
    for pts in groups:
        # Smooth softly through midpoint quadratics while preserving endpoints.
        if len(pts)==2: d=f'M {pts[0][0]:.2f} {pts[0][1]:.2f} L {pts[1][0]:.2f} {pts[1][1]:.2f}'
        else:
            d=f'M {pts[0][0]:.2f} {pts[0][1]:.2f}'
            for i in range(1,len(pts)-1):
                mx=(pts[i][0]+pts[i+1][0])/2; my=(pts[i][1]+pts[i+1][1])/2
                d+=f' Q {pts[i][0]:.2f} {pts[i][1]:.2f} {mx:.2f} {my:.2f}'
            d+=f' L {pts[-1][0]:.2f} {pts[-1][1]:.2f}'
        paths.append(f'<path d="{d}"/>')
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{round(w*scale)}" height="{round(h*scale)}" viewBox="0 0 {w:.2f} {h:.2f}"><rect width="100%" height="100%" fill="#fffefa"/><g fill="none" stroke="#20252b" stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round">{''.join(paths)}</g></svg>'''

def render_png(svg, path, width=None):
    try:
        import cairosvg
        cairosvg.svg2png(bytestring=svg.encode(),write_to=str(path),output_width=width)
        return
    except (ImportError, OSError):
        # CairoSVG can be installed without the optional system libcairo
        # library; in that case its import raises OSError rather than
        # ImportError.  The dependency-free Pillow renderer remains usable.
        pass
    try:
        from PIL import Image, ImageDraw
        # Minimal renderer: parse the generated stroke paths and draw sampled points.
        import xml.etree.ElementTree as ET
        root=ET.fromstring(svg)
        vb=list(map(float,root.attrib['viewBox'].split()))
        view_w,view_h=vb[2],vb[3]
        target_w=width or int(root.attrib['width'])
        factor=target_w/view_w
        im=Image.new('RGB',(target_w,round(view_h*factor)),(255,254,250)); draw=ImageDraw.Draw(im)
        # Match CairoSVG's stroke scaling instead of always using the
        # procedural renderer's default 0.72.  The neural API emits 2.2.
        # Resolve the nearest ancestor so multiple SVG groups can use
        # different widths without one group's value leaking into another.
        parents={child:parent for parent in root.iter() for child in parent}
        for p in root.iter('{http://www.w3.org/2000/svg}path'):
            stroke_width=0.72
            element=p
            while True:
                value=element.attrib.get('stroke-width')
                if value is not None:
                    try: stroke_width=float(value)
                    except ValueError: pass
                    break
                if element not in parents: break
                element=parents[element]
            nums=list(map(float,re.findall(r'-?\d+(?:\.\d+)?',p.attrib['d'])))
            points=[(nums[i]*factor,nums[i+1]*factor) for i in range(0,len(nums)-1,2)]
            if len(points)>1: draw.line(points,fill=(32,37,43),width=max(1,round(stroke_width*factor)),joint='curve')
        im.save(path); return
    except ImportError:
        raise RuntimeError('PNG-Erzeugung benötigt Pillow oder CairoSVG: pip install Pillow')

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('text'); ap.add_argument('--strokes',default='strokes.json'); ap.add_argument('--image',default='handwriting.png'); ap.add_argument('--width',type=int,default=1200); ap.add_argument('--seed',type=int,default=None); args=ap.parse_args()
    seed=args.seed if args.seed is not None else random.SystemRandom().randrange(2**32); data=make_strokes(args.text,seed)
    Path(args.strokes).parent.mkdir(parents=True,exist_ok=True); Path(args.image).parent.mkdir(parents=True,exist_ok=True)
    Path(args.strokes).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    svg=svg_content(data); render_png(svg,args.image,args.width)
    Path(args.image).with_suffix('.svg').write_text(svg,encoding='utf8')
    print(f"Fertig: {args.strokes} ({len(data['strokes'])} Punkte), {args.image} (Seed {seed})")
if __name__=='__main__': main()
