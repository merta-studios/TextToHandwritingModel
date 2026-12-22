#!/usr/bin/env python3
"""Generate human-like monoline pen trajectories with hybrid UJI inference."""
from __future__ import annotations
import argparse, json, math, random
from pathlib import Path
import numpy as np
from fontgen import calibrate
from fontgen.infer import load_model
from fontgen.service import sample
from fontgen.strokes import BASELINE_Y, CHAR_INDEX
from handwriting import render_png, svg_content

ROOT=Path(__file__).resolve().parent

def expand_text(text):
    return (text.replace('ä','ae').replace('ö','oe').replace('ü','ue').replace('Ä','Ae')
            .replace('Ö','Oe').replace('Ü','Ue').replace('ß','ss').replace('ẞ','SS'))

def make_document(text, seed=42, temperature=.15, candidates=4, line_width=185, style_path=None,
                  style_vector=None, style_samples=None, hybrid=True):
    rng=random.Random(seed)
    model=load_model('wewrite')
    style_path=Path(style_path or ROOT/'fontgen/model/default_style.json')
    style_doc=json.loads(style_path.read_text(encoding='utf8')) if style_vector is None and not style_samples else {}
    if style_samples:
        # Every real glyph (including repeated characters) shapes the style vector;
        # raw examples stay in memory and are never saved.
        user_chars=[]; user_glyphs=[]; user_first={}
        for item in style_samples:
            char=item['char']
            if char not in CHAR_INDEX:
                continue
            glyph=[np.asarray(s,dtype=float) for s in item['strokes']]
            if not glyph or not any(len(s) for s in glyph):
                continue
            user_chars.append(char); user_glyphs.append(glyph)
            user_first.setdefault(char,glyph)
        user_chars_first=list(user_first)
        user_glyphs_first=[user_first[c] for c in user_chars_first]
        style=model.encode_style(user_glyphs,user_chars) if user_glyphs else np.zeros(model.cfg['style_dim'],np.float32)
        # A handful of crude references produces a wild style vector that
        # distorts every letter.  Blend toward the default writer until there
        # is enough evidence for a distinct hand.
        if user_glyphs:
            default_doc=json.loads((ROOT/'fontgen/model/default_style.json').read_text(encoding='utf8'))
            default_style=np.asarray(default_doc.get('style',[]),dtype=np.float32)
            if default_style.shape==style.shape:
                strength=min(1.0, len(user_glyphs_first)/6.0)
                style=(1.0-0.35*(1.0-strength))*style + (0.35*(1.0-strength))*default_style
        style_doc={'writer_id':'user-reference','style':style.tolist()}
        # Calibration pairs stay one-per-character so duplicates do not bias the affine fit.
        user_chars, user_glyphs = user_chars_first, user_glyphs_first
    elif style_vector is not None:
        style=np.asarray(style_vector,dtype=np.float32)
        if style.shape!=(model.cfg['style_dim'],) or not np.isfinite(style).all():
            raise ValueError(f'style vector must contain {model.cfg["style_dim"]} finite values')
        style_doc={'writer_id':'custom-style','style':style.tolist()}
    else:
        style=np.asarray(style_doc['style'],dtype=np.float32)
    normalized=expand_text(text)
    target_chars=[c for c in normalized if c in CHAR_INDEX]
    # Include reference-only characters in the sampling batch so calibration
    # still works when the output text does not contain any supplied character.
    sample_chars=list(target_chars)
    if style_samples:
        sample_chars += [c for c in user_chars if c not in target_chars]
    sampled=sample(style,sample_chars,temperature=temperature,seed=seed,candidates=candidates,model=model,hybrid=hybrid) if sample_chars else []
    glyphs=sampled[:len(target_chars)]
    if style_samples and sample_chars:
        # Transfer measured size, slant and placement from characters the user supplied.
        by_char={}
        for c,g in zip(sample_chars,sampled): by_char.setdefault(c,g)
        common=[c for c in user_chars if c in by_char]
        if common:
            params=calibrate.fit([user_glyphs[user_chars.index(c)] for c in common], [by_char[c] for c in common])
            if params is not None:
                glyphs=[[calibrate.apply_one(np.asarray(path),params) for path in g] for g in glyphs]
    stats=json.loads((ROOT/'fontgen/model/char_stats.json').read_text(encoding='utf8'))
    lookup=iter(glyphs); strokes=[]; cursor=9.; line_y=0.; widest=0.; line_count=1
    # Exit point of the previous letter (document mm) for cursive-style joins.
    prev_exit=None; prev_connected=False; prev_char=''
    no_left_join=set("frv;,:.!?'")
    no_right_join=set("frv;,:.!?'")
    # Strip each generated glyph's margin-based cell placement and re-layout on a common baseline.
    for ch in normalized:
        if ch=='\n':
            widest=max(widest,cursor); cursor=9.; line_y+=29.; line_count+=1
            prev_exit=None; prev_connected=False; continue
        if ch.isspace():
            cursor+=4.0 if ch==' ' else 12.0
            prev_exit=None; prev_connected=False
            continue
        if ch not in CHAR_INDEX:
            prev_exit=None; prev_connected=False
            continue
        glyph=next(lookup)
        pts=np.concatenate(glyph,axis=0) if glyph else np.zeros((1,2))
        xmin=float(pts[:,0].min()); xmax=float(pts[:,0].max())
        width=max(1.4,xmax-xmin)
        if cursor+width+2>line_width and cursor>10:
            widest=max(widest,cursor); cursor=9.; line_y+=29.; line_count+=1
            prev_exit=None; prev_connected=False
        info=stats.get(ch,{'top':5.7,'bottom':12.7,'baseline':BASELINE_Y,'cx':6.8})
        sx=rng.uniform(.95,1.05); sy=rng.uniform(.97,1.04); slant=rng.uniform(-.025,.025)
        baseline=line_y+BASELINE_Y
        # Align the writing baseline, not the bounding-box bottom.  For g, p, q,
        # y and j the latter is a descender and would shift the whole glyph up.
        glyph_baseline=float(info.get('baseline', BASELINE_Y))
        def place(x,y):
            xx=cursor+(float(x)-xmin)*sx
            yy=baseline+(float(y)-glyph_baseline)*sy
            xx+=slant*(baseline-yy)
            return xx,yy
        # Transform every stroke first so the advance can use the real right edge.
        placed=[]
        for path in glyph:
            transformed=[place(x,y) for x,y in np.asarray(path)]
            if len(transformed)==1: transformed.append((transformed[0][0]+.03,transformed[0][1]+.02))
            placed.append(transformed)
        all_placed=np.concatenate([np.asarray(p,dtype=float) for p in placed],axis=0) if placed else np.zeros((1,2))
        # Negative slant can push the left edge left of the cursor and into the
        # previous letter; slide the whole glyph right so it starts at the cursor.
        if len(all_placed):
            left_shift=float(all_placed[:,0].min())
            if left_shift<cursor:
                dx=cursor-left_shift
                placed=[[(x+dx,y) for x,y in path] for path in placed]
                all_placed=all_placed.copy()
                all_placed[:,0]+=dx
        right_edge=float(all_placed[:,0].max()) if len(all_placed) else cursor+width
        # Entry for joins: a placed point on the glyph's true left edge near the
        # baseline.  Percentile cuts land inside the letter and make the bridge
        # cut through the ink.
        entry_doc=None
        left_edge=float(all_placed[:,0].min()) if len(all_placed) else None
        if left_edge is not None:
            near=all_placed[all_placed[:,1]>=baseline-4.0]
            if len(near)==0:
                near=all_placed
            left_near=near[near[:,0]<=left_edge+0.35]
            if len(left_near)==0:
                left_near=near[near[:,0]<=left_edge+0.8]
            if len(left_near):
                entry_doc=left_near[np.argmin(np.abs(left_near[:,1]-baseline))]
        join_from=None
        if (prev_exit is not None and prev_connected and entry_doc is not None
                and prev_char not in no_left_join and ch not in no_right_join):
            ex_x,ex_y=prev_exit
            en_x,en_y=float(entry_doc[0]),float(entry_doc[1])
            # Bridge only a small *positive* baseline gap; overlapping letters
            # already touch and an extra stroke there only muddies the word.
            gap_x=en_x-ex_x
            # Only bridge a clear, short baseline gap.  Double letters (tt, oo)
            # already sit close together; an extra stroke there merges them.
            if 0.35<=gap_x<=2.0 and abs(en_y-ex_y)<2.0 and min(ex_y,en_y)>baseline-3.5:
                mid_x=(ex_x+en_x)*0.5
                mid_y=(ex_y+en_y)*0.5+0.2
                join_from=((ex_x,ex_y),(mid_x,mid_y),(en_x,en_y))
        if join_from is not None and placed:
            strokes.append(list(join_from))
        strokes.extend(placed)
        # Exit for joins: a placed point on the glyph's true right edge near the
        # baseline (same edge rule as entry_doc).
        exit_doc=None
        right_edge_val=float(all_placed[:,0].max()) if len(all_placed) else None
        if right_edge_val is not None:
            near_b=all_placed[all_placed[:,1]>=baseline-4.0]
            if len(near_b)==0:
                near_b=all_placed
            right_near=near_b[near_b[:,0]>=right_edge_val-0.35]
            if len(right_near)==0:
                right_near=near_b[near_b[:,0]>=right_edge_val-0.8]
            if len(right_near):
                exit_doc=right_near[np.argmin(np.abs(right_near[:,1]-baseline))]
        prev_exit=(float(exit_doc[0]),float(exit_doc[1])) if exit_doc is not None else None
        prev_connected=ch not in no_right_join
        prev_char=ch
        # Advance from the *actual* right edge (plus half the pen width) so
        # scaled/slanted glyphs never visually collide.
        pen_pad=0.22
        if prev_exit is not None and ch not in no_right_join:
            gap=rng.uniform(1.1,1.9)
        else:
            gap=rng.uniform(1.2,2.3)
        cursor=max(right_edge+pen_pad+gap, cursor+3.5)
    widest=max(widest,cursor)
    if not strokes: strokes=[[(9,12),(9.1,12.1)]]
    # Millimetres -> output pixels, using a realistic ~0.55 mm fineliner line.
    px_per_mm=5.0; margin=10.; points=[]; t=0.
    for path in strokes:
        first=path[0]; t+=rng.uniform(20,55)
        points.append({'pen_down':False,'x':round((first[0]+margin)*px_per_mm,3),
                       'y':round((first[1]+8)*px_per_mm,3),'t_ms':round(t,1),'pressure':0.0})
        previous=first
        for x,y in path:
            distance=math.hypot(x-previous[0],y-previous[1]); steps=max(1,math.ceil(distance/.45))
            for j in range(1,steps+1):
                f=j/steps; t+=distance/steps*11+rng.uniform(0,.7)
                points.append({'pen_down':True,'x':round((previous[0]+(x-previous[0])*f+margin)*px_per_mm,3),
                               'y':round((previous[1]+(y-previous[1])*f+8)*px_per_mm,3),
                               't_ms':round(t,1),'pressure':round(rng.uniform(.40,.68),2)})
            previous=(x,y)
        t+=rng.uniform(25,70)
    return {'format':'texttohandwriting-strokes-v2','text':text,'source_dataset':'UJI Pen Characters v2 (CC BY 4.0)',
            'style_reference':style_doc.get('writer_id','default'),'units':'px',
            'canvas':{'width':round((widest+2*margin)*px_per_mm,2),
                      'height':round((line_count*29+13)*px_per_mm,2)},'strokes':points}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('text'); ap.add_argument('--strokes',default='output/strokes.json'); ap.add_argument('--image',default='output/handwriting.png')
    ap.add_argument('--seed',type=int,default=42); ap.add_argument('--temperature',type=float,default=.15)
    ap.add_argument('--candidates',type=int,default=8); ap.add_argument('--line-width',type=float,default=185)
    ap.add_argument('--style-json',default=None,help='Style profile JSON created from strokes; omit for default writer style.')
    ap.add_argument('--style-samples',default=None,help='JSON file containing labelled stroke examples in millimetres.')
    ap.add_argument('--style-image',default=None,help='Image of one handwritten line; requires --style-text transcript.')
    ap.add_argument('--style-text',default=None,help='Exact left-to-right text on --style-image (image segmentation uses these labels).')
    ap.add_argument('--width',type=int,default=1200,help='PNG preview width in pixels')
    ap.add_argument('--no-hybrid',action='store_true',help='Use LSTM-only sampling for comparison; default uses the train-only real-glyph library.')
    a=ap.parse_args()
    if a.style_image and not a.style_text: ap.error('--style-image requires --style-text for character alignment')
    if a.style_image and (a.style_json or a.style_samples): ap.error('choose one style input')
    style_samples=None; style_vector=None
    if a.style_samples:
        profile=json.loads(Path(a.style_samples).read_text(encoding='utf8'))
        style_samples=profile.get('samples') if isinstance(profile,dict) else profile
    elif a.style_image:
        from fontgen.vectorize import vectorize
        result=vectorize(Path(a.style_image).read_bytes(),a.style_text)
        style_samples=result['samples']
    elif a.style_json:
        profile=json.loads(Path(a.style_json).read_text(encoding='utf8'))
        if profile.get('format')=='texttohandwriting-style-v1':
            style_samples=profile.get('samples') or None
            style_vector=profile.get('embedding')
        else: style_vector=profile.get('style')
    data=make_document(a.text,seed=a.seed,temperature=a.temperature,candidates=a.candidates,
                       line_width=a.line_width,style_path=None if style_vector is not None or style_samples else a.style_json,
                       style_vector=style_vector,style_samples=style_samples,hybrid=not a.no_hybrid)
    for out in (a.strokes,a.image): Path(out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.strokes).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    svg=svg_content(data,stroke_width=2.2); render_png(svg,a.image,a.width); Path(a.image).with_suffix('.svg').write_text(svg,encoding='utf8')
    mode='LSTM-only' if a.no_hybrid else 'UJI hybrid'
    print(f"{mode} handwriting: {a.image}; {a.strokes}; {len(data['strokes'])} pen samples, seed={a.seed}")
if __name__=='__main__': main()
