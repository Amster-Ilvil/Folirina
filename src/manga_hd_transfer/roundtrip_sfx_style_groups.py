"""Coalesce detector fragments of the same visible open lettering."""
from __future__ import annotations

import json
import numpy as np


def _rect(b):
    return (b[2]-b[0])*(b[3]-b[1])


def coalesce_styles(donor, footprint, active, edits, enabled):
    """A shared physical effect gets one appearance and one editing owner."""
    eligible = {}
    for key, reg, win, _scope, ink in footprint:
        edit = edits.get(key,{})
        box = reg['bbox_xyxy']
        if (key not in enabled or reg.get('export_kind') not in ('tight_sfx','tight_text')
                or reg.get('origin') not in (None,'koharu') or reg.get('shape',box)!=box
                or edit.get('allow_donor_extension') or edit.get('donor',box)!=box
                or edit.get('clear',box)!=box or edit.get('paste_offset',[0,0]) not in ([0,0],(0,0))
                or edit.get('paste_scale',100)!=100):
            continue
        x,y,u,v=box
        dark=donor[y:v,x:u].min(axis=2)<175
        canvas=np.zeros_like(dark)
        a,b=max(x,win[1].start),max(y,win[0].start)
        c,d=min(u,win[1].stop), min(v,win[0].stop)
        if a<c and b<d:
            canvas[b-y:d-y,a-x:c-x]=ink[b-win[0].start:d-win[0].start,a-win[1].start:c-win[1].start]
        dark &= canvas
        if dark.sum()>=45:
            eligible[key]=(box,dark,win,ink,reg)
    appearance=('white_outline_px','ink_face','ink_fill','ink_palette')
    group={k:{k} for k in eligible}
    for i,k in enumerate(eligible):
        a,m,*_=eligible[k]
        for z in tuple(eligible)[i+1:]:
            if group[k] is group[z]:continue
            b,n,*_=eligible[z]
            if (eligible[k][4].get('export_kind')=='tight_text' or eligible[z][4].get('export_kind')=='tight_text'):
                # The detector may classify two almost identical masks as
                # text and SFX. Do not merge a tall parent across multiple
                # neighboring statements merely because it contains them.
                if min(_rect(a),_rect(b))<.60*max(_rect(a),_rect(b)):
                    continue
            x,y,u,v=max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])
            if x>=u or y>=v or (u-x)*(v-y)<.78*min(_rect(a),_rect(b)):
                continue
            shared=(m[y-a[1]:v-a[1],x-a[0]:u-a[0]]&n[y-b[1]:v-b[1],x-b[0]:u-b[0]]).sum()
            # A near-identical text/SFX duplicate pair may split the ink
            # scope between the two rows; the box agreement itself is
            # the evidence, so a lower shared-ink bar applies there.
            kinds={eligible[k][4].get('export_kind'),eligible[z][4].get('export_kind')}
            bar=.80 if kinds=={'tight_text','tight_sfx'} else .965
            if shared<bar*min(m.sum(),n.sum()):
                continue
            union=group[k]|group[z]
            # An explicit independent style on any pair is an instruction
            # to keep their layers separate.
            if any(len({json.dumps(edits[j][style],sort_keys=True) for j in union if edits.get(j,{}).get(style) not in (None,{})})>1
                   for style in appearance):
                continue
            for j in union:group[j]=union
    aliases={}; owners={}
    for k,g in group.items():
        if len(g)<2 or k!=min(g):continue
        # SFX classification wins a duplicate pair so every route applies
        # the same SFX backing/fill policy to the merged glyphs.
        o=max(g,key=lambda j:(eligible[j][4].get('export_kind')=='tight_sfx',
                              np.count_nonzero(eligible[j][1]),_rect(eligible[j][0]),j))
        merged=dict(edits.get(o,{}))
        for j in g:
            for field in appearance:
                value=edits.get(j,{}).get(field)
                if value not in (None,{}):merged[field]=value
        edits[o]=merged
        wins=[eligible[j][2] for j in g]
        win=np.s_[min(w[0].start for w in wins):max(w[0].stop for w in wins),
                  min(w[1].start for w in wins):max(w[1].stop for w in wins)]
        support=np.zeros_like(active[win])
        for j in g:
            w,ink=eligible[j][2:4]
            support[w[0].start-win[0].start:w[0].stop-win[0].start,
                    w[1].start-win[1].start:w[1].stop-win[1].start]|=ink
            if j!=o:aliases[j]=o
        owners[o]=(o,eligible[o][4],win,support,support)
    return [owners.get(k,(k,r,w,s,i)) for k,r,w,s,i in footprint if k not in aliases],aliases
