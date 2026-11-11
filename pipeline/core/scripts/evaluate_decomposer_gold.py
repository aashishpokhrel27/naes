"""Frozen 400-caption evaluation: validate labels, export all predictions, positional metrics."""
import argparse,csv,hashlib,json,re,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'negsplit/annotation'));sys.path.insert(0,str(ROOT/'negsplit'))
from score_annotations import cascade_predictions, evaluate, locate
from negsplit import load_negsplit,parse_captions,affirmed_raw
OUT=Path(__file__).resolve().parent/'outputs/decomposer_gold_evaluation'
WORD=re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
CUE=re.compile(r"\b(?:without|neither|never|not|no|none|lacks|lacking|absent|devoid)\b|\b\w+-free\b",re.I)
SCAFFOLD={'a','an','the','this','that','these','those','image','images','picture','photo','photograph','scene','there','is','are','was','were','of','in','on','it','shows','showing','features','featuring','contains','depicts','present','visible','included','shown','notably'}

def spans(text,part,within=None):
    part=(part or '').strip(' ,.;:')
    if not part:return []
    found=[(m.start(),m.end()) for m in re.finditer(r'(?<![A-Za-z0-9])'+re.escape(part)+r'(?![A-Za-z0-9])',text,re.I)]
    return [s for s in found if within is None or (s[0]>=within[0] and s[1]<=within[1])]


def regex_parse(text):
    m=CUE.search(text)
    if m is None:return dict(route='positive',negated='',neg_obj='',span=None)
    # One predeclared lexical baseline; no fitting or error-driven rule changes.
    rest=text[m.end():];stop=re.search(r'[.;]|,|\b(?:but|while|and)\b',rest,re.I)
    end=m.end()+stop.start() if stop else len(text)
    rem=text[:m.start()]+' '+text[end:]
    informative=[w.lower() for w in WORD.findall(rem) if w.lower() not in SCAFFOLD]
    subject_first=bool(re.search(r'\b(?:is|are|was|were)\s+not\s+(?:present|visible|shown|included|found|depicted|seen)\b',text,re.I))
    route='bare' if subject_first or not informative else 'hybrid'
    start=0 if route=='bare' else m.start();end=len(text) if route=='bare' else end
    if subject_first:obj=re.split(r'\b(?:is|are|was|were)\s+not\b',text,flags=re.I)[0].strip(' ,.;:')
    elif m.group().lower().endswith('-free'):obj=m.group()[:-5]
    else:obj=text[m.end():end].strip(' ,.;:')
    return dict(route=route,negated=text[start:end].strip(' ,.;:'),neg_obj=obj,span=(start,end))


def route_metrics(g,p):
    c=np.zeros((3,3),int);labels=['positive','hybrid','bare']
    for a,b in zip(g,p):c[labels.index(a),labels.index(b)]+=1
    f=[]
    for k in range(3):
        den=c[k].sum()+c[:,k].sum();f.append(2*c[k,k]/den if den else 0.)
    return 100*np.trace(c)/len(g),100*np.mean(f),c


def token_set(text,span):
    return {i for i,m in enumerate(WORD.finditer(text)) if span is not None and m.start()<span[1] and m.end()>span[0]}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--validate-only',action='store_true');ap.add_argument('--device',default='cuda')
    ap.add_argument('--refresh-legacy',action='store_true',help='Overwrite the saved legacy snapshot (annotation_final_*_scores.csv) with freshly computed values instead of asserting they match -- use only after an intentional gold-label correction, never to silently absorb an unrelated regression.')
    args=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    g=pd.read_csv(ROOT/'negsplit/annotation/annotate_me.csv',dtype=str).fillna('');assert len(g)==400 and g.id.nunique()==400
    issues=[];resolved={}
    for r in g.itertuples():
        ns=spans(r.text,r.negated);os=spans(r.text,r.neg_obj,within=ns[0] if r.route=='hybrid' and len(ns)==1 else None)
        if r.route not in ['positive','hybrid','bare']:issues.append(dict(id=r.id,source=r.source,field='route',issue='invalid_route',text=r.text,label=r.route))
        for field,label,ss in [('negated',r.negated,ns),('neg_obj',r.neg_obj,os)]:
            if r.route!='positive' and (not label or not ss):issues.append(dict(id=r.id,source=r.source,field=field,issue='missing_or_not_substring',text=r.text,label=label))
            if len(ss)>1:issues.append(dict(id=r.id,source=r.source,field=field,issue='ambiguous_repeated_substring',text=r.text,label=label))
            if r.route=='positive' and label:issues.append(dict(id=r.id,source=r.source,field=field,issue='positive_has_span',text=r.text,label=label))
        if r.route=='bare' and ns and ns[0]!=(0,len(r.text.rstrip(' ,.;:'))):issues.append(dict(id=r.id,source=r.source,field='negated',issue='bare_raw_differs_from_whole_sentence_convention',text=r.text,label=r.negated))
        resolved[r.id]=(ns,os)
    pd.DataFrame(issues,columns=['id','source','field','issue','text','label']).to_csv(OUT/'label_validation.csv',index=False)
    print('Validation:',pd.Series([r['issue'] for r in issues]).value_counts().to_dict(),flush=True)
    if args.validate_only:return
    (OUT/'COMPLETE').unlink(missing_ok=True);torch.set_num_threads(4)
    systems=[('regex_frozen',[regex_parse(t) for t in g.text],0)];device=args.device
    for checkpoint in ['scratch-v2','berttiny-pruned-v2','negsplit-scratch','negsplit-berttiny']:
        model,tok=load_negsplit(str(ROOT/'negsplit/checkpoints'/checkpoint),device=device)
        pred=parse_captions(g.text.tolist(),model,tok,device=device)
        systems.append((checkpoint,pred,sum(p.numel() for p in model.parameters())));del model,tok
    deb=ROOT/'data_pipeline_v2/checkpoints/deberta-decomposer-v2'
    # Existing cascade has no denied-object output; do not fabricate one.
    pred=cascade_predictions(g.text.tolist(),str(deb),str(ROOT/'decomposer'));systems.append(('deberta_rules_cascade',pred,None))
    records=[];metrics=[];legacy=[]
    canonical=g.copy();canonical.loc[canonical.route=='bare','negated']=canonical.loc[canonical.route=='bare','text']
    canonical['affirmed']=[r.text if r.route=='positive' else ('' if r.route=='bare' else affirmed_raw(r.text,*locate(r.text,r.negated))) for r in g.itertuples()]
    for name,pred,params in systems:
        if name in ['scratch-v2','berttiny-pruned-v2']:
            legacy.append(evaluate('NegSplit ('+name+')',canonical,pred))
        for i,r in enumerate(g.itertuples()):
            p=pred[i];ns,os=resolved[r.id]
            pns=spans(r.text,p.get('negated'));pns=pns if len(pns)==1 else []
            pos=spans(r.text,p.get('neg_obj'),within=pns[0] if pns else None)
            rec=dict(system=name,id=r.id,source=r.source,text=r.text,gold_route=r.route,pred_route=p['route'],gold_negated=r.negated,pred_negated=p.get('negated') or '',gold_neg_obj=r.neg_obj,pred_neg_obj=p.get('neg_obj') or '',parameters=params)
            for field,gs,ps in [('negated_raw',ns,pns),('negated_canonical',[(0,len(r.text))] if r.route=='bare' else ns,pns),('neg_obj',os,pos)]:
                valid=r.route!='positive' and len(gs)==1 and name!='deberta_rules_cascade' if field=='neg_obj' else r.route!='positive' and len(gs)==1
                rec[field+'_eligible']=valid
                if valid:
                    a=token_set(r.text,gs[0]);bb=token_set(r.text,ps[0] if len(ps)==1 else None);hit=len(a&bb);rec[field+'_f1']=2*hit/(len(a)+len(bb)) if a or bb else 1.;rec[field+'_token_em']=int(a==bb);rec[field+'_tp']=hit;rec[field+'_gold_tokens']=len(a);rec[field+'_pred_tokens']=len(bb)
            records.append(rec)
        sub=pd.DataFrame([r for r in records if r['system']==name])
        groups=[('all',sub)]+[('source:'+src,v) for src,v in sub.groupby('source')]+[('route:'+rt,v) for rt,v in sub.groupby('gold_route')]
        for group,ss in groups:
            acc,mf,conf=route_metrics(ss.gold_route,ss.pred_route);row=dict(system=name,group=group,n=len(ss),route_accuracy=acc,route_macro_f1=mf)
            for field in ['negated_raw','negated_canonical','neg_obj']:
                valid=ss[ss[field+'_eligible']];row[field+'_n']=len(valid)
                if len(valid):
                    row[field+'_token_em']=100*valid[field+'_token_em'].mean();row[field+'_macro_token_f1']=100*valid[field+'_f1'].mean();den=valid[field+'_gold_tokens'].sum()+valid[field+'_pred_tokens'].sum();row[field+'_micro_token_f1']=100*2*valid[field+'_tp'].sum()/den if den else 100.
            metrics.append(row)
            if group=='all':pd.DataFrame(conf,index=['positive','hybrid','bare'],columns=['positive','hybrid','bare']).to_csv(OUT/(name+'_confusion.csv'))
    pd.DataFrame(records).to_csv(OUT/'complete_predictions.csv',index=False);pd.DataFrame(metrics).to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(legacy).to_csv(OUT/'legacy_metric_replay.csv',index=False)
    for row in legacy:
        file='annotation_final_scratch_scores.csv' if 'scratch' in row['system'] else 'annotation_final_berttiny_scores.csv'
        path=ROOT/'negsplit/annotation'/file
        if args.refresh_legacy:
            old=pd.read_csv(path)
            fresh=old.copy();fresh.iloc[0]=[row.get(c,old.iloc[0][c]) for c in old.columns]
            fresh.to_csv(path,index=False)
            print(f'[refresh-legacy] updated {file} from the corrected gold set',flush=True)
        else:
            old=pd.read_csv(path).iloc[0]
            for key in ['route_acc','negated_em','negated_f1','neg_obj_em','neg_obj_f1']:assert abs(row[key]-old[key])<1e-9,(file,key,row[key],old[key])
    (OUT/'metadata.json').write_text(json.dumps(dict(annotation='User-confirmed: two annotators labeled disjoint halves of 200 captions each from scratch, text-only, using provided guidelines, without model-prefilled labels',gold_sha256=hashlib.sha256((ROOT/'negsplit/annotation/annotate_me.csv').read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),device=device,baseline='Frozen lexical cue/scaffolding parser, specified before inspecting predictions; no tuning on the gold set',span_metric='Position-sensitive lexical-token overlap and exact equality of token-index sets; punctuation excluded; case-insensitive word-boundary substring location; hybrid objects located inside gold negated span; ambiguous/missing gold locations excluded and counted',conventions='Raw annotated negated spans and existing whole-caption bare convention evaluated separately; two gold labels corrected 2026-10-07 (id 220 negated span "pictures"->"pictured", id 304 neg_obj "airplane"->"airplanes"); cascade has no denied-object output'),indent=2))
    (OUT/'COMPLETE').write_text('Complete\n');print(pd.DataFrame(metrics).query("group=='all'").to_string(index=False),flush=True)

if __name__=='__main__':main()
