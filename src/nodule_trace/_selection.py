"""Internal DEV model selection for the B/E7 training recipe."""
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, f1_score

from .data import padded
from .model import tree_map

FAMILIES = ('G', 'S', 'G_AND_S')
INHERITED = {'G': .32874488830566406, 'S': .18025091290473938, 'G_AND_S': 0.06853749603033066}


def pad(sequences, device):
    return padded(sequences).to(device)


def binary(y,s,threshold=.5):
    y=np.asarray(y,dtype=int);s=np.asarray(s,float)
    if not len(y):return {'n':0,'AUC':None,'AP':None}
    assert np.isfinite(s).all()
    tn,fp,fn,tp=confusion_matrix(y,s>=threshold,labels=[0,1]).ravel().tolist()
    return dict(n=len(y),positive=int(y.sum()),AUC=float(roc_auc_score(y,s)) if len(set(y))==2 else None,
                AP=float(average_precision_score(y,s)) if y.sum() else None,TP=tp,FP=fp,FN=fn,TN=tn,
                recall=tp/(tp+fn) if tp+fn else None,precision=tp/(tp+fp) if tp+fp else None,
                specificity=tn/(tn+fp) if tn+fp else None,accuracy=(tp+tn)/len(y))

def mean(values):
    vv=[v for v in values if v is not None]
    return float(np.mean(vv)) if vv else None

def base_metrics(model, data, device):
    model.eval();bank=data.qbank
    catalog=data.specs
    primary=catalog['joint_primary']
    families=['G','S','G_AND_S']+catalog['type_auxiliary']+primary
    records=data.dev
    records=[r for r in records if r['family'] in families]
    groups=defaultdict(list)
    for r in records:groups[(r['early_path'],r['late_path'])].append(r)
    local=[]
    for (a,b),rr in sorted(groups.items()):
        aa=data.load_crop(a)[None].to(device)
        bb=data.load_crop(b)[None].to(device)
        with torch.cuda.amp.autocast():obs=model.encode(aa,bb)
        for off in range(0,len(rr),4):
            rows=rr[off:off+4]
            ids=pad([bank[r['family']+'/dev_unseen_wording/0']['encoder_input_ids'] for r in rows],device)
            with torch.cuda.amp.autocast():
                out=model.query(tree_map(obs,lambda t:t.expand(len(rows),*t.shape[1:])),ids,ids!=0,True,False)[-1]
            for j,r in enumerate(rows):
                local.append(dict(record_id=r['record_id'],family=r['family'],patient_key=r['patient_key'],
                    early_path=a,late_path=b,target=r['match_label'],density_target=r.get('density_target',-1),
                    endpoint_path=a if r.get('density_phase')=='E' else b,
                    conditional=float(out['conditional_probability'][j]),joint=float(out['joint_probability'][j]),
                    scope=int(out['scope_logit'][j]>=0),early_scope=int(out['early_scope_logit'][j]>=0),
                    scope_target=r['temporal_scope_target'],early_scope_target=r['early_scope_target'],
                    state=out['state'][j].float().cpu().numpy()))
    allrows = local
    byf={f:[r for r in allrows if r['family']==f] for f in families}
    metrics={f:binary([r['target'] for r in rr],[r['conditional'] for r in rr]) for f,rr in byf.items()}
    types={}
    for phase in ['E','L']:
        endpoints=defaultdict(dict)
        for k in range(3):
            for r in byf[f'{phase}_D{k}']:endpoints[r['endpoint_path']][k]=r
        y=[];pred=[]
        for path,dd in sorted(endpoints.items()):
            assert len(dd)==3
            y.append(dd[0]['density_target']);pred.append(int(np.argmax([dd[k]['conditional'] for k in range(3)])))
        types[phase]=dict(n_unique_endpoints=len(y),class_counts=np.bincount(y,minlength=3).tolist(),
            accuracy=float(np.mean(np.asarray(y)==pred)),macro_F1=float(f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)),
            confusion=confusion_matrix(y,pred,labels=[0,1,2]).tolist())
    lookup={r['record_id']:r for r in allrows};bag_rows=[]
    for bag in data.dev_bags:
        if not all(k in lookup for k in bag['candidate_record_ids']):continue
        rr=[lookup[k] for k in bag['candidate_record_ids']]
        assert [r['target'] for r in rr]==bag['candidate_match_labels']
        states=torch.tensor(np.stack([r['state'] for r in rr]),device=device)
        scores=torch.logit(torch.tensor([r['joint'] for r in rr],device=device).clamp(1e-6,1-1e-6))
        probability=float(model.null_logit(states,scores).sigmoid())
        bag_rows.append(dict(bag_id=bag['bag_id'],family=bag['family'],target=bag['no_target_label'],
                             probability=probability,candidate_count=len(rr)))
    null_metrics={}
    for f in primary:
        rr=[r for r in bag_rows if r['family']==f]
        m=binary([r['target'] for r in rr],[r['probability'] for r in rr])
        m['balanced_accuracy']=.5*(m['recall']+m['specificity']) if m.get('recall') is not None and m.get('specificity') is not None else None
        null_metrics[f]=m
    # Eligibility follows immutable DEV labels. Single-class families are
    # reported honestly and excluded from AUC/BAcc denominators.
    primary_auc=mean([metrics[f]['AUC'] for f in primary])
    control_auc=mean([metrics[f]['AUC'] for f in ['G','S','G_AND_S']])
    null_bacc=mean([null_metrics[f]['balanced_accuracy'] for f in primary])
    assert primary_auc is not None and control_auc is not None and null_bacc is not None
    score=.6*primary_auc+.2*control_auc+.2*null_bacc
    result=dict(selection_score=score,families=metrics,density=types,
                joint_primary_macro_AUC=primary_auc,control_macro_AUC=control_auc,
                joint_rejection_macro_balanced_accuracy=null_bacc,
                joint_primary_AUC_families=sum(metrics[f]['AUC'] is not None for f in primary),
                joint_rejection=null_metrics,joint_reference_bags=len(bag_rows),
                joint_rejection_scope='Same full query, all-known annotated tracks in one internalDEV patient/date pair; not exhaustive whole-lung truth',
                temporal_scope_accuracy=float(np.mean([r['scope']==r['scope_target'] for r in allrows])),
                early_scope_accuracy=float(np.mean([r['early_scope']==r['early_scope_target'] for r in allrows])),
                TEST_used=False,DEV_wording='unseen wording0, fixed before training')
    return result

@torch.inference_mode()
def evaluate(model, data, device, epoch):
    model.eval()
    base=base_metrics(model,data,device)
    records=data.dev
    records=[r for r in records if r['family'] in FAMILIES]
    groups=defaultdict(list)
    for r in records:groups[r['early_path'],r['late_path']].append(r)
    bank=data.bank;old=data.qbank
    panel=[]
    for (a,b),rr in sorted(groups.items()):
        aa=data.load_crop(a)[None].to(device);bb=data.load_crop(b)[None].to(device)
        with torch.cuda.amp.autocast():obs=model.encode(aa,bb)
        queries=[(r,name,entry) for r in rr for name,entry in [('canonical',old[r['family']+'/dev_canonical/0'])]+[(f'dev{i}',v) for i,v in enumerate(bank[r['family']]['dev'])]]
        for off in range(0,len(queries),4):
            qq=queries[off:off+4];ids=pad([v['encoder_input_ids'] for r,name,v in qq],device)
            with torch.cuda.amp.autocast():out=model.query(tree_map(obs,lambda t:t.expand(len(qq),*t.shape[1:])),ids,ids!=0,True,False)[-1]
            for j,(r,name,_) in enumerate(qq):
                panel.append(dict(record_id=r['record_id'],patient=r['patient_key'],family=r['family'],wording=name,target=r['match_label'],probability=float(out['conditional_probability'][j])))
    stats={};agreement=[];allauc=[]
    for f in FAMILIES:
        stats[f]={};canonical={r['record_id']:r for r in panel if r['family']==f and r['wording']=='canonical'}
        for name in ['canonical']+[f'dev{i}' for i in range(4)]:
            rr=[r for r in panel if r['family']==f and r['wording']==name];t=INHERITED[f]
            m=binary([r['target'] for r in rr],[r['probability'] for r in rr],t)
            if name!='canonical':
                m['decision_agreement']=float(np.mean([(r['probability']>=t)==(canonical[r['record_id']]['probability']>=t) for r in rr]));agreement.append(m['decision_agreement'])
                m['mean_absolute_score_difference']=float(np.mean([abs(r['probability']-canonical[r['record_id']]['probability']) for r in rr]))
            stats[f][name]=m
            if m['AUC'] is not None:allauc.append(m['AUC'])
    canonical_auc=mean([stats[f]['canonical']['AUC'] for f in FAMILIES])
    a=float(np.mean(allauc));agree=float(np.mean(agreement));score=.75*a+.25*agree
    result=dict(epoch=epoch,original_DEV=base,wording=stats,canonical_core_macro_AUC=canonical_auc,
                wording_macro_AUC=a,wording_decision_agreement=agree,selection_score=score,TEST_used=False,
                frozen_thresholds={f:INHERITED[f] for f in FAMILIES},patients=len({r['patient'] for r in panel}),panel_rows=len(panel))
    return result

def eligible(result,baseline,protocol):
    t=protocol['selection']['guardrails'];reasons=[]
    if result['canonical_core_macro_AUC']<baseline['canonical_core_macro_AUC']-t['canonical_core_macro_AUC_drop']:reasons.append('canonical_core_AUC')
    for f in ['S','G_AND_S']:
        if result['wording'][f]['canonical']['AUC']<baseline['wording'][f]['canonical']['AUC']-t['individual_S_GS_AUC_drop']:reasons.append(f+'_AUC')
    for key,tolerance in [('joint_primary_macro_AUC',t['original_primary_macro_AUC_drop']),('joint_rejection_macro_balanced_accuracy',t['reference_null_BAcc_drop'])]:
        if result['original_DEV'][key]<baseline['original_DEV'][key]-tolerance:reasons.append(key)
    return not reasons,reasons
