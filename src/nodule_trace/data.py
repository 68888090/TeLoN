"""Deterministic family-balanced windows; synthetic labelled bags share one text."""
from pathlib import Path
from collections import defaultdict
from datetime import date
import hashlib,json,math
import numpy as np
import torch

from .geometry import channels
from torch.utils.data import Dataset

def read(p):return json.loads(Path(p).read_text())
def seed(*parts):return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:4],'little')
def load_lines(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]
def move(x,device):
    if torch.is_tensor(x):return x.to(device,non_blocking=True)
    if isinstance(x,dict):return {k:move(v,device) for k,v in x.items()}
    return x

class Catalog:
    def __init__(self, root):
        self.root = Path(root).resolve()
        labels = self.root / 'labels'
        self.rows = load_lines(labels/'train_queries.jsonl')
        self.dev = load_lines(labels/'dev_queries.jsonl')
        validate_patients(self.rows, self.dev)
        validate_rows(self.rows)
        validate_rows(self.dev, require_both=True)
        self.dev_bags = load_lines(labels/'dev_query_bags.jsonl')
        validate_bags(self.dev_bags, self.dev)
        self.bank = read(self.root/'wording_bank.json')
        self.qbank=read(labels/'QUERY_TOKEN_BANK.json');self.fbank=read(labels/'FACT_TOKEN_BANK.json')
        self.specs=read(labels/'QUERY_SPECS.json')
        self.by_family=defaultdict(list)
        for i,r in enumerate(self.rows):self.by_family[r['family']].append(i)
        primary=set(self.specs['joint_primary'])
        controls=set(self.specs['clinical_controls'])
        auxiliary=set(self.specs['type_auxiliary'])
        if set(self.by_family) != primary | controls | auxiliary:
            raise ValueError('Training query families must match the families in QUERY_SPECS.json')
        if not primary or not {'G', 'S', 'G_AND_S'} <= controls or auxiliary != {f'{p}_D{i}' for p in ('E', 'L') for i in range(3)}:
            raise ValueError('Require joint queries, the three core controls and six density auxiliaries')
        if primary & controls or primary & auxiliary or controls & auxiliary:
            raise ValueError('Training family groups must be disjoint')
        for family in self.by_family:
            if len({bool(self.rows[i]['early_path']) for i in self.by_family[family]}) != 1:
                raise ValueError(f'Mixed single-visit and paired training rows in {family}')
            for i in range(64):
                validate_tokens(self.qbank[f'{family}/train/{i}'])
            validate_tokens(self.qbank[f'{family}/dev_unseen_wording/0'])
            validate_tokens(self.qbank[f'{family}/dev_canonical/0'])
            variants = self.bank[family]
            if len(variants['train']) < 3:
                raise ValueError(f'{family} requires at least three training wordings')
            for variant in variants['train']:
                validate_tokens(variant)
                if variant.get('family') != family:
                    raise ValueError(f'Training wording has an inconsistent family: {family}')
        for family in ('G', 'S', 'G_AND_S'):
            if len(self.bank[family]['dev']) != 4:
                raise ValueError(f'{family} requires four DEV wordings')
            for variant in self.bank[family]['dev']:
                validate_tokens(variant)
        self.weights={f:w/len(group) for group,w in [(primary,.8),(controls,.1),(auxiliary,.1)] for f in sorted(group)}
        self.record_index={r['record_id']:i for i,r in enumerate(self.rows)}
        self.natural=defaultdict(list);self.controlled=defaultdict(list)
        natural = load_lines(labels/'train_query_bags.jsonl')
        validate_bags(natural, self.rows)
        for r in natural:
            if r['candidate_count']<=16:self.natural[r['family']].append(r)
        grouped=defaultdict(list)
        controlled = load_lines(labels/'train_controlled_joint_bags.jsonl')
        validate_bags(controlled, self.rows)
        for r in controlled:
            if r['candidate_count']<=8:grouped[r['bag_id'].rsplit(':',1)[0]].append(r)
        for pair in grouped.values():
            assert len(pair)==2 and pair[0]['query_key']==pair[1]['query_key']
            self.controlled[pair[0]['family']].append(pair)
        self.orders={f:np.random.default_rng(seed('reservoir',f)).permutation(indices) for f,indices in self.by_family.items()}
        self.candidates=read(labels/'train_correct_candidate_views.json')
        paths = {r[k] for r in self.rows + self.dev for k in ('early_path','late_path') if r[k] is not None}
        paths.update(v[k] for options in self.candidates.values() for v in options for k in ('early_path','late_path') if v[k] is not None)
        self.signatures = {}
        for key in sorted(paths):
            path = self.root / key
            if not path.is_file():
                raise ValueError(f'Crop file is missing: {key}')
            stat = path.stat()
            self.signatures[key] = (stat.st_size, stat.st_mtime_ns)
        for r in self.rows:
            fact = hashlib.sha256(r['fact_recovery_target'].encode()).hexdigest()
            if fact not in self.fbank:
                raise ValueError(f'Missing fact token entry for {r["record_id"]}')
        for fact in {hashlib.sha256(r['fact_recovery_target'].encode()).hexdigest() for r in self.rows}:
            validate_tokens(self.fbank[fact], encoder=False)
        self.weights = {f: .5 * weight for f, weight in self.weights.items()}
        for family, weight in [('G', .10), ('S', .15), ('G_AND_S', .25)]:
            self.weights[family] += weight

    def load_crop(self, key):
        path = self.root / key
        stat = path.stat()
        if self.signatures[key] != (stat.st_size, stat.st_mtime_ns):
            raise ValueError(f'Crop changed during the run: {key}')
        with np.load(path, allow_pickle=False) as data:
            return torch.from_numpy(channels(data['ct'], data['mask']))

    def schedule(self,epoch,windows=1280,block=16):
        exact={f:windows*w for f,w in self.weights.items()};counts={f:int(v) for f,v in exact.items()}
        left=windows-sum(counts.values())
        for f in sorted(counts,key=lambda f:(-(exact[f]-counts[f]),f))[:left]:counts[f]+=1
        families=[f for f,n in counts.items() for _ in range(n)]
        np.random.default_rng(seed(epoch,'window-order')).shuffle(families)
        offsets={f:(epoch-1)*counts[f]*block for f in counts};seen=defaultdict(int)
        table=[]
        for f in families:
            n=offsets[f]+seen[f]*block;pool=self.orders[f]
            table.append((f,pool[(np.arange(block)+n)%len(pool)].tolist()))
            seen[f]+=1
        return table,counts

def padded(sequences,value=0):
    out=torch.full((len(sequences),max(map(len,sequences))),value,dtype=torch.long)
    for i,s in enumerate(sequences):out[i,:len(s)]=torch.tensor(s)
    return out

def teacher_batch(bank,task):
    ids=padded([r['decoder_input_ids'] for r in bank]);target=padded([r['decoder_target_ids'] for r in bank],-100)
    valid=ids!=0;weights=torch.zeros_like(ids,dtype=torch.float32);clauses=torch.full_like(ids,-1)
    for i,r in enumerate(bank):
        n=len(r['decoder_input_ids'])
        weights[i,:n]=torch.tensor(r.get('target_loss_weights',[1.]*n))
        clauses[i,:n]=torch.tensor(r.get('target_clause_ids',[0]*n))
    return dict(input_ids=ids,targets=target,valid=valid,weights=weights,clauses=clauses,task=task)

class Windows(Dataset):
    def __init__(self,catalog,epoch,rank,world,start=0,windows=1280,per_rank=4):
        assert world*per_rank==16
        self.catalog=catalog;self.epoch=epoch;self.rank=rank;self.world=world;self.start=start;self.per_rank=per_rank
        self.table,self.counts=catalog.schedule(epoch,windows,world*per_rank)
    def __len__(self):
        return len(self.table) - self.start

    def load(self, path):
        return self.catalog.load_crop(path)

    def __getitem__(self,index):
        index+=self.start;family,indices=self.table[index]
        rng=np.random.default_rng(seed(self.epoch,index,'known-bags'))
        bags=[]
        primary=family in self.catalog.specs['joint_primary']
        selected=[]
        if primary and index%2 and self.catalog.controlled[family]:
            pool=self.catalog.controlled[family]
            selected=pool[int(rng.integers(len(pool)))]
        elif primary and self.catalog.natural[family]:
            pool=self.catalog.natural[family]
            selected=[pool[int(rng.integers(len(pool)))]]
        if selected:
            anchor=list(dict.fromkeys(rid for bag in selected for rid in bag['candidate_record_ids']))
            assert len(anchor)<=16
            anchor_indices=[self.catalog.record_index[rid] for rid in anchor]
            indices=(anchor_indices+[i for i in indices if i not in anchor_indices]+indices)[:16]
            slots={self.catalog.rows[i]['record_id']:j for j,i in reversed(list(enumerate(indices)))}
            for bag in selected:
                ix=[slots[rid] for rid in bag['candidate_record_ids']]
                assert int(not any(self.catalog.rows[indices[i]]['match_label'] for i in ix))==bag['no_target_label']
                bags.append((ix,bag['no_target_label']))
        allrows=[self.catalog.rows[i] for i in indices]
        rr=allrows[self.rank*self.per_rank:(self.rank+1)*self.per_rank]
        if primary and not bags:
            neg=[i for i,r in enumerate(allrows) if r['match_label']==0]
            pos=[i for i,r in enumerate(allrows) if r['match_label']==1]
            if neg:bags.append((neg,1))
            if pos:bags.append((list(range(len(allrows))),0))
        template=seed(self.epoch,index,family,'wording')%64
        token=self.catalog.qbank[f'{family}/train/{template}']
        early,late=[],[]
        for slot,r in enumerate(rr):
            a,b=r['early_path'],r['late_path']
            options=self.catalog.candidates.get(r.get('pair_id'),[])
            view_rng=np.random.default_rng(seed(self.epoch,index,self.rank,slot,'view'))
            if options and view_rng.random()<.5:
                view=options[int(view_rng.integers(len(options)))];a,b=view['early_path'],view['late_path']
            aa=None if a is None else self.load(a);bb=self.load(b)
            rot=int(view_rng.integers(4));flip=[d for d in (1,2,3) if view_rng.integers(2)]
            def augment(x):
                x=torch.rot90(x,rot,(2,3));return (x.flip(flip) if flip else x).contiguous()
            if aa is not None:early.append(augment(aa))
            late.append(augment(bb))
        assert not early or len(early)==len(late)
        ids=torch.tensor(token['encoder_input_ids'],dtype=torch.long)[None].expand(len(rr),-1).clone()
        facts=[self.catalog.fbank[hashlib.sha256(r['fact_recovery_target'].encode()).hexdigest()] for r in rr]
        batch=dict(early=torch.stack(early) if early else None,late=torch.stack(late),ids=ids,text_valid=ids!=0,
                   target=torch.tensor([r['match_label'] for r in rr]),scope_target=torch.tensor([r['temporal_scope_target'] for r in rr]),
                   early_scope_target=torch.tensor([r['early_scope_target'] for r in rr]),fact=teacher_batch(facts,0),
                   sentence=teacher_batch([token]*len(rr),1),bag_groups=bags,class_ids=None,density_target=None,
                   window=index,family=family,record_indices=indices)
        phase=rr[0].get('density_phase')
        if phase is not None:
            phrases=[self.catalog.qbank[f'{phase}_D{k}/train/{template}']['encoder_input_ids'] for _ in rr for k in range(3)]
            p=padded(phrases);batch['class_ids']=p.reshape(len(rr),3,-1)
            batch['density_target']=torch.tensor([r['density_target'] for r in rr])
        return batch


class PairedWindows(Windows):
    def __init__(self,catalog,epoch,windows=640):
        super().__init__(catalog,epoch,0,1,windows=windows,per_rank=16)
    def __getitem__(self,index):
        b=super().__getitem__(index);f=b['family'];i=index+self.start
        rng=np.random.default_rng(seed(self.epoch,i,f,'equivalent-pair'))
        variants=self.catalog.bank[f]['train']
        # Alternate canonical/full pairs and two independently selected full forms.
        first=0 if (self.epoch+i)%2==0 else int(rng.integers(1,len(variants)))
        second=int(rng.integers(1,len(variants)))
        if second==first:second=1+second%(len(variants)-1)
        v=[variants[first],variants[second]]
        tokens=padded([x['encoder_input_ids'] for x in v]);n=len(b['target'])
        b['paired_ids']=tokens[:,None,:].expand(2,n,-1).reshape(2*n,-1).clone()
        b['paired_sentence']=teacher_batch([v[0]]*n+[v[1]]*n,1)
        b['wording_indices']=[first,second]
        assert v[0]['family']==v[1]['family']==f and first!=second
        return b


def validate_patients(train, dev):
    train_keys = {r.get('patient_key') for r in train}
    dev_keys = {r.get('patient_key') for r in dev}
    if any(not isinstance(key, str) or not key.strip() for key in train_keys | dev_keys):
        raise ValueError('Every record must specify a nonempty patient_key')
    if train_keys & dev_keys:
        raise ValueError('TRAIN and DEV patient overlap')


def validate_rows(rows, require_both=False):
    if not rows or len({r['record_id'] for r in rows}) != len(rows):
        raise ValueError('Each split needs nonempty, uniquely identified query rows')
    for row in rows:
        for field in ('match_label', 'temporal_scope_target', 'early_scope_target'):
            if row[field] not in (0, 1):
                raise ValueError(f'{field} must be binary. Omit queries with unknown/inapplicable labels')
        if (not row['late_path'] or (require_both and not row['early_path'])
                or (row['temporal_scope_target'] and not row['early_path'])):
            raise ValueError('Required CT visit is missing')
        if row['early_path'] and date.fromisoformat(row['early_date']) >= date.fromisoformat(row['late_date']):
            raise ValueError('The earlier scan must precede the later scan')
        if row.get('density_phase') is not None:
            if row['density_phase'] not in ('E', 'L') or row.get('density_target') not in (0, 1, 2):
                raise ValueError('Invalid density auxiliary label')


def validate_bags(bags, rows):
    reference = {row['record_id']: row for row in rows}
    for bag in bags:
        ids = bag['candidate_record_ids']
        if len(ids) != bag['candidate_count'] or not ids or len(set(ids)) != len(ids):
            raise ValueError('Invalid candidate bag')
        if any(i not in reference or reference[i]['family'] != bag['family'] for i in ids):
            raise ValueError('Bag references an invalid record or mixes query families')
        labels = [reference[i]['match_label'] for i in ids]
        if labels != bag['candidate_match_labels'] or bag['no_target_label'] != int(not any(labels)):
            raise ValueError('Bag labels are inconsistent with its candidate rows')


def validate_tokens(variant, encoder=True):
    if encoder:
        ids = variant['encoder_input_ids']
        if not 2 <= len(ids) <= 256 or ids[0] != 101 or ids[-1] != 102:
            raise ValueError('Encoder input must have 2–256 tokens including CLS and SEP')
    lengths = {len(variant[k]) for k in ('decoder_input_ids', 'decoder_target_ids')}
    for key in ('target_loss_weights','target_clause_ids'):
        if key in variant:
            lengths.add(len(variant[key]))
    if len(lengths) != 1 or not 1 <= min(lengths) <= 256:
        raise ValueError('Decoder token arrays must align and have length 1–256')
