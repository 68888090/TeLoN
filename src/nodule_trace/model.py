"""B/E7 text fusion and paired-wording training objective."""
import contextlib
import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertModel

from .fusion import BudgetedSpatialTokenizer, TriStreamFusionBlock, SharedQueryStateHead, masked_pool
from .losses import reconstruction_per_example

SCALES = (0, 2, 4)


def tree_map(x,fn):
    if torch.is_tensor(x):return fn(x)
    if isinstance(x,dict):return {k:tree_map(v,fn) for k,v in x.items()}
    if isinstance(x,list):return [tree_map(v,fn) for v in x]
    return x

class StateRecovery(nn.Module):
    def __init__(self,vocab=21128,max_length=96):
        super().__init__();self.max_length=max_length
        self.embedding=nn.Embedding(vocab,128,padding_idx=0)
        self.position=nn.Embedding(max_length,128);self.task=nn.Embedding(2,128)
        self.memory=nn.Linear(640,8*128);self.memory_position=nn.Parameter(torch.randn(1,8,128)*.02)
        layer=nn.TransformerDecoderLayer(128,4,512,.1,activation='gelu',batch_first=True,norm_first=True)
        self.decoder=nn.TransformerDecoder(layer,2,norm=nn.LayerNorm(128))
        self.output_bias=nn.Parameter(torch.zeros(vocab))
        # A tied language head must not inherit nn.Embedding's unit-scale
        # initialization, which produces extreme previous-token copy logits.
        nn.init.normal_(self.embedding.weight,std=.02)
        nn.init.normal_(self.position.weight,std=.02)
        nn.init.normal_(self.task.weight,std=.02)
        with torch.no_grad():self.embedding.weight[0].zero_()

    def forward(self,state,ids,valid,task):
        length=ids.shape[1]
        if length>self.max_length or not valid.any(1).all():raise ValueError('Invalid causal recovery input')
        x=self.embedding(ids)+self.position(torch.arange(length,device=ids.device))[None]+self.task.weight[task]
        memory=self.memory(state).reshape(-1,8,128)+self.memory_position
        causal=torch.ones(length,length,device=ids.device,dtype=torch.bool).triu(1)
        out=self.decoder(x,memory,tgt_mask=causal,tgt_key_padding_mask=~valid.bool())
        return nn.functional.linear(out,self.embedding.weight,self.output_bias)

    @torch.no_grad()
    def generate(self,state,task=0,bos=101,eos=102):
        ids=torch.full((len(state),1),bos,device=state.device,dtype=torch.long)
        ended=torch.zeros(len(state),device=state.device,dtype=torch.bool)
        for _ in range(self.max_length):
            logits=self(state,ids,ids!=0,task)[:,-1]
            token=logits.float().argmax(-1);token=torch.where(ended,torch.full_like(token,eos),token)
            ids=torch.cat((ids,token[:,None]),1);ended|=token==eos
            if ended.all():break
        return ids[:,1:]

class ConditionalNoduleTrace(nn.Module):
    def __init__(self, image, bert_config):
        super().__init__();self.image=image;self.image_frozen=True
        self.bert=BertModel(bert_config, add_pooling_layer=False)
        self.bert.requires_grad_(False)
        for layer in self.bert.encoder.layer[-4:]:layer.requires_grad_(True)
        self.text_projection=nn.Sequential(nn.Linear(768,128),nn.LayerNorm(128))
        self.current_tokenizers=nn.ModuleList(BudgetedSpatialTokenizer(c,g) for c,g in zip((384,96,48),(4,6,8)))
        self.pair_tokenizers=nn.ModuleList(BudgetedSpatialTokenizer(128,g) for g in (4,6,8))
        self.fusion=nn.ModuleList(TriStreamFusionBlock() for _ in range(3))
        self.state_head=SharedQueryStateHead();self.recovery=StateRecovery(self.bert.config.vocab_size)
        self.pair_reference_adapters=nn.ModuleList(nn.Sequential(nn.LayerNorm(257),nn.Linear(257,256)) for _ in range(3))
        for adapter in self.pair_reference_adapters:
            nn.init.zeros_(adapter[-1].weight);nn.init.zeros_(adapter[-1].bias)
        self.scope_head=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))
        self.configure_stage(1)

    def configure_stage(self,stage):
        self.image_frozen=stage==1;self.image.requires_grad_(not self.image_frozen)
        if self.image_frozen:self.image.eval()

    def train(self,mode=True):
        super().train(mode)
        if self.image_frozen:self.image.eval()
        return self

    def endpoint(self, x, return_mask=False):
        with torch.no_grad() if self.image_frozen else contextlib.nullcontext():
            out=self.image.forward_single(x)
            visit=self.image.cached_visit(out)
        current=[m(out['features'][i])['tokens'] for m,i in zip(self.current_tokenizers,SCALES)]
        result = dict(visit=visit, current=current)
        if return_mask:
            result["mask"] = out["seg_logits"][-1].float().sigmoid() >= .5
        return result

    def observations(self,early,late):
        if early is None:return dict(current=late['current'],evidence=None,paired=None,reference_states=None,pair_logit=None)
        local=[];evidence=[]
        with torch.no_grad() if self.image_frozen else contextlib.nullcontext():
            for i,module in enumerate(self.image.common_interactions):
                p,e=module(early['visit']['tokens'][i],late['visit']['tokens'][i],
                    self.image.common_context(early['visit']['context'][i],late['visit']['context'][i]))
                local.append(p);evidence.append(e)
            def promote(visit):
                return {k:([t.float() for t in v] if isinstance(v,list) else v.float()) for k,v in visit.items()}
            anchor=self.image.pair_from_cache(promote(early['visit']),promote(late['visit']))
        paired=[]
        for m,i in zip(self.pair_tokenizers,SCALES):
            p=local[i];g=self.image.common_interactions[i].grid
            assert p.shape[1]==g**3
            paired.append(m(p.transpose(1,2).reshape(len(p),128,g,g,g))['tokens'])
        return dict(current=late['current'],evidence=evidence,paired=paired,
                    reference_states=anchor['shared_temporal_states'],pair_logit=anchor['logits']['pair'][-1])



class TraceModel(ConditionalNoduleTrace):
    def __init__(self, image, bert_config):
        super().__init__(image,bert_config)
        self.phase_embeddings=nn.Parameter(torch.zeros(2,128))
        self.early_scope_head=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))
        nn.init.zeros_(self.early_scope_head[-1].weight);nn.init.constant_(self.early_scope_head[-1].bias,-6.)
        self.no_target_head=nn.Sequential(nn.LayerNorm(1283),nn.Linear(1283,256),nn.SiLU(),nn.Dropout(.1),nn.Linear(256,1))
        nn.init.zeros_(self.no_target_head[-1].weight);nn.init.constant_(self.no_target_head[-1].bias,-4.)
        self.configure_stage(1)

    def encode(self,early,late):
        a=None if early is None else self.endpoint(early)
        b=self.endpoint(late)
        out=self.observations(a,b)
        out['early_current']=None if a is None else a['current']
        return out

    def query(self,observations,ids,valid,deterministic=False,all_depths=True):
        text=self.text_projection(self.bert(input_ids=ids,attention_mask=valid.long()).last_hidden_state)
        with torch.cuda.amp.autocast(enabled=False):
            pooled=masked_pool(text.float(),valid)
            scope_logit=self.scope_head(pooled).squeeze(-1)
            early_logit=self.early_scope_head(pooled).squeeze(-1)
        temporal_scope=scope_logit.detach().sigmoid()>=.5
        read_early=early_logit.detach().sigmoid()>=.5
        h=text.new_zeros(len(text),256);outputs=[];j=0
        for i in range(5):
            if observations['evidence'] is not None:
                h=self.image.shared_temporal_gru(observations['evidence'][i],h)
            if i not in SCALES:continue
            p=None if observations['paired'] is None else observations['paired'][j]
            reference=h
            if p is not None:
                x=torch.cat((observations['reference_states'][i].detach().float(),observations['pair_logit'].detach().float()[:,None]),-1)
                reference=h+self.pair_reference_adapters[j](x)
            current=observations['current'][j]+self.phase_embeddings[1]
            current_valid=None
            if observations.get('early_current') is not None:
                early=observations['early_current'][j]+self.phase_embeddings[0]
                current=torch.cat((early,current),1)
                current_valid=torch.cat((read_early[:,None].expand(-1,early.shape[1]),
                                         torch.ones(current.shape[0],current.shape[1]-early.shape[1],device=current.device,dtype=torch.bool)),1)
            fused=self.fusion[j](current,text,valid,None if p is None else reference,p,
                                 current_valid=current_valid,
                                 has_previous=temporal_scope if p is not None else torch.zeros_like(temporal_scope))
            h,text=fused['history'],fused['text_tokens']
            if all_depths or j==2:
                out=self.state_head(fused,deterministic)
                out.update(conditional_logit=out['match_logit'],scope_logit=scope_logit,
                           early_scope_logit=early_logit,temporal_scope=temporal_scope,
                           pair_logit=observations['pair_logit'])
                out['conditional_probability']=out['conditional_logit'].float().sigmoid()
                applicability=1. if p is None else 1-temporal_scope.float()+temporal_scope.float()*observations['pair_logit'].float().sigmoid()
                out['joint_probability']=out['conditional_probability']*applicability
                outputs.append(out)
            j+=1
        return outputs

    def null_logit(self,states,scores):
        """Permutation-invariant head; no family, labels or GT counts are inputs."""
        assert len(states)>0 and states.shape==(len(scores),640)
        score=scores.float().clamp(-15,15)
        stats=torch.stack((score.max(),torch.logsumexp(score,0)-math.log(len(score)),score.new_tensor(math.log1p(len(score)))))
        feature=torch.cat((states.float().mean(0),states.float().amax(0),stats),0)
        return self.no_target_head(feature[None]).squeeze()

    def recovery_loss(self,state,bank):
        logits=self.recovery(state,bank['input_ids'],bank['valid'],bank['task'])
        loss,_=reconstruction_per_example(logits,bank['targets'],bank['valid'],bank['weights'],bank['clauses'])
        return loss


    def forward(self,batch):
        n=len(batch['target']);observations=self.encode(batch['early'],batch['late'])
        expanded=tree_map(observations,lambda t:torch.cat((t,t),0))
        self.state_head.equivalent_batch=n
        ids=batch['paired_ids']
        outputs=self.query(expanded,ids,ids!=0)
        self.state_head.equivalent_batch=None
        y=batch['target'].float().repeat(2)
        match=sum(w*F.binary_cross_entropy_with_logits(x['conditional_logit'].float(),y) for w,x in zip((.1,.2,1.),outputs))/1.3
        consistency=sum(w*js_bernoulli(x['conditional_logit'][:n].sigmoid(),x['conditional_logit'][n:].sigmoid()).mean() for w,x in zip((.1,.2,1.),outputs))/1.3
        state=outputs[-1]['state'];facts={k:(torch.cat((v,v),0) if torch.is_tensor(v) else v) for k,v in batch['fact'].items()}
        fact=self.recovery_loss(state,facts).mean();sentence=self.recovery_loss(state,batch['paired_sentence']).mean()
        scope=F.binary_cross_entropy_with_logits(outputs[-1]['scope_logit'],batch['scope_target'].float().repeat(2))
        early_scope=F.binary_cross_entropy_with_logits(outputs[-1]['early_scope_logit'],batch['early_scope_target'].float().repeat(2))
        joint=torch.logit(outputs[-1]['joint_probability'].clamp(1e-6,1-1e-6));bagloss=[]
        for view in (0,1):
            for indices,target in batch['bag_groups']:
                ix=torch.as_tensor(indices,device=state.device)+view*n
                z=self.null_logit(state[ix],joint[ix]);bagloss.append(F.binary_cross_entropy_with_logits(z,z.new_tensor(float(target))))
        null=torch.stack(bagloss).mean() if bagloss else self.no_target_head(state.new_zeros(1,1283)).sum()*0
        classification=state.sum()*0
        if batch.get('class_ids') is not None:
            ci=batch['class_ids'];b,k,l=ci.shape
            obs=tree_map(observations,lambda t:t[:,None].expand(b,k,*t.shape[1:]).reshape(b*k,*t.shape[1:]))
            out=self.query(obs,ci.reshape(b*k,l),ci.reshape(b*k,l)!=0,all_depths=False)[-1]
            classification=F.cross_entropy(out['conditional_logit'].float().reshape(b,k),batch['density_target'])
        weight=self.consistency_weight*min(1.,self.optimizer_step/100.)
        losses=dict(match=match,consistency=consistency,weighted_consistency=weight*consistency,fact=fact,sentence=sentence,scope=scope,early_scope=early_scope,no_target=null,density_classification=classification)
        total=match+weight*consistency+fact+.1*sentence+.1*scope+.1*early_scope+.2*null+.2*classification
        return total,losses


def js_bernoulli(a,b):
    a=a.float().clamp(1e-6,1-1e-6);b=b.float().clamp(1e-6,1-1e-6);m=(a+b)/2
    return .5*(a*(a/m).log()+(1-a)*((1-a)/(1-m)).log()+b*(b/m).log()+(1-b)*((1-b)/(1-m)).log())

def coupled_head(self,fused,deterministic=False):
    logits=self.posterior(fused['latent_input']).reshape(-1,32,16)
    p=.99*logits.float().softmax(-1)+.01/16
    pair=getattr(self,'equivalent_batch',None)
    if deterministic:index=p.argmax(-1)
    elif pair is not None:
        assert len(p)==2*pair
        u=torch.rand(pair,32,1,device=p.device).repeat(2,1,1)
        index=(u>p.cumsum(-1)).sum(-1).clamp_max(15)
    else:index=torch.multinomial(p.reshape(-1,16),1).reshape(p.shape[:-1])
    hard=F.one_hot(index,16).to(p.dtype);z=hard+(p-p.detach())
    c=self.context(fused['text_summary']);state=torch.cat((c,z.flatten(-2)),-1)
    return dict(state=state,z=z,categorical_probability=p,match_logit=self.match(state).squeeze(-1))
