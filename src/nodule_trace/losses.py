"""Loss functions shared by fusion and training."""
import torch
from torch.nn import functional as F

def grouped_st(logits, deterministic=False, uniform_mix=.01):
    """Multiple categorical one-hots with the declared biased ST surrogate."""
    if not torch.isfinite(logits).all():
        raise ValueError('Nonfinite categorical logits')
    assert 0 <= uniform_mix < 1
    p = (1-uniform_mix)*logits.float().softmax(-1) + uniform_mix/logits.shape[-1]
    index = p.argmax(-1) if deterministic else torch.multinomial(p.reshape(-1,p.shape[-1]),1).reshape(p.shape[:-1])
    hard = F.one_hot(index,p.shape[-1]).to(p.dtype)
    return hard+(p-p.detach()), p

def reconstruction_per_example(logits, targets, valid, token_weights, clause_ids):
    """Token CE -> weighted mean within clause -> mean clauses per example.

    Inputs are already causally shifted; a real decoder still needs its causal
    and PAD attention masks. No averaging over absent clauses or all-PAD cases.
    """
    assert logits.ndim == 3 and logits.shape[:2] == targets.shape == valid.shape == token_weights.shape == clause_ids.shape
    ce = F.cross_entropy(logits.float().transpose(1,2), targets, reduction='none', ignore_index=-100)
    output, example_valid = [], []
    for index in range(len(logits)):
        mask = valid[index].bool() & (targets[index] != -100) & (token_weights[index] > 0) & (clause_ids[index] >= 0)
        clauses = clause_ids[index][mask].unique()
        terms = []
        for clause in clauses:
            selected = mask & (clause_ids[index] == clause)
            weight = token_weights[index][selected].float()
            terms.append((ce[index][selected]*weight).sum()/weight.sum())
        output.append(torch.stack(terms).mean() if terms else logits[index].sum()*0)
        example_valid.append(bool(terms))
    return torch.stack(output), torch.tensor(example_valid, device=logits.device)
