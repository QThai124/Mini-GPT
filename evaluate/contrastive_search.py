"""Opt-in, uncached contrastive-search diagnostic for the project GPT.

Score: (1-alpha) * original model probability - alpha * maximum cosine
similarity to earlier final hidden states (Su et al., NeurIPS 2022).
No weight update, reranking model, retrieved text, or prompt rewriting.
"""
import math
import torch
from torch.nn import functional as F
from evaluate.utf8 import UTF8Constraint


def contrastive_scores(probabilities, context_hidden, candidate_hidden, alpha):
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('alpha must be finite and in [0, 1]')
    if (probabilities.ndim != 1 or context_hidden.ndim != 2 or candidate_hidden.ndim != 2
            or candidate_hidden.shape != (len(probabilities), context_hidden.shape[1])
            or not len(context_hidden)):
        raise ValueError('Invalid contrastive score shapes')
    if not all(torch.isfinite(x).all() for x in (probabilities, context_hidden, candidate_hidden)):
        raise ValueError('Non-finite contrastive input')
    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError('Invalid candidate probabilities')
    if (context_hidden.norm(dim=-1) == 0).any() or (candidate_hidden.norm(dim=-1) == 0).any():
        raise ValueError('Undefined cosine for zero hidden state')
    similarities = (F.normalize(candidate_hidden.float(), dim=-1)
                    @ F.normalize(context_hidden.float(), dim=-1).T).max(dim=-1).values
    return (1-alpha)*probabilities-alpha*similarities, similarities


def logits_and_hidden(model, ids):
    """Observe the actual model path; remove the hook even if forward fails."""
    if model.training or not hasattr(model, 'final_norm'):
        raise ValueError('Requires project GPT in evaluation mode')
    observed = []
    hook = model.final_norm.register_forward_hook(lambda module, args, output: observed.append(output))
    try:
        logits = model(ids)
    finally:
        hook.remove()
    if len(observed) != 1 or observed[0].shape[:2] != ids.shape:
        raise ValueError('Unexpected hidden-state path')
    return logits, observed[0]


@torch.no_grad()
def contrastive_generate(model, tokenizer, prompt, *, alpha=.6, candidates=4,
                         max_new_tokens=48, special_ids, device='cpu'):
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('alpha must be finite and in [0, 1]')
    if type(candidates) != int or not 1 <= candidates <= model.config.vocab_size:
        raise ValueError('Invalid candidate count')
    if type(max_new_tokens) != int or max_new_tokens < 1:
        raise ValueError('Invalid generation length')
    bos,eos,pad=(special_ids[k] for k in ('<bos>','<eos>','<pad>'))
    prompt_ids=tokenizer.encode(prompt, add_special_tokens=False).ids
    if not set(prompt_ids).isdisjoint((bos,eos,pad)):
        raise ValueError('Prompt contains reserved token IDs')
    sequence=[bos,*prompt_ids]
    # Candidate evaluation needs one more position, including on the final step.
    if len(sequence)+max_new_tokens > model.config.context_length:
        raise ValueError('Diagnostic rejects context overflow; no cropping')
    device=torch.device(device); utf8=UTF8Constraint(tokenizer)
    generated=[];trace=[];stop='max_new_tokens';was_training=model.training
    model.eval()
    try:
        for step in range(max_new_tokens):
            ids=torch.tensor([sequence], dtype=torch.long, device=device)
            logits,hidden=logits_and_hidden(model,ids)
            raw=logits[0,-1].float()
            if not torch.isfinite(raw).all():raise ValueError('Non-finite model logits')
            probabilities=raw.softmax(-1)
            allowed=torch.tensor(utf8.allowed(remaining_tokens=max_new_tokens-step),device=device)
            allowed[bos]=allowed[pad]=False
            if not utf8.complete:allowed[eos]=False
            feasible=raw.masked_fill(~allowed,-torch.inf)
            count=min(candidates,int(allowed.sum()))
            if not count:raise ValueError('No valid UTF-8 candidate')
            indices=feasible.topk(count).indices
            probs=probabilities[indices]
            if alpha==0:
                chosen=int(feasible.argmax()); similarities=None;scores=probs
            else:
                branches=torch.cat([ids.expand(count,-1),indices[:,None]],dim=1)
                _,branch_hidden=logits_and_hidden(model,branches)
                scores,similarities=contrastive_scores(probs,hidden[0],branch_hidden[:,-1],alpha)
                chosen=int(indices[scores.argmax()])
            trace.append(dict(candidate_ids=indices.tolist(),probabilities=probs.tolist(),
                              similarities=None if similarities is None else similarities.tolist(),
                              scores=scores.tolist(),chosen=chosen))
            if chosen==eos:
                stop='eos';break
            generated.append(chosen);sequence.append(chosen);utf8.accept(chosen)
        assert utf8.complete
        normalized=tokenizer.decode(prompt_ids);text=tokenizer.decode(prompt_ids+generated)
        if not text.startswith(normalized):raise ValueError('Prompt changed on decode')
        return dict(prompt=prompt,normalized_prompt=normalized,text=text,
                    continuation=text[len(normalized):],new_token_ids=generated,stop=stop,trace=trace,
                    config=dict(method='contrastive_search',alpha=alpha,candidates=candidates,
                                max_new_tokens=max_new_tokens,valid_utf8=True,context_length=model.config.context_length,
                                confidence='original full-vocabulary probability; only candidate eligibility masked',
                                context='all prior final hidden states including BOS',use_kv_cache=False))
    finally:
        model.train(was_training)
