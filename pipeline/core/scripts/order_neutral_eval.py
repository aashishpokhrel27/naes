"""Explicit score-order audit; no favorable tie or option-order selection."""
import itertools
import numpy as np


def predict(scores):
    scores=np.asarray(scores)
    if scores.ndim!=3 or not np.isfinite(scores).all():
        raise ValueError('Expected finite [questions,views,options] scores')
    order=np.argsort(-scores,axis=-1,kind='stable');rank=np.empty_like(order)
    np.put_along_axis(rank,order,np.broadcast_to(np.arange(scores.shape[-1]),order.shape),axis=-1)
    return rank.mean(1).argmin(1)


def correctness(scores,gt):
    """Uniform over ALL actual permutations for K<=8; main research uses K4."""
    scores=np.asarray(scores);gt=np.asarray(gt);k=scores.shape[-1]
    if k>8:raise ValueError('Exact factorial audit limited to K<=8')
    total=np.zeros(len(gt),float);all_correct=np.ones(len(gt),bool)
    count=0
    for perm in itertools.permutations(range(k)):
        perm=np.array(perm);ok=perm[predict(scores[:,:,perm])]==gt
        total+=ok;all_correct&=ok;count+=1
    return total/count,all_correct


def metrics(scores,gt,types):
    avg,robust=correctness(scores,gt)
    rec=dict(n=len(gt),original=100*np.mean(predict(scores)==gt),uniform=100*avg.mean(),all_orders=100*robust.mean())
    for family in ['positive','negative','hybrid']:
        mask=np.asarray(types)==family
        rec[family]=100*avg[mask].mean() if mask.any() else np.nan
    return rec,avg


def smoke_checks():
    # A fully tied question must not favor the first target.
    x=np.ones((1,2,4));avg,robust=correctness(x,np.array([0]))
    np.testing.assert_array_equal(avg,[.25]);assert not robust[0]
    # Uniform accuracy is invariant to relabeling positions, even with view ties.
    x=np.array([[[1.,1.,0.,0.],[0.,1.,1.,0.]]]);gt=np.array([1])
    avg,_=correctness(x,gt)
    p=np.array([2,0,3,1]);new_gt=np.array([np.where(p==gt[0])[0][0]])
    np.testing.assert_array_equal(correctness(x[:,:,p],new_gt)[0],avg)


if __name__=='__main__':smoke_checks();print('Order-neutral evaluation checks passed.')
