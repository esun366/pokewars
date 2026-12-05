"""Predict held-out or test battles with the learned image and matchup models."""
import argparse
import numpy as np
from scipy.special import softmax
from train import ROOT, log
from train_cnn import load_pixels
from matchups import split_rows


def predict(images, ids, logits, pairs, table, seen, temperature=1.15):
    index=np.searchsorted(images,pairs)
    assert np.array_equal(images[index],pairs)
    probability=softmax(logits.astype('f')/temperature,axis=1)
    out=np.empty(len(pairs),'f')
    for start in range(0,len(pairs),256):
        rows=slice(start,start+256)
        l,r=index[rows].T
        a,b=ids[l,:,None],ids[r,None,:]
        joint=probability[l,:,None]*probability[r,None,:]
        # Every labeled training matchup has its smaller anonymous ID first.
        # The challenge asks for unseen matchups. Trust confirmed training IDs
        # more strongly than identities inferred from unlabeled training data.
        weight=joint*(a<b)*seen[a,b]
        total=weight.sum((1,2))
        empty=total<1e-15
        weight[empty]=joint[empty];total[empty]=1
        out[rows]=(weight*table[a,b]).sum((1,2))/total
    return np.clip(out,0,10)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--prefix',default='views')
    parser.add_argument('--output',default='submission_shape.csv')
    args=parser.parse_args()
    _,p,ids,y,test,sample=load_pixels()
    tr,val=split_rows(p)
    suffix='full' if args.full else 'val'
    known=(ids[:,0]>0) if args.full else (tr & (ids[:,0]>0))
    table=np.load(ROOT/'data'/f'battle-augmented-{suffix}-64-0.06.npy')
    pseudo=np.load(ROOT/'data'/f'pseudo-{suffix}.npz')['pairs']-1
    seen=np.ones((1025,1025),'f')
    seen[tuple(pseudo.T)]=.035
    seen[tuple((ids[known]-1).T)]=0.
    name='test' if args.full else 'val'
    z=np.load(ROOT/'data'/f'{args.prefix}-{name}.npz')
    pred=predict(z['images'],z['indices'],z['values'],test if args.full else p[val],table,seen)
    if args.full:
        sample['result']=pred
        assert sample.columns.tolist()==['row_id','result'] and len(sample)==80000
        assert sample.row_id.tolist()==[f'test-{i:06d}' for i in range(80000)]
        assert sample.result.between(0,10).all()
        sample.to_csv(ROOT/args.output,index=False)
        log(f'Wrote {len(sample):,} test predictions to {args.output}')
    else:
        rmse=np.mean((pred-y[val])**2)**.5
        log(f'Validation RMSE {rmse:.5f}, equivalent score {100*(1-rmse/4.382900214041612):.5f}')


if __name__=='__main__':main()
