"""Unidentifiable corrected effects must remain separate from non-retention."""
import numpy as np
import pandas as pd

from ptmanchor.pipeline import build_protein_lookup, run_modality


def test_unidentifiable_site_is_not_counted_as_not_retained(tmp_path, mock_args):
    rng=np.random.default_rng(734)
    columns=[f'P{i:03d}-{condition}' for condition in ['T','N'] for i in range(10)]
    ptm=[];protein=[]
    for i in range(2):
        metadata={'ID':f'site{i}','UniProtAccession':f'P0000{i+1}','Gene Symbol':f'G{i}'}
        y=np.r_[rng.normal(.8,.03,10),np.zeros(10)]
        x=np.r_[np.ones(10) if i==0 else np.zeros(10),np.zeros(10)]
        ptm.append(dict(metadata,**dict(zip(columns,y))))
        protein.append(dict(metadata,**dict(zip(columns,x))))
    ptm_path=tmp_path/'ptm.tsv';protein_path=tmp_path/'protein.tsv'
    pd.DataFrame(ptm).to_csv(ptm_path,sep='\t',index=False)
    pd.DataFrame(protein).to_csv(protein_path,sep='\t',index=False)
    samples,exact,canonical,gene=build_protein_lookup(protein_path)
    out=tmp_path/'results';out.mkdir()
    summary=run_modality('phospho',ptm_path,samples,exact,canonical,gene,mock_args,out,None,[])
    files=list(out.rglob('all_sites.tsv'))
    assert len(files)==1
    d=pd.read_csv(files[0],sep='\t').set_index('ID')
    assert bool(d.loc['site0','is_raw_up'])
    assert not bool(d.loc['site0','protein_driven_lm'])
    assert not bool(d.loc['site0','is_lm_testable'])
    assert bool(d.loc['site1','is_lm_testable'])
    assert bool(d.loc['site1','is_true_lm'])
    assert summary['raw_up_not_retained_lm']==0
    assert summary['raw_up_not_testable_lm']==1
    assert summary['raw_up_retained_lm']==1
    assert summary['raw_up_sites']==2
