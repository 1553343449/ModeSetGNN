import pytest
from src.paired_retrieval import paired_difference

def test_paired_bootstrap_aligns_by_query_and_handles_identical_models():
    a=[{'query_source_row':1,'true_smiles':'C','rank_worst_tie':2},{'query_source_row':2,'true_smiles':'N','rank_worst_tie':20}]
    result=paired_difference(a,list(reversed(a)),k=10,draws=50)
    assert result['difference_selected_minus_baseline']==0 and result['bootstrap_95_percent_interval']==[0,0]
    with pytest.raises(ValueError): paired_difference(a,a[:1])
    filtered=[dict(a[0],rank_worst_tie=None),a[1]]
    assert paired_difference(a,filtered,k=10,draws=50)['difference_selected_minus_baseline']==-.5
