import pytest
from src.scale_modes import prepare_fresh_holdout

def make_record(row,smiles):
    return {'graph':{'row':row,'canonical':smiles}}

def test_fresh_holdout_excludes_old_structures_and_checks_provenance(tmp_path):
    original=[make_record(1,'C'),make_record(2,'CO')]
    old={'split':[{'row':1,'canonical':'C','split':'train'},{'row':2,'canonical':'CO','split':'test'}]}
    fresh=[make_record(3,'C'),make_record(4,'N'),make_record(5,'N'),make_record(6,'O')]
    meta={'sha256':'hash','sheet':'SQuIRL'}
    accepted,manifest=prepare_fresh_holdout(original,old,fresh,meta,meta,tmp_path)
    assert [r['graph']['canonical'] for r in accepted]==['N','O']
    assert [r['split'] for r in manifest['split']]==['test','test']
    with pytest.raises(ValueError,match='行号重合'):
        prepare_fresh_holdout(original,old,[make_record(1,'O')],meta,meta,tmp_path)
    with pytest.raises(ValueError,match='同一文件'):
        prepare_fresh_holdout(original,old,fresh,{'sha256':'other','sheet':'SQuIRL'},meta,tmp_path)
