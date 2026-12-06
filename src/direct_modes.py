"""完整理论模式数量与总原子数的换算，不对实验可见峰作推断。"""
def infer_atom_centers(mode_count,geometry):
    """由用户声明的完整理论模式数推算可能的总原子数，含氢。"""
    if not isinstance(mode_count,int) or isinstance(mode_count,bool) or mode_count<1: raise ValueError('完整模式数必须是正整数')
    if geometry not in ('linear','nonlinear','unknown'): raise ValueError('几何类型必须为 linear、nonlinear 或 unknown')
    candidates=[]
    if geometry in ('nonlinear','unknown') and (mode_count+6)%3==0 and (mode_count+6)//3>=3:
        candidates.append((mode_count+6)//3)
    if geometry in ('linear','unknown') and (mode_count+5)%3==0 and (mode_count+5)//3>=2:
        candidates.append((mode_count+5)//3)
    if not candidates: raise ValueError('模式数量与声明的完整线性/非线性模式数不符，请检查是否遗漏或重复')
    return sorted(set(candidates))
