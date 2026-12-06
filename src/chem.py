"""读取、验证及保守的原子映射。索引均为零基。"""
import ast
from collections import Counter
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors, AllChem

ELEMENTS = {1, 6, 7, 8, 9}
RADII = {1: .31, 6: .76, 7: .71, 8: .66, 9: .57}

def parse_array(value, name):
    """安全解析数值数组并拒绝非有限值。"""
    try:
        a = np.asarray(ast.literal_eval(value) if isinstance(value, str) else value, dtype=float)
    except (ValueError, SyntaxError, TypeError) as e:
        raise ValueError(f'{name}: 格式错误') from e
    if not np.all(np.isfinite(a)):
        raise ValueError(f'{name}: 存在非有限值')
    return a

def smiles_mol(smiles):
    m = Chem.MolFromSmiles(str(smiles))
    if m is None:
        raise ValueError('无效 SMILES')
    m = Chem.AddHs(m)
    if any(a.GetAtomicNum() not in ELEMENTS for a in m.GetAtoms()):
        raise ValueError('存在不支持的元素')
    return m

def build_graph(smiles, numbers, coords, mapping=None):
    """匹配元素及几何邻接图；仅接受完全匹配和对称等价映射。

    mapping 为 RDKit 显式氢原子索引到输入坐标索引的列表。
    几何邻接只用于辅助检查，不代表化学键级推断。
    """
    mol = smiles_mol(smiles)
    nums = parse_array(numbers, '原子序数')
    xyz = parse_array(coords, '坐标')
    n = mol.GetNumAtoms()
    if nums.ndim != 1 or xyz.shape != (len(nums), 3) or len(nums) != n:
        raise ValueError('原子数或坐标形状不符')
    if any(v != int(v) for v in nums) or Counter(nums.astype(int)) != Counter(a.GetAtomicNum() for a in mol.GetAtoms()):
        raise ValueError('元素组成不符')
    nums = nums.astype(int)
    dist = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=2)
    # 宽松共价半径阈值：对异常接触和弱键可能不可靠。
    adjacency = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(i):
            adjacency[i,j] = adjacency[j,i] = .45 < dist[i,j] < 1.25 * (RADII[nums[i]] + RADII[nums[j]])
    def valid(p):
        if len(p) != n or sorted(p) != list(range(n)):
            return False
        if any(mol.GetAtomWithIdx(i).GetAtomicNum() != nums[p[i]] for i in range(n)):
            return False
        for i in range(n):
            for j in range(i):
                if bool(mol.GetBondBetweenAtoms(i,j)) != adjacency[p[i],p[j]]:
                    return False
        return True
    if mapping is not None:
        p = list(mapping)
        if any(not isinstance(v, (int, np.integer)) for v in p):
            raise ValueError('映射索引必须是整数')
        if not valid(p):
            raise ValueError('显式映射不是有效双射、元素不符或几何连接冲突')
        kind, ambiguity = 'provided', '未枚举'
    else:
        # 搜索元素和连接度一致的双射；加上上限避免组合爆炸。
        degree = [a.GetDegree() for a in mol.GetAtoms()]
        choices = [[j for j in range(n) if nums[j] == a.GetAtomicNum() and int(adjacency[j].sum()) == degree[a.GetIdx()]] for a in mol.GetAtoms()]
        order = sorted(range(n), key=lambda i: len(choices[i]))
        matches, assigned = [], {}
        def visit(k):
            if len(matches) >= 1024:
                return
            if k == n:
                matches.append([assigned[i] for i in range(n)]); return
            i = order[k]
            for j in choices[i]:
                if j in assigned.values(): continue
                if all(bool(mol.GetBondBetweenAtoms(i, q)) == bool(adjacency[j, r]) for q,r in assigned.items()):
                    assigned[i] = j; visit(k+1); del assigned[i]
        visit(0)
        if not matches:
            raise ValueError('元素标注与几何连接冲突，无法可靠映射；请检查原子序数顺序')
        if len(matches) >= 1024:
            raise ValueError('映射数超过上限，需人工检查')
        # 将所有映射与 RDKit 化学图自同构比较，区分连接图等价与键型不同的歧义。
        autos = set(mol.GetSubstructMatches(mol, uniquify=False, maxMatches=4096, useChirality=True))
        p = matches[0]
        inverse = {v:i for i,v in enumerate(p)}
        if any(tuple(inverse[v] for v in q) not in autos for q in matches):
            raise ValueError('存在非化学对称等价的映射歧义，需人工指定映射')
        kind, ambiguity = 'geometry_graph', ('unique' if len(matches)==1 else f'symmetry_equivalent:{len(matches)}')
    edges=[]
    for b in mol.GetBonds():
        i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
        length=float(dist[p[i],p[j]])
        edges.append((i,j,str(b.GetBondType()),length))
    return {'smiles':str(smiles), 'canonical':Chem.MolToSmiles(Chem.RemoveHs(mol),isomericSmiles=True),
            'formula':rdMolDescriptors.CalcMolFormula(mol), 'atomic_numbers':[a.GetAtomicNum() for a in mol.GetAtoms()],
            'coordinates':xyz[p].tolist(), 'input_atomic_numbers':nums.tolist(), 'input_coordinates':xyz.tolist(),
            'mapping':p,'mapping_type':kind,'ambiguity':ambiguity,'edges':edges,'rdkit_version':rdBase.rdkitVersion,
            'formal_charges':[a.GetFormalCharge() for a in mol.GetAtoms()], 'radicals':[a.GetNumRadicalElectrons() for a in mol.GetAtoms()]}

def generate_geometry(smiles, seed=42):
    """ETKDG 单构象，MMFF 或 UFF 优化；返回收敛状态。"""
    mol=smiles_mol(smiles)
    if AllChem.EmbedMolecule(mol,randomSeed=int(seed)) != 0: raise ValueError('ETKDG 构象生成失败')
    if AllChem.MMFFHasAllMoleculeParams(mol):
        method='MMFF94'; status=AllChem.MMFFOptimizeMolecule(mol)
    else:
        method='UFF'; status=AllChem.UFFOptimizeMolecule(mol)
    if status != 0: raise ValueError(f'{method} 优化未收敛: {status}')
    return [a.GetAtomicNum() for a in mol.GetAtoms()], mol.GetConformer().GetPositions().tolist(), method
