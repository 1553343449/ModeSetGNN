"""可靠的检查点保存、恢复和实验队列管理。"""
import json, hashlib, os, random, shutil, tempfile, time
from pathlib import Path
import numpy as np
import torch

IMMUTABLE_CFG_KEYS = {'hidden', 'mode_set', 'spectrum', 'tolerance', 'seed'}

def _safe_atomic_save(obj, path):
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)

def _config_hash(cfg):
    """只对不可变的模型结构参数做哈希；epochs/batch_size/lr 等可变。"""
    immutable = {k: cfg[k] for k in IMMUTABLE_CFG_KEYS if k in cfg}
    return hashlib.sha256(json.dumps(immutable, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]

def _split_hash(records):
    canonicals = sorted(set(r['graph']['canonical'] for r in records))
    return hashlib.sha256(json.dumps(canonicals, sort_keys=True).encode()).hexdigest()[:16]

def save_checkpoint(path, model, optimizer, scheduler, epoch, global_step,
                    batch_order, batch_pos, rng_state, best_val, best_epoch,
                    patience_counter, cfg, split_hash_val, train_log, scaler=None):
    cp = {
        'model_state': {k: v.detach().clone() for k, v in model.state_dict().items()},
        'optimizer_state': optimizer.state_dict(),
        'scheduler_state': scheduler.state_dict() if scheduler else None,
        'epoch': epoch, 'global_step': global_step,
        'batch_order': batch_order, 'batch_pos': batch_pos,
        'rng_state': rng_state,
        'best_val': best_val, 'best_epoch': best_epoch,
        'patience_counter': patience_counter,
        'config_hash': _config_hash(cfg), 'split_hash': split_hash_val,
        'train_log': train_log,
        'python_version': '.'.join(map(str, __import__('sys').version_info[:3])),
        'numpy_version': np.__version__,
        'torch_version': torch.__version__,
        'timestamp': time.time(),
    }
    if scaler is not None:
        cp['scaler_state'] = scaler.state_dict()
    _safe_atomic_save(cp, path)

def load_checkpoint(path, model, optimizer, scheduler, cfg, split_hash_val, scaler=None):
    if not path.exists():
        return None
    try:
        cp = torch.load(path, map_location='cpu', weights_only=False)
    except Exception:
        return None
    required = ['model_state', 'optimizer_state', 'epoch', 'global_step',
                'batch_order', 'batch_pos', 'rng_state', 'best_val', 'best_epoch',
                'patience_counter', 'config_hash', 'split_hash', 'train_log']
    if not all(k in cp for k in required):
        return None
    if cp['config_hash'] != _config_hash(cfg):
        raise RuntimeError(f'检查点模型配置哈希不匹配: {cp["config_hash"]} vs {_config_hash(cfg)}')
    if cp['split_hash'] != split_hash_val:
        raise RuntimeError(f'检查点数据划分哈希不匹配: {cp["split_hash"]} vs {split_hash_val}')
    model.load_state_dict(cp['model_state'])
    optimizer.load_state_dict(cp['optimizer_state'])
    if scheduler and cp['scheduler_state']:
        scheduler.load_state_dict(cp['scheduler_state'])
    if scaler and 'scaler_state' in cp:
        scaler.load_state_dict(cp['scaler_state'])
    return cp

def save_rng_state():
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }

def restore_rng_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['torch_cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['torch_cuda'])

class ExperimentQueue:
    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.state_file = self.path / 'queue_state.json'
        self._load()

    def _load(self):
        if self.state_file.exists():
            self.state = json.loads(self.state_file.read_text(encoding='utf-8'))
        else:
            self.state = {'experiments': {}, 'meta': {}}

    def _save(self):
        tmp = self.state_file.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(tmp, self.state_file)

    def register(self, exp_id, config, retry_max=2):
        if exp_id not in self.state['experiments']:
            self.state['experiments'][exp_id] = {
                'status': 'pending', 'retry_count': 0, 'retry_max': retry_max,
                'config_summary': {k: config[k] for k in ['hidden', 'learning_rate', 'epochs']
                                   if k in config},
            }
        self._save()

    def set_status(self, exp_id, status, extra=None):
        if exp_id in self.state['experiments']:
            self.state['experiments'][exp_id]['status'] = status
            self.state['experiments'][exp_id]['updated'] = time.time()
            if extra:
                self.state['experiments'][exp_id].update(extra)
        self._save()

    def get_pending(self):
        return [eid for eid, e in self.state['experiments'].items()
                if e['status'] in ('pending', 'interrupted')
                and e.get('retry_count', 0) <= e.get('retry_max', 2)]

    def get_status(self, exp_id):
        return self.state['experiments'].get(exp_id, {}).get('status', 'unknown')

    def inc_retry(self, exp_id, reason=''):
        if exp_id in self.state['experiments']:
            self.state['experiments'][exp_id]['retry_count'] = \
                self.state['experiments'].get(exp_id, {}).get('retry_count', 0) + 1
            self.state['experiments'][exp_id]['last_error'] = reason
            self.state['experiments'][exp_id]['status'] = 'interrupted'
        self._save()

    def is_done(self, exp_id):
        return self.get_status(exp_id) == 'completed'

    def summary(self):
        statuses = {}
        for eid, e in self.state['experiments'].items():
            s = e['status']
            statuses[s] = statuses.get(s, 0) + 1
        return statuses
