"""带断点恢复的模式集合训练，支持预划分数据。"""
import json, os, random, signal, time
from pathlib import Path
import numpy as np
import torch
from .model import ModeSetGNN
from .mode_set import set_loss, predict_modes
from .pipeline import split
from .spectra import match_peaks
from .checkpoint import (save_checkpoint, load_checkpoint, save_rng_state,
                          restore_rng_state, _config_hash, _split_hash, _safe_atomic_save)

class _InterruptFlag:
    def __init__(self): self.raised = False

def _get_row(r):
    return r.get('excel_row', r['graph'].get('row', 0))

def train_modes_v3(records, cfg, out, exp_id='default', queue=None,
                   train_records=None, val_records=None, test_records=None):
    """模式集合训练，支持预划分或自动划分。

    如果提供 train/val/test_records，使用预划分；否则调用 split() 自动划分。
    """
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    settings = cfg['mode_set']; seed = cfg['seed']
    slots = int(settings['slots']); num_layers = settings.get('num_layers', 1)
    max_epochs = cfg.get('epochs', 100); patience = cfg.get('early_stop_patience', 15)
    batch_size = cfg.get('batch_size', 8)

    # Use pre-split or auto-split
    if train_records is not None and val_records is not None:
        train = train_records; val = val_records
        test = test_records if test_records is not None else []
        all_recs = train + val + test
    else:
        assignments = split(records, seed)
        all_recs = records
        train = [r for r, s in zip(records, assignments) if s == 'train']
        val = [r for r, s in zip(records, assignments) if s == 'validation']
        test = [r for r, s in zip(records, assignments) if s == 'test']

    if slots <= 0 or any(len(r['frequency']) > slots for r in train + val + test):
        raise ValueError('模式数超过 slots')

    for r in train + val + test:
        f = np.asarray(r['frequency'], dtype=float)
        a = np.asarray(r['intensity'], dtype=float)
        if f.ndim != 1 or a.shape != f.shape or not np.isfinite(f).all() or not np.isfinite(a).all() or (a < 0).any():
            raise ValueError('模式标签无效')

    max_intensity = max((max(r['intensity'], default=0) for r in train), default=0)
    params = {k: settings[k] for k in ('frequency_scale', 'frequency_weight', 'intensity_weight', 'presence_weight')}
    params['intensity_scale'] = float(np.log1p(max_intensity)) or 1.

    # Save split info
    (out / 'split_info.json').write_text(json.dumps({
        'seed': seed, 'train_count': len(train), 'val_count': len(val), 'test_count': len(test),
        'entries': [{'row': _get_row(r), 'canonical': r['graph']['canonical'], 'split': 'train'}
                     for r in train] +
                    [{'row': _get_row(r), 'canonical': r['graph']['canonical'], 'split': 'validation'}
                     for r in val] +
                    [{'row': _get_row(r), 'canonical': r['graph']['canonical'], 'split': 'test'}
                     for r in test],
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf-8')

    split_h = _split_hash(all_recs)
    chkpt_path = out / 'checkpoint_latest.pt'
    chkpt_backup = out / 'checkpoint_backup.pt'
    best_path = out / 'checkpoint_best.pt'

    model = ModeSetGNN(slots, cfg['hidden'], True, num_layers)
    with torch.no_grad():
        model.readout[-1].bias.reshape(slots, 3)[:, 0].copy_(
            torch.linspace(0, 4000 / settings['frequency_scale'], slots))
    opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    scheduler = None

    start_epoch = 0; global_step = 0
    best_val = float('inf'); best_epoch = 0
    patience_counter = 0; train_log = []
    batch_order = list(range(len(train))); batch_pos = 0

    # Try restore
    restored = None
    if chkpt_path.exists():
        try:
            restored = load_checkpoint(chkpt_path, model, opt, scheduler, cfg, split_h)
        except RuntimeError as e:
            print(f'[警告] 最新检查点一致性失败: {e}')
            if chkpt_backup.exists():
                restored = load_checkpoint(chkpt_backup, model, opt, scheduler, cfg, split_h)
                if restored is None:
                    print('[警告] 备份也无效，从头训练')

    if restored is not None:
        start_epoch = restored['epoch']; global_step = restored['global_step']
        batch_order = restored['batch_order']; batch_pos = restored['batch_pos']
        best_val = restored['best_val']; best_epoch = restored['best_epoch']
        patience_counter = restored['patience_counter']
        train_log = restored['train_log']
        restore_rng_state(restored['rng_state'])
        print(f'[恢复] epoch={start_epoch}, step={global_step}, best_val={best_val:.6f} @ epoch {best_epoch}')
    else:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    if queue:
        queue.set_status(exp_id, 'running')

    flag = _InterruptFlag()
    last_save_time = time.time()

    def _handle_signal(sig, frame):
        flag.raised = True
        print(f'\n[信号] 收到 {sig}，保存后退出...')
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    epoch = start_epoch
    try:
        for epoch in range(start_epoch, max_epochs):
            if flag.raised: break
            model.train()
            if batch_pos == 0:
                random.shuffle(batch_order)
            epoch_losses = []
            while batch_pos < len(batch_order):
                if flag.raised: break
                opt.zero_grad(); losses = []
                batch_end = min(batch_pos + batch_size, len(batch_order))
                for idx in batch_order[batch_pos:batch_end]:
                    r = train[idx]
                    losses.append(set_loss(model(r['graph']), r['frequency'], r['intensity'], params)[0])
                torch.stack(losses).mean().backward(); opt.step()
                global_step += 1
                epoch_losses.append(float(losses[-1].detach()))
                batch_pos = batch_end
                if time.time() - last_save_time >= 60:
                    save_checkpoint(chkpt_path, model, opt, scheduler, epoch, global_step,
                                    batch_order, batch_pos, save_rng_state(), best_val, best_epoch,
                                    patience_counter, cfg, split_h, train_log)
                    last_save_time = time.time()

            train_loss = float(np.mean(epoch_losses)) if epoch_losses else float('inf')
            model.eval()
            with torch.no_grad():
                val_losses = [set_loss(model(r['graph']), r['frequency'], r['intensity'], params)[0].item() for r in val]
                val_loss = float(np.mean(val_losses))

            train_log.append({'epoch': epoch + 1, 'train_loss': train_loss, 'val_loss': val_loss,
                              'global_step': global_step, 'timestamp': time.time()})

            improved = val_loss < best_val
            if improved:
                best_val = val_loss; best_epoch = epoch + 1; patience_counter = 0
                save_checkpoint(best_path, model, opt, scheduler, epoch + 1, global_step,
                                batch_order, batch_pos, save_rng_state(), best_val, best_epoch,
                                patience_counter, cfg, split_h, train_log)
                print(f'[Epoch {epoch+1}] train={train_loss:.6f} val={val_loss:.6f} *best*')
            else:
                patience_counter += 1
                print(f'[Epoch {epoch+1}] train={train_loss:.6f} val={val_loss:.6f} patience={patience_counter}/{patience}')

            batch_pos = 0
            rng = save_rng_state()
            if chkpt_path.exists():
                try: os.replace(chkpt_path, chkpt_backup)
                except OSError: pass
            save_checkpoint(chkpt_path, model, opt, scheduler, epoch + 1, global_step,
                            batch_order, batch_pos, rng, best_val, best_epoch,
                            patience_counter, cfg, split_h, train_log)
            last_save_time = time.time()

            if patience_counter >= patience:
                print(f'[提前停止] 验证损失连续 {patience} 轮未改善')
                break

            (out / 'training_log.json').write_text(json.dumps(train_log, ensure_ascii=False, indent=2), encoding='utf-8')

    except Exception as e:
        print(f'[异常] {e}')
        if queue: queue.inc_retry(exp_id, str(e))
        try:
            current_epoch = epoch
            if chkpt_path.exists(): os.replace(chkpt_path, chkpt_backup)
            save_checkpoint(chkpt_path, model, opt, scheduler, current_epoch,
                            global_step, batch_order, batch_pos, save_rng_state(), best_val, best_epoch,
                            patience_counter, cfg, split_h, train_log)
        except Exception: pass
        raise

    if best_path.exists():
        best_cp = torch.load(best_path, map_location='cpu', weights_only=False)
        model.load_state_dict(best_cp['model_state'])

    final_cp = {
        'model_type': 'mode_set', 'state_dict': {k: v.detach().clone() for k, v in model.state_dict().items()},
        'slots': slots, 'hidden': cfg['hidden'], 'use_length': True,
        'num_layers': num_layers, 'params': params,
        'presence_threshold': settings['presence_threshold'],
        'spectrum': cfg['spectrum'],
        'train_structures': sorted({r['graph']['canonical'] for r in train}),
    }
    _safe_atomic_save(final_cp, out / 'model.pt')

    model.eval()
    test_metrics = []
    for r in test:
        predicted = predict_modes(model, r['graph'], params, settings['presence_threshold'])
        truth = [{'position': float(f), 'height': float(i)} for f, i in zip(r['frequency'], r['intensity'])]
        m = match_peaks(truth, predicted, cfg['tolerance'])
        test_metrics.append({
            'row': _get_row(r), 'target_count': len(truth), 'predicted_count': len(predicted),
            'matched': len(m['matches']), 'missed': len(m['unmatched_experimental']),
            'extra': len(m['unmatched_predicted']),
            'coverage': m['coverage'], 'precision': m['precision'],
            'mean_abs_frequency_error': float(np.mean([abs(p['delta']) for p in m['matches']])) if m['matches'] else None,
        })

    total_epochs = epoch + 1
    summary = {
        'best_epoch': best_epoch, 'best_validation_loss': best_val,
        'total_epochs': total_epochs,
        'train_log': train_log, 'test_metrics': test_metrics,
    }
    (out / 'evaluation.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    if queue:
        queue.set_status(exp_id, 'completed', {'best_val': best_val, 'best_epoch': best_epoch})

    return summary
