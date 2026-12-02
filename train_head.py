from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


WORK = Path(__file__).resolve().parent
LABELS = (
    'fall_height', 'slip_trip', 'caught_in_machine', 'struck_by_lifting',
    'electrical_energy', 'fire_explosion', 'chemical_exposure', 'other',
)


def normalize(features, mean, scale):
    centered = (features - mean) / scale
    return centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-6)


def f1_by_class(actual, predicted):
    correct = (actual & predicted).sum(axis=0)
    positive = actual.sum(axis=0) + predicted.sum(axis=0)
    return np.divide(2 * correct, positive, out=np.zeros_like(correct, dtype=float), where=positive > 0)


def measure(actual, predicted):
    count = actual.sum(axis=1)
    negative = count == 0
    multi = count >= 2
    exact = (actual == predicted).all(axis=1)
    fp = predicted.any(axis=1) & negative
    present = (actual | predicted).any(axis=0)
    class_f1 = f1_by_class(actual, predicted)
    return {
        'macro_f1': float(class_f1[present].mean()),
        'exact': float(exact.mean()),
        'no_hazard_fp': int(fp.sum()),
        'no_hazard_total': int(negative.sum()),
        'multi_recall': float((actual[multi] & predicted[multi]).sum() / max(1, actual[multi].sum())),
        'multi_exact': float(exact[multi].mean()),
        'per_class': {name: round(float(score), 4) for name, score in zip(LABELS, class_f1, strict=True)},
    }


def classify(scores, thresholds, scene_gate=None):
    margins = scores[:, :-1] - thresholds
    selected = margins > 0
    if scene_gate is not None:
        selected &= scores[:, -1:] > scene_gate
    order = np.argsort(-margins, kind='stable', axis=1)[:, 3:]
    np.put_along_axis(selected, order, False, axis=1)
    return selected


def binary_f1(label, score, cutoff):
    accepted = score > cutoff
    return float(2 * (label & accepted).sum() / max(1, label.sum() + accepted.sum()))


def calibration_options(scores, actual):
    grid = np.arange(-1.5, 1.81, 0.15)
    global_candidates = [np.full(len(LABELS), value) for value in grid]
    ranked = sorted(global_candidates, key=lambda t: measure(actual, classify(scores, t))['macro_f1'], reverse=True)
    for shared in ranked[:4]:
        per_class = shared.copy()
        for idx, count in enumerate(actual.sum(0)):
            all_best = max(grid, key=lambda val: (binary_f1(actual[:, idx], scores[:, idx], val), -abs(val - shared[idx])))
            weight = count / (count + 14)
            per_class[idx] = weight * all_best + (1 - weight) * shared[idx]
        for candidate in (shared, per_class):
            for gate in (None, -1.0, -0.6, -0.2, 0.2, 0.6):
                yield candidate, gate


def fit_candidates(train_x, train_y, calib_x, calib_y):
    target = np.column_stack((train_y, train_y.any(axis=1)))
    mean = train_x.mean(axis=0)
    spread = train_x.std(axis=0)
    best = None
    for scale_mode in ('center', 'standardize'):
        scale = np.ones_like(mean) if scale_mode == 'center' else np.maximum(spread, np.quantile(spread, 0.20))
        features = normalize(train_x, mean, scale)
        calibration = normalize(calib_x, mean, scale)
        for regularization in (1.0, 4.0, 16.0, 64.0):
            estimators = [LogisticRegression(C=regularization, class_weight='balanced', max_iter=300)
                          .fit(features, labels) for labels in target.T]
            weights = np.vstack([model.coef_[0] for model in estimators]).astype(np.float32)
            biases = np.asarray([model.intercept_[0] for model in estimators], dtype=np.float32)
            scores = calibration @ weights.T + biases
            for thresholds, gate in calibration_options(scores, calib_y):
                result = measure(calib_y, classify(scores, thresholds, gate))
                objective = result['macro_f1'], -result['no_hazard_fp'], result['multi_recall']
                if best is None or objective > best['objective']:
                    best = dict(mean=mean, scale=scale, weights=weights, biases=biases,
                                thresholds=thresholds.astype(np.float32), gate=gate, scale_mode=scale_mode,
                                regularization=regularization, objective=objective, calib=result)
    return best


def strong_thresholds(scores, actual, normal_thresholds):
    thresholds = np.full(len(LABELS), np.inf, dtype=np.float32)
    for idx in range(len(LABELS)):
        score, label = scores[:, idx], actual[:, idx]
        levels = [x for x in np.unique(score) if x >= normal_thresholds[idx]]
        viable = []
        for level in levels:
            selected = score > level
            if selected.sum() >= 5 and label[selected].mean() >= 0.75:
                viable.append((selected.sum(), level))
        if viable:
            thresholds[idx] = max(viable)[1]
    return thresholds


def hazard_veto(score, actual):
    negative = ~actual.any(axis=1)
    valid = []
    for limit in np.unique(score):
        selected = score <= limit
        if selected.sum() >= 12 and negative[selected].mean() >= 0.90:
            valid.append((selected.sum(), limit))
    return max(valid)[1] if valid else -np.inf


def fusion_signal_summary(scores, actual, high, veto):
    strong = scores[:, :-1] > high
    safe = scores[:, -1] <= veto
    supported = int(strong.sum())
    return {'strong_count': supported,
            'strong_precision': float((strong & actual).sum() / supported) if supported else None,
            'veto_count': int(safe.sum()),
            'veto_precision': float((~actual[safe].any(axis=1)).mean()) if safe.any() else None}


def main():
    plan = json.loads((WORK / 'split.json').read_text(encoding='utf-8'))
    completed = json.loads((WORK / 'visual-224.progress.json').read_text(encoding='utf-8'))
    if completed['done'] != len(plan):
        raise RuntimeError(f"Feature extraction incomplete: {completed['done']}/{len(plan)}")
    features = np.load(WORK / 'visual-224.npy')
    sets = {split: np.asarray([row['split'] == split for row in plan]) for split in ('train','calibration','test')}
    y = np.asarray([[code in row['codes'] for code in LABELS] for row in plan], dtype=bool)
    train, calib, test = (sets[name] for name in ('train','calibration','test'))
    with threadpool_limits(limits=2):
        best = fit_candidates(features[train], y[train], features[calib], y[calib])
    calibration_scores = normalize(features[calib], best['mean'], best['scale']) @ best['weights'].T + best['biases']
    test_scores = normalize(features[test], best['mean'], best['scale']) @ best['weights'].T + best['biases']
    high = strong_thresholds(calibration_scores, y[calib], best['thresholds'])
    veto = hazard_veto(calibration_scores[:, -1], y[calib])
    report = {
        'sizes': {name: int(mask.sum()) for name, mask in sets.items()},
        'model': {name: best[name] for name in ('regularization','scale_mode','gate')},
        'calibrated_thresholds': best['thresholds'].tolist(),
        'strong_classes': [code for code, threshold in zip(LABELS, high, strict=True) if np.isfinite(threshold)],
        'calibration': best['calib'],
        'test_uncalibrated': measure(y[test], classify(test_scores, np.zeros(len(LABELS)))),
        'test_calibrated': measure(y[test], classify(test_scores, best['thresholds'], best['gate'])),
        'fusion_calibration': fusion_signal_summary(calibration_scores, y[calib], high, veto),
        'fusion_test': fusion_signal_summary(test_scores, y[test], high, veto),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    (WORK / 'head-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    np.savez(WORK / 'vision_head.npz', labels=np.asarray(LABELS), mean=best['mean'], scale=best['scale'],
             weights=best['weights'], biases=best['biases'], thresholds=best['thresholds'], high=high,
             scene_gate=np.asarray(best['gate'] if best['gate'] is not None else -np.inf, dtype=np.float32),
             veto=np.asarray(veto, dtype=np.float32))
    test_plan = [row for row in plan if row['split'] == 'test']
    with (WORK / 'heldout_head.jsonl').open('w', encoding='utf-8') as output:
        for row, score in zip(test_plan, test_scores, strict=True):
            output.write(json.dumps({'sample_id': row['sample_id'], 'scores': score.tolist()}) + '\n')


if __name__ == '__main__':
    main()
