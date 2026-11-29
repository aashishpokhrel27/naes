"""Independent bare NAES, with optional native-score adapters. Cached CPU replay.

No sibling claim scores, elimination, MCQ label fitting, or fold calibration.
External calibration has annotated presence; MCQ truth is an annotation proxy.
"""
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import contextual_step1_eval as base

OUT = base.ISSUE / 'outputs/standalone_bare_naes'
EXT = base.ISSUE / 'outputs/presence_calibration_factorial'
EPS = 1e-6


def best_threshold(x, y):
    """Max balanced calibration accuracy; equal optima choose median boundary."""
    values = np.unique(np.asarray(x, dtype=float))
    candidates = np.r_[np.nextafter(values[0], -np.inf),
                       (values[:-1] + values[1:]) / 2,
                       np.nextafter(values[-1], np.inf)]
    y = np.asarray(y, dtype=bool)
    pred = np.asarray(x)[None, :] >= candidates[:, None]
    acc = .5 * (pred[:, y].mean(1) + (~pred[:, ~y]).mean(1))
    winners = candidates[np.isclose(acc, acc.max(), rtol=0, atol=1e-12)]
    return float(winners[len(winners)//2])


def metrics(y, pred):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp = int((y & pred).sum()); tn = int((~y & ~pred).sum())
    fp = int((~y & pred).sum()); fn = int((y & ~pred).sum())
    recall = tp / (tp + fn) if tp + fn else float('nan')
    specificity = tn / (tn + fp) if tn + fp else float('nan')
    return dict(n=len(y), true_absence_n=int(y.sum()), true_presence_n=int((~y).sum()),
                accuracy=100 * (y == pred).mean(), balanced_accuracy=50*(recall+specificity),
                absence_recall=100*recall, present_rejection=100*specificity,
                false_absence_rate=100*(1-specificity), tp=tp, tn=tn, fp=fp, fn=fn)


def calibrators():
    d = pd.read_csv(EXT / 'external_scores.csv')
    saved = json.loads((EXT / 'calibrators.json').read_text())
    train, test = d[d.split == 'calibration'], d[d.split == 'evaluation']
    assert not set(train.image_id) & set(test.image_id)
    fits, records = {}, []
    for source in ['global_clip', 'grounded_owlvit']:
        tau = best_threshold(train[source], train.present)
        per = {o: best_threshold(g[source], g.present) for o, g in train.groupby('object')}
        for mode, threshold, objects in [
            ('saved_logistic', saved[source]['threshold'], {}),
            ('balanced_global', tau, {}),
            ('balanced_object40', tau, per),
        ]:
            fits[source, mode] = dict(threshold=threshold, object_thresholds=objects,
                                     sd=max(float(train[source].std(ddof=0)), EPS))
            for group, sub in [('all', test), ('seen_categories', test[test.seen_category]),
                               ('heldout_categories', test[~test.seen_category])]:
                thresholds = np.array([objects.get(o, threshold) for o in sub.object])
                records.append(dict(source=source, calibration=mode, population='external_'+group,
                                    **metrics(~sub.present.astype(bool), sub[source].to_numpy() < thresholds)))
    return d, fits, records


def annotation_objects(ds, paths):
    if ds == 'coco':
        known, present = {}, {}
        # Union annotations by COCO ID: 2014/2017 split names do not identify new images.
        for path in [base.ROOT / 'instances_val2017.json',
                     Path(os.environ.get('COCO_ANNOTATIONS_DIR',
                          '/cluster/medbow/gscratch/apokhrel/coco_annotations/annotations')) / 'instances_val2014.json']:
            ann = json.loads(path.read_text())
            names = {c['id']: c['name'] for c in ann['categories']}
            for im in ann['images']:
                known[int(im['id'])] = True
                present.setdefault(int(im['id']), set())
            for a in ann['annotations']:
                present[int(a['image_id'])].add(names[a['category_id']])
        return [present[int(Path(p).stem)] if int(Path(p).stem) in known else None for p in paths]
    import xml.etree.ElementTree as ET
    root = Path(os.environ.get('NEAT_DATA_DIR', str(Path.home() / 'Desktop/neat/neat_c/NEAT'))) / 'raw_data/images/VOC2007/Annotations'
    aliases = {**base.ALIASES, 'diningtable': 'dining table', 'pottedplant': 'potted plant'}
    result = []
    for p in paths:
        path = root / (Path(p).stem + '.xml')
        result.append({aliases.get(n.text, n.text) for n in ET.parse(path).findall('object/name')}
                      if path.exists() else None)
    return result


def rank_audit(views, gt):
    order_correct = []
    for perm in itertools.permutations(range(4)):
        perm = np.array(perm)
        pred = perm[base.rank_predict(views[:, :, perm])]
        order_correct.append(pred == gt)
    return np.stack(order_correct)


def mcq_record(ds, name, views, native, bare, gt, types, masks, predictions, records):
    assert np.array_equal(views.transpose(0, 2, 1)[~bare], native.transpose(0, 2, 1)[~bare])
    assert np.isfinite(views).all()
    pred = base.rank_predict(views)
    audit = rank_audit(views, gt)
    for population, mask in [('full', np.ones(len(gt), bool))] + masks:
        row = dict(dataset=ds, variant=name, population=population, n=int(mask.sum()),
                   accuracy=100*(pred[mask] == gt[mask]).mean(),
                   uniform_order_accuracy=100*audit[:, mask].mean(),
                   all_order_accuracy=100*audit[:, mask].all(0).mean())
        for typ in ['positive', 'hybrid', 'negative']:
            selected = mask & (types == typ)
            row[typ+'_accuracy'] = 100*(pred[selected] == gt[selected]).mean() if selected.any() else None
        records.append(row)
    predictions[name] = pred


def run_mcq(ds, key, csvpath, external, fits, truth_records, mcq_records):
    d = torch.load(base.ISSUE / f'outputs/step2_exclusion/{ds}_score_inputs.pt', weights_only=True)
    rows = d['rows']; n = len(rows)//4
    native = d['views'].numpy().reshape(2, n, 4).transpose(1, 0, 2).copy()
    bare = np.array([r['caption_type'] == 'pure_negative' for r in rows]).reshape(n, 4)
    assert np.array_equal(np.flatnonzero(bare), np.array(d['pn']))
    gt = np.array([r['correct_answer'] for r in rows[::4]])
    types = np.array([r['correct_answer_template'] for r in rows[::4]])
    paths = sorted(pd.read_csv(csvpath).image_path.unique())
    path_index = {p: i for i, p in enumerate(paths)}
    row_images = np.array([path_index[r['image_path']] for r in rows]).reshape(n, 4)
    cache = base.ISSUE / f'scripts/cache_{ds}_original'
    concepts = torch.load(EXT / 'concept_features.pt', weights_only=True)
    pooled = torch.load(cache / f'pooled_{key}.pt', weights_only=True)
    source_scores = {'global_clip': (pooled @ concepts.T).numpy()}
    # Cached detector uses COCO category IDs including gaps; concept cache uses 80 names.
    helpers = __import__('ast')
    tree = helpers.parse((base.ROOT / 'coco_detector_correction/mcq_held_out_minimal.py').read_text())
    original_names = next(helpers.literal_eval(node.value) for node in tree.body
                          if isinstance(node, helpers.Assign) and
                          any(isinstance(t, helpers.Name) and t.id == 'COCO_INSTANCE_CATEGORY_NAMES'
                              for t in node.targets))
    detector = torch.load(next(cache.glob('detector_conf_owlvit_*.pt')), weights_only=True).numpy()
    source_scores['grounded_owlvit'] = detector[:, [original_names.index(o) for o in base.NAMES]]
    negative = [base.categories(r['negsplit']['negated']) if bare.ravel()[i] else ()
                for i, r in enumerate(rows)]
    resolved = np.array([bool(o) for o in negative]).reshape(n, 4) & bare
    oracle = annotation_objects(ds, paths)
    if ds == 'coco':
        mcq_ids = {int(Path(p).stem) for p in paths}
        assert not mcq_ids & set(external[external.split == 'calibration'].image_id)
    masks = []
    for fold in range(5):
        split = json.loads((base.ROOT / f'coco_detector_correction/{ds}_mcq_kfold_5/fold{fold}.json').read_text())
        test = np.ones(n, bool); test[split['val_row_idx']] = False
        qpaths = np.array([r['image_path'] for r in rows[::4]])
        assert not set(qpaths[test]) & set(qpaths[~test])
        masks.append((f'fold{fold}_test', test))
    native_mu = native.mean(-1, keepdims=True)
    native_sd = np.maximum(native.std(-1, keepdims=True), EPS)
    nonbare_mu = np.zeros((n, 2, 1)); nonbare_sd = np.zeros((n, 2, 1))
    ext_clip = external[external.split == 'calibration'].global_clip
    ext_mu, ext_sd = float(ext_clip.mean()), max(float(ext_clip.std(ddof=0)), EPS)
    for q in range(n):
        vals = native[q][:, ~bare[q]]
        nonbare_mu[q, :, 0] = vals.mean(-1) if vals.shape[1] else ext_mu
        nonbare_sd[q, :, 0] = np.maximum(vals.std(-1), EPS) if vals.shape[1] else ext_sd
    predictions = {}
    mcq_record(ds, 'native_caption', native, native, bare, gt, types, masks, predictions, mcq_records)
    truth_details = []
    for (source, mode), fit in fits.items():
        margins = np.zeros((n, 4))
        truth_y, truth_p = [], []
        evidence = source_scores[source]
        for i in np.flatnonzero(resolved):
            q, j = divmod(int(i), 4); ids = negative[i]; image = row_images[q, j]
            thresholds = np.array([fit['object_thresholds'].get(base.NAMES[o], fit['threshold']) for o in ids])
            component = thresholds - evidence[image, list(ids)]
            # Single object is the main population. A conjunction requires all absent.
            b = float(component.min()); margins[q, j] = b
            present = oracle[image]
            if present is not None:
                true = all(base.NAMES[o] not in present for o in ids)
                truth_y.append(true); truth_p.append(b > 0)
                truth_details.append(dict(dataset=ds, source=source, calibration=mode,
                                          row_idx=q, cap_idx=j, image_path=rows[i]['image_path'],
                                          objects='|'.join(base.NAMES[o] for o in ids),
                                          object_count=len(ids), truth_absent=true, predicted_absent=b>0,
                                          margin=b, designated_answer=(j==gt[q])))
        truth_records.append(dict(source=source, calibration=mode, population=ds+'_bare_captions',
                                  **metrics(truth_y, truth_p)))
        standardized = margins[:, None, :] / fit['sd']
        targets = {
            'external_affine': ext_mu + ext_sd * standardized,
            'candidate_native_scale': native_mu + native_sd * standardized,
            'nonbare_native_scale': nonbare_mu + nonbare_sd * standardized,
        }
        if source == 'global_clip':
            # For a single object: e + 2*(tau-e) = 2*tau-e.
            reflected = np.zeros((n, 4))
            for i in np.flatnonzero(resolved):
                q, j = divmod(int(i), 4); ids = negative[i]; image = row_images[q, j]
                reflected[q, j] = evidence[image, list(ids)].mean() + 2*margins[q, j]
            targets['raw_reflection'] = np.broadcast_to(reflected[:, None, :], native.shape)
        for adapter, target in targets.items():
            views = np.where(resolved[:, None, :], target, native)
            mcq_record(ds, f'{source}_{mode}_{adapter}', views, native, bare, gt, types,
                       masks, predictions, mcq_records)
        # Standalone scores depend only on the image, extracted objects, and external fit.
        # Mapping changes no margin sign and never uses an MCQ ground-truth answer.
        assert np.isfinite(margins).all()
    pd.DataFrame(truth_details).to_csv(OUT / f'{ds}_bare_truth_details.csv', index=False)
    frame = pd.DataFrame(dict(row_idx=np.arange(n), image_path=[r['image_path'] for r in rows[::4]],
                              ground_truth=gt, answer_type=types, **predictions))
    frame.to_csv(OUT / f'{ds}_mcq_predictions.csv', index=False)
    np.savez_compressed(OUT / f'{ds}_score_reference.npz', native=native, bare=bare, resolved=resolved)
    print(f'{ds}: {n} questions; bare={bare.sum()}, resolved={resolved.sum()}, '
          f'annotation_covered={sum(o is not None for o in oracle)}/{len(paths)} images', flush=True)
    return dict(dataset=ds, questions=n, images=len(paths), bare_candidates=int(bare.sum()),
                resolved_bare=int(resolved.sum()), multi_object_bare=int(sum(len(x)>1 for x in negative)),
                missing_annotations=int(sum(o is None for o in oracle)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    external, fits, truth = calibrators()
    records, coverage = [], []
    for ds, key, path in [('coco', 'c26576e2698b', base.ROOT/'retrieval/COCO-MCQ.csv'),
                          ('voc', '4937dd29a65e', base.ROOT/'coco_detector_correction/VOC2007-MCQ.csv')]:
        coverage.append(run_mcq(ds, key, path, external, fits, truth, records))
    pd.DataFrame(truth).to_csv(OUT/'standalone_truth_metrics.csv', index=False)
    table = pd.DataFrame(records)
    table.to_csv(OUT/'mcq_metrics.csv', index=False)
    fields = ['accuracy', 'uniform_order_accuracy', 'all_order_accuracy',
              'positive_accuracy', 'hybrid_accuracy', 'negative_accuracy']
    table[table.population != 'full'].groupby(['dataset', 'variant'])[fields].mean().reset_index().to_csv(
        OUT/'mcq_five_split_means.csv', index=False)
    (OUT/'calibration.json').write_text(json.dumps({f'{s}_{m}':f for (s,m),f in fits.items()}, indent=2)+'\n')
    (OUT/'metadata.json').write_text(json.dumps(dict(coverage=coverage,
        external_calibration_pairs=int((external.split=='calibration').sum()),
        external_evaluation_pairs=int((external.split=='evaluation').sum()),
        no_mcq_label_selection=True, no_sibling_claim_scores=True, positive_hybrid_preserved=True,
        absence_definition='no instance annotation for the recognized category; not verified visual absence',
        multi_object_rule='minimum signed margin; every denied object must be absent',
        fallback='unresolved bare captions keep their native CLIP scores',
        numerical_sd_floor=EPS, inference='cached original standard-GELU OpenAI-weight ViT-B/32; cached OWL-ViT',
        external_affine='mean_external_clip + sd_external_clip * B / sd_external_source',
        candidate_native_scale='mean_all_native_view + sd_all_native_view * B / sd_external_source',
        nonbare_native_scale='same adapter with only nonbare native scores; external statistics if none',
        raw_reflection='mean_object_evidence + 2*B; equals 2*tau-e for single objects',
        threshold_policy='saved logistic boundary; balanced global threshold; balanced category thresholds for 40 calibration categories with global fallback',
        development_scope='already inspected benchmarks; prespecified replay variants, no test-based deployment selection'), indent=2)+'\n')
    print(table[table.population=='full'][['dataset','variant','accuracy','uniform_order_accuracy']].to_string(index=False), flush=True)
    print(pd.DataFrame(truth).query("population in ['external_all','coco_bare_captions','voc_bare_captions']")[[
        'source','calibration','population','accuracy','balanced_accuracy','false_absence_rate']].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
