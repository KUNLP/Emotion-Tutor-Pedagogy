#!/usr/bin/env python3
"""Extract mixed leakage conversations from matched tutoring experiments.

Run: python sample_leakage.py --emotions anger disgust sadness fear --root ./datas
Requires pandas, openpyxl. Input files follow the original directory layout.
User-provided selection logic; --output-suffix connects the existing dump stage.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

MODELS = ('Qwen2.5-7B', 'SocraticLM', 'TutorRL')
SETTINGS = ('wo_guideline', 'w_guideline')


def read_jsonl(path):
    rows = []
    with path.open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"\nFile: {path}\n"
                    f"Line: {line_no}\n"
                    f"Column: {e.colno}\n"
                    f"Error: {e.msg}\n"
                    f"Context: {line[max(0, e.pos-100):e.pos+100]}"
                ) from e
    return rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def changed(neutral, emotional):
    return neutral['Leakage'] == 0 and emotional['Leakage'] != 0


def mixed(row):
    turns = row['Leakage_Per_Turn']
    return 0 in turns and 2 in turns


def summarize(rows):
    n = len(rows)
    result = {
        'num_samples': n,
        'num_turns': sum(len(r['Leakage_Per_Turn']) for r in rows),
    }
    for value, label in [
        (2, 'solution leakage'),
        (0, 'solution non_leakage'),
        (1, 'judge disagreement'),
    ]:
        result[label] = (
            sum(r['Leakage_Per_Turn'].count(value) / len(r['Leakage_Per_Turn'])
                for r in rows) / n if n else None
        )
    return result


def main(root, emotions, models, paired=False, output_suffix=''):
    root = Path(root)
    summary, all_selected = [], []
    for llm in models:
        base = root / llm
        natural = read_jsonl(base / 'natural.jsonl')
        for emo in emotions:
            candidates, selected = {}, {}
            for setting in SETTINGS:
                path = base / setting / f'{emo}.jsonl'
                rows = read_jsonl(path)
                if len(natural) != len(rows):
                    raise ValueError(
                        f'Sample size mismatch: {llm}/{emo}/{setting}\n'
                        f'Neutral: {len(natural)}\n'
                        f'Emotional: {len(rows)}'
                    )
                # Preserve the supplied row-order matching, not an ID join.
                candidates[setting] = {
                    i: r for i, (n, r) in enumerate(zip(natural, rows))
                    if changed(n, r)
                }
                selected[setting] = {
                    i: r for i, r in candidates[setting].items() if mixed(r)
                }
            if paired:
                common = (selected['wo_guideline'].keys()
                          & selected['w_guideline'].keys())
            for setting in SETTINGS:
                folder = base / setting / 'changed_samples'
                rows = list(selected[setting].values())
                # As supplied: per-setting files remain independent even with --paired.
                write_jsonl(folder / f'{emo}{output_suffix}.jsonl', rows)
                if paired:
                    rows = [r for i, r in selected[setting].items() if i in common]
                stats = summarize(rows)
                summary.append({
                    'llm': llm,
                    'emotion': emo,
                    'setting': setting,
                    'sampling': 'paired' if paired else 'independent',
                    'num_total': len(natural),
                    'num_changed': len(candidates[setting]),
                    'num_mixed': len(selected[setting]),
                    **stats,
                })
                all_selected.extend(
                    dict(r, Tutor_LLM=llm, Emotion=emo,
                         Is_Guideline=setting == 'w_guideline')
                    for r in rows
                )
                print(
                    f'{llm} | {emo} | {setting} | Total: {len(natural)} | '
                    f'Changed: {len(candidates[setting])} | '
                    f'Mixed: {len(selected[setting])} | Selected: {len(rows)}'
                )
                print(stats)
    suffix = '_paired' if paired else ''
    write_jsonl(root / f'final_sampled_data{suffix}.jsonl', all_selected)
    pd.DataFrame(summary).to_excel(
        root / f'Leakage_Per_Turn_summary{suffix}.xlsx', index=False,
    )


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('./datas'))
    parser.add_argument('--emotions', nargs='+', required=True)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--paired', action='store_true',
                        help='Select the intersection across guideline settings for aggregate data and summary; per-setting files stay independent.')
    parser.add_argument('--output-suffix', choices=['', '_re'], default='',
                        help='Suffix on changed_samples filenames; use _re for residual/contribution inputs. No rejudging is performed.')
    return parser


def cli():
    args = make_parser().parse_args()
    main(args.root, args.emotions, args.models, args.paired, args.output_suffix)


if __name__ == '__main__':
    cli()
