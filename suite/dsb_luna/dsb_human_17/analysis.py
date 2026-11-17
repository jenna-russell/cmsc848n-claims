from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

BASE = Path(__file__).resolve().parent
INPUT = BASE / 'data.csv'
CLEANED = BASE / 'cleaned_data.csv'
RULES = BASE / 'association_rules.csv'
PDF = BASE / 'rules_analysis.pdf'
RESULTS = BASE / 'results.json'
MIN_SUPPORT = 0.01
MIN_CONFIDENCE = 0.05
TOP_N = 5


def _key_text(items: tuple[str, ...]) -> str:
    return ' + '.join(items)


def mine_rules(transactions: list[tuple[str, ...]], min_support: float, min_confidence: float):
    n_transactions = len(transactions)
    min_count = math.ceil(min_support * n_transactions - 1e-12)
    singleton_counts = Counter(item for basket in transactions for item in basket)
    frequent: dict[frozenset[str], int] = {
        frozenset([item]): count for item, count in singleton_counts.items() if count >= min_count
    }
    all_frequent = dict(frequent)
    k = 2
    while frequent:
        prev = sorted(frequent, key=lambda x: tuple(sorted(x)))
        prev_sets = set(prev)
        candidates: set[frozenset[str]] = set()
        for i, left in enumerate(prev):
            for right in prev[i + 1:]:
                union = left | right
                if len(union) == k and all(frozenset(subset) in prev_sets for subset in itertools.combinations(union, k - 1)):
                    candidates.add(union)
        if not candidates:
            break
        counts = Counter()
        candidate_by_tuple = {tuple(sorted(c)): c for c in candidates}
        for basket in transactions:
            if len(basket) < k:
                continue
            for subset in itertools.combinations(basket, k):
                candidate = candidate_by_tuple.get(tuple(sorted(subset)))
                if candidate is not None:
                    counts[candidate] += 1
        frequent = {items: count for items, count in counts.items() if count >= min_count}
        all_frequent.update(frequent)
        k += 1

    rules = []
    for itemset, itemset_count in all_frequent.items():
        if len(itemset) < 2:
            continue
        ordered = tuple(sorted(itemset))
        support = itemset_count / n_transactions
        for size in range(1, len(ordered)):
            for antecedent_tuple in itertools.combinations(ordered, size):
                antecedent = frozenset(antecedent_tuple)
                consequent = itemset - antecedent
                antecedent_count = all_frequent.get(antecedent)
                consequent_count = all_frequent.get(consequent)
                if not antecedent_count or not consequent_count:
                    continue
                confidence = itemset_count / antecedent_count
                if confidence < min_confidence:
                    continue
                consequent_support = consequent_count / n_transactions
                lift = confidence / consequent_support
                rules.append({
                    'antecedents': tuple(sorted(antecedent)),
                    'consequents': tuple(sorted(consequent)),
                    'support': float(support),
                    'confidence': float(confidence),
                    'consequent_support': float(consequent_support),
                    'lift': float(lift),
                })
    rules.sort(key=lambda r: (-r['lift'], -r['confidence'], -r['support'], r['antecedents'], r['consequents']))
    return rules[:TOP_N], all_frequent


def make_pdf(results: dict, top_rules: list[dict]):
    with PdfPages(PDF) as pdf:
        fig = plt.figure(figsize=(11.7, 8.3))
        fig.patch.set_facecolor('white')
        fig.text(0.07, 0.91, 'Association rule analysis', fontsize=24, weight='bold', color='#172554')
        fig.text(0.07, 0.865, 'Retail item co-occurrence at the member-date transaction level', fontsize=12, color='#475569')
        summary = (
            f"The cleaned data contains {results['n_transactions']:,} unique transactions and "
            f"{results['n_unique_items']:,} distinct items. The preparation step removed "
            f"{results['duplicate_transaction_item_rows_removed']:,} repeated transaction-item rows "
            f"from {results['n_raw_rows']:,} source rows. Rules were mined with minimum support "
            f"{MIN_SUPPORT:.0%} and minimum confidence {MIN_CONFIDENCE:.0%}; the table lists up to "
            f"five qualifying rules ordered by lift. Support is the share of all transactions "
            f"containing both sides of a rule, confidence is the share of antecedent transactions "
            f"that also contain the consequent, and lift compares that confidence with the "
            f"consequent's transaction-wide prevalence."
        )
        fig.text(0.07, 0.79, summary, fontsize=11.3, color='#1e293b', va='top', wrap=True, linespacing=1.55)

        if top_rules:
            table_data = [[
                f"{i+1}", _key_text(r['antecedents']), _key_text(r['consequents']),
                f"{r['support']:.3%}", f"{r['confidence']:.1%}", f"{r['lift']:.2f}"
            ] for i, r in enumerate(top_rules)]
            ax = fig.add_axes([0.06, 0.43, 0.88, 0.24])
            ax.axis('off')
            table = ax.table(cellText=table_data,
                             colLabels=['Rank', 'If transaction has', 'Then also has', 'Support', 'Confidence', 'Lift'],
                             colWidths=[0.07, 0.31, 0.24, 0.12, 0.12, 0.10],
                             cellLoc='left', loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(9.5)
            table.scale(1, 1.8)
            for (row, col), cell in table.get_celld().items():
                cell.set_edgecolor('#cbd5e1')
                if row == 0:
                    cell.set_facecolor('#dbeafe')
                    cell.set_text_props(weight='bold', color='#172554')
                elif row % 2:
                    cell.set_facecolor('#f8fafc')
            strongest = top_rules[0]
            fig.text(0.07, 0.35,
                     f"The highest-lift rule is {_key_text(strongest['antecedents'])} → "
                     f"{_key_text(strongest['consequents'])} (lift {strongest['lift']:.2f}, "
                     f"confidence {strongest['confidence']:.1%}, support {strongest['support']:.3%}). "
                     f"This means its consequent occurs {strongest['lift']:.2f} times as often among "
                     "transactions containing the antecedent as it does across all transactions.",
                     fontsize=11.3, color='#1e293b', va='top', wrap=True, linespacing=1.5)
            if len(top_rules) > 1:
                most_common = max(top_rules, key=lambda r: (r['support'], r['confidence'], r['lift']))
                fig.text(0.07, 0.23,
                         f"Among the displayed rules, {_key_text(most_common['antecedents'])} → "
                         f"{_key_text(most_common['consequents'])} has the greatest support "
                         f"({most_common['support']:.3%}) among the listed rules; its reverse rule "
                         "ties in support. Lift ranking and transaction prevalence describe different properties.",
                         fontsize=11.3, color='#1e293b', va='top', wrap=True, linespacing=1.5)
        else:
            fig.text(0.07, 0.60, 'No rules met both specified thresholds.', fontsize=14, color='#b91c1c')
        fig.text(0.07, 0.07,
                 'Interpretation: association rules describe co-purchase patterns, not causal effects or recommendations. '
                 'They may also reflect transaction frequency and catalog popularity.',
                 fontsize=9.5, color='#64748b', va='bottom', wrap=True)
        plt.axis('off')
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)


def main():
    raw = pd.read_csv(INPUT)
    required = ['Member_number', 'Date', 'itemDescription']
    missing = [col for col in required if col not in raw.columns]
    if missing:
        raise ValueError(f'Missing required columns: {missing}')
    raw_rows = len(raw)
    clean = raw[required].copy()
    for col in required:
        clean[col] = clean[col].astype('string').str.strip()
    clean = clean.dropna(subset=required)
    clean = clean[(clean['Member_number'] != '') & (clean['Date'] != '') & (clean['itemDescription'] != '')]
    before_dedup = len(clean)
    clean = clean.drop_duplicates(subset=required, keep='first').reset_index(drop=True)
    duplicates_removed = before_dedup - len(clean)
    clean.to_csv(CLEANED, index=False)

    grouped = clean.groupby(['Member_number', 'Date'], sort=False)['itemDescription'].agg(lambda s: tuple(sorted(set(s))))
    transactions = list(grouped.tolist())
    if not transactions:
        raise ValueError('No non-empty transactions remain after cleaning.')
    top_rules, frequent = mine_rules(transactions, MIN_SUPPORT, MIN_CONFIDENCE)
    rule_rows = []
    for rank, rule in enumerate(top_rules, 1):
        rule_rows.append({
            'rank': int(rank),
            'antecedents': json.dumps(list(rule['antecedents']), ensure_ascii=False),
            'consequents': json.dumps(list(rule['consequents']), ensure_ascii=False),
            'support': float(rule['support']),
            'confidence': float(rule['confidence']),
            'consequent_support': float(rule['consequent_support']),
            'lift': float(rule['lift']),
        })
    pd.DataFrame(rule_rows, columns=['rank', 'antecedents', 'consequents', 'support', 'confidence', 'consequent_support', 'lift']).to_csv(RULES, index=False)

    results = {
        'n_raw_rows': int(raw_rows),
        'n_cleaned_rows': int(len(clean)),
        'duplicate_transaction_item_rows_removed': int(duplicates_removed),
        'n_transactions': int(len(transactions)),
        'n_unique_items': int(clean['itemDescription'].nunique()),
        'n_frequent_itemsets': int(len(frequent)),
        'n_rules_returned': int(len(top_rules)),
        'min_support': float(MIN_SUPPORT),
        'min_confidence': float(MIN_CONFIDENCE),
        'neutral_lift': float(1.0),
    }
    if top_rules:
        for i, rule in enumerate(top_rules, 1):
            results[f'rule_{i}_antecedent'] = _key_text(rule['antecedents'])
            results[f'rule_{i}_consequent'] = _key_text(rule['consequents'])
            results[f'rule_{i}_support'] = float(rule['support'])
            results[f'rule_{i}_confidence'] = float(rule['confidence'])
            results[f'rule_{i}_consequent_prevalence'] = float(rule['consequent_support'])
            results[f'rule_{i}_lift'] = float(rule['lift'])
    results['top_rule_lift'] = float(top_rules[0]['lift']) if top_rules else 0.0
    results['top_rule_support'] = float(top_rules[0]['support']) if top_rules else 0.0
    results['top_rule_confidence'] = float(top_rules[0]['confidence']) if top_rules else 0.0
    most_supported = max(top_rules, key=lambda r: (r['support'], r['confidence'], r['lift'])) if top_rules else None
    results['most_supported_rule'] = (_key_text(most_supported['antecedents']) + ' -> ' + _key_text(most_supported['consequents'])) if most_supported else 'none'
    results['most_supported_rule_support'] = float(most_supported['support']) if most_supported else 0.0
    make_pdf(results, top_rules)
    RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
