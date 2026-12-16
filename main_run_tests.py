from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb
from demo import NAMES, WEIGHTS, load_model, classify
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

DATA = Path('data/gesture_training_data')
OUT = Path('results/main_run_tests')
BATCH_SIZE = 128

def main():
    OUT.mkdir(parents=True, exist_ok=True)

    x = np.load(DATA / 'test_X.npy', mmap_mode='r')
    y = np.load(DATA / 'test_y.npy')
    device = torch.device('mps' if torch.backends.mps.is_available() else
                          'cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model().to(device).eval()
    pred = []
    scores = []
    with torch.inference_mode():
        for i in range(0, len(x), BATCH_SIZE):
            batch = torch.from_numpy(np.asarray(x[i:i+BATCH_SIZE]).copy()).float().to(device)
            probs = model(batch).softmax(1).cpu().numpy()
            pred.extend(probs.argmax(1).tolist())
            scores.extend(probs)

    cm = confusion_matrix(y, pred, labels=range(len(NAMES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=range(len(NAMES)), average=None, zero_division=0
    )
    accuracy = np.trace(cm) / cm.sum()
    false_pos = cm.sum(0) - np.diag(cm)
    false_neg = cm.sum(1) - np.diag(cm)

    rows = [
        [name, int(support[i]), float(precision[i]), float(recall[i]), float(f1[i])]
        for i, name in enumerate(NAMES)
    ]
    rows.append(['Macro avg.', len(y), float(precision.mean()),
                 float(recall.mean()), float(f1.mean())])

    print(f'\nCheckpoint: {WEIGHTS.name}')
    print(f'Test samples: {len(y):,} | Accuracy: {accuracy:.2%}\n')
    print(f'{"Class":<17} {"Support":>8} {"Prec.":>7} {"Rec.":>7} {"F1":>7}')
    for name, count, p, r, score in rows:
        print(f'{name:<17} {count:>8,} {p:>7.3f} {r:>7.3f} {score:>7.3f}')

    fig, ax = plt.subplots(figsize=(9, 7))
    normalized = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    image = ax.imshow(normalized, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(NAMES)), NAMES, rotation=35, ha='right')
    ax.set_yticks(range(len(NAMES)), NAMES)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix')
    for i in range(len(NAMES)):
        for j in range(len(NAMES)):
            value = str(cm[i, j])
            if i == j:
                value += f'\n({normalized[i, j]:.0%})'
            ax.text(j, i, value, ha='center', va='center', fontsize=9,
                    color='white' if normalized[i, j] > 0.65 else 'black')
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(OUT / 'confusion_matrix.png', dpi=180)
    plt.close(fig)

    positions = np.arange(len(NAMES))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(positions - 0.2, false_pos, 0.4, label='False positives')
    ax.bar(positions + 0.2, false_neg, 0.4, label='False negatives')
    ax.set_xticks(positions, NAMES, rotation=25, ha='right')
    ax.set_ylabel('Count')
    ax.set_title('False Positives vs. False Negatives')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'false_positives_vs_false_negatives.png', dpi=180)
    plt.close(fig)

    np.savetxt(OUT / 'confusion_matrix.csv', cm, fmt='%d', delimiter=',')

    import csv
    with (OUT / 'classification_report.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Class', 'Support', 'Precision', 'Recall', 'F1'])
        writer.writerows(rows)

    actual = np.where(np.isin(y, [0, 4]), 0, y)
    raw = np.where(np.isin(pred, [0, 4]), 0, pred)
    gated = np.array([classify(p)[0] or 0 for p in scores])

    labels = [0, 1, 2, 3, 5, 6]
    comparison = []
    for name, predicted in [('Raw CNN', raw), ('Confidence gate', gated)]:
        correct = int(((actual != 0) & (predicted == actual)).sum())
        missed = int(((actual != 0) & (predicted == 0)).sum())
        wrong = int(((actual != 0) & (predicted != 0) & (predicted != actual)).sum())
        false = int(((actual == 0) & (predicted != 0)).sum())
        action_precision = correct / max(correct + wrong + false, 1)
        action_recall = correct / max(int((actual != 0).sum()), 1)
        _, _, class_f1, _ = precision_recall_fscore_support(
            actual, predicted, labels=labels, average=None, zero_division=0
        )
        comparison.append([
            name, correct, missed, wrong, false,
            float(action_precision), float(action_recall),
            float(class_f1.mean()), float(class_f1[1:].mean())
        ])

    print('\nRaw CNN vs. Confidence Filtering')
    print(f'{"Method":<18} {"Correct":>8} {"Missed":>8} {"Wrong":>8} {"False":>8} {"Precision":>10} {"Recall":>9} {"Macro-F1":>10}')
    for name, correct, missed, wrong, false, p, r, macro_f1, action_f1 in comparison:
        print(f'{name:<18} {correct:>8} {missed:>8} {wrong:>8} {false:>8} {p:>10.3f} {r:>9.3f} {macro_f1:>10.3f}')

    positions = np.arange(3)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(positions - 0.2, comparison[0][2:5], 0.4, label='Raw CNN')
    ax.bar(positions + 0.2, comparison[1][2:5], 0.4, label='Confidence gate')
    ax.set_xticks(positions, ['Missed gestures', 'Wrong gestures', 'Potential false actions'])
    ax.set_ylabel('Count')
    ax.set_title('Raw CNN vs. Confidence Filtering')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'action_filter_comparison.png', dpi=180)
    plt.close(fig)

    with (OUT / 'action_filter_comparison.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Method', 'Correct', 'Missed', 'Wrong', 'False',
                         'Action Precision', 'Action Recall', '6-Class Macro-F1', 'Action Macro-F1'])
        writer.writerows(comparison)

    summary = [
        ['Test samples', int(len(y))],
        ['Correct predictions', int(np.trace(cm))],
        ['Accuracy', float(accuracy)],
        ['Macro precision', float(precision.mean())],
        ['Macro recall', float(recall.mean())],
        ['Macro F1', float(f1.mean())]
    ]

    with wandb.init(project='gesture-nav', name='main_run_tests', job_type='evaluation') as run:
        run.log({
            'test/summary': wandb.Table(
                columns=['Metric', 'Value'], data=summary
            ),
            'test/classification_report': wandb.Table(
                columns=['Class', 'Support', 'Precision', 'Recall', 'F1'], data=rows
            ),
            'test/action_filter_table': wandb.Table(
                columns=['Method', 'Correct', 'Missed', 'Wrong', 'False',
                         'Action Precision', 'Action Recall', '6-Class Macro-F1', 'Action Macro-F1'],
                data=comparison
            ),
            'test/confusion_matrix': wandb.Image(str(OUT / 'confusion_matrix.png')),
            'test/false_positives_vs_false_negatives': wandb.Image(
                str(OUT / 'false_positives_vs_false_negatives.png')
            ),
            'test/action_filter_comparison': wandb.Image(
                str(OUT / 'action_filter_comparison.png')
            ),
        })

if __name__ == '__main__':
    main()
