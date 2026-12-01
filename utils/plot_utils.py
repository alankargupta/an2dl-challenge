from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


def save_training_plots(history, output_dir, y_true=None, y_pred=None, model_name='Model'):
    """Save epoch metrics and plots; classification plots use the best checkpoint."""
    root = Path(output_dir)
    plots = root / 'plots'
    metrics = root / 'metrics'
    plots.mkdir(parents=True, exist_ok=True)
    metrics.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(history)
    if df.empty or 'epoch' not in df:
        raise ValueError('History must contain at least one epoch.')
    df.to_csv(metrics / 'history.csv', index=False)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(plots / name, dpi=180, bbox_inches='tight')
        plt.close(fig)

    def curves(columns, title, ylabel, filename, limits=None, log=False):
        available = [c for c in columns if c in df and df[c].notna().any()]
        if not available:
            return
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for c in available:
            ax.plot(df['epoch'], df[c], marker='o', label=c.replace('_', ' '))
        ax.set(title=f'{model_name} — {title}', xlabel='Epoch', ylabel=ylabel)
        if limits is not None:
            ax.set_ylim(*limits)
        if log:
            ax.set_yscale('log')
        ax.grid(alpha=0.25)
        ax.legend()
        save(fig, filename)

    curves(['train_loss', 'val_loss'], 'Loss', 'Loss', 'loss.png')
    curves(['train_accuracy', 'val_accuracy'], 'Accuracy', 'Accuracy', 'accuracy.png', (0, 1))
    curves(['val_weighted_f1', 'val_macro_f1'], 'Validation F1', 'F1', 'f1_score.png', (0, 1))
    curves([c for c in df.columns if c == 'lr' or c.startswith('lr_')], 'Learning rate', 'Learning rate', 'learning_rate.png')
    curves(['peak_vram_mb'], 'Peak allocated GPU memory', 'MiB', 'gpu_memory.png')
    if {'train_seconds', 'val_seconds'}.issubset(df.columns):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(df['epoch'], df['train_seconds'], label='Training')
        ax.bar(df['epoch'], df['val_seconds'], bottom=df['train_seconds'], label='Validation')
        ax.set(title=f'{model_name} — Time per epoch', xlabel='Epoch', ylabel='Seconds')
        ax.legend()
        save(fig, 'epoch_time.png')

    if y_true is None or y_pred is None:
        return
    labels = list(range(10))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).rename_axis('true_label').to_csv(metrics / 'confusion_matrix.csv')
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(metrics / 'classification_report.csv')
    for normalize, filename in [(False, 'confusion_matrix.png'), (True, 'confusion_matrix_normalized.png')]:
        matrix = cm.astype(float) if normalize else cm
        if normalize:
            totals = matrix.sum(axis=1, keepdims=True)
            matrix = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals != 0)
        fig, ax = plt.subplots(figsize=(8, 7))
        ConfusionMatrixDisplay(matrix, display_labels=labels).plot(ax=ax, values_format='.2f' if normalize else 'd', cmap='Blues', colorbar=True)
        ax.set_title(f'{model_name} — Best checkpoint' + (' (row-normalized)' if normalize else ''))
        save(fig, filename)
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(labels))
    for i, metric in enumerate(['precision', 'recall', 'f1-score']):
        ax.bar(x + (i-1)*0.25, [report[str(c)][metric] for c in labels], width=0.25, label=metric)
    ax.set(title=f'{model_name} — Best checkpoint: per-class metrics', xlabel='Class', ylabel='Score', ylim=(0, 1), xticks=x)
    ax.legend()
    ax.grid(axis='y', alpha=0.25)
    save(fig, 'class_metrics.png')
