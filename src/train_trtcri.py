"""Self-contained TRTCRi stratified fivefold training.

The model, data utilities and training configuration are embedded here so
this entry point needs no other source file from this repository.
"""

import argparse
import datetime
import gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer
import json
import os
import random
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_recall_curve, roc_auc_score, roc_curve
from torch.utils.data import Dataset
from torch import nn
from torch.nn import functional as F
from transformers import EsmConfig, EsmModel
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers.models.esm.modeling_esm import EsmPreTrainedModel
import inspect
from functools import partial
from transformers import Trainer, TrainingArguments
TCR_COLUMNS = ['TRAV', 'CDR3a', 'TRAJ', 'TRBV', 'CDR3b', 'TRBJ']

class TCRDataset(Dataset):

    def __init__(self, sequences, tokenizer, labels=None, max_length=320):
        self.sequences = list(sequences)
        self.labels = None if labels is None else list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        encoding = self.tokenizer(str(self.sequences[idx]), add_special_tokens=True, max_length=self.max_length, padding='max_length', truncation=True, return_attention_mask=True, return_tensors='pt')
        item = {'input_ids': encoding['input_ids'].flatten(), 'attention_mask': encoding['attention_mask'].flatten()}
        if self.labels is not None:
            item['labels'] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def read_table(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {'.xlsx', '.xls'}:
        return pd.read_excel(path)
    if suffix == '.csv':
        return pd.read_csv(path)
    if suffix == '.tsv':
        return pd.read_csv(path, sep='\t')
    raise ValueError('Input file must be .xlsx, .xls, .csv, or .tsv')

def build_tcr_sequences(df):
    missing = [col for col in TCR_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f'Missing required TCR columns: {missing}')
    return df[TCR_COLUMNS].fillna('').astype(str).agg('_'.join, axis=1).tolist()

def require_label_column(df, label_col='Label'):
    if label_col not in df.columns:
        raise ValueError(f'Missing label column: {label_col}')
    if df[label_col].isna().any() or not df[label_col].isin([0, 1]).all():
        raise ValueError(f'{label_col} must contain only binary values 0 and 1.')
    return df[label_col].astype(int).tolist()

def compute_binary_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {'accuracy': float(accuracy_score(y_true, y_pred)), 'f1': float(f1_score(y_true, y_pred, zero_division=0)), 'threshold': float(threshold), 'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()}
    if len(np.unique(y_true)) == 2:
        metrics['roc_auc'] = float(roc_auc_score(y_true, y_prob))
        metrics['average_precision'] = float(average_precision_score(y_true, y_prob))
    else:
        metrics['roc_auc'] = None
        metrics['average_precision'] = None
    return metrics

def save_metrics_json(metrics, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', encoding='utf-8') as handle:
        json.dump(metrics, handle, indent=2)

def save_curves(y_true, y_prob, output_dir, prefix='validation'):
    import matplotlib.pyplot as plt
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(np.unique(y_true)) != 2:
        return
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, lw=2)
    ax.plot([0, 1], [0, 1], ls='--', color='0.5', lw=1)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    fig.tight_layout()
    fig.savefig(output_dir / f'{prefix}_roc_curve.pdf')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision, lw=2)
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve')
    fig.tight_layout()
    fig.savefig(output_dir / f'{prefix}_pr_curve.pdf')
    plt.close(fig)

def predict_probabilities(model, dataset, device, batch_size=16):
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    probs = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs['logits'] if isinstance(outputs, dict) else outputs.logits
            batch_probs = torch.softmax(logits, dim=1)[:, 1]
            probs.extend(batch_probs.detach().cpu().numpy().tolist())
    return np.asarray(probs, dtype=float)
HEAD_TYPE = 'cls_mean_max_multisample_v1'

def pool_sequence(hidden, input_ids, attention_mask, config):
    """Concatenate CLS, amino-acid mean and max; exclude padding and boundaries."""
    mask = attention_mask.bool()
    cls_id = getattr(config, 'cls_token_id', None)
    eos_id = getattr(config, 'eos_token_id', None)
    for token_id in (config.pad_token_id, 0 if cls_id is None else cls_id, 2 if eos_id is None else eos_id):
        if token_id is not None:
            mask = mask & input_ids.ne(token_id)
    weights = mask.unsqueeze(-1)
    mean = (hidden.float() * weights).sum(dim=1)
    mean = (mean / weights.sum(dim=1).clamp_min(1)).to(hidden.dtype)
    maximum = hidden.masked_fill(~weights, torch.finfo(hidden.dtype).min).max(dim=1).values
    maximum = torch.where(mask.any(dim=1, keepdim=True), maximum, torch.zeros_like(maximum))
    return torch.cat((hidden[:, 0], mean, maximum), dim=-1)

class TCRForSequenceClassification(EsmPreTrainedModel):
    """Three independent dropout masks share ONE classifier; average their logits."""
    config_class = EsmConfig

    def __init__(self, config):
        config.tcr_head_type = HEAD_TYPE
        config.tcr_dropout_rates = list(getattr(config, 'tcr_dropout_rates', [0.2] * 3))
        config.tcr_label_smoothing = float(getattr(config, 'tcr_label_smoothing', 0.1))
        if len(config.tcr_dropout_rates) != 3 or any((not 0 <= p < 1 for p in config.tcr_dropout_rates)):
            raise ValueError('Exactly three dropout rates in [0, 1) are required.')
        if not 0 <= config.tcr_label_smoothing < 1:
            raise ValueError('Label smoothing must lie in [0, 1).')
        if config.num_labels != 2:
            raise ValueError('TRTCRi/Tumori require two labels.')
        super().__init__(config)
        self.esm = EsmModel(config, add_pooling_layer=False)
        self.projection = nn.Sequential(nn.Linear(3 * config.hidden_size, config.hidden_size), nn.GELU(), nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps))
        self.dropouts = nn.ModuleList((nn.Dropout(p) for p in config.tcr_dropout_rates))
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, labels=None, output_attentions=None, output_hidden_states=None, return_dict=None):
        if input_ids is None:
            raise ValueError('input_ids are required for special-token masking.')
        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.pad_token_id).long()
        use_dict = self.config.use_return_dict if return_dict is None else return_dict
        outputs = self.esm(input_ids=input_ids, attention_mask=attention_mask, output_attentions=output_attentions, output_hidden_states=output_hidden_states, return_dict=True)
        pooled = pool_sequence(outputs.last_hidden_state, input_ids, attention_mask, self.config)
        feature = self.projection(pooled)
        logits = torch.stack([self.classifier(dropout(feature)) for dropout in self.dropouts]).mean(dim=0)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.float(), labels.long(), label_smoothing=self.config.tcr_label_smoothing)
        if not use_dict:
            result = (logits,) + tuple((x for x in (outputs.hidden_states, outputs.attentions) if x is not None))
            return (loss,) + result if loss is not None else result
        return SequenceClassifierOutput(loss=loss, logits=logits, hidden_states=outputs.hidden_states, attentions=outputs.attentions)

def initialize_tcr_model(base_model, dropout_rates, label_smoothing):
    """Always initialize a new head from the ORIGINAL ESM checkpoint, per run/fold."""
    config = EsmConfig.from_pretrained(base_model)
    if getattr(config, 'tcr_head_type', None) or any(('SequenceClassification' in name for name in config.architectures or [])):
        raise ValueError('--base_model must be an original pretrained ESM-2 encoder/MLM, not a TRTCRi/Tumori checkpoint.')
    config.num_labels = 2
    config.problem_type = 'single_label_classification'
    config.tcr_dropout_rates = list(dropout_rates)
    config.tcr_label_smoothing = label_smoothing
    config.tcr_base_model = str(base_model)
    model, info = TCRForSequenceClassification.from_pretrained(base_model, config=config, output_loading_info=True)
    missing_encoder = [key for key in info['missing_keys'] if key.startswith('esm.')]
    if missing_encoder:
        raise ValueError(f'Pretrained encoder weights are missing: {missing_encoder[:5]}')
    return model

class DifferentialLRTrainer(Trainer):

    def __init__(self, *args, head_learning_rate, **kwargs):
        self.head_learning_rate = head_learning_rate
        super().__init__(*args, **kwargs)

    def create_optimizer(self):
        if self.optimizer is None:
            groups = {}
            for name, parameter in self.model.named_parameters():
                if not parameter.requires_grad:
                    continue
                encoder = name.startswith('esm.')
                decay = parameter.ndim > 1
                key = (encoder, decay)
                if key not in groups:
                    groups[key] = {'params': [], 'lr': self.args.learning_rate if encoder else self.head_learning_rate, 'weight_decay': self.args.weight_decay if decay else 0.0}
                groups[key]['params'].append(parameter)
            self.optimizer = torch.optim.AdamW(list(groups.values()), betas=(self.args.adam_beta1, self.args.adam_beta2), eps=self.args.adam_epsilon)
        return self.optimizer

def add_head_arguments(parser):
    parser.add_argument('--head_learning_rate', type=float, default=None, help='Head LR; default is 10 times --learning_rate (encoder LR).')
    parser.add_argument('--dropout_rates', type=float, nargs=3, default=None, help='Three branch probabilities; default repeats --classifier_dropout.')
    parser.add_argument('--label_smoothing', type=float, default=0.1)
    parser.add_argument('--save_total_limit', type=int, default=2, help='Retained trainer checkpoints per fold; best checkpoint is preserved.')

def validate_training_arguments(args):
    args.head_learning_rate = args.head_learning_rate if args.head_learning_rate is not None else 10 * args.learning_rate
    args.dropout_rates = args.dropout_rates if args.dropout_rates is not None else [args.classifier_dropout] * 3
    if min(args.learning_rate, args.head_learning_rate) <= 0:
        raise ValueError('Encoder and head learning rates must be positive.')
    if any((not 0 <= p < 1 for p in args.dropout_rates)) or not 0 <= args.label_smoothing < 1:
        raise ValueError('Dropout and label smoothing must lie in [0, 1).')
    if not 0 < args.threshold < 1:
        raise ValueError('The classification threshold must lie in (0, 1).')
    if getattr(args, 'save_total_limit', 2) < 1:
        raise ValueError('At least one trainer checkpoint must be retained.')

def build_training_args(output_dir, args):
    kwargs = {'output_dir': str(output_dir / 'trainer_checkpoints'), 'num_train_epochs': args.epochs, 'per_device_train_batch_size': args.batch_size, 'per_device_eval_batch_size': args.batch_size, 'gradient_accumulation_steps': args.gradient_accumulation_steps, 'save_strategy': 'epoch', 'logging_steps': 100, 'save_total_limit': getattr(args, 'save_total_limit', 2), 'learning_rate': args.learning_rate, 'weight_decay': args.weight_decay, 'load_best_model_at_end': True, 'metric_for_best_model': 'eval_f1', 'greater_is_better': True, 'report_to': 'none', 'lr_scheduler_type': 'cosine', 'fp16': torch.cuda.is_available() and args.fp16, 'seed': args.seed, 'data_seed': args.seed, 'label_smoothing_factor': 0.0}
    keyword = 'eval_strategy' if 'eval_strategy' in inspect.signature(TrainingArguments).parameters else 'evaluation_strategy'
    kwargs[keyword] = 'epoch'
    return TrainingArguments(**kwargs)

def compute_trainer_metrics(pred, threshold=0.5):
    logits = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
    probabilities = torch.softmax(torch.as_tensor(logits), dim=1).numpy()[:, 1]
    metrics = compute_binary_metrics(pred.label_ids, probabilities, threshold=threshold)
    return {name: metrics[name] for name in ('accuracy', 'f1', 'roc_auc', 'average_precision')}

def make_trainer(model, output_dir, train_dataset, val_dataset, args):
    return DifferentialLRTrainer(model=model, args=build_training_args(output_dir, args), head_learning_rate=args.head_learning_rate, train_dataset=train_dataset, eval_dataset=val_dataset, compute_metrics=partial(compute_trainer_metrics, threshold=args.threshold))

def new_model(args):
    return initialize_tcr_model(args.base_model, args.dropout_rates, args.label_smoothing)

def save_run_config(args, output_dir, labels, split_method):
    import transformers
    values = dict(vars(args))
    values.update({'architecture': 'CLS + masked mean + masked max -> Linear/GELU/LayerNorm -> 3 shared-classifier dropout branches', 'checkpoint_selection': 'highest validation F1', 'initialization': 'original pretrained ESM-2; independent head per run/fold', 'split_method': split_method, 'n_records': len(labels), 'n_positive': sum(labels), 'n_negative': len(labels) - sum(labels), 'torch_version': torch.__version__, 'transformers_version': transformers.__version__})
    save_metrics_json(values, output_dir / 'run_config.json')

def train_fold(fold_id, train_idx, val_idx, sequences, labels, tokenizer, args, run_dir, device):
    fold_dir = run_dir / f'fold_{fold_id}'
    fold_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed + fold_id)
    train_sequences = [sequences[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_sequences = [sequences[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]
    model = new_model(args).to(device)
    train_dataset = TCRDataset(train_sequences, tokenizer, train_labels, max_length=args.max_length)
    val_dataset = TCRDataset(val_sequences, tokenizer, val_labels, max_length=args.max_length)
    trainer = make_trainer(model, fold_dir, train_dataset, val_dataset, args)
    trainer.train()
    trainer.save_model(fold_dir)
    tokenizer.save_pretrained(fold_dir)
    val_probs = predict_probabilities(trainer.model, val_dataset, device, batch_size=args.predict_batch_size)
    metrics = compute_binary_metrics(val_labels, val_probs, threshold=args.threshold)
    metrics['fold'] = fold_id
    save_metrics_json(metrics, fold_dir / 'metrics.json')
    save_curves(val_labels, val_probs, fold_dir)
    pd.DataFrame({'row_index': val_idx, 'sequence': val_sequences, 'Label': val_labels, 'TRTCRi_probability': val_probs, 'TRTCRi_prediction': (val_probs >= args.threshold).astype(int)}).to_csv(fold_dir / 'validation_predictions.csv', index=False)
    del trainer, model
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return metrics

def main():
    parser = argparse.ArgumentParser(description='Train the TRTCRi five-fold model.')
    parser.add_argument('--train_file', default='datasets/train_TRTCRi.xlsx')
    parser.add_argument('--base_model', default='facebook/esm2_t33_650M_UR50D')
    parser.add_argument('--output_root', default='modelresult/TRTCRi')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--epochs', type=float, default=10)
    parser.add_argument('--batch_size', type=int, default=3)
    parser.add_argument('--predict_batch_size', type=int, default=16)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4)
    parser.add_argument('--learning_rate', type=float, default=3e-05)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--classifier_dropout', type=float, default=0.2)
    parser.add_argument('--max_length', type=int, default=320)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fp16', action='store_true')
    add_head_arguments(parser)
    args = parser.parse_args()
    validate_training_arguments(args)
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    df = read_table(args.train_file)
    sequences = build_tcr_sequences(df)
    labels = require_label_column(df, 'Label')
    run_name = datetime.datetime.now().strftime('TRTCRi_ESM2_%Y%m%d-%H%M%S')
    run_dir = Path(args.output_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    save_run_config(args, run_dir, labels, 'stratified sequence-record fivefold')
    fold_metrics = []
    assignments = np.zeros(len(labels), dtype=int)
    for fold_id, (train_idx, val_idx) in enumerate(splitter.split(sequences, labels), start=1):
        assignments[val_idx] = fold_id
        print(f'Training fold {fold_id}/{args.folds}')
        fold_metrics.append(train_fold(fold_id, train_idx, val_idx, sequences, labels, tokenizer, args, run_dir, device))
    pd.DataFrame({'row_index': np.arange(len(labels)), 'Label': labels, 'validation_fold': assignments}).to_csv(run_dir / 'fold_assignments.csv', index=False)
    summary = pd.DataFrame(fold_metrics)
    summary.to_csv(run_dir / 'fold_metrics.csv', index=False)
    numeric_cols = [col for col in summary.columns if col not in {'fold', 'confusion_matrix'}]
    averages = summary[numeric_cols].mean(numeric_only=True).to_dict()
    standard_deviations = summary[numeric_cols].std(ddof=1, numeric_only=True).to_dict()
    save_metrics_json({'folds': fold_metrics, 'average': averages, 'sample_sd': standard_deviations}, run_dir / 'summary.json')
    print(f'Training complete. Results saved to: {run_dir}')
if __name__ == '__main__':
    main()
