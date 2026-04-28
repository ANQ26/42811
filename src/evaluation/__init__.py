import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Optional, Union, Any
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import label_binarize
import pandas as pd
from pathlib import Path
from datetime import datetime

from src.config import config


class MetricsCalculator:
    def __init__(
        self,
        num_classes: int,
        class_names: Optional[List[str]] = None,
        average: str = 'weighted',
    ):
        self.num_classes = num_classes
        self.class_names = class_names if class_names else [f'Class_{i}' for i in range(num_classes)]
        self.average = average
        
        self.reset()
    
    def reset(self):
        self.all_labels = []
        self.all_preds = []
        self.all_probs = []
    
    def update(self, labels: torch.Tensor, preds: torch.Tensor, probs: Optional[torch.Tensor] = None):
        self.all_labels.extend(labels.cpu().numpy())
        self.all_preds.extend(preds.cpu().numpy())
        if probs is not None:
            self.all_probs.extend(probs.cpu().numpy())
    
    def compute(self) -> Dict[str, float]:
        labels = np.array(self.all_labels)
        preds = np.array(self.all_preds)
        
        metrics = {
            'accuracy': accuracy_score(labels, preds),
            'precision': precision_score(labels, preds, average=self.average, zero_division=0),
            'recall': recall_score(labels, preds, average=self.average, zero_division=0),
            'f1': f1_score(labels, preds, average=self.average, zero_division=0),
        }
        
        if self.all_probs:
            probs = np.array(self.all_probs)
            if self.num_classes == 2:
                fpr, tpr, _ = roc_curve(labels, probs[:, 1])
                metrics['auc'] = auc(fpr, tpr)
                metrics['ap'] = average_precision_score(labels, probs[:, 1])
            else:
                labels_bin = label_binarize(labels, classes=range(self.num_classes))
                auc_scores = []
                ap_scores = []
                for i in range(self.num_classes):
                    if np.sum(labels_bin[:, i]) > 0:
                        fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
                        auc_scores.append(auc(fpr, tpr))
                        ap_scores.append(average_precision_score(labels_bin[:, i], probs[:, i]))
                
                if auc_scores:
                    metrics['auc'] = np.mean(auc_scores)
                if ap_scores:
                    metrics['ap'] = np.mean(ap_scores)
        
        return metrics
    
    def get_confusion_matrix(self, normalize: bool = False) -> np.ndarray:
        labels = np.array(self.all_labels)
        preds = np.array(self.all_preds)
        
        cm = confusion_matrix(labels, preds)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        return cm
    
    def get_classification_report(self) -> str:
        labels = np.array(self.all_labels)
        preds = np.array(self.all_preds)
        
        return classification_report(labels, preds, target_names=self.class_names)


class ModelEvaluator:
    def __init__(
        self,
        model: nn.Module,
        device: Optional[torch.device] = None,
        num_classes: Optional[int] = None,
        class_names: Optional[List[str]] = None,
        output_dir: Optional[str] = None,
    ):
        self.model = model
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.num_classes = num_classes
        self.class_names = class_names
        self.output_dir = Path(output_dir) if output_dir else Path(config.paths.get('output_dir', 'outputs'))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.evaluation_results = {}
    
    def load_checkpoint(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        self.model.eval()
        print(f"Checkpoint loaded from {checkpoint_path}")
    
    def evaluate(
        self,
        data_loader: DataLoader,
        num_classes: Optional[int] = None,
        class_names: Optional[List[str]] = None,
        return_predictions: bool = False,
    ) -> Dict[str, Any]:
        self.model.eval()
        
        nc = num_classes if num_classes else self.num_classes
        if nc is None:
            raise ValueError("num_classes must be specified")
        
        cn = class_names if class_names else self.class_names
        metrics_calculator = MetricsCalculator(nc, cn)
        
        all_labels = []
        all_preds = []
        all_probs = []
        
        with torch.no_grad():
            for images, labels in data_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                probs = F.softmax(outputs, dim=1)
                _, preds = outputs.max(1)
                
                metrics_calculator.update(labels, preds, probs)
                
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        metrics = metrics_calculator.compute()
        confusion_matrix_data = metrics_calculator.get_confusion_matrix()
        classification_report_str = metrics_calculator.get_classification_report()
        
        self.evaluation_results = {
            'metrics': metrics,
            'confusion_matrix': confusion_matrix_data,
            'classification_report': classification_report_str,
            'labels': np.array(all_labels),
            'predictions': np.array(all_preds),
            'probabilities': np.array(all_probs),
            'num_classes': nc,
            'class_names': cn,
        }
        
        print("\n" + "=" * 50)
        print("Evaluation Results")
        print("=" * 50)
        for metric, value in metrics.items():
            print(f"{metric.upper()}: {value:.4f}")
        print("\nClassification Report:")
        print(classification_report_str)
        print("=" * 50 + "\n")
        
        if return_predictions:
            return self.evaluation_results
        
        return {'metrics': metrics}
    
    def visualize_confusion_matrix(
        self,
        save_path: Optional[str] = None,
        normalize: bool = True,
        show: bool = True,
        title: str = 'Confusion Matrix',
    ) -> plt.Figure:
        if not self.evaluation_results:
            raise ValueError("No evaluation results found. Run evaluate() first.")
        
        cm = self.evaluation_results['confusion_matrix']
        class_names = self.evaluation_results['class_names']
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
        else:
            fmt = 'd'
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax
        )
        
        ax.set_title(title, fontsize=14)
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
    
    def visualize_roc_curve(
        self,
        save_path: Optional[str] = None,
        show: bool = True,
        title: str = 'ROC Curves',
    ) -> plt.Figure:
        if not self.evaluation_results:
            raise ValueError("No evaluation results found. Run evaluate() first.")
        
        labels = self.evaluation_results['labels']
        probs = self.evaluation_results['probabilities']
        num_classes = self.evaluation_results['num_classes']
        class_names = self.evaluation_results['class_names']
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        if num_classes == 2:
            fpr, tpr, _ = roc_curve(labels, probs[:, 1])
            roc_auc = auc(fpr, tpr)
            
            ax.plot(fpr, tpr, color='darkorange', lw=2,
                    label=f'ROC curve (area = {roc_auc:.4f})')
            ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        else:
            labels_bin = label_binarize(labels, classes=range(num_classes))
            
            colors = plt.cm.rainbow(np.linspace(0, 1, num_classes))
            
            for i, color in enumerate(colors):
                if np.sum(labels_bin[:, i]) > 0:
                    fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
                    roc_auc = auc(fpr, tpr)
                    ax.plot(fpr, tpr, color=color, lw=2,
                            label=f'{class_names[i]} (AUC = {roc_auc:.4f})')
            
            ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(title, fontsize=14)
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
    
    def visualize_precision_recall_curve(
        self,
        save_path: Optional[str] = None,
        show: bool = True,
        title: str = 'Precision-Recall Curves',
    ) -> plt.Figure:
        if not self.evaluation_results:
            raise ValueError("No evaluation results found. Run evaluate() first.")
        
        labels = self.evaluation_results['labels']
        probs = self.evaluation_results['probabilities']
        num_classes = self.evaluation_results['num_classes']
        class_names = self.evaluation_results['class_names']
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        if num_classes == 2:
            precision, recall, _ = precision_recall_curve(labels, probs[:, 1])
            ap = average_precision_score(labels, probs[:, 1])
            
            ax.plot(recall, precision, color='darkorange', lw=2,
                    label=f'PR curve (AP = {ap:.4f})')
            ax.set_ylim([0.0, 1.05])
        else:
            labels_bin = label_binarize(labels, classes=range(num_classes))
            
            colors = plt.cm.rainbow(np.linspace(0, 1, num_classes))
            
            for i, color in enumerate(colors):
                if np.sum(labels_bin[:, i]) > 0:
                    precision, recall, _ = precision_recall_curve(labels_bin[:, i], probs[:, i])
                    ap = average_precision_score(labels_bin[:, i], probs[:, i])
                    ax.plot(recall, precision, color=color, lw=2,
                            label=f'{class_names[i]} (AP = {ap:.4f})')
            
            ax.set_ylim([0.0, 1.05])
        
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title(title, fontsize=14)
        ax.legend(loc='lower left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
    
    def visualize_metrics_bar(
        self,
        save_path: Optional[str] = None,
        show: bool = True,
        title: str = 'Performance Metrics',
    ) -> plt.Figure:
        if not self.evaluation_results:
            raise ValueError("No evaluation results found. Run evaluate() first.")
        
        metrics = self.evaluation_results['metrics']
        
        metric_names = ['accuracy', 'precision', 'recall', 'f1']
        if 'auc' in metrics:
            metric_names.append('auc')
        if 'ap' in metrics:
            metric_names.append('ap')
        
        values = [metrics[name] for name in metric_names]
        metric_display = [name.upper() for name in metric_names]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(metric_names)))
        bars = ax.bar(metric_display, values, color=colors)
        
        ax.set_ylabel('Score')
        ax.set_title(title, fontsize=14)
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3, axis='y')
        
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f'{value:.4f}',
                ha='center', va='bottom'
            )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig


class ComparisonExperiment:
    def __init__(
        self,
        models: Dict[str, nn.Module],
        output_dir: Optional[str] = None,
    ):
        self.models = models
        self.output_dir = Path(output_dir) if output_dir else Path(config.paths.get('output_dir', 'outputs'))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.results = {}
    
    def run_comparison(
        self,
        data_loader: DataLoader,
        num_classes: int,
        class_names: Optional[List[str]] = None,
        device: Optional[torch.device] = None,
    ) -> pd.DataFrame:
        device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        all_metrics = []
        
        for model_name, model in self.models.items():
            print(f"\nEvaluating {model_name}...")
            
            evaluator = ModelEvaluator(
                model=model,
                device=device,
                num_classes=num_classes,
                class_names=class_names,
                output_dir=str(self.output_dir),
            )
            
            results = evaluator.evaluate(data_loader, return_predictions=True)
            self.results[model_name] = results
            
            metrics_row = {'Model': model_name}
            metrics_row.update(results['metrics'])
            all_metrics.append(metrics_row)
        
        df = pd.DataFrame(all_metrics)
        df = df.set_index('Model')
        
        print("\n" + "=" * 70)
        print("Comparison Results")
        print("=" * 70)
        print(df.round(4))
        print("=" * 70 + "\n")
        
        return df
    
    def visualize_comparison(
        self,
        comparison_df: Optional[pd.DataFrame] = None,
        save_path: Optional[str] = None,
        show: bool = True,
        title: str = 'Model Comparison',
    ) -> plt.Figure:
        if comparison_df is None:
            if not self.results:
                raise ValueError("No comparison results found. Run run_comparison() first.")
            
            all_metrics = []
            for model_name, results in self.results.items():
                metrics_row = {'Model': model_name}
                metrics_row.update(results['metrics'])
                all_metrics.append(metrics_row)
            comparison_df = pd.DataFrame(all_metrics)
            comparison_df = comparison_df.set_index('Model')
        
        metric_cols = [col for col in comparison_df.columns if col != 'Model']
        num_models = len(comparison_df)
        num_metrics = len(metric_cols)
        
        fig, axes = plt.subplots(1, num_metrics, figsize=(5 * num_metrics, 6))
        if num_metrics == 1:
            axes = [axes]
        
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, num_models))
        
        for ax, metric in zip(axes, metric_cols):
            values = comparison_df[metric].values
            bars = ax.bar(comparison_df.index, values, color=colors)
            
            ax.set_ylabel('Score')
            ax.set_title(metric.upper(), fontsize=12)
            ax.set_ylim([0, 1.1])
            ax.grid(True, alpha=0.3, axis='y')
            plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
            
            for bar, value in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f'{value:.4f}',
                    ha='center', va='bottom', fontsize=9
                )
        
        fig.suptitle(title, fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
    
    def save_results(self, filename: str = 'comparison_results.csv'):
        if not self.results:
            raise ValueError("No comparison results found. Run run_comparison() first.")
        
        all_metrics = []
        for model_name, results in self.results.items():
            metrics_row = {'Model': model_name}
            metrics_row.update(results['metrics'])
            all_metrics.append(metrics_row)
        
        df = pd.DataFrame(all_metrics)
        df.to_csv(self.output_dir / filename, index=False)
        print(f"Comparison results saved to {self.output_dir / filename}")
