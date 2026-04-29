import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from typing import Optional, Dict, Any, Tuple, List
import os
import logging
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import numpy as np
import warnings

from src.config import config


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        test_loader: Optional[DataLoader] = None,
        optimizer: Optional[Optimizer] = None,
        scheduler: Optional[_LRScheduler] = None,
        criterion: Optional[nn.Module] = None,
        device: Optional[torch.device] = None,
        num_epochs: int = 100,
        log_dir: Optional[str] = None,
        checkpoint_dir: Optional[str] = None,
        experiment_name: Optional[str] = None,
        save_best_only: bool = True,
        early_stopping_patience: int = 10,
        gradient_clip_val: Optional[float] = None,
    ):
        if model is None:
            raise ValueError("Model cannot be None")
        if train_loader is None:
            raise ValueError("Train loader cannot be None")
        
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        self.has_validation = val_loader is not None
        
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            else:
                self.device = torch.device('cpu')
                warnings.warn("CUDA is not available, using CPU. Training may be slow.")
        else:
            self.device = device
        
        if next(model.parameters()).device != self.device:
            self.model = self.model.to(self.device)
        
        self._validate_config_parameters()
        
        if optimizer is None:
            self.optimizer = self._create_safe_optimizer()
        else:
            self._validate_optimizer(optimizer)
            self.optimizer = optimizer
        
        self.scheduler = scheduler
        self.criterion = criterion if criterion else nn.CrossEntropyLoss()
        
        self.num_epochs = self._validate_positive_int(num_epochs, "num_epochs", 1)
        self.save_best_only = save_best_only
        self.gradient_clip_val = gradient_clip_val
        
        if self.has_validation:
            self.early_stopping_enabled = True
            self.early_stopping_patience = self._validate_positive_int(early_stopping_patience, "early_stopping_patience", 1)
        else:
            self.early_stopping_enabled = False
            self.early_stopping_patience = 0
            warnings.warn(
                "No validation loader provided. "
                "Early stopping is disabled. "
                "Validation evaluation will be skipped."
            )
        
        self.experiment_name = experiment_name if experiment_name else f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        try:
            base_log_dir = config.paths.get('log_dir', 'logs') if hasattr(config, 'paths') else 'logs'
            self.log_dir = Path(log_dir if log_dir else base_log_dir) / self.experiment_name
        except Exception as e:
            self.log_dir = Path('logs') / self.experiment_name
            warnings.warn(f"Using default log directory due to config error: {e}")
        
        try:
            base_ckpt_dir = config.paths.get('checkpoint_dir', 'checkpoints') if hasattr(config, 'paths') else 'checkpoints'
            self.checkpoint_dir = Path(checkpoint_dir if checkpoint_dir else base_ckpt_dir) / self.experiment_name
        except Exception as e:
            self.checkpoint_dir = Path('checkpoints') / self.experiment_name
            warnings.warn(f"Using default checkpoint directory due to config error: {e}")
        
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            raise RuntimeError(f"Failed to create directories: {e}")
        
        try:
            self.writer = SummaryWriter(log_dir=str(self.log_dir))
        except Exception as e:
            warnings.warn(f"TensorBoard writer initialization failed: {e}. Logging will be disabled.")
            self.writer = None
        
        self.logger = self._setup_logger()
        
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        self.best_train_loss = float('inf')
        self.best_train_acc = 0.0
        self.patience_counter = 0
        self.current_epoch = 0
        self.global_step = 0
        
        self.train_history = {'loss': [], 'accuracy': []}
        self.val_history = {'loss': [], 'accuracy': []}
        
        self._log_initialization_info()
    
    def _validate_config_parameters(self):
        try:
            training_config = config.training if hasattr(config, 'training') else {}
            
            if 'learning_rate' in training_config:
                lr = training_config['learning_rate']
                if not isinstance(lr, (int, float)) or lr <= 0:
                    warnings.warn(f"Invalid learning_rate: {lr}. Using default 1e-4.")
                    training_config['learning_rate'] = 1e-4
            
            if 'weight_decay' in training_config:
                wd = training_config['weight_decay']
                if not isinstance(wd, (int, float)) or wd < 0:
                    warnings.warn(f"Invalid weight_decay: {wd}. Using default 1e-4.")
                    training_config['weight_decay'] = 1e-4
            
            if 'batch_size' in training_config:
                bs = training_config['batch_size']
                if not isinstance(bs, int) or bs <= 0:
                    warnings.warn(f"Invalid batch_size: {bs}. Using default 32.")
                    training_config['batch_size'] = 32
                    
        except Exception as e:
            warnings.warn(f"Config validation error: {e}. Using defaults.")
    
    def _validate_optimizer(self, optimizer: Optimizer):
        if not isinstance(optimizer, Optimizer):
            raise TypeError(f"Optimizer must be an instance of torch.optim.Optimizer, got {type(optimizer)}")
        
        param_groups = optimizer.param_groups
        if len(param_groups) == 0:
            raise ValueError("Optimizer has no parameter groups")
        
        for i, group in enumerate(param_groups):
            if 'lr' not in group:
                warnings.warn(f"Optimizer param group {i} has no 'lr' key")
            else:
                lr = group['lr']
                if lr <= 0:
                    warnings.warn(f"Optimizer param group {i} has non-positive learning rate: {lr}")
    
    def _validate_positive_int(self, value: int, name: str, min_val: int = 1) -> int:
        if not isinstance(value, int):
            try:
                value = int(value)
                warnings.warn(f"{name} should be integer, converted from {type(value)}")
            except (TypeError, ValueError):
                warnings.warn(f"Invalid {name}: {value}. Using default {min_val}.")
                return min_val
        
        if value < min_val:
            warnings.warn(f"{name} should be >= {min_val}, got {value}. Using {min_val}.")
            return min_val
        
        return value
    
    def _create_safe_optimizer(self) -> Optimizer:
        try:
            training_config = config.training if hasattr(config, 'training') else {}
            
            lr = training_config.get('learning_rate', 1e-4)
            if not isinstance(lr, (int, float)) or lr <= 0:
                lr = 1e-4
                warnings.warn(f"Invalid learning rate in config, using default: {lr}")
            
            weight_decay = training_config.get('weight_decay', 1e-4)
            if not isinstance(weight_decay, (int, float)) or weight_decay < 0:
                weight_decay = 1e-4
                warnings.warn(f"Invalid weight_decay in config, using default: {weight_decay}")
            
            optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=float(lr),
                weight_decay=float(weight_decay)
            )
            
            self.logger.info(f"Created AdamW optimizer with lr={lr}, weight_decay={weight_decay}")
            return optimizer
            
        except Exception as e:
            self.logger.error(f"Failed to create optimizer: {e}. Using default AdamW.")
            return torch.optim.AdamW(self.model.parameters(), lr=1e-4, weight_decay=1e-4)
    
    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger(self.experiment_name)
        logger.setLevel(logging.INFO)
        
        if logger.handlers:
            logger.handlers.clear()
        
        try:
            log_file = self.log_dir / 'training.log'
            fh = logging.FileHandler(log_file)
            fh.setLevel(logging.INFO)
        except Exception as e:
            warnings.warn(f"Failed to create file handler: {e}")
            fh = None
        
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        if fh:
            fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        if fh:
            logger.addHandler(fh)
        logger.addHandler(ch)
        
        return logger
    
    def _log_initialization_info(self):
        self.logger.info("=" * 60)
        self.logger.info("Trainer Initialization Complete")
        self.logger.info("=" * 60)
        self.logger.info(f"Experiment Name: {self.experiment_name}")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Model Parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        self.logger.info(f"Train Samples: {len(self.train_loader.dataset)}")
        
        if self.has_validation:
            self.logger.info(f"Validation Samples: {len(self.val_loader.dataset)}")
            self.logger.info(f"Early Stopping: Enabled (patience={self.early_stopping_patience})")
        else:
            self.logger.info("Validation: Disabled (no validation loader)")
            self.logger.info("Early Stopping: Disabled")
        
        self.logger.info(f"Number of Epochs: {self.num_epochs}")
        self.logger.info(f"Log Directory: {self.log_dir}")
        self.logger.info(f"Checkpoint Directory: {self.checkpoint_dir}")
        self.logger.info("=" * 60)
    
    def _train_epoch(self) -> Tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}/{self.num_epochs} [Train]")
        
        for batch_idx, (images, labels) in enumerate(pbar):
            try:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                
                self.optimizer.zero_grad(set_to_none=True)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                if torch.isnan(loss) or torch.isinf(loss):
                    self.logger.warning(f"NaN/Inf loss detected at batch {batch_idx}, skipping")
                    continue
                
                loss.backward()
                
                if self.gradient_clip_val is not None and self.gradient_clip_val > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_val)
                
                self.optimizer.step()
                
                total_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                self.global_step += 1
                
                if self.writer and self.global_step % 10 == 0:
                    self.writer.add_scalar('Train/batch_loss', loss.item(), self.global_step)
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.2f}%'})
                
            except Exception as e:
                self.logger.error(f"Error in training batch {batch_idx}: {e}")
                continue
        
        if total == 0:
            self.logger.warning("No valid samples processed in training epoch")
            return float('inf'), 0.0
        
        avg_loss = total_loss / total
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def _validate(self, loader: DataLoader, phase: str = "Val") -> Tuple[float, float, Dict[str, Any]]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            pbar = tqdm(loader, desc=f"Epoch {self.current_epoch + 1}/{self.num_epochs} [{phase}]")
            
            for images, labels in pbar:
                try:
                    images = images.to(self.device, non_blocking=True)
                    labels = labels.to(self.device, non_blocking=True)
                    
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                    
                    probs = torch.softmax(outputs, dim=1)
                    _, predicted = outputs.max(1)
                    
                    total_loss += loss.item() * images.size(0)
                    total += labels.size(0)
                    correct += predicted.eq(labels).sum().item()
                    
                    all_preds.extend(predicted.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    all_probs.extend(probs.cpu().numpy())
                    
                    pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.2f}%'})
                    
                except Exception as e:
                    self.logger.error(f"Error in validation batch: {e}")
                    continue
        
        if total == 0:
            self.logger.warning("No valid samples processed in validation")
            return float('inf'), 0.0, {'predictions': [], 'labels': [], 'probabilities': []}
        
        avg_loss = total_loss / total
        accuracy = 100. * correct / total
        
        results = {
            'predictions': np.array(all_preds),
            'labels': np.array(all_labels),
            'probabilities': np.array(all_probs),
        }
        
        return avg_loss, accuracy, results
    
    def _save_checkpoint(self, is_best: bool = False, save_train_best: bool = False):
        try:
            checkpoint = {
                'epoch': self.current_epoch,
                'global_step': self.global_step,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'best_val_loss': self.best_val_loss,
                'best_val_acc': self.best_val_acc,
                'best_train_loss': self.best_train_loss,
                'best_train_acc': self.best_train_acc,
                'train_history': self.train_history,
                'val_history': self.val_history,
                'has_validation': self.has_validation,
                'early_stopping_enabled': self.early_stopping_enabled,
            }
            
            if self.scheduler is not None:
                try:
                    checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
                except Exception as e:
                    self.logger.warning(f"Failed to save scheduler state: {e}")
            
            if not self.save_best_only:
                checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{self.current_epoch + 1}.pt'
                torch.save(checkpoint, checkpoint_path)
                self.logger.info(f"Checkpoint saved: {checkpoint_path}")
            
            if is_best and self.has_validation:
                best_path = self.checkpoint_dir / 'best_model.pt'
                torch.save(checkpoint, best_path)
                self.logger.info(f"New best validation model saved: {best_path}")
            
            if save_train_best and not self.has_validation:
                best_path = self.checkpoint_dir / 'best_train_model.pt'
                torch.save(checkpoint, best_path)
                self.logger.info(f"New best training model saved: {best_path}")
            
            latest_path = self.checkpoint_dir / 'latest_model.pt'
            torch.save(checkpoint, latest_path)
            
        except Exception as e:
            self.logger.error(f"Failed to save checkpoint: {e}")
    
    def _log_metrics_without_val(self, train_loss: float, train_acc: float):
        if self.writer:
            self.writer.add_scalar('Loss/train', train_loss, self.current_epoch)
            self.writer.add_scalar('Accuracy/train', train_acc, self.current_epoch)
            
            if self.scheduler is not None:
                try:
                    current_lr = self.scheduler.get_last_lr()[0] if hasattr(self.scheduler, 'get_last_lr') else self.optimizer.param_groups[0]['lr']
                    self.writer.add_scalar('LearningRate', current_lr, self.current_epoch)
                except Exception as e:
                    self.logger.warning(f"Failed to log learning rate: {e}")
        
        self.train_history['loss'].append(train_loss)
        self.train_history['accuracy'].append(train_acc)
        
        self.logger.info(
            f"Epoch {self.current_epoch + 1}/{self.num_epochs} - "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% "
            f"(No validation)"
        )
    
    def _log_metrics_with_val(self, train_loss: float, train_acc: float, val_loss: float, val_acc: float):
        if self.writer:
            self.writer.add_scalar('Loss/train', train_loss, self.current_epoch)
            self.writer.add_scalar('Loss/val', val_loss, self.current_epoch)
            self.writer.add_scalar('Accuracy/train', train_acc, self.current_epoch)
            self.writer.add_scalar('Accuracy/val', val_acc, self.current_epoch)
            
            if self.scheduler is not None:
                try:
                    current_lr = self.scheduler.get_last_lr()[0] if hasattr(self.scheduler, 'get_last_lr') else self.optimizer.param_groups[0]['lr']
                    self.writer.add_scalar('LearningRate', current_lr, self.current_epoch)
                except Exception as e:
                    self.logger.warning(f"Failed to log learning rate: {e}")
        
        self.train_history['loss'].append(train_loss)
        self.train_history['accuracy'].append(train_acc)
        self.val_history['loss'].append(val_loss)
        self.val_history['accuracy'].append(val_acc)
        
        self.logger.info(
            f"Epoch {self.current_epoch + 1}/{self.num_epochs} - "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% - "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%"
        )
    
    def train(self) -> Dict[str, Any]:
        self.logger.info("=" * 60)
        self.logger.info("Starting Training")
        self.logger.info("=" * 60)
        
        for epoch in range(self.num_epochs):
            self.current_epoch = epoch
            
            try:
                train_loss, train_acc = self._train_epoch()
                
                if self.has_validation:
                    val_loss, val_acc, _ = self._validate(self.val_loader, "Val")
                    self._log_metrics_with_val(train_loss, train_acc, val_loss, val_acc)
                    
                    is_best = False
                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self.best_val_acc = val_acc
                        self.patience_counter = 0
                        is_best = True
                        self.logger.info(f"New best validation! Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
                    else:
                        self.patience_counter += 1
                        self.logger.info(f"Patience: {self.patience_counter}/{self.early_stopping_patience}")
                    
                    self._save_checkpoint(is_best=is_best)
                    
                    if self.scheduler is not None:
                        try:
                            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                                self.scheduler.step(val_loss)
                            else:
                                self.scheduler.step()
                        except Exception as e:
                            self.logger.warning(f"Scheduler step failed: {e}")
                    
                    if self.early_stopping_enabled and self.patience_counter >= self.early_stopping_patience:
                        self.logger.info(
                            f"Early stopping triggered after {self.early_stopping_patience} "
                            f"epochs without validation improvement"
                        )
                        break
                        
                else:
                    self._log_metrics_without_val(train_loss, train_acc)
                    
                    is_train_best = False
                    if train_loss < self.best_train_loss:
                        self.best_train_loss = train_loss
                        self.best_train_acc = train_acc
                        is_train_best = True
                        self.logger.info(f"New best training! Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
                    
                    self._save_checkpoint(is_best=False, save_train_best=is_train_best)
                    
                    if self.scheduler is not None:
                        try:
                            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                                self.scheduler.step(train_loss)
                            else:
                                self.scheduler.step()
                        except Exception as e:
                            self.logger.warning(f"Scheduler step failed: {e}")
                    
            except Exception as e:
                self.logger.error(f"Error in epoch {epoch + 1}: {e}")
                import traceback
                self.logger.error(traceback.format_exc())
                
                latest_path = self.checkpoint_dir / f'recovery_epoch_{self.current_epoch + 1}.pt'
                try:
                    torch.save({
                        'epoch': self.current_epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                    }, latest_path)
                    self.logger.info(f"Recovery checkpoint saved: {latest_path}")
                except:
                    pass
                
                continue
        
        if self.writer:
            try:
                self.writer.close()
            except Exception as e:
                self.logger.warning(f"Failed to close TensorBoard writer: {e}")
        
        self.logger.info("=" * 60)
        self.logger.info("Training Completed")
        self.logger.info("=" * 60)
        
        if self.has_validation:
            self.logger.info(f"Best Validation Loss: {self.best_val_loss:.4f}")
            self.logger.info(f"Best Validation Accuracy: {self.best_val_acc:.2f}%")
        else:
            self.logger.info(f"Best Training Loss: {self.best_train_loss:.4f}")
            self.logger.info(f"Best Training Accuracy: {self.best_train_acc:.2f}%")
        
        self.logger.info(f"Total Epochs Completed: {self.current_epoch + 1}")
        self.logger.info("=" * 60)
        
        return {
            'train_history': self.train_history,
            'val_history': self.val_history,
            'best_val_loss': self.best_val_loss,
            'best_val_acc': self.best_val_acc,
            'best_train_loss': self.best_train_loss,
            'best_train_acc': self.best_train_acc,
            'total_epochs': self.current_epoch + 1,
            'has_validation': self.has_validation,
        }
    
    def test(self, test_loader: Optional[DataLoader] = None, return_predictions: bool = True) -> Dict[str, Any]:
        loader = test_loader if test_loader else self.test_loader
        if loader is None:
            self.logger.error("No test loader provided")
            raise ValueError("No test loader provided. Please provide test_loader parameter.")
        
        self.logger.info("=" * 60)
        self.logger.info("Running Test Evaluation")
        self.logger.info("=" * 60)
        self.logger.info(f"Test Samples: {len(loader.dataset)}")
        
        test_loss, test_acc, results = self._validate(loader, "Test")
        
        self.logger.info(f"Test Results:")
        self.logger.info(f"  Loss: {test_loss:.4f}")
        self.logger.info(f"  Accuracy: {test_acc:.2f}%")
        
        output = {
            'loss': test_loss,
            'accuracy': test_acc,
        }
        
        if return_predictions:
            predictions = results['predictions']
            labels = results['labels']
            probabilities = results['probabilities']
            
            correct = (predictions == labels).sum()
            total = len(labels)
            
            per_class_correct = {}
            per_class_total = {}
            
            for pred, label in zip(predictions, labels):
                label_int = int(label)
                if label_int not in per_class_total:
                    per_class_total[label_int] = 0
                    per_class_correct[label_int] = 0
                per_class_total[label_int] += 1
                if pred == label:
                    per_class_correct[label_int] += 1
            
            per_class_accuracy = {}
            for class_idx in per_class_total:
                if per_class_total[class_idx] > 0:
                    per_class_accuracy[class_idx] = per_class_correct[class_idx] / per_class_total[class_idx]
                else:
                    per_class_accuracy[class_idx] = 0.0
            
            output.update({
                'predictions': predictions,
                'labels': labels,
                'probabilities': probabilities,
                'per_class_correct': per_class_correct,
                'per_class_total': per_class_total,
                'per_class_accuracy': per_class_accuracy,
            })
            
            self.logger.info("\nPer-Class Accuracy:")
            for class_idx in sorted(per_class_accuracy.keys()):
                acc = per_class_accuracy[class_idx]
                total = per_class_total[class_idx]
                self.logger.info(f"  Class {class_idx}: {acc:.2%} ({per_class_correct[class_idx]}/{total})")
        
        self.logger.info("=" * 60)
        
        return output
    
    def load_checkpoint(self, checkpoint_path: str, strict: bool = False) -> bool:
        checkpoint_path = Path(checkpoint_path)
        
        if not checkpoint_path.exists():
            self.logger.error(f"Checkpoint file not found: {checkpoint_path}")
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
        
        self.logger.info(f"Loading checkpoint from: {checkpoint_path}")
        
        try:
            checkpoint = torch.load(
                checkpoint_path,
                map_location=self.device,
                weights_only=False
            )
        except Exception as e:
            self.logger.error(f"Failed to load checkpoint file: {e}")
            try:
                checkpoint = torch.load(
                    checkpoint_path,
                    map_location=self.device,
                    pickle_module='pickle'
                )
            except Exception as e2:
                self.logger.error(f"Alternative loading also failed: {e2}")
                raise RuntimeError(f"Failed to load checkpoint: {e}")
        
        model_state = None
        if 'model_state_dict' in checkpoint:
            model_state = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            model_state = checkpoint['state_dict']
            self.logger.warning("Using 'state_dict' key instead of 'model_state_dict'")
        else:
            model_state = checkpoint
            self.logger.warning("Checkpoint appears to be a raw state dict")
        
        if model_state is not None:
            try:
                load_result = self.model.load_state_dict(model_state, strict=strict)
                
                if not strict:
                    if load_result.missing_keys:
                        self.logger.warning(f"Missing keys in model: {len(load_result.missing_keys)} keys")
                        if len(load_result.missing_keys) < 10:
                            self.logger.warning(f"Missing keys: {load_result.missing_keys}")
                    
                    if load_result.unexpected_keys:
                        self.logger.warning(f"Unexpected keys in checkpoint: {len(load_result.unexpected_keys)} keys")
                        if len(load_result.unexpected_keys) < 10:
                            self.logger.warning(f"Unexpected keys: {load_result.unexpected_keys}")
                
                self.logger.info("Model weights loaded successfully")
                
            except Exception as e:
                self.logger.error(f"Failed to load model weights: {e}")
                
                if not strict:
                    self.logger.info("Attempting partial weight loading...")
                    model_dict = self.model.state_dict()
                    
                    matched_keys = []
                    for k, v in model_state.items():
                        if k in model_dict and model_dict[k].shape == v.shape:
                            model_dict[k] = v
                            matched_keys.append(k)
                    
                    self.model.load_state_dict(model_dict)
                    self.logger.warning(f"Partially loaded model: {len(matched_keys)}/{len(model_dict)} keys matched")
                else:
                    raise RuntimeError(f"Failed to load model weights: {e}")
        
        try:
            if 'optimizer_state_dict' in checkpoint:
                optimizer_state = checkpoint['optimizer_state_dict']
                
                try:
                    self.optimizer.load_state_dict(optimizer_state)
                    self.logger.info("Optimizer state loaded successfully")
                except Exception as e:
                    self.logger.warning(f"Failed to load optimizer state: {e}")
            else:
                self.logger.info("No optimizer state found in checkpoint")
                
        except Exception as e:
            self.logger.warning(f"Error processing optimizer state: {e}")
        
        try:
            if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
                scheduler_state = checkpoint['scheduler_state_dict']
                
                try:
                    self.scheduler.load_state_dict(scheduler_state)
                    self.logger.info("Scheduler state loaded successfully")
                except Exception as e:
                    self.logger.warning(f"Failed to load scheduler state: {e}")
                    
        except Exception as e:
            self.logger.warning(f"Error processing scheduler state: {e}")
        
        try:
            self.current_epoch = checkpoint.get('epoch', 0)
            self.global_step = checkpoint.get('global_step', 0)
            self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
            self.best_val_acc = checkpoint.get('best_val_acc', 0.0)
            self.best_train_loss = checkpoint.get('best_train_loss', float('inf'))
            self.best_train_acc = checkpoint.get('best_train_acc', 0.0)
            self.train_history = checkpoint.get('train_history', {'loss': [], 'accuracy': []})
            self.val_history = checkpoint.get('val_history', {'loss': [], 'accuracy': []})
            
            self.logger.info(f"Resumed from epoch {self.current_epoch + 1}")
            
        except Exception as e:
            self.logger.warning(f"Failed to load training state: {e}")
        
        self.logger.info(f"Checkpoint loaded successfully from: {checkpoint_path}")
        return True
