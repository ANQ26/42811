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
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)
        
        self.optimizer = optimizer if optimizer else self._create_optimizer()
        self.scheduler = scheduler
        self.criterion = criterion if criterion else nn.CrossEntropyLoss()
        
        self.num_epochs = num_epochs
        self.save_best_only = save_best_only
        self.early_stopping_patience = early_stopping_patience
        self.gradient_clip_val = gradient_clip_val
        
        self.experiment_name = experiment_name if experiment_name else f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.log_dir = Path(log_dir if log_dir else config.paths['log_dir']) / self.experiment_name
        self.checkpoint_dir = Path(checkpoint_dir if checkpoint_dir else config.paths['checkpoint_dir']) / self.experiment_name
        
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        self.logger = self._setup_logger()
        
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        self.patience_counter = 0
        self.current_epoch = 0
        self.global_step = 0
        
        self.train_history = {'loss': [], 'accuracy': []}
        self.val_history = {'loss': [], 'accuracy': []}
    
    def _create_optimizer(self) -> Optimizer:
        lr = config.training.get('learning_rate', 1e-4)
        weight_decay = config.training.get('weight_decay', 1e-4)
        return torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
    
    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger(self.experiment_name)
        logger.setLevel(logging.INFO)
        
        fh = logging.FileHandler(self.log_dir / 'training.log')
        fh.setLevel(logging.INFO)
        
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        logger.addHandler(fh)
        logger.addHandler(ch)
        
        return logger
    
    def _train_epoch(self) -> Tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}/{self.num_epochs} [Train]")
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            loss.backward()
            
            if self.gradient_clip_val is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_val)
            
            self.optimizer.step()
            
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            self.global_step += 1
            
            if self.global_step % 10 == 0:
                self.writer.add_scalar('Train/batch_loss', loss.item(), self.global_step)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.2f}%'})
        
        avg_loss = total_loss / total
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def _validate(self, loader: DataLoader, phase: str = "Val") -> Tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            pbar = tqdm(loader, desc=f"Epoch {self.current_epoch + 1}/{self.num_epochs} [{phase}]")
            
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.2f}%'})
        
        avg_loss = total_loss / total
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def _save_checkpoint(self, is_best: bool = False):
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_val_acc': self.best_val_acc,
            'train_history': self.train_history,
            'val_history': self.val_history,
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        if not self.save_best_only:
            checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{self.current_epoch + 1}.pt'
            torch.save(checkpoint, checkpoint_path)
            self.logger.info(f"Checkpoint saved: {checkpoint_path}")
        
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pt'
            torch.save(checkpoint, best_path)
            self.logger.info(f"Best model saved: {best_path}")
        
        latest_path = self.checkpoint_dir / 'latest_model.pt'
        torch.save(checkpoint, latest_path)
    
    def _log_metrics(self, train_loss: float, train_acc: float, val_loss: float, val_acc: float):
        self.writer.add_scalar('Loss/train', train_loss, self.current_epoch)
        self.writer.add_scalar('Loss/val', val_loss, self.current_epoch)
        self.writer.add_scalar('Accuracy/train', train_acc, self.current_epoch)
        self.writer.add_scalar('Accuracy/val', val_acc, self.current_epoch)
        
        if self.scheduler is not None:
            current_lr = self.scheduler.get_last_lr()[0] if hasattr(self.scheduler, 'get_last_lr') else self.optimizer.param_groups[0]['lr']
            self.writer.add_scalar('LearningRate', current_lr, self.current_epoch)
        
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
        self.logger.info(f"Starting training on {self.device}")
        self.logger.info(f"Experiment: {self.experiment_name}")
        self.logger.info(f"Number of epochs: {self.num_epochs}")
        self.logger.info(f"Training samples: {len(self.train_loader.dataset)}")
        if self.val_loader:
            self.logger.info(f"Validation samples: {len(self.val_loader.dataset)}")
        
        for epoch in range(self.num_epochs):
            self.current_epoch = epoch
            
            train_loss, train_acc = self._train_epoch()
            
            if self.val_loader:
                val_loss, val_acc = self._validate(self.val_loader, "Val")
            else:
                val_loss, val_acc = train_loss, train_acc
            
            self._log_metrics(train_loss, train_acc, val_loss, val_acc)
            
            is_best = False
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_val_acc = val_acc
                self.patience_counter = 0
                is_best = True
                self.logger.info(f"New best model! Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            else:
                self.patience_counter += 1
                self.logger.info(f"Patience: {self.patience_counter}/{self.early_stopping_patience}")
            
            self._save_checkpoint(is_best=is_best)
            
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            if self.patience_counter >= self.early_stopping_patience:
                self.logger.info(f"Early stopping triggered after {self.early_stopping_patience} epochs without improvement")
                break
        
        self.writer.close()
        
        self.logger.info("Training completed!")
        self.logger.info(f"Best Val Loss: {self.best_val_loss:.4f}")
        self.logger.info(f"Best Val Acc: {self.best_val_acc:.2f}%")
        
        return {
            'train_history': self.train_history,
            'val_history': self.val_history,
            'best_val_loss': self.best_val_loss,
            'best_val_acc': self.best_val_acc,
            'total_epochs': self.current_epoch + 1,
        }
    
    def test(self, test_loader: Optional[DataLoader] = None) -> Tuple[float, float]:
        loader = test_loader if test_loader else self.test_loader
        if loader is None:
            raise ValueError("No test loader provided")
        
        self.logger.info("Running test evaluation...")
        test_loss, test_acc = self._validate(loader, "Test")
        
        self.logger.info(f"Test Results - Loss: {test_loss:.4f}, Accuracy: {test_acc:.2f}%")
        
        return test_loss, test_acc
    
    def load_checkpoint(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint.get('epoch', 0)
        self.global_step = checkpoint.get('global_step', 0)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.best_val_acc = checkpoint.get('best_val_acc', 0.0)
        self.train_history = checkpoint.get('train_history', {'loss': [], 'accuracy': []})
        self.val_history = checkpoint.get('val_history', {'loss': [], 'accuracy': []})
        
        self.logger.info(f"Checkpoint loaded from {checkpoint_path}")
        self.logger.info(f"Resumed from epoch {self.current_epoch + 1}")
