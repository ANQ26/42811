import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import argparse
from pathlib import Path
from typing import Optional

from src.config import config
from src.data.dataset import get_cifar10_dataloaders, get_custom_dataloaders
from src.models.vision_transformer import VisionTransformer
from src.training.trainer import Trainer
from src.inference.classifier import ImageClassifier
from src.inference.visualizer import Visualizer
from src.evaluation.metrics import ModelEvaluator


def train(args):
    print("=" * 60)
    print("Starting Training")
    print("=" * 60)
    
    image_size = config.data.get('image_size', 224)
    patch_size = config.model.get('patch_size', 16)
    embed_dim = config.model.get('embed_dim', 768)
    num_heads = config.model.get('num_heads', 12)
    num_layers = config.model.get('num_layers', 12)
    mlp_ratio = config.model.get('mlp_ratio', 4.0)
    num_classes = config.data.get('num_classes', 10)
    
    in_channels = 3
    dropout = config.model.get('dropout', 0.1)
    
    model = VisionTransformer(
        image_size=image_size,
        patch_size=patch_size,
        in_channels=in_channels,
        num_classes=num_classes,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        mlp_ratio=mlp_ratio,
        dropout=dropout,
    )
    
    print(f"Model created: {sum(p.numel() for p in model.parameters()):,} parameters")
    
    if args.dataset == 'cifar10':
        train_loader, val_loader, test_loader = get_cifar10_dataloaders(
            batch_size=config.training.get('batch_size', 32),
            image_size=image_size,
            data_dir=args.data_dir,
            download=True,
        )
    else:
        train_loader, val_loader, test_loader = get_custom_dataloaders(
            data_dir=args.data_dir,
            batch_size=config.training.get('batch_size', 32),
            image_size=image_size,
            val_split=config.data.get('val_split', 0.2),
            test_split=config.data.get('test_split', 0.1),
        )
    
    num_epochs = config.training.get('num_epochs', 100)
    learning_rate = config.training.get('learning_rate', 1e-4)
    weight_decay = config.training.get('weight_decay', 1e-4)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    scheduler = None
    if config.training.get('use_scheduler', True):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs, eta_min=1e-6
        )
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=nn.CrossEntropyLoss(),
        num_epochs=num_epochs,
        experiment_name=args.experiment_name,
        save_best_only=config.training.get('save_best_only', True),
        early_stopping_patience=config.training.get('early_stopping_patience', 10),
        gradient_clip_val=config.training.get('gradient_clip_val', 1.0),
    )
    
    if args.resume:
        checkpoint_path = Path(args.resume)
        if checkpoint_path.exists():
            trainer.load_checkpoint(str(checkpoint_path))
    
    history = trainer.train()
    
    if test_loader:
        test_loss, test_acc = trainer.test()
        print(f"\nFinal Test Results: Loss = {test_loss:.4f}, Accuracy = {test_acc:.2f}%")
    
    print("\n" + "=" * 60)
    print("Training Completed")
    print("=" * 60)
    
    return history


def infer(args):
    print("=" * 60)
    print("Starting Inference")
    print("=" * 60)
    
    image_size = config.data.get('image_size', 224)
    patch_size = config.model.get('patch_size', 16)
    embed_dim = config.model.get('embed_dim', 768)
    num_heads = config.model.get('num_heads', 12)
    num_layers = config.model.get('num_layers', 12)
    mlp_ratio = config.model.get('mlp_ratio', 4.0)
    num_classes = config.data.get('num_classes', 10)
    
    in_channels = 3
    dropout = config.model.get('dropout', 0.1)
    
    model = VisionTransformer(
        image_size=image_size,
        patch_size=patch_size,
        in_channels=in_channels,
        num_classes=num_classes,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        mlp_ratio=mlp_ratio,
        dropout=dropout,
    )
    
    class_names = None
    if args.class_names:
        class_names = args.class_names.split(',')
    
    classifier = ImageClassifier(
        model=model,
        class_names=class_names,
    )
    
    if args.checkpoint:
        classifier.load_checkpoint(args.checkpoint)
    
    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    print(f"Processing image: {image_path}")
    
    prediction = classifier.predict_single(str(image_path), return_features=args.extract_features)
    
    print("\nPrediction Results:")
    print(f"  Predicted Class: {prediction.get('predicted_class_name', prediction['predicted_class'])}")
    print(f"  Confidence: {prediction['confidence']:.2%}")
    
    print("\nTop 5 Predictions:")
    for i, item in enumerate(prediction['top_5']):
        print(f"  {i+1}. {item['class']}: {item['confidence']:.2%}")
    
    if args.visualize or args.visualize_attention:
        visualizer = Visualizer(
            model=model,
            class_names=class_names,
        )
        
        if args.checkpoint:
            visualizer.load_checkpoint(args.checkpoint)
        
        if args.visualize:
            print("\nGenerating prediction visualization...")
            visualizer.visualize_prediction(
                str(image_path),
                prediction,
                save_path='prediction_visualization.png',
                show=args.show,
            )
        
        if args.visualize_attention:
            print("\nGenerating attention visualization...")
            visualizer.visualize_attention(
                str(image_path),
                layer_idx=args.attention_layer,
                save_path='attention_visualization.png',
                show=args.show,
            )
    
    print("\n" + "=" * 60)
    print("Inference Completed")
    print("=" * 60)
    
    return prediction


def evaluate(args):
    print("=" * 60)
    print("Starting Evaluation")
    print("=" * 60)
    
    image_size = config.data.get('image_size', 224)
    patch_size = config.model.get('patch_size', 16)
    embed_dim = config.model.get('embed_dim', 768)
    num_heads = config.model.get('num_heads', 12)
    num_layers = config.model.get('num_layers', 12)
    mlp_ratio = config.model.get('mlp_ratio', 4.0)
    num_classes = config.data.get('num_classes', 10)
    
    in_channels = 3
    dropout = config.model.get('dropout', 0.1)
    
    model = VisionTransformer(
        image_size=image_size,
        patch_size=patch_size,
        in_channels=in_channels,
        num_classes=num_classes,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        mlp_ratio=mlp_ratio,
        dropout=dropout,
    )
    
    class_names = None
    if args.class_names:
        class_names = args.class_names.split(',')
    
    if args.dataset == 'cifar10':
        _, _, test_loader = get_cifar10_dataloaders(
            batch_size=config.training.get('batch_size', 32),
            image_size=image_size,
            data_dir=args.data_dir,
            download=True,
        )
    else:
        _, _, test_loader = get_custom_dataloaders(
            data_dir=args.data_dir,
            batch_size=config.training.get('batch_size', 32),
            image_size=image_size,
            val_split=0.0,
            test_split=1.0,
        )
    
    evaluator = ModelEvaluator(
        model=model,
        num_classes=num_classes,
        class_names=class_names,
    )
    
    if args.checkpoint:
        evaluator.load_checkpoint(args.checkpoint)
    
    results = evaluator.evaluate(test_loader, return_predictions=True)
    
    if args.visualize:
        print("\nGenerating evaluation visualizations...")
        
        evaluator.visualize_confusion_matrix(
            save_path='confusion_matrix.png',
            normalize=True,
            show=args.show,
        )
        
        evaluator.visualize_roc_curve(
            save_path='roc_curve.png',
            show=args.show,
        )
        
        evaluator.visualize_precision_recall_curve(
            save_path='pr_curve.png',
            show=args.show,
        )
        
        evaluator.visualize_metrics_bar(
            save_path='metrics_bar.png',
            show=args.show,
        )
    
    print("\n" + "=" * 60)
    print("Evaluation Completed")
    print("=" * 60)
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Vision Transformer for Image Classification')
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    train_parser = subparsers.add_parser('train', help='Train the model')
    train_parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'custom'],
                               help='Dataset to use (default: cifar10)')
    train_parser.add_argument('--data_dir', type=str, default='./data', help='Data directory')
    train_parser.add_argument('--experiment_name', type=str, default=None, help='Experiment name')
    train_parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    
    infer_parser = subparsers.add_parser('infer', help='Run inference on images')
    infer_parser.add_argument('--image', type=str, required=True, help='Path to input image')
    infer_parser.add_argument('--checkpoint', type=str, default=None, help='Path to model checkpoint')
    infer_parser.add_argument('--class_names', type=str, default=None, help='Comma-separated class names')
    infer_parser.add_argument('--extract_features', action='store_true', help='Extract features')
    infer_parser.add_argument('--visualize', action='store_true', help='Visualize predictions')
    infer_parser.add_argument('--visualize_attention', action='store_true', help='Visualize attention maps')
    infer_parser.add_argument('--attention_layer', type=int, default=-1, help='Attention layer to visualize')
    infer_parser.add_argument('--show', action='store_true', help='Show plots')
    
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate the model')
    eval_parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'custom'],
                              help='Dataset to use (default: cifar10)')
    eval_parser.add_argument('--data_dir', type=str, default='./data', help='Data directory')
    eval_parser.add_argument('--checkpoint', type=str, default=None, help='Path to model checkpoint')
    eval_parser.add_argument('--class_names', type=str, default=None, help='Comma-separated class names')
    eval_parser.add_argument('--visualize', action='store_true', help='Visualize results')
    eval_parser.add_argument('--show', action='store_true', help='Show plots')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train(args)
    elif args.command == 'infer':
        infer(args)
    elif args.command == 'evaluate':
        evaluate(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
