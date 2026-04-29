import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import List, Dict, Tuple, Optional, Union, Any
from pathlib import Path
import seaborn as sns

from src.data.preprocessing import ImagePreprocessor
from src.models.vision_transformer import VisionTransformer
from src.config import config


class ImageClassifier:
    def __init__(
        self,
        model: nn.Module,
        preprocessor: Optional[ImagePreprocessor] = None,
        device: Optional[torch.device] = None,
        class_names: Optional[List[str]] = None,
    ):
        self.model = model
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.preprocessor = preprocessor if preprocessor else ImagePreprocessor(
            image_size=config.data.get('image_size', 224),
            mean=tuple(config.data.get('mean', [0.485, 0.456, 0.406])),
            std=tuple(config.data.get('std', [0.229, 0.224, 0.225])),
        )
        
        self.class_names = class_names
    
    def load_checkpoint(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        self.model.eval()
        print(f"Checkpoint loaded from {checkpoint_path}")
    
    def _preprocess_image(self, image: Union[str, Path, Image.Image, np.ndarray]) -> torch.Tensor:
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert('RGB')
        
        return self.preprocessor.preprocess(image, normalize=True)
    
    def predict_single(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        return_probs: bool = True,
        return_features: bool = False,
    ) -> Dict[str, Any]:
        self.model.eval()
        
        with torch.no_grad():
            x = self._preprocess_image(image).unsqueeze(0).to(self.device)
            
            if return_features:
                outputs, features = self.model.extract_features(x, return_class_token=True)
            else:
                outputs = self.model(x)
            
            probs = F.softmax(outputs, dim=1)
            confidence, predicted = probs.max(1)
            
            result = {
                'predicted_class': predicted.item(),
                'confidence': confidence.item(),
                'logits': outputs[0].cpu().numpy(),
                'probabilities': probs[0].cpu().numpy(),
            }
            
            if self.class_names:
                result['predicted_class_name'] = self.class_names[predicted.item()]
                result['top_5'] = [
                    {'class': self.class_names[i], 'confidence': probs[0][i].item()}
                    for i in probs[0].topk(5).indices.cpu().numpy()
                ]
            else:
                result['top_5'] = [
                    {'class': i, 'confidence': probs[0][i].item()}
                    for i in probs[0].topk(5).indices.cpu().numpy()
                ]
            
            if return_features:
                result['features'] = features.cpu().numpy()
            
            return result
    
    def predict_batch(
        self,
        images: List[Union[str, Path, Image.Image, np.ndarray]],
        batch_size: int = 32,
        return_probs: bool = True,
    ) -> List[Dict[str, Any]]:
        self.model.eval()
        
        results = []
        num_batches = (len(images) + batch_size - 1) // batch_size
        
        with torch.no_grad():
            for i in range(num_batches):
                batch_images = images[i * batch_size:(i + 1) * batch_size]
                
                batch_tensors = []
                for img in batch_images:
                    batch_tensors.append(self._preprocess_image(img))
                
                x = torch.stack(batch_tensors, dim=0).to(self.device)
                outputs = self.model(x)
                probs = F.softmax(outputs, dim=1)
                confidences, predictions = probs.max(1)
                
                for j in range(len(batch_images)):
                    result = {
                        'predicted_class': predictions[j].item(),
                        'confidence': confidences[j].item(),
                        'logits': outputs[j].cpu().numpy(),
                        'probabilities': probs[j].cpu().numpy(),
                    }
                    
                    if self.class_names:
                        result['predicted_class_name'] = self.class_names[predictions[j].item()]
                    
                    results.append(result)
        
        return results
    
    def extract_features(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        layer: Optional[int] = None,
        return_class_token: bool = True,
    ) -> np.ndarray:
        self.model.eval()
        
        with torch.no_grad():
            x = self._preprocess_image(image).unsqueeze(0).to(self.device)
            
            if hasattr(self.model, 'extract_features'):
                features = self.model.extract_features(x, layer=layer, return_class_token=return_class_token)
            else:
                features = x
                for i, block in enumerate(self.model.encoder.layers):
                    features = block(features)
                    if layer is not None and i == layer:
                        break
                
                if return_class_token:
                    features = features[:, 0]
                else:
                    features = features
            
            if isinstance(features, tuple):
                features = features[0]
            
            return features.cpu().numpy()


class Visualizer:
    def __init__(
        self,
        model: nn.Module,
        preprocessor: Optional[ImagePreprocessor] = None,
        device: Optional[torch.device] = None,
        class_names: Optional[List[str]] = None,
        output_dir: Optional[str] = None,
    ):
        self.model = model
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.preprocessor = preprocessor if preprocessor else ImagePreprocessor(
            image_size=config.data.get('image_size', 224),
            mean=tuple(config.data.get('mean', [0.485, 0.456, 0.406])),
            std=tuple(config.data.get('std', [0.229, 0.224, 0.225])),
        )
        
        self.class_names = class_names
        self.output_dir = Path(output_dir) if output_dir else Path(config.paths.get('output_dir', 'outputs'))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.attention_weights = None
    
    def _get_attention_weights(self, x: torch.Tensor) -> List[torch.Tensor]:
        self.model.eval()
        attention_weights = []
        
        def hook_fn(module, input, output):
            if hasattr(module, 'attention_weights') and module.attention_weights is not None:
                attention_weights.append(module.attention_weights.detach().cpu())
        
        hooks = []
        if hasattr(self.model, 'encoder'):
            for layer in self.model.encoder.layers:
                if hasattr(layer, 'attn'):
                    hook = layer.attn.register_forward_hook(hook_fn)
                    hooks.append(hook)
        
        with torch.no_grad():
            _ = self.model(x)
        
        for hook in hooks:
            hook.remove()
        
        return attention_weights
    
    def visualize_attention(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        layer_idx: int = -1,
        head_idx: Optional[int] = None,
        save_path: Optional[str] = None,
        show: bool = True,
    ) -> plt.Figure:
        if isinstance(image, (str, Path)):
            original_image = Image.open(image).convert('RGB')
        else:
            original_image = image if isinstance(image, Image.Image) else Image.fromarray(image)
        
        x = self.preprocessor.preprocess(original_image).unsqueeze(0).to(self.device)
        
        attention_weights = self._get_attention_weights(x)
        
        if not attention_weights:
            raise ValueError("No attention weights captured. Make sure the model has attention layers.")
        
        attn_map = attention_weights[layer_idx]
        
        batch_size, num_heads, num_tokens, _ = attn_map.shape
        
        cls_attn = attn_map[0, :, 0, 1:]
        
        if head_idx is not None:
            cls_attn = cls_attn[head_idx:head_idx + 1]
        
        num_patches_side = int(np.sqrt(num_tokens - 1))
        patch_size = self.preprocessor.image_size // num_patches_side
        
        fig, axes = plt.subplots(1, len(cls_attn) + 1, figsize=(4 * (len(cls_attn) + 1), 4))
        
        if len(cls_attn) + 1 == 1:
            axes = [axes]
        
        axes[0].imshow(original_image.resize((self.preprocessor.image_size, self.preprocessor.image_size)))
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        for i, attn in enumerate(cls_attn):
            attn_map_2d = attn.reshape(num_patches_side, num_patches_side).numpy()
            
            attn_map_upscaled = np.zeros((self.preprocessor.image_size, self.preprocessor.image_size))
            for row in range(num_patches_side):
                for col in range(num_patches_side):
                    attn_map_upscaled[
                        row * patch_size:(row + 1) * patch_size,
                        col * patch_size:(col + 1) * patch_size
                    ] = attn_map_2d[row, col]
            
            axes[i + 1].imshow(original_image.resize((self.preprocessor.image_size, self.preprocessor.image_size)))
            axes[i + 1].imshow(attn_map_upscaled, cmap='jet', alpha=0.5)
            axes[i + 1].set_title(f'Attention Head {head_idx if head_idx is not None else i}')
            axes[i + 1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
    
    def visualize_prediction(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        predictions: Dict[str, Any],
        save_path: Optional[str] = None,
        show: bool = True,
    ) -> plt.Figure:
        if isinstance(image, (str, Path)):
            original_image = Image.open(image).convert('RGB')
        else:
            original_image = image if isinstance(image, Image.Image) else Image.fromarray(image)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        axes[0].imshow(original_image)
        title = f"Predicted: {predictions.get('predicted_class_name', predictions['predicted_class'])}\n"
        title += f"Confidence: {predictions['confidence']:.2%}"
        axes[0].set_title(title, fontsize=12)
        axes[0].axis('off')
        
        top_5 = predictions.get('top_5', [])
        if top_5:
            classes = [item['class'] for item in top_5]
            confidences = [item['confidence'] for item in top_5]
            
            colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(classes)))
            bars = axes[1].barh(range(len(classes)), confidences, color=colors)
            
            axes[1].set_yticks(range(len(classes)))
            axes[1].set_yticklabels([str(c) for c in classes])
            axes[1].invert_yaxis()
            axes[1].set_xlabel('Confidence')
            axes[1].set_title('Top 5 Predictions')
            axes[1].set_xlim(0, 1)
            
            for bar, conf in zip(bars, confidences):
                axes[1].text(
                    bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{conf:.2%}", va='center'
                )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
    
    def visualize_features(
        self,
        features: np.ndarray,
        method: str = 'tsne',
        labels: Optional[np.ndarray] = None,
        save_path: Optional[str] = None,
        show: bool = True,
        title: str = 'Feature Visualization',
    ) -> plt.Figure:
        from sklearn.manifold import TSNE
        from sklearn.decomposition import PCA
        
        if features.ndim > 2:
            features = features.reshape(features.shape[0], -1)
        
        if method == 'tsne':
            reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(features) - 1))
            embeddings = reducer.fit_transform(features)
        elif method == 'pca':
            reducer = PCA(n_components=2, random_state=42)
            embeddings = reducer.fit_transform(features)
        else:
            raise ValueError(f"Unknown method: {method}. Use 'tsne' or 'pca'.")
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        if labels is not None:
            unique_labels = np.unique(labels)
            cmap = plt.cm.get_cmap('tab10', len(unique_labels))
            
            for i, label in enumerate(unique_labels):
                mask = labels == label
                ax.scatter(
                    embeddings[mask, 0], embeddings[mask, 1],
                    c=[cmap(i)], label=str(label),
                    alpha=0.7, s=50
                )
            ax.legend()
        else:
            ax.scatter(embeddings[:, 0], embeddings[:, 1], alpha=0.7, s=50, c='steelblue')
        
        ax.set_title(title, fontsize=14)
        ax.set_xlabel(f'{method.upper()} Dimension 1')
        ax.set_ylabel(f'{method.upper()} Dimension 2')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
    
    def visualize_training_history(
        self,
        train_history: Dict[str, List[float]],
        val_history: Dict[str, List[float]],
        save_path: Optional[str] = None,
        show: bool = True,
    ) -> plt.Figure:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        epochs = range(1, len(train_history['loss']) + 1)
        
        axes[0].plot(epochs, train_history['loss'], 'b-', label='Training Loss', linewidth=2)
        if val_history['loss']:
            axes[0].plot(epochs, val_history['loss'], 'r-', label='Validation Loss', linewidth=2)
        axes[0].set_title('Training and Validation Loss')
        axes[0].set_xlabel('Epochs')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(epochs, train_history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
        if val_history['accuracy']:
            axes[1].plot(epochs, val_history['accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
        axes[1].set_title('Training and Validation Accuracy')
        axes[1].set_xlabel('Epochs')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        return fig
