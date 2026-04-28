import os
import yaml
from pathlib import Path
from typing import Dict, Any


class Config:
    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = Path(__file__).parent.parent / "config.yaml"
        
        with open(config_path, 'r', encoding='utf-8') as f:
            self._config = yaml.safe_load(f)
        
        self._setup_paths()
    
    def _setup_paths(self):
        base_dir = Path(__file__).parent.parent
        paths = self._config.get('paths', {})
        
        self._config['paths']['log_dir'] = str(base_dir / paths.get('log_dir', 'logs'))
        self._config['paths']['checkpoint_dir'] = str(base_dir / paths.get('checkpoint_dir', 'checkpoints'))
        self._config['paths']['output_dir'] = str(base_dir / paths.get('output_dir', 'outputs'))
        
        for path_key in ['log_dir', 'checkpoint_dir', 'output_dir']:
            path = Path(self._config['paths'][path_key])
            path.mkdir(parents=True, exist_ok=True)
    
    def get(self, key: str, default: Any = None) -> Any:
        keys = key.split('.')
        value = self._config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value
    
    @property
    def data(self) -> Dict[str, Any]:
        return self._config.get('data', {})
    
    @property
    def model(self) -> Dict[str, Any]:
        return self._config.get('model', {})
    
    @property
    def training(self) -> Dict[str, Any]:
        return self._config.get('training', {})
    
    @property
    def paths(self) -> Dict[str, str]:
        return self._config.get('paths', {})
    
    @property
    def augmentation(self) -> Dict[str, Any]:
        return self._config.get('augmentation', {})


config = Config()
