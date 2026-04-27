"""Configuration loader and validation."""

import os
from pathlib import Path
from typing import Any, Dict
import yaml
from dotenv import load_dotenv


class ConfigLoader:
    """Loads and manages bot configuration from YAML file."""
    
    _instance = None
    _config = None
    
    def __new__(cls):
        """Singleton pattern - ensure only one config instance."""
        if cls._instance is None:
            cls._instance = super(ConfigLoader, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        """Initialize config loader and load settings."""
        if self._config is None:
            load_dotenv()  # Load environment variables
            self._load_config()
    
    def _load_config(self) -> None:
        """Load configuration from YAML file."""
        config_path = Path(__file__).parent / "settings.yaml"
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_path, "r") as f:
            self._config = yaml.safe_load(f)
        
        # Substitute environment variables
        self._config = self._substitute_env_vars(self._config)
        
        # Validate required fields
        self._validate_config()
    
    def _substitute_env_vars(self, obj: Any) -> Any:
        """Recursively substitute ${VAR_NAME} with environment variables."""
        if isinstance(obj, dict):
            return {k: self._substitute_env_vars(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._substitute_env_vars(item) for item in obj]
        elif isinstance(obj, str):
            if obj.startswith("${") and obj.endswith("}"):
                var_name = obj[2:-1]
                env_value = os.getenv(var_name)
                if env_value is None:
                    # For optional env vars, return empty string instead of raising
                    return ""
                return env_value
            return obj
        return obj
    
    def _validate_config(self) -> None:
        """Validate required configuration fields."""
        required_fields = ["trading", "data_feed", "technical_analysis"]
        
        for field in required_fields:
            if field not in self._config:
                raise ValueError(f"Missing required configuration field: {field}")
        
        # Validate trading mode
        if self._config["trading"]["mode"] not in ["paper", "live"]:
            raise ValueError("Invalid trading mode. Must be 'paper' or 'live'")
        
        # Validate broker
        if self._config["trading"]["broker"] not in ["oanda", "alpaca"]:
            raise ValueError("Invalid broker. Must be 'oanda' or 'alpaca'")
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by dotted key (e.g., 'trading.mode')."""
        keys = key.split(".")
        value = self._config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
        
        return value
    
    def get_section(self, section: str) -> Dict[str, Any]:
        """Get entire configuration section."""
        return self._config.get(section, {})
    
    def get_all(self) -> Dict[str, Any]:
        """Get entire configuration dictionary."""
        return self._config
    
    def reload(self) -> None:
        """Reload configuration from file."""
        self._config = None
        self._load_config()


# Global config instance
config = ConfigLoader()


def get_config() -> ConfigLoader:
    """Get global config instance."""
    return config
