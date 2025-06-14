"""Shared pytest fixtures and configuration for all tests."""

import os
import shutil
import tempfile
from pathlib import Path
from typing import Iterator, Dict, Any

import pytest
import numpy as np
import cv2
import torch
import yaml


@pytest.fixture
def temp_dir() -> Iterator[Path]:
    """Create a temporary directory for test files."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def sample_image(temp_dir: Path) -> Path:
    """Create a sample test image."""
    img_path = temp_dir / "test_image.jpg"
    # Create a simple 640x480 RGB image
    img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    cv2.imwrite(str(img_path), img)
    return img_path


@pytest.fixture
def sample_model_config() -> Dict[str, Any]:
    """Provide a sample model configuration."""
    return {
        "nc": 4,  # number of classes
        "names": ["person", "cat", "dog", "horse"],
        "depth_multiple": 0.33,
        "width_multiple": 0.50,
        "anchors": [
            [10, 13, 16, 30, 33, 23],
            [30, 61, 62, 45, 59, 119],
            [116, 90, 156, 198, 373, 326]
        ],
    }


@pytest.fixture
def sample_yaml_config(temp_dir: Path, sample_model_config: Dict[str, Any]) -> Path:
    """Create a sample YAML configuration file."""
    config_path = temp_dir / "test_config.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(sample_model_config, f)
    return config_path


@pytest.fixture
def mock_model_weights(temp_dir: Path) -> Path:
    """Create a mock model weights file."""
    weights_dir = temp_dir / "runs" / "detect" / "train" / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    weights_path = weights_dir / "last.pt"
    
    # Create a minimal mock checkpoint
    checkpoint = {
        'model': torch.nn.Linear(10, 4).state_dict(),
        'epoch': 100,
        'best_fitness': 0.95,
        'optimizer': None,
    }
    torch.save(checkpoint, weights_path)
    return weights_path


@pytest.fixture
def sample_detection_results() -> torch.Tensor:
    """Create sample detection results."""
    # Format: [x1, y1, x2, y2, confidence, class]
    detections = torch.tensor([
        [100, 100, 200, 200, 0.9, 0],  # person
        [300, 300, 400, 400, 0.8, 1],  # cat
        [50, 50, 150, 150, 0.7, 2],     # dog
    ])
    return detections


@pytest.fixture
def mock_video_file(temp_dir: Path) -> Path:
    """Create a mock video file for testing."""
    video_path = temp_dir / "test_video.mp4"
    # Create a simple video with 10 frames
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(video_path), fourcc, 20.0, (640, 480))
    
    for i in range(10):
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        out.write(frame)
    
    out.release()
    return video_path


@pytest.fixture
def environment_setup(monkeypatch):
    """Set up test environment variables."""
    monkeypatch.setenv("YOLO_VERBOSE", "false")
    monkeypatch.setenv("YOLO_QUIET", "true")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    

@pytest.fixture
def clean_cuda_cache():
    """Clean CUDA cache before and after tests."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    yield
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture(autouse=True)
def change_test_dir(request, monkeypatch):
    """Change to test directory for the duration of the test."""
    monkeypatch.chdir(request.fspath.dirname)


@pytest.fixture
def capture_logs(caplog):
    """Capture log messages during tests."""
    with caplog.at_level("DEBUG"):
        yield caplog


@pytest.fixture
def performance_timer():
    """Simple timer for performance testing."""
    import time
    
    class Timer:
        def __init__(self):
            self.start_time = None
            self.elapsed = None
            
        def __enter__(self):
            self.start_time = time.time()
            return self
            
        def __exit__(self, *args):
            self.elapsed = time.time() - self.start_time
    
    return Timer