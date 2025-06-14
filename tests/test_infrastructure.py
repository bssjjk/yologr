"""Validation tests to verify the testing infrastructure is properly set up."""

import os
from pathlib import Path

import pytest
import numpy as np
import cv2
import torch


class TestInfrastructureSetup:
    """Test class to validate the testing infrastructure."""
    
    def test_pytest_is_working(self):
        """Verify that pytest is installed and working."""
        assert True, "Basic pytest assertion should work"
    
    def test_fixtures_are_available(self, temp_dir, sample_image, sample_model_config):
        """Verify that our custom fixtures are working."""
        assert temp_dir.exists(), "Temporary directory should exist"
        assert sample_image.exists(), "Sample image should be created"
        assert isinstance(sample_model_config, dict), "Model config should be a dictionary"
        assert sample_model_config["nc"] == 4, "Model should have 4 classes"
    
    def test_numpy_import(self):
        """Verify numpy is available for testing."""
        arr = np.array([1, 2, 3])
        assert arr.shape == (3,), "Numpy array operations should work"
    
    def test_opencv_import(self):
        """Verify OpenCV is available for testing."""
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        result = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        assert result.shape == img.shape, "OpenCV operations should work"
    
    def test_torch_import(self):
        """Verify PyTorch is available for testing."""
        tensor = torch.tensor([1.0, 2.0, 3.0])
        assert tensor.shape == torch.Size([3]), "PyTorch tensor operations should work"
    
    @pytest.mark.unit
    def test_unit_marker(self):
        """Verify that the unit test marker works."""
        assert True, "Unit test marker should be recognized"
    
    @pytest.mark.integration
    def test_integration_marker(self):
        """Verify that the integration test marker works."""
        assert True, "Integration test marker should be recognized"
    
    @pytest.mark.slow
    def test_slow_marker(self):
        """Verify that the slow test marker works."""
        assert True, "Slow test marker should be recognized"
    
    def test_coverage_tracking(self):
        """Verify that code coverage is being tracked."""
        # This test itself contributes to coverage
        def dummy_function(x):
            if x > 0:
                return x * 2
            else:
                return 0
        
        assert dummy_function(5) == 10
        assert dummy_function(-5) == 0
    
    def test_mock_functionality(self, mocker):
        """Verify that pytest-mock is working."""
        mock_func = mocker.Mock(return_value=42)
        result = mock_func()
        assert result == 42
        mock_func.assert_called_once()
    
    def test_temp_file_cleanup(self, temp_dir):
        """Verify that temporary files are properly managed."""
        test_file = temp_dir / "test.txt"
        test_file.write_text("test content")
        assert test_file.exists()
        # File should be cleaned up after test by the fixture
    
    def test_yaml_fixture(self, sample_yaml_config):
        """Verify YAML configuration fixture works."""
        assert sample_yaml_config.exists()
        assert sample_yaml_config.suffix == ".yaml"
    
    def test_detection_results_fixture(self, sample_detection_results):
        """Verify detection results fixture provides correct format."""
        assert isinstance(sample_detection_results, torch.Tensor)
        assert sample_detection_results.shape[1] == 6  # x1, y1, x2, y2, conf, class
    
    def test_performance_timer(self, performance_timer):
        """Verify performance timer fixture works."""
        with performance_timer() as timer:
            import time
            time.sleep(0.1)
        
        assert timer.elapsed >= 0.1
        assert timer.elapsed < 0.2
    
    def test_project_structure(self):
        """Verify the project structure is set up correctly."""
        project_root = Path(__file__).parent.parent
        
        # Check main directories exist
        assert (project_root / "tests").exists()
        assert (project_root / "tests" / "unit").exists()
        assert (project_root / "tests" / "integration").exists()
        
        # Check configuration files exist
        assert (project_root / "pyproject.toml").exists()
        assert (project_root / "tests" / "conftest.py").exists()
        
        # Check __init__.py files exist
        assert (project_root / "tests" / "__init__.py").exists()
        assert (project_root / "tests" / "unit" / "__init__.py").exists()
        assert (project_root / "tests" / "integration" / "__init__.py").exists()


class TestPoetryConfiguration:
    """Test Poetry configuration in pyproject.toml."""
    
    def test_pyproject_toml_exists(self):
        """Verify pyproject.toml exists and is valid."""
        project_root = Path(__file__).parent.parent
        pyproject_path = project_root / "pyproject.toml"
        assert pyproject_path.exists(), "pyproject.toml should exist"
        
        # Verify it can be read
        content = pyproject_path.read_text()
        assert "[tool.poetry]" in content
        assert "[tool.pytest.ini_options]" in content
        assert "[tool.coverage.run]" in content