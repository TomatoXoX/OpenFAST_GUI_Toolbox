import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import MagicMock
import sys


@pytest.fixture
def mock_root():
    """Create a mock Tk root window."""
    return MagicMock()


@pytest.fixture
def app_fixture(mock_root):
    """Create the GUI app with mocked root and patched icon setting."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    import openfast_gui

    with MagicMock() as mock_calc_geo:
        mock_calc_geo.calculate_semisub_properties.return_value = {
            'structural_properties': {'weight': 1000.0, 'cg': (0, 0, -5.0)},
            'mooring_points': [
                {'x': 1.0, 'y': 1.0, 'z': 0.0},
                {'x': -1.0, 'y': 1.0, 'z': 0.0},
                {'x': 0.0, 'y': -1.0, 'z': 0.0}
            ],
            'total_inertia_about_cm': {'roll': 100.0, 'pitch': 200.0, 'yaw': 300.0}
        }
        sys.modules['geometry'] = mock_calc_geo

        with MagicMock() as mock_processing:
            mock_processing.SCIPY_AVAILABLE = True
            sys.modules['processing'] = mock_processing

        with patch.object(openfast_gui.OpenFASTTestCaseGUI, '_set_app_icon'):
            app = openfast_gui.OpenFASTTestCaseGUI(mock_root)

        yield app

        sys.modules['geometry'] = MagicMock()
        sys.modules['processing'] = MagicMock()


@pytest.fixture
def temp_fst_file(tmp_path):
    """Create a minimal temporary FST file for testing."""
    content = """Test.fst
--- EDIT ME ---
False    CompAero   - Compute aerodynamic forces (flag)
10.0     RotSpeed   - Rotational speed (rpm)
1         NumTwr    - Number of towers (switch)
"""
    fst_path = tmp_path / "Test.fst"
    fst_path.write_text(content)
    return fst_path


@pytest.fixture
def temp_csvGeometry(tmp_path):
    """Create a valid geometry CSV for testing."""
    content = """ID,MC_radius,MC_height_above_SWL,MC_height_below_SWL,MC_thickness,distance,UC_radius,UC_height_above_SWL,UC_height_below_SWL,UC_thickness,BC_radius,BC_height,BC_thickness
1,5.0,10.0,10.0,0.1,20.0,3.0,5.0,5.0,0.05,8.0,2.0,0.1
2,6.0,12.0,12.0,0.12,22.0,4.0,6.0,6.0,0.06,9.0,2.5,0.12
"""
    csv_path = tmp_path / "geometry.csv"
    csv_path.write_text(content)
    return csv_path


@pytest.fixture
def temp_output_dir(tmp_path):
    """Create a temporary output directory."""
    output_dir = tmp_path / "test_cases"
    output_dir.mkdir()
    return output_dir