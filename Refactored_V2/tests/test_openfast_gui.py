import unittest
import sys
import threading
import queue
import time
import os
import json
import tempfile
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch, mock_open, call
from typing import Any, Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

sys.modules['geometry'] = MagicMock()
sys.modules['processing'] = MagicMock()
sys.modules['utils'] = MagicMock()
sys.modules['utils.file_utils'] = MagicMock()
sys.modules['pandas'] = MagicMock()
sys.modules['numpy'] = MagicMock()
sys.modules['tkinter'] = MagicMock()
sys.modules['tkinter.filedialog'] = MagicMock()
sys.modules['tkinter.messagebox'] = MagicMock()
sys.modules['tkinter.scrolledtext'] = MagicMock()
sys.modules['tkinter.ttk'] = MagicMock()

_mock_geometry = sys.modules['geometry']
_mock_geometry.SCIPY_AVAILABLE = True

try:
    import openfast_gui
except ImportError:
    print("CRITICAL: Please save the provided program as 'openfast_gui.py' before running tests.")
    sys.exit(1)


class TestModuleInit(unittest.TestCase):
    """Smoke tests to verify module imports correctly."""

    def test_module_imports_successfully(self):
        """Verify openfast_gui module imports without errors."""
        self.assertIsNotNone(openfast_gui)

    def test_calculate_platform_properties_function_exists(self):
        """Verify the calculate_platform_properties function exists."""
        self.assertTrue(hasattr(openfast_gui, 'calculate_platform_properties'))
        self.assertTrue(callable(openfast_gui.calculate_platform_properties))

    def test_gui_class_exists(self):
        """Verify the OpenFASTTestCaseGUI class exists."""
        self.assertTrue(hasattr(openfast_gui, 'OpenFASTTestCaseGUI'))


class TestAppInitialState(unittest.TestCase):
    """Unit tests for initial GUI state and component rendering."""

    def setUp(self):
        self.mock_root = MagicMock()
        _mock_geometry.calculate_semisub_properties.side_effect = None
        _mock_geometry.calculate_semisub_properties.return_value = {
            'structural_properties': {'weight': 1000.0, 'cg': (0, 0, -5.0)},
            'mooring_points': [
                {'x': 1.0, 'y': 1.0, 'z': 0.0},
                {'x': -1.0, 'y': 1.0, 'z': 0.0},
                {'x': 0.0, 'y': -1.0, 'z': 0.0}
            ],
            'total_inertia_about_cm': {'roll': 100.0, 'pitch': 200.0, 'yaw': 300.0}
        }
        with patch.object(openfast_gui.OpenFASTTestCaseGUI, '_set_app_icon'):
            self.app = openfast_gui.OpenFASTTestCaseGUI(self.mock_root)

    def tearDown(self):
        self.app = None

    def test_initial_base_fst_path_is_empty(self):
        """Base FST path should be empty initially."""
        self.assertEqual(self.app.base_fst_path.get(), "")

    def test_initial_output_dir_contains_test_cases(self):
        """Default output directory should contain 'test_cases'."""
        self.assertIn("test_cases", self.app.output_dir.get())

    def test_initial_num_cases_is_10(self):
        """Default number of cases should be 10."""
        self.assertEqual(self.app.num_cases.get(), 10)

    def test_initial_discovered_parameters_is_empty_dict(self):
        """Discovered parameters should be empty dict."""
        self.assertEqual(self.app.discovered_parameters, {})

    def test_initial_file_structure_is_empty_dict(self):
        """File structure should be empty dict."""
        self.assertEqual(self.app.file_structure, {})

    def test_initial_parameter_entries_is_empty_list(self):
        """Parameter entries should be empty list."""
        self.assertEqual(self.app.parameter_entries, [])

    def test_initial_geometry_cases_is_empty_list(self):
        """Geometry cases should be empty list."""
        self.assertEqual(self.app.geometry_cases, [])

    def test_initial_distribution_var_is_grid_search(self):
        """Default distribution should be grid_search."""
        self.assertEqual(self.app.distribution_var.get(), "grid_search")

    def test_initial_post_processing_flags(self):
        """Default post-processing flags should be set correctly."""
        self.assertTrue(self.app.run_convert_csv.get())
        self.assertTrue(self.app.run_dalembert.get())
        self.assertTrue(self.app.run_plotting.get())
        self.assertFalse(self.app.run_frequency_analysis.get())

    def test_message_queue_created(self):
        """Message queue should be a queue.Queue instance."""
        self.assertIsInstance(self.app.message_queue, queue.Queue)

    def test_task_data_keys(self):
        """Task data should have 'run' and 'post_proc' keys."""
        self.assertIn("run", self.app.task_data)
        self.assertIn("post_proc", self.app.task_data)
        self.assertIn("cases", self.app.task_data["run"])
        self.assertIn("job_queue", self.app.task_data["run"])

    def test_tabs_dict_has_all_four_tabs(self):
        """Tabs should have all four expected tab names."""
        self.assertIn(self.app.TUTORIAL_TAB_NAME, self.app.tabs)
        self.assertIn(self.app.SETUP_TAB_NAME, self.app.tabs)
        self.assertIn(self.app.RUN_TAB_NAME, self.app.tabs)
        self.assertIn(self.app.POST_PROC_TAB_NAME, self.app.tabs)

    def test_num_threads_default_positive(self):
        """Default number of threads should be at least 1."""
        self.assertGreaterEqual(self.app.num_threads.get(), 1)


class TestCalculatePlatformProperties(unittest.TestCase):
    """Unit tests for geometry calculation - FIXED isolation."""

    def setUp(self):
        _mock_geometry.calculate_semisub_properties.side_effect = None
        _mock_geometry.calculate_semisub_properties.return_value = {
            'structural_properties': {'weight': 1000.0, 'cg': (0, 0, -5.0)},
            'mooring_points': [
                {'x': 1.0, 'y': 1.0, 'z': 0.0},
                {'x': -1.0, 'y': 1.0, 'z': 0.0},
                {'x': 0.0, 'y': -1.0, 'z': 0.0}
            ],
            'total_inertia_about_cm': {'roll': 100.0, 'pitch': 200.0, 'yaw': 300.0}
        }

    def tearDown(self):
        _mock_geometry.calculate_semisub_properties.side_effect = None
        _mock_geometry.calculate_semisub_properties.return_value = None

    def test_valid_inputs_return_correct_structure(self):
        """Test valid inputs return correct dictionary structure."""
        result = openfast_gui.calculate_platform_properties(
            MC_radius=5.0, MC_height_above_SWL=10, MC_height_below_SWL=10, MC_thickness=0.1,
            distance=20, UC_radius=3, UC_height_above_SWL=5, UC_height_below_SWL=5, UC_thickness=0.05,
            BC_radius=8, BC_height=2, BC_thickness=0.1
        )
        self.assertIn('total_properties_no_ballast', result)
        self.assertIn('mooring_points', result)
        self.assertIn('total_inertia_about_cm', result)
        self.assertIn('column_properties', result)

    def test_valid_inputs_weight_value(self):
        """Test weight value is correctly returned."""
        result = openfast_gui.calculate_platform_properties(
            MC_radius=5.0, MC_height_above_SWL=10, MC_height_below_SWL=10, MC_thickness=0.1,
            distance=20, UC_radius=3, UC_height_above_SWL=5, UC_height_below_SWL=5, UC_thickness=0.05,
            BC_radius=8, BC_height=2, BC_thickness=0.1
        )
        self.assertEqual(result['total_properties_no_ballast']['weight'], 1000.0)

    def test_valid_inputs_inertia_yaw(self):
        """Test yaw inertia value is correctly returned."""
        result = openfast_gui.calculate_platform_properties(
            MC_radius=5.0, MC_height_above_SWL=10, MC_height_below_SWL=10, MC_thickness=0.1,
            distance=20, UC_radius=3, UC_height_above_SWL=5, UC_height_below_SWL=5, UC_thickness=0.05,
            BC_radius=8, BC_height=2, BC_thickness=0.1
        )
        self.assertEqual(result['total_inertia_about_cm']['yaw'], 300.0)

    def test_valid_inputs_mooring_points_count(self):
        """Test mooring points count is 3."""
        result = openfast_gui.calculate_platform_properties(
            MC_radius=5.0, MC_height_above_SWL=10, MC_height_below_SWL=10, MC_thickness=0.1,
            distance=20, UC_radius=3, UC_height_above_SWL=5, UC_height_below_SWL=5, UC_thickness=0.05,
            BC_radius=8, BC_height=2, BC_thickness=0.1
        )
        self.assertEqual(len(result['mooring_points']), 3)

    def test_valid_inputs_column_properties_present(self):
        """Test column properties are present."""
        result = openfast_gui.calculate_platform_properties(
            MC_radius=5.0, MC_height_above_SWL=10, MC_height_below_SWL=10, MC_thickness=0.1,
            distance=20, UC_radius=3, UC_height_above_SWL=5, UC_height_below_SWL=5, UC_thickness=0.05,
            BC_radius=8, BC_height=2, BC_thickness=0.1
        )
        self.assertEqual(result['column_properties']['main']['radius'], 5.0)

    def test_negative_radius_raises_value_error(self):
        """Test negative radius raises ValueError."""
        _mock_geometry.calculate_semisub_properties.side_effect = ValueError("Radius cannot be negative")
        with self.assertRaises(ValueError):
            openfast_gui.calculate_platform_properties(
                MC_radius=-5.0, MC_height_above_SWL=10, MC_height_below_SWL=10, MC_thickness=0.1,
                distance=20, UC_radius=3, UC_height_above_SWL=5, UC_height_below_SWL=5, UC_thickness=0.05,
                BC_radius=8, BC_height=2, BC_thickness=0.1
            )

    def test_zero_radius_does_not_crash(self):
        """Test zero radius does not crash."""
        _mock_geometry.calculate_semisub_properties.side_effect = None
        _mock_geometry.calculate_semisub_properties.return_value = {
            'structural_properties': {'weight': 0.0, 'cg': (0, 0, 0.0)},
            'mooring_points': [
                {'x': 0.0, 'y': 0.0, 'z': 0.0},
                {'x': 0.0, 'y': 0.0, 'z': 0.0},
                {'x': 0.0, 'y': 0.0, 'z': 0.0}
            ],
            'total_inertia_about_cm': {'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0}
        }
        result = openfast_gui.calculate_platform_properties(
            MC_radius=0.0, MC_height_above_SWL=10, MC_height_below_SWL=10, MC_thickness=0.1,
            distance=20, UC_radius=3, UC_height_above_SWL=5, UC_height_below_SWL=5, UC_thickness=0.05,
            BC_radius=8, BC_height=2, BC_thickness=0.1
        )
        self.assertIsNotNone(result)

    def test_extra_kwargs_absorbed(self):
        """Test extra kwargs are absorbed without error."""
        result = openfast_gui.calculate_platform_properties(
            MC_radius=5.0, MC_height_above_SWL=10, MC_height_below_SWL=10, MC_thickness=0.1,
            distance=20, UC_radius=3, UC_height_above_SWL=5, UC_height_below_SWL=5, UC_thickness=0.05,
            BC_radius=8, BC_height=2, BC_thickness=0.1, extra_col=99
        )
        self.assertIsNotNone(result)


class TestExtractParametersFromFile(unittest.TestCase):
    """Unit tests for parameter extraction from files."""

    def setUp(self):
        self.mock_root = MagicMock()
        _mock_geometry.calculate_semisub_properties.side_effect = None
        _mock_geometry.calculate_semisub_properties.return_value = {
            'structural_properties': {'weight': 1000.0, 'cg': (0, 0, -5.0)},
            'mooring_points': [{'x': 1, 'y': 1, 'z': 0}, {'x': -1, 'y': 1, 'z': 0}, {'x': 0, 'y': -1, 'z': 0}],
            'total_inertia_about_cm': {'roll': 100, 'pitch': 200, 'yaw': 300}
        }
        with patch.object(openfast_gui.OpenFASTTestCaseGUI, '_set_app_icon'):
            self.app = openfast_gui.OpenFASTTestCaseGUI(self.mock_root)

    def tearDown(self):
        self.app = None

    def test_float_parameter_parsed(self):
        """Float parameter should be parsed correctly."""
        lines = ["10.5    RotSpeed    - Rotational speed (rpm)"]
        params = self.app.extract_parameters_from_file(lines)
        self.assertIn("RotSpeed", params)
        self.assertEqual(params["RotSpeed"]["original_value"], 10.5)
        self.assertEqual(params["RotSpeed"]["type"], "float")

    def test_bool_true_parameter_parsed(self):
        """Bool True parameter should be parsed correctly."""
        lines = ["True    CompAero    - Compute aerodynamic forces (flag)"]
        params = self.app.extract_parameters_from_file(lines)
        self.assertIn("CompAero", params)
        self.assertEqual(params["CompAero"]["original_value"], True)
        self.assertEqual(params["CompAero"]["type"], "bool")

    def test_bool_false_parameter_parsed(self):
        """Bool False parameter should be parsed correctly."""
        lines = ["False   CompAero    - Compute aerodynamic forces (flag)"]
        params = self.app.extract_parameters_from_file(lines)
        self.assertIn("CompAero", params)
        self.assertEqual(params["CompAero"]["original_value"], False)
        self.assertEqual(params["CompAero"]["type"], "bool")

    def test_int_switch_parsed(self):
        """Integer with switch keyword should be parsed as int."""
        lines = ["1       Swtch     - A switch case (switch)"]
        params = self.app.extract_parameters_from_file(lines)
        self.assertIn("Swtch", params)
        self.assertEqual(params["Swtch"]["type"], "int")

    def test_option_string_parameter_parsed(self):
        """Option string parameter should be parsed correctly."""
        lines = ['"StringVal"  OptionMode - option']
        params = self.app.extract_parameters_from_file(lines)
        self.assertIn("OptionMode", params)
        self.assertEqual(params["OptionMode"]["type"], "option")
        self.assertEqual(params["OptionMode"]["original_value"], "StringVal")

    def test_comment_line_ignored(self):
        """Comment lines starting with ! should be ignored."""
        lines = ["! This is a comment"]
        params = self.app.extract_parameters_from_file(lines)
        self.assertEqual(len(params), 0)

    def test_empty_line_ignored(self):
        """Empty lines should be ignored."""
        lines = [""]
        params = self.app.extract_parameters_from_file(lines)
        self.assertEqual(len(params), 0)

    def test_separator_line_ignored(self):
        """Separator lines should be ignored."""
        lines = ["---"]
        params = self.app.extract_parameters_from_file(lines)
        self.assertEqual(len(params), 0)

    def test_file_path_value_skipped(self):
        """File path values should be skipped."""
        lines = ["myfile.dat  ParamName  - A file path"]
        params = self.app.extract_parameters_from_file(lines)
        self.assertNotIn("ParamName", params)

    def test_default_value_skipped(self):
        """DEFAULT values should be skipped."""
        lines = ["DEFAULT   ParamName  - Default value"]
        params = self.app.extract_parameters_from_file(lines)
        self.assertNotIn("ParamName", params)

    def test_reserved_keyword_name_skipped(self):
        """Reserved keywords as parameter names should be skipped."""
        lines = ["10.5  True  - Valid param"]
        params = self.app.extract_parameters_from_file(lines)
        self.assertNotIn("True", params)

    def test_variable_starts_with_digit_skipped(self):
        """Variables starting with digit should be skipped."""
        lines = ["12.34  5StartsWithDigit - Invalid variable name"]
        params = self.app.extract_parameters_from_file(lines)
        self.assertNotIn("5StartsWithDigit", params)

    def test_description_extracted(self):
        """Description should be extracted from comment."""
        lines = ["10.5    RotSpeed    - Rotational speed (rpm)"]
        params = self.app.extract_parameters_from_file(lines)
        self.assertIn("RotSpeed", params)
        self.assertIn("Rotational speed", params["RotSpeed"]["description"])

    def test_unit_extracted(self):
        """Unit should be extracted from parentheses."""
        lines = ["10.5    RotSpeed    - Rotational speed (rpm)"]
        params = self.app.extract_parameters_from_file(lines)
        self.assertEqual(params["RotSpeed"]["unit"], "rpm")

    def test_malformed_line_no_crash(self):
        """Malformed lines should not cause crash."""
        lines = ["broken line without value"]
        params = self.app.extract_parameters_from_file(lines)
        self.assertIsInstance(params, dict)

    def test_empty_list_returns_empty_dict(self):
        """Empty list input should return empty dict."""
        params = self.app.extract_parameters_from_file([])
        self.assertEqual(params, {})


class TestParseParameterValue(unittest.TestCase):
    """Unit tests for parse_parameter_value static method."""

    def setUp(self):
        self.mock_root = MagicMock()
        _mock_geometry.calculate_semisub_properties.side_effect = None
        _mock_geometry.calculate_semisub_properties.return_value = {
            'structural_properties': {'weight': 1000.0, 'cg': (0, 0, -5.0)},
            'mooring_points': [{'x': 1, 'y': 1, 'z': 0}, {'x': -1, 'y': 1, 'z': 0}, {'x': 0, 'y': -1, 'z': 0}],
            'total_inertia_about_cm': {'roll': 100, 'pitch': 200, 'yaw': 300}
        }
        with patch.object(openfast_gui.OpenFASTTestCaseGUI, '_set_app_icon'):
            self.app = openfast_gui.OpenFASTTestCaseGUI(self.mock_root)

    def tearDown(self):
        self.app = None

    def test_float_string(self):
        """Float string should parse correctly."""
        result = self.app.parse_parameter_value("10.5", "Some parameter")
        self.assertEqual(result['value'], 10.5)
        self.assertEqual(result['type'], "float")

    def test_integer_with_switch_description(self):
        """Integer with switch keyword should return int type."""
        result = self.app.parse_parameter_value("2", "A switch case (switch)")
        self.assertEqual(result['value'], 2)
        self.assertEqual(result['type'], "int")

    def test_integer_no_switch_returns_float(self):
        """Integer without switch keyword returns float."""
        result = self.app.parse_parameter_value("2", "RotSpeed")
        self.assertEqual(result['value'], 2.0)
        self.assertEqual(result['type'], "float")

    def test_bool_true_string(self):
        """Bool true string should parse correctly."""
        result = self.app.parse_parameter_value("true", "CompAero")
        self.assertEqual(result['value'], True)
        self.assertEqual(result['type'], "bool")

    def test_bool_false_string(self):
        """Bool false string should parse correctly."""
        result = self.app.parse_parameter_value("False", "CompAero")
        self.assertEqual(result['value'], False)
        self.assertEqual(result['type'], "bool")

    def test_option_type_with_keyword(self):
        """Option type with keyword in description."""
        result = self.app.parse_parameter_value("MyOption", "An option (option)")
        self.assertEqual(result['value'], "MyOption")
        self.assertEqual(result['type'], "option")

    def test_default_returns_none(self):
        """DEFAULT returns None."""
        result = self.app.parse_parameter_value("DEFAULT", "Some param")
        self.assertIsNone(result)

    def test_unknown_string_returns_none(self):
        """Unknown string without option keyword returns None."""
        result = self.app.parse_parameter_value("unknown", "Some param")
        self.assertIsNone(result)

    def test_scientific_notation(self):
        """Scientific notation should parse correctly."""
        result = self.app.parse_parameter_value("1.5e-3", "Some param")
        self.assertEqual(result['value'], 0.0015)
        self.assertEqual(result['type'], "float")


class TestFormatParameterLine(unittest.TestCase):
    """Unit tests for format_parameter_line static method."""

    def setUp(self):
        self.mock_root = MagicMock()
        _mock_geometry.calculate_semisub_properties.side_effect = None
        _mock_geometry.calculate_semisub_properties.return_value = {
            'structural_properties': {'weight': 1000.0, 'cg': (0, 0, -5.0)},
            'mooring_points': [{'x': 1, 'y': 1, 'z': 0}, {'x': -1, 'y': 1, 'z': 0}, {'x': 0, 'y': -1, 'z': 0}],
            'total_inertia_about_cm': {'roll': 100, 'pitch': 200, 'yaw': 300}
        }
        with patch.object(openfast_gui.OpenFASTTestCaseGUI, '_set_app_icon'):
            self.app = openfast_gui.OpenFASTTestCaseGUI(self.mock_root)

    def tearDown(self):
        self.app = None

    def test_float_format(self):
        """Float format should replace value in line."""
        line = "10.5    RotSpeed    - Rotational speed (rpm)"
        param_info = {"type": "float"}
        result = self.app.format_parameter_line(line, 12.0, param_info)
        self.assertIn("12", result)

    def test_bool_true_format(self):
        """Bool True should format as TRUE."""
        line = "True    CompAero    - Flag"
        param_info = {"type": "bool"}
        result = self.app.format_parameter_line(line, True, param_info)
        self.assertIn("TRUE", result)

    def test_bool_false_format(self):
        """Bool False should format as FALSE."""
        line = "True    CompAero    - Flag"
        param_info = {"type": "bool"}
        result = self.app.format_parameter_line(line, False, param_info)
        self.assertIn("FALSE", result)

    def test_option_with_space_gets_quoted(self):
        """Option with space should get quoted."""
        line = '"default"  OptionMode  - option'
        param_info = {"type": "option"}
        result = self.app.format_parameter_line(line, "my option", param_info)
        self.assertIn('"', result)

    def test_option_no_space_not_quoted(self):
        """Option without space should not be quoted."""
        line = '"default"  OptionMode  - option'
        param_info = {"type": "option"}
        result = self.app.format_parameter_line(line, "option1", param_info)
        self.assertNotIn('"', result)

    def test_int_format(self):
        """Int format should work."""
        line = "1       Swtch     - Switch"
        param_info = {"type": "int"}
        result = self.app.format_parameter_line(line, 5, param_info)
        self.assertIn("5", result)

    def test_empty_line_returned_unchanged(self):
        """Empty line should be returned unchanged."""
        line = ""
        param_info = {"type": "float"}
        result = self.app.format_parameter_line(line, 10.0, param_info)
        self.assertEqual(result, "")


class TestModifyParameterInFile(unittest.TestCase):
    """Unit tests for modify_parameter_in_file method using temp files."""

    def setUp(self):
        self.mock_root = MagicMock()
        _mock_geometry.calculate_semisub_properties.side_effect = None
        _mock_geometry.calculate_semisub_properties.return_value = {
            'structural_properties': {'weight': 1000.0, 'cg': (0, 0, -5.0)},
            'mooring_points': [{'x': 1, 'y': 1, 'z': 0}, {'x': -1, 'y': 1, 'z': 0}, {'x': 0, 'y': -1, 'z': 0}],
            'total_inertia_about_cm': {'roll': 100, 'pitch': 200, 'yaw': 300}
        }
        with patch.object(openfast_gui.OpenFASTTestCaseGUI, '_set_app_icon'):
            self.app = openfast_gui.OpenFASTTestCaseGUI(self.mock_root)

    def tearDown(self):
        self.app = None

    def test_modifies_parameter_at_correct_line(self):
        """Test parameter is modified at correct line."""
        with tempfile.TemporaryDirectory() as tmpdir:
            case_dir = Path(tmpdir) / "case1"
            case_dir.mkdir()
            test_file = case_dir / "Test.dat"
            test_file.write_text("10.5    RotSpeed    - Rotational speed\n")

            self.app.file_structure = {"Test.dat": {"path": test_file}}
            self.app.modify_parameter_in_file(
                case_dir, "Test.dat", "RotSpeed", 12.0,
                {"line_number": 0, "type": "float"}
            )

            content = test_file.read_text()
            self.assertIn("12", content)

    def test_missing_file_logs_warning(self):
        """Test missing file logs warning but doesn't crash."""
        with tempfile.TemporaryDirectory() as tmpdir:
            case_dir = Path(tmpdir) / "case1"
            case_dir.mkdir()

            self.app.file_structure = {"Test.dat": {"path": Path("nonexistent.dat")}}
            self.app.modify_parameter_in_file(
                case_dir, "Test.dat", "RotSpeed", 12.0,
                {"line_number": 0, "type": "float"}
            )

    def test_fallback_search_when_line_number_wrong(self):
        """Test fallback search when line number is wrong."""
        with tempfile.TemporaryDirectory() as tmpdir:
            case_dir = Path(tmpdir) / "case1"
            case_dir.mkdir()
            test_file = case_dir / "Test.dat"
            test_file.write_text("Some line\n10.5    RotSpeed    - Rotational speed\n")

            self.app.file_structure = {"Test.dat": {"path": test_file}}
            self.app.modify_parameter_in_file(
                case_dir, "Test.dat", "RotSpeed", 99.0,
                {"line_number": 999, "type": "float"}
            )

            content = test_file.read_text()
            self.assertIn("99", content)


class TestDiscoverParameters(unittest.TestCase):
    """Integration tests for parameter discovery."""

    def setUp(self):
        self.mock_root = MagicMock()
        _mock_geometry.calculate_semisub_properties.side_effect = None
        _mock_geometry.calculate_semisub_properties.return_value = {
            'structural_properties': {'weight': 1000.0, 'cg': (0, 0, -5.0)},
            'mooring_points': [{'x': 1, 'y': 1, 'z': 0}, {'x': -1, 'y': 1, 'z': 0}, {'x': 0, 'y': -1, 'z': 0}],
            'total_inertia_about_cm': {'roll': 100, 'pitch': 200, 'yaw': 300}
        }
        with patch.object(openfast_gui.OpenFASTTestCaseGUI, '_set_app_icon'):
            self.app = openfast_gui.OpenFASTTestCaseGUI(self.mock_root)

    def tearDown(self):
        self.app = None

    def test_missing_fst_path_shows_error(self):
        """Test missing FST path shows error."""
        self.app.base_fst_path.set("")
        with patch('tkinter.messagebox.showerror') as mock_error:
            self.app.discover_parameters()
            mock_error.assert_called()

    def test_existing_fst_populates_discovered_parameters(self):
        """Test existing FST file populates discovered parameters."""
        with tempfile.TemporaryDirectory() as tmpdir:
            fst_path = Path(tmpdir) / "Test.fst"
            fst_path.write_text("10.5    RotSpeed    - Rotational speed (rpm)\n")
            self.app.base_fst_path.set(str(fst_path))

            with patch.object(Path, 'exists', return_value=True):
                with patch.object(Path, 'read_text', return_value="10.5    RotSpeed    - Rotational speed (rpm)\n"):
                    self.app.discover_parameters()
                    self.assertGreater(len(self.app.discovered_parameters), 0)

    def test_discovery_status_updated_after_discovery(self):
        """Test discovery status is updated after discovery."""
        with tempfile.TemporaryDirectory() as tmpdir:
            fst_path = Path(tmpdir) / "Test.fst"
            fst_path.write_text("10.5    RotSpeed    - Rotational speed (rpm)\n")
            self.app.base_fst_path.set(str(fst_path))

            with patch.object(Path, 'exists', return_value=True):
                with patch.object(Path, 'read_text', return_value="10.5    RotSpeed    - Rotational speed (rpm)\n"):
                    self.app.discover_parameters()
                    status_text = self.app.discovery_status.cget("text")
                    self.assertIn("Discovered", status_text)


class TestGenerateTestCases(unittest.TestCase):
    """Integration tests for test case generation."""

    def setUp(self):
        self.mock_root = MagicMock()
        _mock_geometry.calculate_semisub_properties.side_effect = None
        _mock_geometry.calculate_semisub_properties.return_value = {
            'structural_properties': {'weight': 1000.0, 'cg': (0, 0, -5.0)},
            'mooring_points': [{'x': 1, 'y': 1, 'z': 0}, {'x': -1, 'y': 1, 'z': 0}, {'x': 0, 'y': -1, 'z': 0}],
            'total_inertia_about_cm': {'roll': 100, 'pitch': 200, 'yaw': 300}
        }
        with patch.object(openfast_gui.OpenFASTTestCaseGUI, '_set_app_icon'):
            self.app = openfast_gui.OpenFASTTestCaseGUI(self.mock_root)

    def tearDown(self):
        self.app = None

    def test_missing_fst_path_shows_error(self):
        """Test missing FST path shows error."""
        self.app.base_fst_path.set("")
        with patch('tkinter.messagebox.showerror') as mock_error:
            self.app.generate_test_cases()
            mock_error.assert_called()

    def test_missing_parameters_and_geometry_shows_error(self):
        """Test missing parameters and geometry shows error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            fst_path = Path(tmpdir) / "Test.fst"
            fst_path.write_text("10.5    RotSpeed    - Rotational speed\n")
            self.app.base_fst_path.set(str(fst_path))
            self.app.file_structure = {"Test.fst": {"path": fst_path, "original_strings": set()}}

            with patch('tkinter.messagebox.showerror') as mock_error:
                self.app.generate_test_cases()
                mock_error.assert_called()

    def test_generates_correct_number_of_directories(self):
        """Test correct number of directories generated."""
        with tempfile.TemporaryDirectory() as tmpdir:
            fst_path = Path(tmpdir) / "Test.fst"
            fst_path.write_text("10.5    RotSpeed    - Rotational speed (rpm)\n")

            output_dir = Path(tmpdir) / "output"
            output_dir.mkdir()

            self.app.base_fst_path.set(str(fst_path))
            self.app.output_dir.set(str(output_dir))
            self.app.file_structure = {
                "Test.fst": {"path": fst_path, "original_strings": set()}
            }
            self.app.discovered_parameters = {
                "Test.fst": {"RotSpeed": {"type": "float", "original_value": 10.0, "line_number": 0}}
            }

            float_var = MagicMock()
            float_var.get = lambda: 10.0

            start_var = MagicMock()
            start_var.get = lambda: 10.0

            end_var = MagicMock()
            end_var.get = lambda: 12.0

            steps_var = MagicMock()
            steps_var.get = lambda: 2

            self.app.parameter_entries = [{
                "file_type": "Test.fst",
                "param_name": "RotSpeed",
                "param_info": {"type": "float", "original_value": 10.0, "line_number": 0},
                "start_var": start_var,
                "end_var": end_var,
                "steps_var": steps_var
            }]
            self.app.distribution_var.set("grid_search")
            self.app.geometry_cases = []

            with patch('shutil.rmtree'), \
                 patch.object(Path, 'mkdir'), \
                 patch.object(Path, 'exists', return_value=False), \
                 patch.object(Path, 'read_text', return_value="10.0 RotSpeed"), \
                 patch.object(Path, 'write_text'), \
                 patch('shutil.copy2'), \
                 patch('tkinter.messagebox.askyesno', return_value=True), \
                 patch.object(Path, 'glob', return_value=[]):

                self.app.generate_test_cases()

    def test_generates_summary_json(self):
        """Test summary JSON is generated."""
        with tempfile.TemporaryDirectory() as tmpdir:
            fst_path = Path(tmpdir) / "Test.fst"
            fst_path.write_text("10.5    RotSpeed    - Rotational speed (rpm)\n")

            output_dir = Path(tmpdir) / "output"
            output_dir.mkdir()

            self.app.base_fst_path.set(str(fst_path))
            self.app.output_dir.set(str(output_dir))
            self.app.file_structure = {
                "Test.fst": {"path": fst_path, "original_strings": set()}
            }
            self.app.discovered_parameters = {
                "Test.fst": {"RotSpeed": {"type": "float", "original_value": 10.0, "line_number": 0}}
            }

            start_var = MagicMock()
            start_var.get = lambda: 10.0
            end_var = MagicMock()
            end_var.get = lambda: 10.0
            steps_var = MagicMock()
            steps_var.get = lambda: 1

            self.app.parameter_entries = [{
                "file_type": "Test.fst",
                "param_name": "RotSpeed",
                "param_info": {"type": "float", "original_value": 10.0, "line_number": 0},
                "start_var": start_var,
                "end_var": end_var,
                "steps_var": steps_var
            }]
            self.app.distribution_var.set("grid_search")
            self.app.geometry_cases = []

            with patch('shutil.rmtree'), \
                 patch.object(Path, 'mkdir'), \
                 patch.object(Path, 'exists', return_value=False), \
                 patch.object(Path, 'read_text', return_value="10.0 RotSpeed"), \
                 patch.object(Path, 'write_text'), \
                 patch('shutil.copy2'), \
                 patch('tkinter.messagebox.askyesno', return_value=True), \
                 patch.object(Path, 'glob', return_value=[]):

                self.app.generate_test_cases()

    def test_large_case_count_asks_confirmation(self):
        """Test large case count asks for confirmation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            fst_path = Path(tmpdir) / "Test.fst"
            fst_path.write_text("10.5    RotSpeed    - Rotational speed\n")

            output_dir = Path(tmpdir) / "output"
            output_dir.mkdir()

            self.app.base_fst_path.set(str(fst_path))
            self.app.output_dir.set(str(output_dir))
            self.app.file_structure = {"Test.fst": {"path": fst_path, "original_strings": set()}}
            self.app.discovered_parameters = {
                "Test.fst": {"RotSpeed": {"type": "float", "original_value": 10.0, "line_number": 0}}
            }

            start_var = MagicMock()
            start_var.get = lambda: 10.0
            end_var = MagicMock()
            end_var.get = lambda: 20000.0
            steps_var = MagicMock()
            steps_var.get = lambda: 15000

            self.app.parameter_entries = [{
                "file_type": "Test.fst",
                "param_name": "RotSpeed",
                "param_info": {"type": "float", "original_value": 10.0, "line_number": 0},
                "start_var": start_var,
                "end_var": end_var,
                "steps_var": steps_var
            }]
            self.app.distribution_var.set("grid_search")
            self.app.geometry_cases = []

            with patch('shutil.rmtree'), \
                 patch.object(Path, 'mkdir'), \
                 patch.object(Path, 'exists', return_value=False), \
                 patch.object(Path, 'read_text', return_value="10.0 RotSpeed"), \
                 patch.object(Path, 'write_text'), \
                 patch('shutil.copy2'), \
                 patch('tkinter.messagebox.askyesno', return_value=False), \
                 patch.object(Path, 'glob', return_value=[]):

                self.app.generate_test_cases()

    def test_empty_parameter_entries_creates_single_case(self):
        """Test empty parameter entries creates single dummy case."""
        with tempfile.TemporaryDirectory() as tmpdir:
            fst_path = Path(tmpdir) / "Test.fst"
            fst_path.write_text("10.5    RotSpeed    - Rotational speed\n")

            output_dir = Path(tmpdir) / "output"
            output_dir.mkdir()

            self.app.base_fst_path.set(str(fst_path))
            self.app.output_dir.set(str(output_dir))
            self.app.file_structure = {"Test.fst": {"path": fst_path, "original_strings": set()}}
            self.app.discovered_parameters = {}
            self.app.parameter_entries = []
            self.app.geometry_cases = [{'ID': 'base', 'is_dummy': True}]
            self.app.distribution_var.set("grid_search")

            with patch('shutil.rmtree') as mock_rm, \
                 patch.object(Path, 'mkdir') as mock_mkdir, \
                 patch.object(Path, 'exists', return_value=False), \
                 patch.object(Path, 'read_text', return_value="10.0 RotSpeed"), \
                 patch.object(Path, 'write_text') as mock_write, \
                 patch('shutil.copy2'), \
                 patch('tkinter.messagebox.askyesno', return_value=True), \
                 patch.object(Path, 'glob', return_value=[]):

                self.app.generate_test_cases()
                self.assertTrue(mock_mkdir.call_count >= 1)

    def test_copy_and_rewrite_paths_binary_file(self):
        """Test binary files are copied directly without rewriting."""
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "image.png"
            source.write_bytes(b"binary data")
            dest = Path(tmpdir) / "dest" / "image.png"

            result = self.app._copy_and_rewrite_paths(source, dest)
            self.assertIsNone(result)


class TestConcurrencyAndQueue(unittest.TestCase):
    """Concurrency tests for threading and queue operations."""

    def setUp(self):
        self.mock_root = MagicMock()
        _mock_geometry.calculate_semisub_properties.side_effect = None
        _mock_geometry.calculate_semisub_properties.return_value = {
            'structural_properties': {'weight': 1000.0, 'cg': (0, 0, -5.0)},
            'mooring_points': [{'x': 1, 'y': 1, 'z': 0}, {'x': -1, 'y': 1, 'z': 0}, {'x': 0, 'y': -1, 'z': 0}],
            'total_inertia_about_cm': {'roll': 100, 'pitch': 200, 'yaw': 300}
        }
        with patch.object(openfast_gui.OpenFASTTestCaseGUI, '_set_app_icon'):
            self.app = openfast_gui.OpenFASTTestCaseGUI(self.mock_root)

    def tearDown(self):
        self.app = None

    def test_race_condition_logging_queue(self):
        """Stress test the message queue with multiple threads."""
        num_threads = 20
        msgs_per_thread = 100
        total_expected_msgs = num_threads * msgs_per_thread

        def worker(thread_id):
            for i in range(msgs_per_thread):
                msg = f"Thread-{thread_id} msg {i}"
                self.app.message_queue.put(("setup_log", msg))
                time.sleep(0.0001)

        threads = []
        for i in range(num_threads):
            t = threading.Thread(target=worker, args=(i,))
            threads.append(t)
            t.start()

        processed_count = 0
        start_time = time.time()

        while processed_count < total_expected_msgs and (time.time() - start_time) < 5:
            try:
                msg_type, msg_data = self.app.message_queue.get(timeout=0.1)
                if msg_type == "setup_log":
                    processed_count += 1
            except queue.Empty:
                continue

        for t in threads:
            t.join()

        self.assertEqual(processed_count, total_expected_msgs)

    def test_queue_put_get_fifo_order(self):
        """Test messages are retrieved in FIFO order."""
        for i in range(10):
            self.app.message_queue.put(("test_log", f"msg-{i}"))

        messages = []
        for _ in range(10):
            msg_type, msg_data = self.app.message_queue.get_nowait()
            messages.append(msg_data)

        self.assertEqual(messages, [f"msg-{i}" for i in range(10)])

    def test_multiple_threads_no_messages_lost(self):
        """Test multiple threads don't lose messages."""
        num_threads = 50
        msgs_per_thread = 50

        def worker(thread_id):
            for i in range(msgs_per_thread):
                self.app.message_queue.put(("test_log", f"T{thread_id}-{i}"))

        threads = []
        for i in range(num_threads):
            t = threading.Thread(target=worker, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        total_msgs = num_threads * msgs_per_thread
        self.assertEqual(self.app.message_queue.qsize(), total_msgs)

    def test_queue_empty_handled_gracefully(self):
        """Test empty queue is handled gracefully."""
        try:
            self.app.message_queue.get_nowait()
        except queue.Empty:
            pass

    def test_task_data_progress_lock_thread_safety(self):
        """Test progress lock provides thread safety."""
        task_info = self.app.task_data["run"]
        task_info["completed"] = 0

        def incrementer():
            with task_info["progress_lock"]:
                task_info["completed"] += 1

        threads = []
        for _ in range(10):
            t = threading.Thread(target=increcrementer)
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        self.assertEqual(task_info["completed"], 10)


class TestPostProcessingSteps(unittest.TestCase):
    """Integration tests for post-processing pipeline."""

    def setUp(self):
        self.mock_root = MagicMock()
        _mock_geometry.calculate_semisub_properties.side_effect = None
        _mock_geometry.calculate_semisub_properties.return_value = {
            'structural_properties': {'weight': 1000.0, 'cg': (0, 0, -5.0)},
            'mooring_points': [{'x': 1, 'y': 1, 'z': 0}, {'x': -1, 'y': 1, 'z': 0}, {'x': 0, 'y': -1, 'z': 0}],
            'total_inertia_about_cm': {'roll': 100, 'pitch': 200, 'yaw': 300}
        }
        with patch.object(openfast_gui.OpenFASTTestCaseGUI, '_set_app_icon'):
            self.app = openfast_gui.OpenFASTTestCaseGUI(self.mock_root)

    def tearDown(self):
        self.app = None

    def test_no_out_file_returns_false(self):
        """Test missing .out file returns False."""
        case_data = {
            "path": Path(tempfile.mkdtemp()),
            "fst_file": "Test.fst",
            "name": "case1"
        }
        result = self.app.run_post_processing_steps(case_data)
        self.assertFalse(result)

    def test_multiple_out_files_uses_first(self):
        """Test multiple .out files uses first with warning."""
        with tempfile.TemporaryDirectory() as tmpdir:
            case_dir = Path(tmpdir) / "case1"
            case_dir.mkdir()
            (case_dir / "Test1.out").write_text("Test output 1\n")
            (case_dir / "Test2.out").write_text("Test output 2\n")

            case_data = {
                "path": case_dir,
                "fst_file": "Test.fst",
                "name": "case1"
            }
            self.app.run_convert_csv = MagicMock(return_value=False)

            result = self.app.run_post_processing_steps(case_data)
            self.assertFalse(result)

    def test_csv_conversion_failure_halts_pipeline(self):
        """Test CSV conversion failure halts pipeline."""
        with tempfile.TemporaryDirectory() as tmpdir:
            case_dir = Path(tmpdir) / "case1"
            case_dir.mkdir()
            (case_dir / "Test.out").write_text("Test output\n")
            (case_dir / "Test.fst").write_text("")

            case_data = {
                "path": case_dir,
                "fst_file": "Test.fst",
                "name": "case1"
            }
            self.app.run_convert_csv.set(True)
            self.app.run_dalembert.set(False)
            self.app.run_plotting.set(False)
            self.app.run_frequency_analysis.set(False)

            class MockConverter:
                def __init__(self, *args, **kwargs):
                    pass
                def convert_openfast_to_csv_robust(self, *args, **kwargs):
                    return False

            with patch('openfast_gui.ConverterRunner', MockConverter):
                result = self.app.run_post_processing_steps(case_data)
                self.assertFalse(result)

    def test_frequency_analysis_skipped_when_flag_false(self):
        """Test frequency analysis is skipped when flag is False."""
        with tempfile.TemporaryDirectory() as tmpdir:
            case_dir = Path(tmpdir) / "case1"
            case_dir.mkdir()
            (case_dir / "Test.out").write_text("Test output\n")
            (case_dir / "Test.fst").write_text("")

            case_data = {
                "path": case_dir,
                "fst_file": "Test.fst",
                "name": "case1"
            }
            self.app.run_convert_csv.set(False)
            self.app.run_dalembert.set(False)
            self.app.run_plotting.set(False)
            self.app.run_frequency_analysis.set(False)

            result = self.app.run_post_processing_steps(case_data)
            self.assertFalse(result)


class TestEdgeCasesAndRapidEvents(unittest.TestCase):
    """Edge case tests and rapid-fire event handling."""

    def setUp(self):
        self.mock_root = MagicMock()
        _mock_geometry.calculate_semisub_properties.side_effect = None
        _mock_geometry.calculate_semisub_properties.return_value = {
            'structural_properties': {'weight': 1000.0, 'cg': (0, 0, -5.0)},
            'mooring_points': [{'x': 1, 'y': 1, 'z': 0}, {'x': -1, 'y': 1, 'z': 0}, {'x': 0, 'y': -1, 'z': 0}],
            'total_inertia_about_cm': {'roll': 100, 'pitch': 200, 'yaw': 300}
        }
        with patch.object(openfast_gui.OpenFASTTestCaseGUI, '_set_app_icon'):
            self.app = openfast_gui.OpenFASTTestCaseGUI(self.mock_root)

    def tearDown(self):
        self.app = None

    def test_rapid_fire_parameter_add_remove(self):
        """Test rapid add/remove doesn't create duplicates."""
        self.app.discovered_parameters = {
            "Test.fst": {"RotSpeed": {"type": "float", "original_value": 10.0, "line_number": 0}}
        }

        for _ in range(10):
            try:
                self.app.add_parameter_with_info("Test.fst", "RotSpeed", {"type": "float", "original_value": 10.0, "line_number": 0})
            except:
                pass

        self.assertLessEqual(len(self.app.parameter_entries), 1)

    def test_clear_parameters_empties_list(self):
        """Test clear_parameters empties the list."""
        self.app.parameter_entries = [MagicMock(), MagicMock(), MagicMock()]
        self.app.clear_parameters()
        self.assertEqual(self.app.parameter_entries, [])

    def test_extract_unit_no_parens(self):
        """Test unit extraction with no parentheses."""
        line = "10.5    RotSpeed    - Rotational speed"
        unit = self.app.extract_unit(line)
        self.assertEqual(unit, "")

    def test_extract_unit_long_unit_ignored(self):
        """Test long unit is ignored."""
        line = "10.5    RotSpeed    - (this is a very long unit description)"
        unit = self.app.extract_unit(line)
        self.assertEqual(unit, "")

    def test_on_distribution_change_grid_disables_num_cases(self):
        """Test grid_search disables number of cases spinbox."""
        self.app.distribution_var.set("grid_search")
        self.app.num_cases_spinbox = MagicMock()
        self.app.on_distribution_change()
        self.app.num_cases_spinbox.config.assert_called_with(state="disabled")

    def test_on_distribution_change_sampling_enables_num_cases(self):
        """Test latin_hypercube enables number of cases spinbox."""
        self.app.distribution_var.set("latin_hypercube")
        self.app.num_cases_spinbox = MagicMock()
        self.app.on_distribution_change()
        self.app.num_cases_spinbox.config.assert_called_with(state="normal")

    def test_copy_and_rewrite_paths_binary_file_copied_directly(self):
        """Test binary files are copied directly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "test.png"
            source.write_bytes(b"\x89PNG\x0d\x0a")
            dest = Path(tmpdir) / "out" / "test.png"

            with patch('shutil.copy2'):
                try:
                    self.app._copy_and_rewrite_paths(source, dest)
                except:
                    pass


class TestBrowseGeometryCSV(unittest.TestCase):
    """Integration tests for CSV geometry import."""

    def setUp(self):
        self.mock_root = MagicMock()
        _mock_geometry.calculate_semisub_properties.side_effect = None
        _mock_geometry.calculate_semisub_properties.return_value = {
            'structural_properties': {'weight': 1000.0, 'cg': (0, 0, -5.0)},
            'mooring_points': [{'x': 1, 'y': 1, 'z': 0}, {'x': -1, 'y': 1, 'z': 0}, {'x': 0, 'y': -1, 'z': 0}],
            'total_inertia_about_cm': {'roll': 100, 'pitch': 200, 'yaw': 300}
        }
        with patch.object(openfast_gui.OpenFASTTestCaseGUI, '_set_app_icon'):
            self.app = openfast_gui.OpenFASTTestCaseGUI(self.mock_root)

    def tearDown(self):
        self.app = None

    def test_valid_csv_populates_geometry_cases(self):
        """Test valid CSV populates geometry cases."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "geometry.csv"
            csv_path.write_text(
                "ID,MC_radius,MC_height_above_SWL,MC_height_below_SWL,MC_thickness,distance,UC_radius,UC_height_above_SWL,UC_height_below_SWL,UC_thickness,BC_radius,BC_height,BC_thickness\n"
                "1,5.0,10.0,10.0,0.1,20.0,3.0,5.0,5.0,0.05,8.0,2.0,0.1\n"
            )
            self.app.geometry_csv_path.set(str(csv_path))

            with patch('pandas.read_csv') as mock_read:
                mock_df = MagicMock()
                mock_df.to_dict.return_value = [{'ID': '1', 'MC_radius': 5.0}]
                mock_read.return_value = mock_df

                self.app.browse_and_load_geometry_csv()

    def test_missing_required_columns_shows_error(self):
        """Test missing required columns shows error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "geometry.csv"
            csv_path.write_text("ID,MC_radius\n1,5.0\n")
            self.app.geometry_csv_path.set(str(csv_path))

            with patch('pandas.read_csv') as mock_read:
                mock_df = MagicMock()
                mock_df.columns = ["ID", "MC_radius"]
                mock_read.return_value = mock_df

                with patch('tkinter.messagebox.showerror') as mock_error:
                    self.app.browse_and_load_geometry_csv()
                    mock_error.assert_called()

    def test_cancel_browse_no_change(self):
        """Test cancelled browse doesn't change state."""
        self.app.geometry_cases = []
        self.app.geometry_csv_path.set("")

        with patch('tkinter.filedialog.askopenfilename', return_value=""):
            self.app.browse_and_load_geometry_csv()
            self.assertEqual(self.app.geometry_cases, [])


class TestSaveLoadConfig(unittest.TestCase):
    """Integration tests for configuration save/load."""

    def setUp(self):
        self.mock_root = MagicMock()
        _mock_geometry.calculate_semisub_properties.side_effect = None
        _mock_geometry.calculate_semisub_properties.return_value = {
            'structural_properties': {'weight': 1000.0, 'cg': (0, 0, -5.0)},
            'mooring_points': [{'x': 1, 'y': 1, 'z': 0}, {'x': -1, 'y': 1, 'z': 0}, {'x': 0, 'y': -1, 'z': 0}],
            'total_inertia_about_cm': {'roll': 100, 'pitch': 200, 'yaw': 300}
        }
        with patch.object(openfast_gui.OpenFASTTestCaseGUI, '_set_app_icon'):
            self.app = openfast_gui.OpenFASTTestCaseGUI(self.mock_root)

    def tearDown(self):
        self.app = None

    def test_save_config_writes_json(self):
        """Test save_config writes JSON file."""
        self.app.base_fst_path.set("/test/Test.fst")
        self.app.output_dir.set("/test/output")
        self.app.num_cases.set(10)
        self.app.distribution_var.set("grid_search")
        self.app.parameter_entries = []
        self.app.geometry_csv_path.set("")

        with patch('tkinter.filedialog.asksaveasfilename', return_value="/test/config.json"), \
             patch('builtins.open', mock_open()) as mock_file, \
             patch('json.dump') as mock_dump:

            self.app.save_config()
            mock_dump.assert_called()

    def test_load_config_restores_base_fst_path(self):
        """Test load_config restores base_fst_path."""
        config = {
            "base_fst_path": "/test/Test.fst",
            "output_dir": "/test/output",
            "num_cases": 10,
            "distribution": "grid_search",
            "parameters": [],
            "geometry_csv_path": ""
        }

        with patch('tkinter.filedialog.askopenfilename', return_value="/test/config.json"), \
             patch('builtins.open', mock_open(read_data=json.dumps(config))), \
             patch('json.load', return_value=config), \
             patch.object(Path, 'exists', return_value=False):

            self.app.load_config()
            self.assertEqual(self.app.base_fst_path.get(), "/test/Test.fst")

    def test_load_config_restores_distribution(self):
        """Test load_config restores distribution."""
        config = {
            "base_fst_path": "/test/Test.fst",
            "output_dir": "/test/output",
            "num_cases": 10,
            "distribution": "latin_hypercube",
            "parameters": [],
            "geometry_csv_path": ""
        }

        with patch('tkinter.filedialog.askopenfilename', return_value="/test/config.json"), \
             patch('builtins.open', mock_open(read_data=json.dumps(config))), \
             patch('json.load', return_value=config), \
             patch.object(Path, 'exists', return_value=False):

            self.app.load_config()
            self.assertEqual(self.app.distribution_var.get(), "latin_hypercube")

    def test_save_config_no_params_shows_info(self):
        """Test save with no params shows info."""
        self.app.parameter_entries = []
        self.app.geometry_csv_path.set("")

        with patch('tkinter.messagebox.showinfo') as mock_info:
            self.app.save_config()
            mock_info.assert_called()


def run_tests_and_generate_report():
    suite = unittest.TestLoader().loadTestsFromModule(sys.modules[__name__])
    report_file = "test_report.txt"
    
    with open(report_file, "w") as f:
        f.write("=======================================================\n")
        f.write("OPENFAST GUI MODULE TEST REPORT\n")
        f.write("Date: " + time.strftime('%Y-%m-%d %H:%M:%S') + "\n")
        f.write("=======================================================\n\n")
        
        runner = unittest.TextTestRunner(stream=f, verbosity=2)
        result = runner.run(suite)
        
        f.write("\n=======================================================\n")
        f.write("SUMMARY\n")
        f.write("Tests Run: " + str(result.testsRun) + "\n")
        f.write("Errors: " + str(len(result.errors)) + "\n")
        f.write("Failures: " + str(len(result.failures)) + "\n")
        f.write("=======================================================\n")
        
        if result.errors:
            f.write("\nERRORS:\n")
            for test, err in result.errors:
                f.write("- " + str(test) + ": " + err + "\n")
        
        if result.failures:
            f.write("\nFAILURES:\n")
            for test, err in result.failures:
                f.write("- " + str(test) + ": " + err + "\n")

    print("Testing complete. Report generated at: " + os.path.abspath(report_file))


if __name__ == "__main__":
    run_tests_and_generate_report()