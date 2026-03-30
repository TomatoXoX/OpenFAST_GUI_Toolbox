import unittest
import sys
import threading
import queue
import time
import os
import json
import tempfile
import shutil
from unittest.mock import MagicMock, patch, mock_open
from pathlib import Path

# Allow running from the tests/ directory or from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# -------------------------------------------------------------------------
# MOCKING EXTERNAL DEPENDENCIES
# -------------------------------------------------------------------------
# We mock these before importing the main module so the import doesn't fail
# due to missing files (geometry.py, processing, etc.)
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

# Now we can import the module to be tested
# Assuming the user's code is saved as 'openfast_gui.py'
try:
    import openfast_gui
except ImportError:
    # If the file isn't named openfast_gui.py, we create a dummy module context
    # This block allows the test to run if you paste the user code into a file named openfast_gui.py
    print("CRITICAL: Please save the provided program as 'openfast_gui.py' before running tests.")
    sys.exit(1)

# -------------------------------------------------------------------------
# TEST CLASS
# -------------------------------------------------------------------------

class TestOpenFASTGUI(unittest.TestCase):

    def setUp(self):
        """Setup run before each test."""
        # Mock the Tk root to prevent GUI windows from popping up
        self.mock_root = MagicMock()
        
        # Patch the geometry module used inside the calculate function
        self.mock_calc_geo = sys.modules['geometry']
        
        # Initialize the app with the mock root
        # We patch _set_app_icon to avoid file system lookups during init
        with patch.object(openfast_gui.OpenFASTTestCaseGUI, '_set_app_icon'):
            self.app = openfast_gui.OpenFASTTestCaseGUI(self.mock_root)

    def tearDown(self):
        """Cleanup after each test."""
        self.app = None

    # ---------------------------------------------------------------------
    # 1. UNIT TESTS: Geometry Calculation (Edge Cases)
    # ---------------------------------------------------------------------
    def test_calculate_platform_properties_valid(self):
        """Test geometry calculation with valid inputs."""
        # Setup mock return from the external geometry lib
        self.mock_calc_geo.calculate_semisub_properties.return_value = {
            'structural_properties': {'weight': 1000.0, 'cg': (0, 0, -5.0)},
            'mooring_points': [{'x': 1, 'y': 1, 'z': 0}, {'x': -1, 'y': 1, 'z': 0}, {'x': 0, 'y': -1, 'z': 0}],
            'total_inertia_about_cm': {'roll': 100, 'pitch': 200, 'yaw': 300}
        }

        result = openfast_gui.calculate_platform_properties(
            MC_radius=5.0, MC_height_above_SWL=10, MC_height_below_SWL=10, MC_thickness=0.1,
            distance=20, UC_radius=3, UC_height_above_SWL=5, UC_height_below_SWL=5, UC_thickness=0.05,
            BC_radius=8, BC_height=2, BC_thickness=0.1
        )

        self.assertEqual(result['total_properties_no_ballast']['weight'], 1000.0)
        self.assertEqual(result['total_inertia_about_cm']['yaw'], 300)
        self.assertEqual(len(result['mooring_points']), 3)

    def test_calculate_platform_properties_edge_cases(self):
        """Test geometry logic handling (Mocking the behavior of the calc_geo library)."""
        # Scenario: External library raises error on negative radius
        self.mock_calc_geo.calculate_semisub_properties.side_effect = ValueError("Radius cannot be negative")

        with self.assertRaises(ValueError):
            openfast_gui.calculate_platform_properties(
                MC_radius=-5.0, # Edge case: Negative radius
                MC_height_above_SWL=10, MC_height_below_SWL=10, MC_thickness=0.1,
                distance=20, UC_radius=3, UC_height_above_SWL=5, UC_height_below_SWL=5, UC_thickness=0.05,
                BC_radius=8, BC_height=2, BC_thickness=0.1
            )

    # ---------------------------------------------------------------------
    # 2. UNIT TESTS: Parameter Parsing (Regex Logic)
    # ---------------------------------------------------------------------
    def test_extract_parameters_standard(self):
        """Test parsing of standard OpenFAST input lines."""
        lines = [
            "10.5    RotSpeed    - Rotational speed (rpm)",
            "True    CompAero    - Compute aerodynamic forces (flag)",
            "1       Swtch       - A switch case (switch)",
            "default Unused      - Should be ignored"
        ]
        params = self.app.extract_parameters_from_file(lines)
        
        self.assertIn("RotSpeed", params)
        self.assertEqual(params["RotSpeed"]["original_value"], 10.5)
        self.assertEqual(params["RotSpeed"]["type"], "float")
        
        self.assertIn("CompAero", params)
        self.assertEqual(params["CompAero"]["original_value"], True)
        self.assertEqual(params["CompAero"]["type"], "bool")

        self.assertIn("Swtch", params)
        self.assertEqual(params["Swtch"]["type"], "int")

        self.assertNotIn("Unused", params)

    def test_extract_parameters_edge_cases(self):
        """Test parsing logic against malformed or edge-case strings."""
        lines = [
            "        EmptyLine",
            "! This is a comment",
            "broken line without value",
            "12.34   5StartsWithDigit - Invalid variable name",
            "\"StringVal\"  OptionMode - String option"
        ]
        params = self.app.extract_parameters_from_file(lines)
        
        self.assertIn("OptionMode", params)
        self.assertEqual(params["OptionMode"]["type"], "option")
        self.assertEqual(params["OptionMode"]["original_value"], "StringVal")
        self.assertNotIn("5StartsWithDigit", params)

    # ---------------------------------------------------------------------
    # 3. CONCURRENCY TESTS: Race Conditions in Logging
    # ---------------------------------------------------------------------
    def test_race_condition_logging_queue(self):
        """
        Stress test the message queue.
        Simulate multiple threads (workers) writing logs simultaneously while
        the main thread (simulated) reads them.
        """
        num_threads = 20
        msgs_per_thread = 100
        total_expected_msgs = num_threads * msgs_per_thread

        def worker(thread_id):
            for i in range(msgs_per_thread):
                msg = f"Thread-{thread_id} msg {i}"
                self.app.message_queue.put(("setup_log", msg))
                time.sleep(0.0001) # Tiny sleep to encourage context switching

        threads = []
        for i in range(num_threads):
            t = threading.Thread(target=worker, args=(i,))
            threads.append(t)
            t.start()

        # Simulate the GUI processing the queue
        processed_count = 0
        start_time = time.time()
        
        # We give it a timeout to prevent infinite loops if something breaks
        while processed_count < total_expected_msgs and (time.time() - start_time) < 5:
            try:
                # In the real app, process_queue uses get_nowait
                msg_type, msg_data = self.app.message_queue.get(timeout=0.1)
                if msg_type == "setup_log":
                    processed_count += 1
            except queue.Empty:
                continue

        for t in threads:
            t.join()

        self.assertEqual(processed_count, total_expected_msgs, 
                         f"Race Condition Detected: Expected {total_expected_msgs} messages, processed {processed_count}")

    # ---------------------------------------------------------------------
    # 4. INTEGRATION TESTS: File Structure & Case Generation
    # ---------------------------------------------------------------------
    def test_discover_parameters_missing_file(self):
        """Test behavior when the base file does not exist."""
        self.app.base_fst_path.set("non_existent_file.fst")
        
        # Mock messagebox to suppress popup
        with patch('tkinter.messagebox.showerror') as mock_error:
            # We expect the recursive discovery to handle the error gracefully or log it
            # The method calls _discover_and_parse_files_recursively
            # We mock pathlib.Path.exists to return False
            with patch('pathlib.Path.exists', return_value=False):
                self.app.discover_parameters()
                # Should not crash, but might log an error internally or show message
                # In the code provided, discover_parameters checks existence at start.
                pass

    def test_generate_test_cases_logic(self):
        """
        Test the logic of generating directories and modifying files.
        We mock the file system heavily here.
        """
        # Setup Inputs
        self.app.base_fst_path.set("/tmp/fake.fst")
        self.app.output_dir.set("/tmp/output")
        self.app.parameter_entries = [{
            "file_type": "fake.fst",
            "param_name": "RotSpeed",
            "param_info": {"type": "float", "original_value": 10.0, "line_number": 0},
            "start_var": MagicMock(get=lambda: 10.0),
            "end_var": MagicMock(get=lambda: 12.0),
            "steps_var": MagicMock(get=lambda: 2),
            "csv_var": MagicMock(get=lambda: ""),
            "int_mode_var": MagicMock(get=lambda: "Range"),
            "bool_var": MagicMock(get=lambda: "Vary"),
            "options_var": MagicMock(get=lambda: "")
        }]
        self.app.distribution_var.set("grid_search")
        
        # Mock discovered parameters
        self.app.file_structure = {"fake.fst": {"path": Path("/tmp/fake.fst"), "original_strings": set()}}
        self.app.discovered_parameters = {
            "fake.fst": {"RotSpeed": {"type": "float", "original_value": 10.0, "line_number": 0}}
        }

        # Mock File System Operations
        with patch('shutil.rmtree') as mock_rm, \
             patch('pathlib.Path.mkdir') as mock_mkdir, \
             patch('pathlib.Path.exists', return_value=False), \
             patch('pathlib.Path.read_text', return_value="10.0 RotSpeed"), \
             patch('pathlib.Path.write_text') as mock_write, \
             patch('shutil.copy2') as mock_copy, \
             patch('tkinter.messagebox.askyesno', return_value=True): # Confirm generation

             self.app.generate_test_cases()

             # Assertions
             # 1. Check if output directory was created
             mock_mkdir.assert_called()
             # 2. Check if write_text was called (modifying the file)
             # We expect 2 cases (steps=2)
             self.assertTrue(mock_write.call_count >= 2) 

# -------------------------------------------------------------------------
# REPORT GENERATION RUNNER
# -------------------------------------------------------------------------

def run_tests_and_generate_report():
    suite = unittest.TestLoader().loadTestsFromTestCase(TestOpenFASTGUI)
    
    report_file = "test_report.txt"
    
    with open(report_file, "w") as f:
        f.write("=======================================================\n")
        f.write(f"OPENFAST GUI MODULE TEST REPORT\n")
        f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=======================================================\n\n")
        
        runner = unittest.TextTestRunner(stream=f, verbosity=2)
        result = runner.run(suite)
        
        f.write("\n=======================================================\n")
        f.write("SUMMARY\n")
        f.write(f"Tests Run: {result.testsRun}\n")
        f.write(f"Errors: {len(result.errors)}\n")
        f.write(f"Failures: {len(result.failures)}\n")
        f.write("=======================================================\n")
        
        if result.errors:
            f.write("\nERRORS:\n")
            for test, err in result.errors:
                f.write(f"- {test}: {err}\n")
        
        if result.failures:
            f.write("\nFAILURES:\n")
            for test, err in result.failures:
                f.write(f"- {test}: {err}\n")

    print(f"Testing complete. Report generated at: {os.path.abspath(report_file)}")

if __name__ == "__main__":
    run_tests_and_generate_report()
