import pytest

from viewmodels.app_viewmodel import AppViewModel

FST = "Main.fst"

FST_TEXT = """\
------- OpenFAST EXAMPLE INPUT FILE -------
False         Echo            - Echo input data (flag)
         60   TMax            - Total run time (s)
          2   InterpOrder     - Interpolation order (switch)
       1025   WtrDens         - Water density (kg/m^3)
"ElastoDyn.dat"    EDFile     - Name of file containing ElastoDyn input
"MoorDyn.dat"      MooringFile - Name of file containing mooring input
"HydroDyn.dat"     HydroFile  - Name of file containing HydroDyn input
"""

ELASTODYN_TEXT = """\
------- ELASTODYN INPUT FILE -------
          0   PtfmCMzt        - Platform CM (meters)
          1   PtfmMass        - Platform mass (kg)
          1   PtfmRIner       - Roll inertia (kg m^2)
          1   PtfmPIner       - Pitch inertia (kg m^2)
          1   PtfmYIner       - Yaw inertia (kg m^2)
"""

MOORDYN_TEXT = """\
---------------------- POINTS --------------------------------
ID     Attachment  X       Y       Z      M   V   CdA  CA
(-)    (-)         (m)     (m)     (m)    (kg) (m^3) (m^2) (-)
1      Fixed    418.8    725.383  -200.0   0   0   0   0
4      Vessel    20.434   35.393   -14.0   0   0   0   0
5      Vessel   -40.868    0.0     -14.0   0   0   0   0
6      Vessel    20.434  -35.393   -14.0   0   0   0   0
---------------------- LINES ---------------------------------
"""

HYDRODYN_TEXT = """\
---------------------- CYLINDRICAL MEMBER CROSS-SECTION PROPERTIES ----
PropSetID    PropD         PropThck
   (-)        (m)            (m)
    1        1.00000        0.01000          ! Main Column
    2        1.00000        0.01000          ! Upper Columns
    3        1.00000        0.01000          ! Base Columns
---------------------- RECTANGULAR MEMBER -----------------------------
"""


@pytest.fixture
def vm(tmp_path):
    """A headless ViewModel with a small model already discovered."""
    model = tmp_path / "model"
    model.mkdir()
    for name, text in {
        FST: FST_TEXT,
        "ElastoDyn.dat": ELASTODYN_TEXT,
        "MoorDyn.dat": MOORDYN_TEXT,
        "HydroDyn.dat": HYDRODYN_TEXT,
    }.items():
        (model / name).write_text(text)
    vm = AppViewModel()
    vm.base_fst_path = str(model / FST)
    vm.output_dir = str(tmp_path / "out")
    vm.cmd_discover_parameters()
    drain(vm)
    return vm


def drain(vm):
    messages = []
    while not vm.message_queue.empty():
        messages.append(vm.message_queue.get())
    return messages
