import mujoco
import mujoco.viewer
from pathlib import Path

xml_path = Path("playground/ATNT/xmls/scene_flat_terrain_backlash.xml")

model = mujoco.MjModel.from_xml_path(xml_path.as_posix())
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()

