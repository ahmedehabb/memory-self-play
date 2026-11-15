"""The smoke gate must exercise supported production configuration fields."""
from pathlib import Path
import re
import importlib.util

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def test_smoke_explicit_overrides_exist_in_current_schema(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    verl = Path(importlib.util.find_spec("verl").origin).parent
    monkeypatch.setenv("VERL_CONFIG_DIR", str(verl / "trainer/config"))
    launcher = (root / "scripts/launch_smoke_gate.sh").read_text()
    overrides = re.findall(r"^\s+(memsp\.[\w.]+)=", launcher, flags=re.M)
    assert len(overrides) >= 7
    with initialize_config_dir(config_dir=str(root / "quarl/config"), version_base=None):
        config = compose(config_name="rl_config")
    for key in overrides:
        assert OmegaConf.select(config, key, default="MISSING_SMOKE_FIELD") != "MISSING_SMOKE_FIELD", key


def test_smoke_and_real_launcher_default_multi_hop_gate_agree():
    root = Path(__file__).resolve().parents[1]
    pattern = r'memsp\.m7\.enable_gate_mh="\$\{ENABLE_GATE_MH:-([^}]+)\}"'
    defaults = [re.search(pattern, (root / "scripts" / name).read_text()).group(1)
                for name in ("launch_smoke_gate.sh", "launch_real_training.sh")]
    assert defaults[0] == defaults[1]
