"""The smoke gate must exercise supported production configuration fields."""
from pathlib import Path
import re
import importlib.util

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest
import os
import subprocess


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


def test_default_smoke_monitor_is_present_in_train_and_disjoint_from_validation():
    from examples.memsp.check_train_val_stream_overlap import stream_ids
    root = Path(__file__).resolve().parents[1]
    train = root / "data/streams/smoke_conv30_train.parquet"
    val = root / "data/streams/smoke_conv49_val.parquet"
    if not train.exists() or not val.exists():
        pytest.skip("Local smoke dataset is not installed")
    text = (root / "scripts/launch_smoke_gate.sh").read_text()
    monitor = re.search(r'memsp\.validation_train_monitor_streams="\$\{VALIDATION_TRAIN_MONITOR_STREAMS:-(.+?)\}"', text).group(1)
    selected = set(OmegaConf.from_dotlist(["streams=" + monitor]).streams)
    assert selected
    assert selected <= stream_ids(train)
    assert selected.isdisjoint(stream_ids(val))


def test_smoke_memory_server_date_view_matches_recipe_default():
    root = Path(__file__).resolve().parents[1]
    launcher = (root / "scripts/launch_smoke_gate.sh").read_text()
    default = re.search(r'--entry_date_view "\$\{ENTRY_DATE_VIEW:-([^}]+)\}"', launcher).group(1)
    env = {k: v for k, v in os.environ.items() if k not in ("ENTRY_DATE_VIEW", "MEMSP_RECIPE")}
    recipe = subprocess.run(["bash", "-c", 'source "$1"; printf "%s" "$ENTRY_DATE_VIEW"',
                             "_", str(root / "examples/memsp/recipe_multisession.env")],
                            env=env, text=True, capture_output=True, check=True)
    assert default == recipe.stdout
