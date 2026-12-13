"""Checks for tasks/install-debian.yml.

- The proprietary kernel module is refused from branch 615, where
  nvidia-kernel-dkms only installs the open one, before anything changes.

The guard expressions are evaluated with ansible-core's templar (2.19+).

Run: uv run --with pytest --with jinja2 --with pyyaml --with 'ansible-core>=2.19' \
    pytest tests/test_debian_tasks.py
"""

from pathlib import Path

import pytest
import yaml
from ansible.template import Templar, trust_as_template

ROLE = Path(__file__).resolve().parent.parent
TASKS = yaml.safe_load((ROLE / "tasks" / "install-debian.yml").read_text())
NAMES = [t.get("name") for t in TASKS]


def _task(name):
    (task,) = [t for t in TASKS if t.get("name") == name]
    return task


def _assert_result(name, **variables):
    """None when the assert is skipped, else whether it passes."""
    task = _task(name)
    templar = Templar(variables={"nvidia_driver_package_state": "present", **variables})
    if not templar.evaluate_conditional(trust_as_template(task["when"])):
        return None
    return templar.evaluate_conditional(trust_as_template(task["ansible.builtin.assert"]["that"]))


@pytest.mark.parametrize("branch,open_modules,accepted", [
    ("580", True, True),
    ("580", False, True),
    ("610", False, True),
    ("615", True, True),
    ("615", False, False),
    ("620", False, False),
])
def test_proprietary_module_check(branch, open_modules, accepted):
    assert _assert_result(
        "Check the proprietary kernel module is available",
        nvidia_driver_debian_branch=branch,
        nvidia_driver_debian_open_kernel_modules=open_modules) is accepted


def test_proprietary_module_check_skipped_on_removal():
    assert _assert_result(
        "Check the proprietary kernel module is available",
        nvidia_driver_package_state="absent",
        nvidia_driver_debian_branch="615",
        nvidia_driver_debian_open_kernel_modules=False) is None


def test_proprietary_module_checked_before_any_change():
    check = NAMES.index("Check the proprietary kernel module is available")
    assert check < NAMES.index("Add CUDA keyring")
