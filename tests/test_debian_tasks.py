"""Checks for tasks/install-debian.yml.

- The driver and kernel module packages must have versions of the branch: a
  branch pin can be published without them, e.g. 580 on Debian 12 arm64.
- An exact version must be a full package version of the branch, and installs
  its own pinning package, which must be published.
- In check mode without the CUDA keyring, the tasks that read the CUDA
  repository are skipped and the driver is reported as changed.
- Removal removes only installed pinning packages and skips the install setup.
- State latest and a branch change install the newest of the branch, state
  present keeps an installed driver of the branch, downgrades are refused.
- The proprietary kernel module is refused from branch 615, where
  nvidia-kernel-dkms only installs the open one.
- Every check runs before the pin changes.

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
MAIN = yaml.safe_load((ROLE / "tasks" / "main.yml").read_text())
VARS = yaml.safe_load((ROLE / "vars" / "main.yml").read_text())
NAMES = [t.get("name") for t in TASKS]
DEBIAN_VARS = ["_debian_packages", "_debian_pin_package", "_debian_installed_version"]

REPO_TASKS = [
    "Read the available driver package versions",
    "Fail unless the driver branch is available",
    "Read the available pinning package",
    "Fail unless the pinning package is available",
    "Pin the driver branch or version",
    "Install driver packages",
]
INSTALL_TASKS = [
    "Check the driver version matches the branch",
    "Check the proprietary kernel module is available",
    "Add CUDA keyring",
    "Update the APT cache",
    "Fail if the request would downgrade the driver",
    "Ensure kmod is installed",
    "Blacklist nouveau",
    "Install kernel headers for the running kernel",
] + REPO_TASKS
CHECKS = [
    "Check the driver version matches the branch",
    "Check the proprietary kernel module is available",
    "Fail unless the driver branch is available",
    "Fail unless the pinning package is available",
    "Fail if the request would downgrade the driver",
]


def _task(name):
    (task,) = [t for t in TASKS if t.get("name") == name]
    return task


def _trusted(value):
    if isinstance(value, str):
        return trust_as_template(value)
    if isinstance(value, list):
        return [_trusted(v) for v in value]
    return value


def _list(value):
    return [] if value is None else value if isinstance(value, list) else [value]


def _templar(task=None, **variables):
    return Templar(variables={
        **{k: _trusted(VARS[k]) for k in DEBIAN_VARS},
        "ansible_check_mode": False,
        "ansible_facts": {"packages": {}, "distribution_major_version": "12",
                          "architecture": "x86_64"},
        "nvidia_driver_package_state": "present",
        "nvidia_driver_package_version": "",
        "nvidia_driver_debian_branch": "580",
        "nvidia_driver_debian_open_kernel_modules": True,
        "nvidia_driver_debian_install_kernel_headers": True,
        "nvidia_driver_add_repos": True,
        "_debian_keyring_missing": False,
        "_debian_pinning": {"changed": False},
        **variables,
        **{k: _trusted(v) for k, v in (task or {}).get("vars", {}).items()},
    })


def _runs(name, **variables):
    task = _task(name)
    templar = _templar(task, **variables)
    return all(templar.evaluate_conditional(trust_as_template(w)) for w in _list(task.get("when")))


def _assert_result(name, **variables):
    """None when the assert is skipped, else whether it passes."""
    task = _task(name)
    templar = _templar(task, **variables)
    if not _runs(name, **variables):
        return None
    that = _list(task["ansible.builtin.assert"]["that"])
    return all(templar.evaluate_conditional(trust_as_template(c)) for c in that)


def _render(name, expr, **variables):
    return _templar(_task(name), **variables).template(trust_as_template(expr))


def _installed(*packages):
    """ansible_facts with these packages installed, as package_facts reports them."""
    return {"packages": {name: [{"name": name, "version": version}]
                         for name, version in packages}}


def _madison(package, *versions):
    return "\n".join(f"{package} | {v} | https://example.invalid  Packages" for v in versions)


# Point 1: a branch pin can exist without the driver packages.

@pytest.mark.parametrize("versions,accepted", [
    (["580.196.11-1", "580.105.08-1"], True),
    (["620.70.10-1", "590.48.01-1"], False),  # Debian 12 arm64: 580 pin, no 580 packages
    ([], False),
    (["5800.1.2-1"], False),  # another branch with the same prefix
])
def test_branch_check(versions, accepted):
    task = _task("Fail unless the driver branch is available")
    result = {"item": "nvidia-driver-cuda", "stdout": _madison("nvidia-driver-cuda", *versions)}
    templar = _templar(task, result=result)
    assert templar.evaluate_conditional(
        trust_as_template(task["ansible.builtin.assert"]["that"])) is accepted


def test_branch_check_reads_driver_and_module():
    task = _task("Read the available driver package versions")
    assert task["loop"] == "{{ _debian_packages }}"
    assert task["ansible.builtin.command"]["argv"][:2] == ["apt-cache", "madison"]


# Point 2: an exact version installs its own pin, of the requested branch.

@pytest.mark.parametrize("branch,version,accepted", [
    ("580", "", True),
    ("580", "580.105.08-1", True),
    ("615", "580.105.08-1", False),  # another branch
    ("580", "580.105.08", False),  # no Debian revision
    ("58", "580.105.08-1", False),  # a branch that is a prefix
])
def test_version_matches_branch(branch, version, accepted):
    assert _assert_result("Check the driver version matches the branch",
                          nvidia_driver_debian_branch=branch,
                          nvidia_driver_package_version=version) is accepted


@pytest.mark.parametrize("version,pin", [
    ("", "nvidia-driver-pinning-580"),
    ("580.105.08-1", "nvidia-driver-pinning-580.105.08"),
])
def test_pin_package(version, pin):
    assert _render("Pin the driver branch or version", "{{ _debian_pin_package }}",
                   nvidia_driver_package_version=version) == pin


@pytest.mark.parametrize("stdout,accepted", [
    (_madison("nvidia-driver-pinning-580.105.08", "580.105.08-1"), True),
    ("", False),  # e.g. nvidia-driver-pinning-580.95.05
])
def test_pin_check(stdout, accepted):
    assert _assert_result("Fail unless the pinning package is available",
                          _debian_pin_available={"stdout": stdout}) is accepted


# Point 3: check mode without the CUDA keyring.

@pytest.mark.parametrize("check_mode,keyring,missing", [
    (True, {"changed": True}, True),
    (True, {"changed": False}, False),
    (True, {"skipped": True, "changed": False}, False),  # nvidia_driver_add_repos false
    (False, {"changed": True}, False),
])
def test_keyring_missing(check_mode, keyring, missing):
    task = _task("Note whether the CUDA keyring is missing")
    expr = task["ansible.builtin.set_fact"]["_debian_keyring_missing"]
    rendered = _templar(task, ansible_check_mode=check_mode, _debian_keyring=keyring).template(
        trust_as_template(expr))
    assert rendered is missing


@pytest.mark.parametrize("name", REPO_TASKS)
def test_repo_tasks_skipped_without_keyring(name):
    assert not _runs(name, _debian_keyring_missing=True)
    assert _runs(name, _debian_keyring_missing=False)


def test_driver_reported_changed_without_keyring():
    task = _task("Set install_driver.changed var for Debian")
    templar = _templar(task, _debian_install={"skipped": True, "changed": False},
                       _debian_remove={"skipped": True, "changed": False},
                       _debian_keyring_missing=True, ansible_check_mode=True)
    assert templar.evaluate_conditional(trust_as_template(task["changed_when"]))


def test_check_mode_skips_install_when_pin_changes():
    assert not _runs("Install driver packages", ansible_check_mode=True,
                     _debian_pinning={"changed": True})
    assert _runs("Install driver packages", ansible_check_mode=False,
                 _debian_pinning={"changed": True})


def test_keyring_tag_reaches_the_keyring():
    (include,) = [t for t in MAIN if t.get("include_tasks") == "install-debian.yml"]
    for task in (include, _task("Add CUDA keyring"), _task("Update the APT cache")):
        assert "nvidia_driver_cuda_keyring" in _list(task.get("tags"))


# Point 4: removal.

@pytest.mark.parametrize("installed,names", [
    ((), []),
    ((("nvidia-driver-pinning-580", "580-5"),), ["nvidia-driver-pinning-580"]),
])
def test_removal_names(installed, names):
    task = _task("Remove driver packages")
    rendered = _templar(task, ansible_facts=_installed(*installed)).template(
        trust_as_template(task["ansible.builtin.apt"]["name"]))
    assert rendered == ["nvidia-driver-cuda", "nvidia-kernel-open-dkms",
                        "nvidia-kernel-dkms"] + names
    assert not any("*" in name for name in rendered)


@pytest.mark.parametrize("name", INSTALL_TASKS)
def test_removal_skips_install_tasks(name):
    assert not _runs(name, nvidia_driver_package_state="absent")


def test_removal_runs_on_absent():
    assert _runs("Remove driver packages", nvidia_driver_package_state="absent")
    assert not _runs("Remove driver packages")


# Point 5: state latest, branch changes and downgrades.

DRIVER_580 = ("nvidia-driver-cuda", "580.105.08-1")
OPEN_580 = ("nvidia-kernel-open-dkms", "580.105.08-1")


@pytest.mark.parametrize("state,version,branch,open_modules,installed,names", [
    # fresh install: the newest of the branch
    ("present", "", "580", True, (), ["nvidia-driver-cuda=580.*", "nvidia-kernel-open-dkms=580.*"]),
    # present keeps an installed driver of the branch
    ("present", "", "580", True, (DRIVER_580, OPEN_580),
     ["nvidia-driver-cuda", "nvidia-kernel-open-dkms"]),
    # latest moves it to the newest of the branch
    ("latest", "", "580", True, (DRIVER_580, OPEN_580),
     ["nvidia-driver-cuda=580.*", "nvidia-kernel-open-dkms=580.*"]),
    # a branch change, also retried after the pin changed
    ("present", "", "615", True, (DRIVER_580, OPEN_580),
     ["nvidia-driver-cuda=615.*", "nvidia-kernel-open-dkms=615.*"]),
    # a kernel module change
    ("present", "", "580", False, (DRIVER_580, OPEN_580),
     ["nvidia-driver-cuda=580.*", "nvidia-kernel-dkms=580.*"]),
    # an exact version
    ("present", "580.196.11-1", "580", True, (DRIVER_580, OPEN_580),
     ["nvidia-driver-cuda=580.196.11-1", "nvidia-kernel-open-dkms=580.196.11-1"]),
])
def test_install_names(state, version, branch, open_modules, installed, names):
    task = _task("Install driver packages")
    templar = _templar(task, nvidia_driver_package_state=state,
                       nvidia_driver_package_version=version,
                       nvidia_driver_debian_branch=branch,
                       nvidia_driver_debian_open_kernel_modules=open_modules,
                       ansible_facts=_installed(*installed))
    assert templar.template(trust_as_template(task["ansible.builtin.apt"]["name"])) == names
    assert templar.template(trust_as_template(task["ansible.builtin.apt"]["state"])) == state


@pytest.mark.parametrize("installed,branch,version,accepted", [
    ("", "580", "", True),  # nothing installed
    ("580.105.08-1", "580", "", True),
    ("580.105.08-1", "615", "", True),  # upgrade to another branch
    ("615.71.10-1", "580", "", False),  # older branch
    ("580.196.11-1", "580", "580.105.08-1", False),  # older version of the branch
    ("580.105.08-1", "580", "580.196.11-1", True),
    ("580.105.08-1", "580", "580.105.08-1", True),
])
def test_downgrade_check(installed, branch, version, accepted):
    facts = _installed(("nvidia-driver-cuda", installed)) if installed else _installed()
    assert _assert_result("Fail if the request would downgrade the driver",
                          ansible_facts=facts, nvidia_driver_debian_branch=branch,
                          nvidia_driver_package_version=version) is accepted


# Point 6: the proprietary kernel module.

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


# Every check runs before the pin changes.

@pytest.mark.parametrize("name", CHECKS)
def test_checks_run_before_the_pin(name):
    assert NAMES.index(name) < NAMES.index("Pin the driver branch or version")


def test_version_checks_run_before_the_keyring():
    for name in CHECKS[:2]:
        assert NAMES.index(name) < NAMES.index("Add CUDA keyring")


def test_install_driver_registered_once():
    assert sum(t.get("register") == "install_driver" for t in TASKS) == 1
