#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════════════════
 SGLang Installation Preflight — macOS & CachyOS (Arch Linux) Edition
═══════════════════════════════════════════════════════════════════════════════

 CONCEPT          : SGLang Installation via pip/uv (platform-aware)
 STACK            : Python 3.10+ · uv · macOS 14+ (Apple Silicon) OR
                    CachyOS (Arch Linux) + NVIDIA CUDA
 TARGET AUDIENCE  : Beginner
 ASSUMED PRIOR    : Basic Python, comfortable with a terminal
 TOOLS            : macOS 14+ on Apple Silicon with Xcode; OR CachyOS with
                    NVIDIA GPU + CUDA Toolkit (`cuda` pacman package).
                    `uv` is the recommended installer on both platforms.
 ESTIMATED TIME   : 30–45 minutes

 This file is self-documenting. Every section of the guide lives inside a
 comment. When you run it:

     python3 sglang_installation_guide.py

 it detects your operating system and runs ONLY the checks that matter for
 that platform. Shell commands you must run yourself are shown in commented
 "SHELL:" blocks — copy them into your terminal.

 WHY THE SCRIPT CHANGED FROM THE LINUX-ONLY VERSION:
   • macOS does NOT use CUDA. It uses Apple Metal / MLX, and the toolkit
     is the Xcode Metal shader compiler (`xcrun metal`), not `nvcc`.
   • CachyOS is Arch-based. CUDA lives at `/opt/cuda` (not
     `/usr/local/cuda-13.0`), and `pip install` into the system Python is
     blocked by PEP 668. `uv` is the supported path.
   • SGLang on macOS requires installing from source with the `all_mps`
     extra — a bare `pip install sglang` is not sufficient for the Metal
     runtime.
═══════════════════════════════════════════════════════════════════════════════
"""

# ── Standard-library imports ────────────────────────────────────────────────
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import List, Tuple


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — WHAT IS "SGLANG INSTALLATION"? (ELI5)
# ═══════════════════════════════════════════════════════════════════════════════
#
# Imagine you want to open a library where neighbours borrow books.
# Before anyone walks in, you must stock THREE shelves:
#
#   1. The building          → Python 3.10+ (the interpreter).
#   2. The tools shelf       → On CachyOS this is the CUDA toolkit (`nvcc`
#                              at /opt/cuda/bin). On macOS this is Xcode's
#                              Metal shader compiler (`xcrun metal`).
#                              SGLang needs whichever tool its platform
#                              uses to build GPU kernels.
#   3. The book collection   → `pip install sglang` (or the source install
#                              with the `all_mps` extra on macOS).
#
# On CachyOS, you reach the tools shelf with `pacman -S cuda`. On macOS,
# you reach it by installing the full Xcode app (not just Command Line
# Tools) and pointing `xcode-select` at it. Once all three shelves are
# stocked, you open the doors and never rebuild the library again.
#
# So in code, that means… the preflight below asks "is this macOS or
# CachyOS?" first, then checks the right toolkit for that platform. The
# same three-layer model, different names for the middle layer.
# ═══════════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
# ═══════════════════════════════════════════════════════════════════════════════
#
# WITHOUT platform awareness, a single preflight script lies to at least
# one of the two platforms. On macOS it complains "nvcc missing" even
# though macOS never had nvcc. On CachyOS it looks for CUDA at
# `/usr/local/cuda-13.0` even though Arch puts it at `/opt/cuda`. The
# developer wastes an hour "fixing" a problem that does not exist.
#
# BEFORE — a check that assumes one platform and misleads the other.

def naive_check_before() -> bool:
    """BEFORE: hard-coded Linux path. Wrong on macOS and CachyOS."""
    # On macOS this is False for the wrong reason (no CUDA at all).
    cuda_home_ok = os.path.isdir("/usr/local/cuda-13.0")
    # On CachyOS this is False because CUDA lives at /opt/cuda.
    nvcc_ok = shutil.which("nvcc") is not None
    print(f"cuda_home_ok={cuda_home_ok}  nvcc_ok={nvcc_ok}")
    # Developer on macOS sees "nvcc missing" and tries to install CUDA,
    # which is impossible — macOS does not ship CUDA.
    return cuda_home_ok and nvcc_ok


# AFTER — branch on the actual platform, check the right toolkit.

def naive_check_after() -> bool:
    """AFTER: detect the OS, then apply the correct toolkit contract."""
    if sys.platform == "darwin":
        # macOS: the "toolkit" is Xcode's Metal compiler, not CUDA.
        ok = shutil.which("xcrun") is not None and _macos_version_ok()
        print(f"darwin metal_ready={ok}")
        return ok
    # Linux (CachyOS / Arch): CUDA lives at /opt/cuda.
    nvcc_ok = shutil.which("nvcc") is not None
    print(f"linux nvcc_ok={nvcc_ok}")
    return nvcc_ok


def _macos_version_ok() -> bool:
    """Apple Silicon MLX runtime requires macOS 14 or newer."""
    # platform.mac_ver() returns ('14.5', ('', '', ''), 'arm64').
    major = int(platform.mac_ver()[0].split(".")[0] or 0)
    return major >= 14


# WHAT IMPROVED: the same two-line call site (`naive_check_after()`) now
# returns a truthful answer on both platforms. Failures point at the right
# fix (install Xcode on macOS; `pacman -S cuda` on CachyOS) instead of
# sending the developer down a dead end.
# ═══════════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — CORE MENTAL MODEL
# ═══════════════════════════════════════════════════════════════════════════════
#
# • THREE LAYERS, TWO TOOLCHAINS.
#     Layer 1 — Python ≥ 3.10 (same on both platforms).
#     Layer 2 — platform-specific "toolkit":
#         macOS  → Xcode + Metal shader compiler (`xcrun metal`), macOS 14+.
#         CachyOS → CUDA Toolkit (`cuda` package), nvcc at /opt/cuda/bin.
#     Layer 3 — the `sglang` Python package importable from the active
#               interpreter. On macOS it must be installed from source
#               with the `all_mps` extra; on CachyOS `uv pip install sglang`
#               is sufficient.
#
# • PATHS ARE PLATFORM CONTRACTS.
#     macOS  : /Applications/Xcode.app/Contents/Developer
#     CachyOS: /opt/cuda/bin/nvcc      (Arch/CachyOS convention)
#     Ubuntu : /usr/local/cuda-13.0    (not used in this guide)
#
# • `pip install` IS BLOCKED ON CACHYOS. Arch-based distros enforce
#   PEP 668. `uv` (or a venv) is the supported way to install Python
#   packages without touching system Python.
#
# ASCII diagram:
#
#     ┌──────────────────────────────────────────────────────────┐
#     │  LAYER 3: sglang package on sys.path                     │
#     │    macOS : uv pip install -e "python[all_mps]" (source)  │
#     │    CachyOS: uv pip install sglang                         │
#     ├──────────────────────────────────────────────────────────┤
#     │  LAYER 2: platform toolkit                               │
#     │    macOS : Xcode + xcrun metal  (macOS 14+ arm64)        │
#     │    CachyOS: /opt/cuda/bin/nvcc  (pacman -S cuda)         │
#     ├──────────────────────────────────────────────────────────┤
#     │  LAYER 1: Python ≥ 3.10                                  │
#     └──────────────────────────────────────────────────────────┘
#
# Common misconceptions, corrected:
#
# ✗ "I'll install CUDA on my Mac."          → CUDA does not exist on macOS.
#                                              The toolkit is Xcode/Metal.
# ✗ "pip install sglang is enough on Mac."  → Not for the Metal runtime.
#                                              Use the source install with
#                                              `all_mps`.
# ✗ "nvcc should be at /usr/local/cuda."    → Not on CachyOS. Arch puts it
#                                              at /opt/cuda/bin/nvcc.
# ═══════════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — APPLICATION SCENARIOS
# ═══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# SCENARIO A: Cross-platform onboarding (one script, two OSes)
# ─────────────────────────────────────────────────────────────────────────────
# BUSINESS PROBLEM: A team has MacBook developers and CachyOS GPU
# workstations. A single `setup_check.py` must not send Mac users hunting
# for `nvcc` or CachyOS users hunting for Xcode.
#
# WHY platform-aware install checks fit: installation is exactly the
# three-layer contract, and the middle layer has a different name per OS.

def scenario_a_cross_platform_report() -> dict:
    """Return a single dict describing install health on the current OS."""
    report = {"platform": sys.platform}
    report["python_ok"] = sys.version_info >= (3, 10)
    report["python_version"] = (
        f"{sys.version_info.major}.{sys.version_info.minor}."
        f"{sys.version_info.micro}"
    )

    if sys.platform == "darwin":
        # macOS: Metal toolchain, not CUDA.
        report["arch"] = platform.machine()          # expect "arm64"
        report["macos_major"] = platform.mac_ver()[0]
        report["xcrun_ok"] = shutil.which("xcrun") is not None
        report["metal_ok"] = _metal_compiler_ok()
        report["toolkit_layer"] = "xcode-metal"
    elif _is_arch_based():
        # CachyOS / Arch: CUDA at /opt/cuda.
        report["nvcc_path"] = shutil.which("nvcc") or ""
        report["cuda_opt_ok"] = os.path.isdir("/opt/cuda")
        report["toolkit_layer"] = "cuda"
    else:
        report["toolkit_layer"] = "unsupported-os"

    try:
        import sglang  # noqa: F401
        report["sglang_importable"] = True
        report["sglang_version"] = getattr(sglang, "__version__", "unknown")
    except Exception as exc:
        report["sglang_importable"] = False
        report["sglang_error"] = repr(exc)
    return report


# EXPECTED OUTPUT on an Apple Silicon Mac:
# {
#   "platform": "darwin", "python_ok": true, "arch": "arm64",
#   "macos_major": "14.5", "xcrun_ok": true, "metal_ok": true,
#   "toolkit_layer": "xcode-metal", "sglang_importable": true, ...
# }
# EXPECTED OUTPUT on CachyOS:
# {
#   "platform": "linux", "python_ok": true,
#   "nvcc_path": "/opt/cuda/bin/nvcc", "cuda_opt_ok": true,
#   "toolkit_layer": "cuda", "sglang_importable": true, ...
# }

# ─────────────────────────────────────────────────────────────────────────────
# SCENARIO B: CachyOS-specific "why is pip blocked?" rescue
# ─────────────────────────────────────────────────────────────────────────────
# BUSINESS PROBLEM: A CachyOS developer runs `pip install sglang` and
# gets `error: externally-managed-environment`. They assume SGLang is
# broken. In reality, Arch's PEP 668 protection is doing its job.
#
# WHY: A preflight can detect "no sglang import" AND "pip is externally
# managed" and print the exact `uv` command that fixes it.

def scenario_b_cachyos_pip_rescue() -> str:
    """If sglang is missing on Arch-based Linux, return the uv fix."""
    try:
        import sglang  # noqa: F401
        return "sglang already importable — nothing to do."
    except Exception:
        pass
    if _is_arch_based():
        # Arch/CachyOS blocks bare pip; uv is the supported path.
        return (
            "# CachyOS / Arch: system pip is blocked by PEP 668.\n"
            "# Use uv (recommended) instead of bare pip:\n"
            "sudo pacman -S --needed uv   # if uv is not installed\n"
            "uv venv .venv --python 3.12\n"
            "source .venv/bin/activate\n"
            "uv pip install sglang"
        )
    return "Install sglang for your platform (see Section 5)."


# EXPECTED OUTPUT on CachyOS without sglang:
# # CachyOS / Arch: system pip is blocked by PEP 668.
# # Use uv (recommended) instead of bare pip:
# sudo pacman -S --needed uv   # if uv is not installed
# uv venv .venv --python 3.12
# source .venv/bin/activate
# uv pip install sglang

# ─────────────────────────────────────────────────────────────────────────────
# SCENARIO C: CI gate that works on both macOS and CachyOS runners
# ─────────────────────────────────────────────────────────────────────────────
# BUSINESS PROBLEM: The same repository runs CI on GitHub-hosted macOS
# runners and on a self-hosted CachyOS GPU runner. A single gate must
# pass on both without OS-specific hacks in the workflow YAML.
#
# WHY: The platform-detection inside the gate encapsulates the branch.

def scenario_c_ci_gate() -> int:
    """Exit 0 if this platform's install layers are healthy, else 1."""
    problems: List[str] = []
    if sys.version_info < (3, 10):
        problems.append(f"python={sys.version_info.major}.{sys.version_info.minor} (<3.10)")

    if sys.platform == "darwin":
        if platform.machine() != "arm64":
            problems.append("macOS is not Apple Silicon (arm64)")
        if not _macos_version_ok():
            problems.append(f"macOS {platform.mac_ver()[0]} (<14)")
        if shutil.which("xcrun") is None:
            problems.append("xcrun not found (install full Xcode)")
        elif not _metal_compiler_ok():
            problems.append("Metal shader compiler not usable")
    elif _is_arch_based():
        if not os.path.isdir("/opt/cuda"):
            problems.append("/opt/cuda missing (sudo pacman -S cuda)")
        if shutil.which("nvcc") is None:
            problems.append("nvcc not on PATH (export PATH=/opt/cuda/bin:$PATH)")
    else:
        problems.append(f"unsupported platform: {sys.platform}")

    try:
        import sglang  # noqa: F401
    except Exception as exc:
        problems.append(f"import sglang failed: {exc!r}")

    if problems:
        print("❌ CI preflight failed:")
        for p in problems:
            print(f"   - {p}")
        return 1
    print("✅ CI preflight passed")
    return 0


# EXPECTED OUTPUT on a healthy machine: ✅ CI preflight passed
# EXPECTED OUTPUT on a broken machine:   ❌ CI preflight failed: ...
# ═══════════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
# ═══════════════════════════════════════════════════════════════════════════════
#
# We build ONE platform-aware preflight in four steps.
# Run the file at any step to see the current behaviour.

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Minimal working version: interpreter check only.
# ─────────────────────────────────────────────────────────────────────────────
# SHELL — CACHYOS (run once in your terminal):
#   sudo pacman -Syu
#   sudo pacman -S --needed cuda nvidia-utils nvidia-settings
#   # If using the default CachyOS kernel and you need the NVIDIA module:
#   sudo pacman -S linux-cachyos-nvidia-open
#   sudo reboot
#   export PATH=/opt/cuda/bin:$PATH
#   export LD_LIBRARY_PATH=/opt/cuda/lib64:$LD_LIBRARY_PATH
#   nvcc --version
#
# SHELL — macOS (run once in your terminal):
#   # Install full Xcode from the App Store (not just Command Line Tools).
#   sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
#   xcrun -sdk macosx metal --version
#   # Install Homebrew if missing, then:
#   brew install uv ffmpeg
#
# WHY: Layer 1 is identical on both platforms. We check it before the
#      platform branch so the rest of the guide can assume Python ≥3.10.

def step1_minimal() -> bool:
    """Smallest possible preflight: does the interpreter meet the bar?"""
    ok = sys.version_info >= (3, 10)
    print(f"[step1] python {sys.version_info.major}.{sys.version_info.minor} "
          f"ok={ok}")
    return ok


# HOW TO RUN:  python3 sglang_installation_guide.py
# EXPECTED:    [step1] python 3.12 ok=True
# PREDICT: If you are on Python 3.9, what will `ok` print?

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Add the platform branch: Metal (macOS) vs. CUDA (CachyOS).
# ─────────────────────────────────────────────────────────────────────────────
# WHY: The middle layer is the only thing that differs between the two
#      platforms. Everything after this step is platform-agnostic because
#      the branch has been resolved once.

def _is_arch_based() -> bool:
    """True when the Linux distro uses pacman (Arch, CachyOS, Manjaro)."""
    # CachyOS is Arch-based; /etc/arch-release exists on Arch derivatives.
    return (
        sys.platform == "linux"
        and (os.path.exists("/etc/arch-release") or shutil.which("pacman") is not None)
    )


def _metal_compiler_ok() -> bool:
    """macOS-only: confirm the Metal shader compiler actually responds."""
    try:
        result = subprocess.run(
            ["xcrun", "-sdk", "macosx", "metal", "--version"],
            capture_output=True, text=True, check=True, timeout=10,
        )
    except (FileNotFoundError, subprocess.CalledProcessError,
            subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and "metal" in result.stdout.lower()


def step2_add_platform_toolkit() -> bool:
    """Layer 2 check: Xcode/Metal on macOS, CUDA on CachyOS."""
    if sys.platform == "darwin":
        if platform.machine() != "arm64":
            print("[step2] ✗ macOS is not Apple Silicon (arm64)")
            return False
        if not _macos_version_ok():
            print(f"[step2] ✗ macOS {platform.mac_ver()[0]} is below 14")
            return False
        if shutil.which("xcrun") is None:
            print("[step2] ✗ xcrun missing (install full Xcode)")
            return False
        if not _metal_compiler_ok():
            print("[step2] ✗ xcrun metal --version failed")
            return False
        print("[step2] ✓ macOS 14+ on Apple Silicon, Metal compiler ready")
        return True

    if _is_arch_based():
        problems: List[str] = []
        if not os.path.isdir("/opt/cuda"):
            problems.append("/opt/cuda missing (sudo pacman -S cuda)")
        if shutil.which("nvcc") is None:
            problems.append("nvcc not on PATH (export PATH=/opt/cuda/bin:$PATH)")
        if problems:
            for p in problems:
                print(f"[step2] ✗ {p}")
            return False
        print("[step2] ✓ CachyOS/Arch CUDA at /opt/cuda, nvcc on PATH")
        return True

    print(f"[step2] ✗ unsupported platform: {sys.platform}")
    return False


# HOW TO RUN:  python3 sglang_installation_guide.py
# EXPECTED on macOS:
#   [step2] ✓ macOS 14+ on Apple Silicon, Metal compiler ready
# EXPECTED on CachyOS:
#   [step2] ✓ CachyOS/Arch CUDA at /opt/cuda, nvcc on PATH
# PREDICT: On macOS you have only Command Line Tools (no full Xcode).
#          Which line prints? (Answer: "xcrun metal --version failed".)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Add the package layer: import sglang and report its version.
# ─────────────────────────────────────────────────────────────────────────────
# WHY: A healthy toolkit says nothing about whether the *package* is on
#      the active interpreter. On macOS a bare `pip install sglang` may
#      import but lack the `all_mps` extra needed for Metal.

def step3_add_import() -> bool:
    """Layer 3 check: can the active interpreter import sglang?"""
    try:
        import sglang  # noqa: F401
    except Exception as exc:
        print(f"[step3] ✗ import sglang failed: {exc!r}")
        if sys.platform == "darwin":
            print(
                "[step3]   hint: install from source with the MPS extra:\n"
                "          git clone https://github.com/sgl-project/sglang.git\n"
                "          cd sglang\n"
                '          rm -f python/pyproject.toml && '
                'mv python/pyproject_other.toml python/pyproject.toml\n'
                '          uv pip install -e "python[all_mps]"'
            )
        return False
    version = getattr(sglang, "__version__", "unknown")
    print(f"[step3] ✓ sglang import ok (version={version})")
    return True


# HOW TO RUN:  python3 sglang_installation_guide.py
# EXPECTED:    [step3] ✓ sglang import ok (version=0.4.x)
# PREDICT: On macOS you ran `pip install sglang` but not the all_mps
#          extra. Does this step detect that? (Answer: no — the import may
#          succeed while Metal support is missing. That is why Section 7
#          pitfall #3 exists.)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Refactor: single source of truth + platform-rich Check objects.
# ─────────────────────────────────────────────────────────────────────────────
# WHY: Three scattered branches are hard to reuse in CI, hard to test,
#      and hard to extend. A `Check` dataclass with a platform tag gives
#      every scenario in Section 4 a stable contract.

@dataclass
class Check:
    """A single preflight result: name, ok flag, human hint, platform tag."""
    name: str
    ok: bool
    hint: str = ""
    platform: str = ""
    extra: dict = field(default_factory=dict)


def step4_hardened() -> List[Check]:
    """Return the full platform-aware check list."""
    checks: List[Check] = []
    plat = "darwin" if sys.platform == "darwin" else "arch" if _is_arch_based() else "other"

    # Layer 1 — identical on both platforms.
    py_ok = sys.version_info >= (3, 10)
    checks.append(Check(
        name="python_version",
        ok=py_ok,
        hint="Upgrade to Python 3.10 or newer.",
        platform="any",
        extra={"version": f"{sys.version_info.major}.{sys.version_info.minor}"},
    ))

    # Layer 2 — platform branch.
    if plat == "darwin":
        arm_ok = platform.machine() == "arm64"
        checks.append(Check(
            name="apple_silicon",
            ok=arm_ok,
            hint="SGLang Metal runtime requires Apple Silicon (arm64).",
            platform="darwin",
            extra={"machine": platform.machine()},
        ))
        macos_ok = _macos_version_ok()
        checks.append(Check(
            name="macos_version_ge_14",
            ok=macos_ok,
            hint="Upgrade to macOS 14 or newer for the MLX runtime.",
            platform="darwin",
            extra={"version": platform.mac_ver()[0]},
        ))
        xcrun_ok = shutil.which("xcrun") is not None
        checks.append(Check(
            name="xcrun_present",
            ok=xcrun_ok,
            hint="Install full Xcode (not just Command Line Tools).",
            platform="darwin",
        ))
        metal_ok = xcrun_ok and _metal_compiler_ok()
        checks.append(Check(
            name="metal_compiler",
            ok=metal_ok,
            hint="Run: sudo xcode-select -s /Applications/Xcode.app/Contents/Developer",
            platform="darwin",
        ))
    elif plat == "arch":
        cuda_dir_ok = os.path.isdir("/opt/cuda")
        checks.append(Check(
            name="cuda_opt_dir",
            ok=cuda_dir_ok,
            hint="sudo pacman -S cuda",
            platform="arch",
        ))
        nvcc_ok = shutil.which("nvcc") is not None
        checks.append(Check(
            name="nvcc_on_path",
            ok=nvcc_ok,
            hint='export PATH=/opt/cuda/bin:$PATH',
            platform="arch",
        ))
    else:
        checks.append(Check(
            name="platform_supported",
            ok=False,
            hint=f"Unsupported platform: {sys.platform}. Use macOS or CachyOS.",
            platform="other",
        ))

    # Layer 3 — import check, with macOS-specific hint.
    try:
        import sglang  # noqa: F401
        checks.append(Check(
            name="sglang_import",
            ok=True,
            platform=plat,
            extra={"version": getattr(sglang, "__version__", "unknown")},
        ))
    except Exception as exc:
        mac_hint = (
            'uv pip install -e "python[all_mps]"  # from the sglang repo root'
            if plat == "darwin"
            else "uv pip install sglang"
        )
        checks.append(Check(
            name="sglang_import",
            ok=False,
            hint=mac_hint,
            platform=plat,
            extra={"error": repr(exc)},
        ))
    return checks


# HOW TO RUN:  python3 sglang_installation_guide.py
# EXPECTED on macOS:  [step4] ✓ apple_silicon / ✓ macos_version_ge_14 /
#                     ✓ xcrun_present / ✓ metal_compiler / ✓ sglang_import
# EXPECTED on CachyOS: [step4] ✓ cuda_opt_dir / ✓ nvcc_on_path /
#                     ✓ sglang_import
# PREDICT: On CachyOS you installed `cuda` but forgot the PATH export.
#          Which check fails? (Answer: nvcc_on_path.)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — EXERCISES
# ═══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# EXERCISE 1 (EASY) — Print the platform's toolkit line
# ─────────────────────────────────────────────────────────────────────────────
# PROBLEM: Write `toolkit_line()` that prints exactly ONE line:
#   On macOS  : "toolkit=metal  xcode=<present|missing>  macos=<major>"
#   On CachyOS: "toolkit=cuda   nvcc=<path|MISSING>  cuda_dir=<yes|no>"
#   Else      : "toolkit=unsupported  platform=<sys.platform>"
#
# STARTER:
def exercise1_starter() -> None:
    # TODO: branch on sys.platform / _is_arch_based()
    # TODO: print the one-line summary
    pass


# <details><summary>Hint 1</summary>
# Use `sys.platform == "darwin"` for macOS and `_is_arch_based()` for CachyOS.
# </details>
# <details><summary>Hint 2</summary>
# `platform.mac_ver()[0].split(".")[0]` gives the macOS major version.
# </details>
# <details><summary>Show solution</summary>

def exercise1_solution() -> None:
    if sys.platform == "darwin":
        xcode = "present" if shutil.which("xcrun") else "missing"
        macos_major = platform.mac_ver()[0].split(".")[0] or "?"
        print(f"toolkit=metal  xcode={xcode}  macos={macos_major}")
    elif _is_arch_based():
        nvcc = shutil.which("nvcc") or "MISSING"
        cuda_dir = "yes" if os.path.isdir("/opt/cuda") else "no"
        print(f"toolkit=cuda   nvcc={nvcc}  cuda_dir={cuda_dir}")
    else:
        print(f"toolkit=unsupported  platform={sys.platform}")


# Line-by-line:
#   darwin: one branch, one f-string — exactly one line of output.
#   arch:   same shape, different keys — the two platforms are symmetric.
#   else:   graceful fallback so the script never crashes on Windows.
#
# EXPECTED OUTPUT on macOS 14.5:
#   toolkit=metal  xcode=present  macos=14
# EXPECTED OUTPUT on CachyOS:
#   toolkit=cuda   nvcc=/opt/cuda/bin/nvcc  cuda_dir=yes
#
# Why this works: a single symmetrical line per platform is the smallest
# unit a human can paste into a bug report and a maintainer can parse.
# </details>

# ─────────────────────────────────────────────────────────────────────────────
# EXERCISE 2 (MEDIUM) — Parse the macOS version and compare to 14
# ─────────────────────────────────────────────────────────────────────────────
# PROBLEM: Write `macos_at_least(major_required: int) -> bool` that parses
# `platform.mac_ver()` and returns whether the running macOS major version
# is >= the argument. Return False on non-macOS. Do not use `_macos_version_ok`.
#
# STARTER:
def exercise2_starter(major_required: int) -> bool:
    # TODO: read platform.mac_ver()
    # TODO: parse the major integer safely
    # TODO: return comparison
    return False


# <details><summary>Hint 1</summary>
# `platform.mac_ver()` returns a tuple whose first element is like "14.5.0".
# </details>
# <details><summary>Hint 2</summary>
# Split on "." and take index 0; wrap in int() inside a try/except.
# </details>
# <details><summary>Show solution</summary>

def exercise2_solution(major_required: int) -> bool:
    if sys.platform != "darwin":
        return False
    version_string = platform.mac_ver()[0]  # e.g. "14.5.0"
    if not version_string:
        return False  # very old macOS or unexpected platform
    try:
        major = int(version_string.split(".")[0])
    except (ValueError, IndexError):
        return False  # malformed version string — treat as too old
    return major >= major_required


# Line-by-line:
#   early-return: non-darwin short-circuits so callers can reuse this
#     function without an outer platform check.
#   empty-string guard: platform.mac_ver() can return "" on unusual builds.
#   try/except: covers both a missing dot and a non-numeric prefix.
#
# EXPECTED OUTPUT: exercise2_solution(14) → True on macOS 14.x
# Why this works: parsing once and returning a boolean keeps every caller
# free of string comparisons, so the "macOS 14" policy lives in exactly
# one place.
# </details>

# ─────────────────────────────────────────────────────────────────────────────
# EXERCISE 3 (CHALLENGING) — Full platform-aware preflight with exit code
# ─────────────────────────────────────────────────────────────────────────────
# PROBLEM: Write `platform_preflight() -> int` that:
#   (a) uses `step4_hardened()` for the check list;
#   (b) prints one line per check: "[PASS] name" or "[FAIL] name → hint";
#   (c) returns 0 if every check passes, 1 otherwise;
#   (d) EDGE CASE: on macOS, if `sglang` imports but the `all_mps` extra
#       is missing, treat it as a FAIL with a clear hint. Detect the extra
#       by checking that `mlx` is importable (MLX is installed by all_mps).
#
# STARTER:
def exercise3_starter() -> int:
    # TODO: get checks from step4_hardened()
    # TODO: add the macOS all_mps edge case
    # TODO: print summary, return 0/1
    return 0


# <details><summary>Hint 1</summary>
# Add a synthetic `Check` named "all_mps_extra" after the import check.
# </details>
# <details><summary>Hint 2</summary>
# On CachyOS, skip the all_mps check entirely — it is macOS-specific.
# </details>
# <details><summary>Show solution</summary>

def exercise3_solution() -> int:
    checks = step4_hardened()

    # (d) macOS edge case: import succeeds but Metal extra is absent.
    if sys.platform == "darwin":
        import_ok = any(c.name == "sglang_import" and c.ok for c in checks)
        if import_ok:
            try:
                import mlx  # noqa: F401  # installed by the all_mps extra
                mlx_ok = True
            except Exception:
                mlx_ok = False
            checks.append(Check(
                name="all_mps_extra",
                ok=mlx_ok,
                hint=(
                    "Install the MPS extra from source: "
                    'uv pip install -e "python[all_mps]"'
                ),
                platform="darwin",
            ))

    failures = 0
    for check in checks:
        if check.ok:
            print(f"[PASS] {check.name}")
        else:
            failures += 1
            suffix = f"  →  {check.hint}" if check.hint else ""
            print(f"[FAIL] {check.name}{suffix}")
    return 0 if failures == 0 else 1


# Line-by-line:
#   import_ok: only run the all_mps check when the base import worked;
#     otherwise the hint would be misleading.
#   mlx import: the all_mps extra is what installs MLX — the cheapest
#     reliable probe for "did the Metal runtime actually land?".
#   failures counter: local, so the function is easy to unit-test.
#
# EXPECTED OUTPUT on macOS without all_mps:
#   [PASS] python_version
#   [PASS] apple_silicon
#   [PASS] macos_version_ge_14
#   [PASS] xcrun_present
#   [PASS] metal_compiler
#   [PASS] sglang_import
#   [FAIL] all_mps_extra  →  Install the MPS extra from source: ...
#
# Why this works: the base import check alone would have said PASS, hiding
# a runtime that cannot use Metal. The MLX probe turns a silent gap into
# an actionable failure.
# </details>


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
# ═══════════════════════════════════════════════════════════════════════════════
#
# 1. SYMPTOM: On macOS, "nvcc: command not found" appears in preflight.
#    CAUSE:   The script is still using a Linux-only check.
#    FIX:     Branch on `sys.platform == "darwin"` and check `xcrun` instead.
#             >>> if sys.platform == "darwin":
#             ...     shutil.which("xcrun") is not None
#
# 2. SYMPTOM: On CachyOS, nvcc works in the shell but preflight says missing.
#    CAUSE:   `export PATH=/opt/cuda/bin:$PATH` was not applied to the
#             environment that runs the script.
#    FIX:     Put the export in ~/.bashrc (or ~/.zshrc) and re-open the shell.
#             >>> export PATH=/opt/cuda/bin:$PATH
#             >>> which nvcc   # /opt/cuda/bin/nvcc
#
# 3. SYMPTOM: On macOS, `import sglang` succeeds but Metal is not used.
#    CAUSE:   `pip install sglang` installed the base package without the
#             `all_mps` extra. (The Metal runtime is not the default path.)
#    FIX:     Reinstall from source with the MPS extra.
#             >>> rm -f python/pyproject.toml && mv python/pyproject_other.toml python/pyproject.toml
#             >>> uv pip install -e "python[all_mps]"
#
# 4. SYMPTOM: On CachyOS, `pip install sglang` fails with
#             "externally-managed-environment".
#    CAUSE:   Arch enforces PEP 668; pip cannot write to system Python.
#    FIX:     Use `uv` (or a venv) — never `sudo pip`.
#             >>> uv venv .venv --python 3.12 && source .venv/bin/activate
#             >>> uv pip install sglang
#
# 5. SYMPTOM: On macOS, `xcrun metal --version` fails even after
#             installing Command Line Tools.
#    CAUSE:   Only the full Xcode app ships the Metal shader compiler;
#             the standalone Command Line Tools do not.
#    FIX:     Install Xcode and point xcode-select at it.
#             >>> sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
#
# 6. SYMPTOM: On CachyOS, CUDA is installed but PyTorch cannot see it.
#    CAUSE:   LD_LIBRARY_PATH does not include `/opt/cuda/lib64`.
#    FIX:     Export the library path alongside PATH.
#             >>> export LD_LIBRARY_PATH=/opt/cuda/lib64:$LD_LIBRARY_PATH
#
# 5-item debugging checklist (reusable, both platforms):
#   [ ] `python3 -c "import sys; print(sys.executable, sys.version_info[:2])"`
#       → confirms the interpreter that will run the script.
#   [ ] macOS: `xcode-select -p && xcrun metal --version`
#       → confirms the Metal toolchain is wired up.
#   [ ] CachyOS: `which nvcc && nvcc --version`
#       → confirms `/opt/cuda/bin` is on PATH.
#   [ ] `python3 -c "import sglang; print(sglang.__version__)"`
#       → confirms the package layer.
#   [ ] macOS only: `python3 -c "import mlx; print(mlx.__version__)"`
#       → confirms the all_mps extra actually installed Metal support.
# ═══════════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — CHEAT SHEET
# ═══════════════════════════════════════════════════════════════════════════════
#
# CACHYOS ─ CUDA TOOLKIT
#   sudo pacman -Syu
#   sudo pacman -S --needed cuda nvidia-utils nvidia-settings
#   sudo pacman -S linux-cachyos-nvidia-open      # only if needed
#   export PATH=/opt/cuda/bin:$PATH
#   export LD_LIBRARY_PATH=/opt/cuda/lib64:$LD_LIBRARY_PATH
#   nvcc --version                                 # /opt/cuda/bin/nvcc
#
# CACHYOS ─ PYTHON PACKAGE (uv, not bare pip)
#   sudo pacman -S --needed uv
#   uv venv .venv --python 3.12
#   source .venv/bin/activate
#   uv pip install sglang
#
# MACOS ─ METAL TOOLCHAIN
#   # Install full Xcode from the App Store
#   sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
#   xcrun -sdk macosx metal --version
#   sw_vers                                         # macOS 14+
#   uname -m                                        # arm64
#
# MACOS ─ SOURCE INSTALL WITH MPS EXTRA
#   brew install uv ffmpeg
#   git clone https://github.com/sgl-project/sglang.git
#   cd sglang
#   uv venv -p 3.12 sglang-metal
#   source sglang-metal/bin/activate
#   rm -f python/pyproject.toml && mv python/pyproject_other.toml python/pyproject.toml
#   uv pip install -e "python[all_mps]"
#
# MACOS ─ LAUNCH (MLX BACKEND)
#   SGLANG_USE_MLX=1 python -m sglang.launch_server \
#     --model <MODEL_ID> --disable-cuda-graph --host 0.0.0.0
#
# PYTHON ─ VERIFY (BOTH PLATFORMS)
#   sys.version_info >= (3, 10)
#   shutil.which("xcrun")          # macOS toolkit
#   shutil.which("nvcc")           # CachyOS toolkit
#   import sglang; sglang.__version__
#   import mlx                     # macOS all_mps probe
#
# FAST DIAGNOSTIC ─ ONE LINE PER LAYER
#   which python3 && python3 --version
#   sw_vers  (macOS)  |  which nvcc && nvcc --version  (CachyOS)
#   python3 -c "import sglang; print(sglang.__version__)"
# ═══════════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 9 — WHAT TO LEARN NEXT
# ═══════════════════════════════════════════════════════════════════════════════
#
# 1. SGLang Quickstart: First Server and Request (Card #3)
#    → With the platform toolchain proven, the next step is proving the
#      server answers one prompt on the correct runtime (MLX on macOS,
#      CUDA on CachyOS).
#
# 2. SGLang Docker Installation (Card #2)
#    → Docker collapses both platforms' toolchains into one image, which
#      removes the macOS-vs-CachyOS branch from the deployment entirely.
#
# 3. SGLang Server Arguments: Model, Host, and Port (Card #7)
#    → Now that the server boots, control where it listens and what it
#      serves — the first production knob after the platform layer.
#
# 4. SGLang Server Arguments: Memory Fraction and KV Cache Sizing (Card #8)
#    → macOS has unified memory (smaller effective budget); CachyOS has
#      discrete GPU memory. This card is the first place that difference
#      becomes visible in tuning.
#
# 5. SGLang Metrics and Prometheus Monitoring (Card #24)
#    → Observability turns "installed" into "operated", and it is where
#      the macOS and CachyOS paths converge again.
# ═══════════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRYPOINT — runs the walked-through preflight and reports results.
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> int:
    """Run every stage of the guide, then exit 0/1 like CI does."""
    print("═" * 70)
    print("SGLang Installation Preflight — macOS & CachyOS Edition")
    print(f"detected: {sys.platform} / {platform.machine()}")
    print("═" * 70)

    # Step 1
    print("\n── Step 1: minimal interpreter check ──")
    step1_minimal()

    # Step 2
    print("\n── Step 2: platform toolkit check ──")
    step2_add_platform_toolkit()

    # Step 3
    print("\n── Step 3: package import check ──")
    step3_add_import()

    # Step 4 — the hardened refactor
    print("\n── Step 4: hardened platform-aware preflight ──")
    for check in step4_hardened():
        marker = "✓" if check.ok else "✗"
        line = f"[step4] {marker} {check.name}"
        if not check.ok and check.hint:
            line += f"  →  {check.hint}"
        print(line)

    # Exercise 3 solution doubles as the CI-style gate.
    print("\n── Exercise 3: CI-style summary ──")
    exit_code = exercise3_solution()

    print("\n" + "═" * 70)
    print("DONE" if exit_code == 0 else "DONE WITH FAILURES")
    print("═" * 70)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
