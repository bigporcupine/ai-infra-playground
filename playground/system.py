import platform
import subprocess

from playground.models import SystemInfo


def _mac_memory_bytes() -> int | None:
    if platform.system() != "Darwin":
        return None
    try:
        result = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            check=True,
            text=True,
        )
        return int(result.stdout.strip())
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def get_system_info() -> SystemInfo:
    machine = platform.machine()
    processor = platform.processor() or machine
    return SystemInfo(
        platform=platform.system(),
        machine=machine,
        processor=processor,
        apple_silicon=platform.system() == "Darwin" and machine == "arm64",
        memory_bytes=_mac_memory_bytes(),
    )

