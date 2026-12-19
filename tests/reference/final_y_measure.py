"""Record wall time, child CPU time and peak resident memory for a native Y phase."""

import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

output, *command = sys.argv[1:]
start = perf_counter()
child = subprocess.run(command, check=False)
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
Path(output).write_text(json.dumps(dict(
    status=child.returncode, elapsed_seconds=perf_counter() - start, user_seconds=usage.ru_utime,
    system_seconds=usage.ru_stime, peak_rss_bytes=usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
), indent=2) + "\n")
sys.exit(child.returncode)
