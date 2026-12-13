"""RICH runner: configure, check and submit RICH runs to SLURM.

The same library serves the command line (`python -m richrunner`, or `runner/rich-runner`) and the web GUI
(`rich-runner gui`). Everything a job needs is in a JobSpec (plain JSON); `make_plan` turns it into the checked
job (errors, warnings, the VOLT configuration and the SLURM scripts) and `submit` sends it.
"""

from .context import Context
from .spec import JobSpec
from .plan import make_plan
from .submit import submit

__all__ = ["Context", "JobSpec", "make_plan", "submit"]
