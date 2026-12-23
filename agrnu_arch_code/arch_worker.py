"""arch_worker.py: the grid's worker (agrnu_code/grid_worker.py), unchanged, with the cross-architecture tasks added.

It makes agrnu_arch.ArchTask available as tasks.ArchTask, then runs grid_worker.py as the main program with the same
arguments, so the job protocol, answers, logging, CPU pinning, watchdog and training code are exactly the grid's.
torch is imported here, in the main thread, before any thread starts (grid_worker's rule for Windows)."""
import os, runpy, sys
import tasks as TK, agrnu_arch as AA

TK.ArchTask = AA.ArchTask
GW = os.path.join(os.path.dirname(os.path.abspath(TK.__file__)), 'grid_worker.py')
sys.argv[0] = GW
runpy.run_path(GW, run_name='__main__')
