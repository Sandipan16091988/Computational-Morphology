"""restart_after_lr.py: once the learning-rate check has finished, restart the grid with the new CPU settings.

1. waits until agrnu_morph/practice/best_lr_v2.json exists (written when the learning-rate check ends)
2. creates STOP, so the running grid stops after the run it is on
3. waits until that process has exited (it holds grid.lock while it runs)
4. starts run_grid.py again (in the background, with pythonw), which carries on from the runs already done
Everything it does goes to restart_log.txt next to this file. Started by restart_after_lr.bat."""
import os, sys, time, subprocess, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
BEST = os.path.join(HERE, 'agrnu_morph', 'practice', 'best_lr_v2.json')
STOP = os.path.join(HERE, 'STOP')
LOCK = os.path.join(HERE, 'grid.lock')
_log = open(os.path.join(HERE, 'restart_log.txt'), 'a', encoding='utf-8', buffering=1)

def say(*a):
    _log.write(time.strftime('%Y-%m-%d %H:%M:%S  ') + ' '.join(map(str, a)) + '\n')

def grid_running():
    """True while another process holds the lock on grid.lock (run_grid.py locks its first byte while it runs)"""
    if not os.path.exists(LOCK): return False
    fd = os.open(LOCK, os.O_RDWR)
    try:
        os.lseek(fd, 0, 0)
        if os.name == 'nt':
            import msvcrt
            try: msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            except OSError: return True
            os.lseek(fd, 0, 0); msvcrt.locking(fd, msvcrt.LK_UNLCK, 1); return False
        import fcntl                                  # only for testing away from Windows
        try: fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, 0)
        except OSError: return True
        fcntl.lockf(fd, fcntl.LOCK_UN, 1, 0); return False
    finally:
        os.close(fd)

def main(poll=20):
    say('watching for', BEST)
    while not os.path.exists(BEST): time.sleep(poll)
    say('learning-rate check finished: asking the running grid to stop after the run it is on')
    if grid_running(): open(STOP, 'w').write('stop\n')
    t0 = time.time()
    while grid_running():
        time.sleep(poll)
        if time.time() - t0 > 6 * 3600: say('the old grid process has not stopped after 6 h: giving up'); return
    say(f'old grid process has stopped ({(time.time() - t0) / 60:.1f} min after STOP); starting run_grid.py with the new settings')
    if os.path.exists(STOP): os.remove(STOP)
    exe = sys.executable
    if os.name == 'nt':
        w = os.path.join(os.path.dirname(exe), 'pythonw.exe'); exe = w if os.path.exists(w) else exe
        p = subprocess.Popen([exe, '-u', os.path.join(HERE, 'run_grid.py')], cwd=HERE, close_fds=True,
                             creationflags=0x00000008 | 0x00000200)        # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        p = subprocess.Popen([exe, '-u', os.path.join(HERE, 'run_grid.py')], cwd=HERE, start_new_session=True)
    say('started run_grid.py, process id', p.pid, '- its progress goes to grid_log.txt')

if __name__ == '__main__':
    try: main()
    except Exception: say('ERROR\n' + traceback.format_exc())
