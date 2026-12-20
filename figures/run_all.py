"""Draw all figures of the paper: python figures/run_all.py"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == '__main__':
    for site in ('inverurie', 'glasgow'):
        for script in ('maps.py', 'three_class.py'):
            subprocess.run([sys.executable, str(HERE / script), '--site', site], check=True)
    for script in ('local.py', 'paper_stats.py'):
        subprocess.run([sys.executable, str(HERE / script)], check=True)
