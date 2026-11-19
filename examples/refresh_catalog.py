"""Refresh the standard searchable catalog for a result database."""
import subprocess, sys

def refresh(database, output):
    subprocess.run([sys.executable, '-m', 'examples.depth_real.explore_v1', '--database', str(database), '--output', str(output)], check=True)

if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--database',required=True); p.add_argument('--output',required=True); a=p.parse_args(); refresh(a.database,a.output)
