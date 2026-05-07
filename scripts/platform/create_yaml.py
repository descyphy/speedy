# Create ckt.yaml
import argparse, os
from datetime import datetime
from pathlib import Path

def main(proj):
    sim_dir = os.environ['SPECTRE_SIM_DIR']
    path = Path(f"ckts/{proj}/run_orig")
    tb_files = list(path.rglob('*.sh'))
    tb_files = ['.'.join(str(x).split('/')[-1].split('.')[:-1]) for x in tb_files]

    with open(f"ckts/{proj}/ckt.yaml", 'w') as f:
        f.write(f"# ckts/{proj}/ckt.yaml generated on:\n")
        f.write(f"#     {datetime.now().strftime("%b %d %H:%M:%S %Y")}\n\n")
        f.write(f"# Simulation configuration for {proj}\n")
        f.write(f"name: {proj}\n")
        f.write(f"src_dir: ./ckts/{proj}\n")
        f.write(f"sim_dir: {'/'.join(sim_dir.split('/')[:-1])}/platform/{proj}\n")
        f.write( "des_csv: des.csv\n")
        f.write( "meas_csv: meas.csv\n" )
        f.write( "tests: # Setup up testbench file names\n" )
        for tb_file in tb_files:
            f.write(f"    - {tb_file}\n")
        f.write("max_time: [0, 5, 0] # h, m, s\n")
    return

if __name__ == "__main__":
    # Initialize parser
    parser = argparse.ArgumentParser(description="Create ckt.yaml")

    # Positional argument (required)
    parser.add_argument("proj", help="Project name", type=str)

    # Accessing the values
    args = parser.parse_args()
    main(args.proj)
    