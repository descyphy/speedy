# Source scs to dut.scs
import argparse, re, os
from datetime import datetime

def main(proj, dut):
    sim_dir = os.environ['SPECTRE_SIM_DIR']
    with open(f"{sim_dir}/{dut}/netlist/input.scs", 'r') as f:
        lines = f.readlines()
        begin_pattern = re.compile(r"^// Library")
        end_pattern = re.compile(r"^// End of subcircuit")
        
        line_num = 0
        while not begin_pattern.search(lines[line_num]):
            line_num += 1
        begin_num = line_num

        line_num = len(lines) - 1
        while not end_pattern.search(lines[line_num]):
            line_num -= 1
        end_num = line_num
    
    with open(f"ckts/{proj}/run_orig/dut.scs", 'w') as f:
        f.write(f"// ckts/{proj}/run_orig/dut.scs generated on:\n")
        f.write(f"//     {datetime.now().strftime("%b %d %H:%M:%S %Y")}\n\n")
        f.write(''.join(lines[begin_num:end_num+1]))

    return

if __name__ == "__main__":
    # Initialize parser
    parser = argparse.ArgumentParser(description="Convert the raw scs file to dut.scs")

    # Positional argument (required)
    parser.add_argument("proj", help="Project name", type=str)
    parser.add_argument("dut", help="Dut name", type=str)

    # Accessing the values
    args = parser.parse_args()
    main(args.proj, args.dut)
    