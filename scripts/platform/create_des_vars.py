# Source scs to design variables
import argparse, os

def main( dut ):
    sim_dir = os.environ['SPECTRE_SIM_DIR']
    with open(f"{sim_dir}/{dut}/netlist/input.scs", 'r') as f:
        lines = f.readlines()
        state = False
        keys = list()
        for line in lines:
            if line[:10] == 'parameters':
                state = True
            if 'include' in line:
                state = False
            if state:
                temp_keys = line.split()
                temp_keys = [x for x in temp_keys if x not in ['parameters', '\\']]
                temp_keys = [x for x in temp_keys if '=' not in x]
                # There's no way that des vars have values since we never assign them
                keys = keys + temp_keys
    with open("scripts/des_vars.log", 'w') as f:
        for key in keys:
            f.write(f"{key} ")
        f.write( "\n")

    return

if __name__ == "__main__":
    # Initialize parser
    parser = argparse.ArgumentParser(description="Get design variables from a dut and output a log file")

    # Positional argument (required)
    parser.add_argument("dut", help="DUT name to be used", type=str)

    # Accessing the values
    args = parser.parse_args()
    main(args.dut)
    