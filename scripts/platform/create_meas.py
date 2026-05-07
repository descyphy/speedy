# MDL to meas.csv converter
import argparse
import yaml_ext

def main( ckt_file ):
    ckt_yaml = yaml_ext.file_load(ckt_file)

    # Find all the keys
    keys = list()
    for test in ckt_yaml['tests']:
        with open(f"{ckt_yaml['src_dir']}/run_orig/{test}.mdl", 'r') as f:
            lines = f.readlines()
            state = False
            tempKeys = list()
            for line in lines:
                if 'alias' in line:
                    state = True
                if '}' in line:
                    state = False
                if not state and 'export' in line:
                    tempKeys.append(line.split()[2])
        keys = keys + tempKeys
    
    # Write meas.csv
    with open(f"{ckt_yaml['src_dir']}/{ckt_yaml['meas_csv']}", 'w') as f:
        f.write("name,unit,err_fix_value,norm_method,norm_coef,optimize,spec_value,obj_base_value\n")
        for key in keys:
            f.write(f"{key},,,,,,,\n")
    print(f"create_meas: File 'ckts/{ckt_yaml['meas_csv']}' is converted from the following files:")
    for test in ckt_yaml['tests']:
        print(f"    {test}.mdl")
    return

if __name__ == "__main__":
    # Initialize parser
    parser = argparse.ArgumentParser(description="Optimizer")

    # Positional argument (required)
    parser.add_argument("ckt", help="Ckt YAML file to be used", type=str)

    # Accessing the values
    args = parser.parse_args()
    main(args.ckt)
    